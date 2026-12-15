"""시선추정 엔진 어댑터 (GazeCtrl 이식, ARCHITECTURE.md #16 Phase 2).

`GazeTracker`는 MediaPipe 랜드마크 감지 + 블링크/자리맞추기 게이팅을 맡고,
실제 "구역을 어떻게 맞히는가"는 전부 `core/zone_model.py`(numpy+sklearn만
쓰는 순수 계산 모듈)에 위임한다. 이 파일의 공개 계약(메서드/속성 이름)은
Phase 2 이전과 하나도 안 바뀐다 - `main.py`의 `_start_calibration()`이 이름
으로 15개 속성을 직접 대입하기 때문이다.

Phase 2에서 삭제한 것: OpenVINO 전체(시선벡터 CNN, 눈 크롭/CLAHE/감마/블러
전처리), `solvePnP` 폴백(메트릭 변환행렬만 남김 - branch flip이 원리적으로
불가능해 §15.4의 필터 자체가 불필요해졌다), Kalman 스무딩 전체(이산 라벨엔
스무딩할 궤적이 없다는 판단), 히스테리시스 투표(틀린 구역에 고정되는 실패
모드가 있었다, §15.20), `quick_refit()`과 그 호출부(검증 없는 온라인
학습 - MLP 앙상블은 재학습이 초 단위라 dwell마다 돌릴 수 없다), 이상치
그룹 필터(전제였던 "점프 구간" 자체가 곧 사라진다), 눈꺼풀/홍채 계열 18차원
피처(→ 4차원 `irisA_t/v`, `irisB_t/v`로 교체).
"""
import time
from datetime import datetime

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pickle
import os
from collections import Counter
from core.accuracy_log import (
    log_retrain, log_calibration_summary, log_blink_removal,
    log_raw_calibration_samples, log_image_blend_decision,
)
from core import diagnostics
from core.zone_model import (
    extract_features, ZoneEnsemble, FEATURE_NAMES, FEATURE_DIM,
    FAST_ENSEMBLE_SEEDS, N_ZONES,
    EYE_A_CORNERS, EYE_B_CORNERS, IRIS_A_CENTER, IRIS_B_CENTER,
)
from config import BASE_DIR

# 이미지 기반 보조 시선 신호(FocusCam 스타일, PyTorch, 선택 사항) - import는
# 항상 시도하고, torch 존재 여부는 eye_image_model.torch_available()로 매번
# 다시 확인한다. import 자체가 실패하면(옛 체크아웃 등) None으로 두고 이미지
# 경로를 비활성화한다.
try:
    import core.eye_image_model as eye_image_model
except Exception:
    eye_image_model = None

# mediapipe>=0.10.x는 mp.solutions.face_mesh를 제거하고 Tasks API로 통합했다.
# FaceLandmarker는 .task 모델을 최초 실행 시 1회 다운로드하며, 478개 랜드마크
# 인덱스는 레거시 Face Mesh(refine_landmarks=True)와 동일해 아래 LEFT_EYE_IDX/
# RIGHT_EYE_IDX를 그대로 재사용한다.
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
FACE_MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")


def _ensure_face_model():
    if not os.path.exists(FACE_MODEL_PATH):
        import urllib.request
        print("얼굴 랜드마크 모델 다운로드 중...", FACE_MODEL_URL)
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
    return FACE_MODEL_PATH


ZONE_NAMES = [
    "좌상단", "우상단",
    "좌중상", "우중상",
    "좌중하", "우중하",
    "좌하단", "우하단"
]

# 눈 감음(블링크) 판정 임계값 - 눈 랜드마크 bounding box의 세로/가로 비율
# (EAR과 같은 원리). 사람마다 뜬 눈 비율이 달라 고정값 하나로는 부정확하므로,
# 캘리브레이션 Phase 0에서 각자의 "눈 뜬 상태" 평균 비율을 재서 그 값의
# EYE_OPEN_BASELINE_BLINK_FRAC 미만이면 블링크로 판정한다. 이 상수는 Phase 0
# 이전(앱 첫 실행 등)에만 쓰는 기본값(fallback)이다.
EYE_OPEN_RATIO_THRESHOLD = 0.12
# 세션 조건 기록용 밝기 표본 추출 간격(collect_last) - 세션 내내 거의 안
# 변하는 값이라 촘촘히 잴 필요가 없다.
BRIGHTNESS_SAMPLE_EVERY = 5
# 원래 20%였는데, 실측(blink_log.csv)해보니 실제 블링크에서도 눈 뜬 비율이
# 그 밑으로 거의 안 떨어져서 필터링이 사실상 작동 안 하고 있었다 - 50%로 완화.
# (2026-09-15) 50% -> 40%. 50%에선 화면 아랫줄을 볼 때 눈꺼풀이 내려온 멀쩡한
# 응시 프레임까지 블링크로 버려서 좌하단/우하단 dwell이 안 찼다(_is_blink 참고).
# 기록된 프레임으로 비율별로 다시 돌려본 결과(양쪽 눈 다 미달 규칙 기준):
#   실사용 19:42 이후 버려진 134프레임 중 계속 버려지는 수 - 50%: 46, 40%: 7, 35%: 3
#   캘리브레이션 윗줄(대부분 진짜 깜빡임) 168개 중 계속 걸러지는 수 - 50%: 145, 40%: 84, 35%: 51
# 40%는 아랫줄 응시 손실을 대부분 없애면서 깜빡임 필터를 절반은 유지하는
# 지점이다. 그래도 아랫줄이 뻑뻑하면 35%까지는 실측상 여지가 있다.
EYE_OPEN_BASELINE_BLINK_FRAC = 0.4

# blendshape을 못 받았을 때(옵션 미지원 mediapipe 등) _eye_look_down()이
# 쓸 대체값 - 진단 전용 값(session_condition_stats)이라 그냥 0으로 둔다.
EYE_LOOK_DOWN_FALLBACK = 0.0

# 저장 포맷 버전 - load()가 이 값과 다르면 무조건 거부한다. 18차원 RandomForest
# 시절 pkl이나, core/variants.py(삭제됨)의 클래스를 참조하던 pkl을 조용히
# 잘못 복원하는 대신 재캘리브레이션을 안내하기 위한 것(031fd3b의 교훈 -
# "길이는 같은데 의미가 밀린" 사고를 포맷 버전 하나로 원천 차단한다).
# "wbwi-gaze-2" -> "wbwi-gaze-3": 이미지 기반 보조 신호(image_clf_blob/
# image_blend_accepted) 필드 추가 - 이전 버전 pkl에는 이 필드가 아예 없어서
# 그냥 두면 .get()이 기본값으로 조용히 넘어가긴 하지만, 버전 자체를 올려서
# "이 세션은 새 기능을 한 번도 안 거쳤다"를 명시적으로 드러낸다.
SAVE_FORMAT = "wbwi-gaze-3"

# 캘리브레이션 "라운드" 그룹 상한 - collect_calibration(round_group=...)로
# 들어오는 진짜 캘리브레이션 라운드는 0..SELECT_ROUNDS-1 값만 쓴다.
# finetune()의 select_mask(=groups < SELECT_ROUNDS)가 이 경계로 "변형 선택
# fold 구성에 넣을 표본"과 "Phase 3/온라인 보정처럼 최종 학습에만 넣을
# 표본"을 가른다 - 후자가 fold에 섞이면 2구역짜리 fold가 나와 변형 선택이
# 오염된다(§16 계획). 이 단계(Phase 2)는 아직 main.py가 옛 16포인트 루프를
# 쓰므로, round_group = point_index % SELECT_ROUNDS로 4개의 "가짜 라운드"에
# 매핑한다 - 진짜 GazeCtrl 라운드 프로토콜은 Phase 3에서 들어온다.
SELECT_ROUNDS = 4


class GazeTracker:
    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h

        self.ensemble = ZoneEnsemble()
        self.is_trained = False
        self.save_path = os.path.join(BASE_DIR, "gaze_model.pkl")
        # 변형 선택(2헤드 x 4드리프트마스크 LORO 비교)은 캘리브레이션당 최초
        # finetune() 호출에서만 하고, 이후(Phase 3 세트 경계 등) 재호출되면
        # 확정된 구성으로 재적합만 한다 - 8변형을 매번 채점하면 호출당 십수
        # 초가 걸려 캘리브레이션 1회가 몇 분씩 "재학습 중" 화면으로 날아간다
        # (ARCHITECTURE.md #16 학습 비용 실측).
        self._variant_locked = False

        # MediaPipe Tasks API(mediapipe>=0.10.x는 mp.solutions.face_mesh를 제거).
        # VIDEO 모드 + detect_for_video는 프레임 간 추적 상태를 유지해서 IMAGE
        # 모드(매 프레임 완전 재탐지)보다 안정적이고 빠르다.
        #
        # model_asset_path(경로 문자열)로 넘기면 한글/공백 섞인 폴더명(예: "바탕
        # 화면")에서 mediapipe 네이티브(C++) 파일 오프너가 "Unable to open file
        # (errno=-1)"로 실패한다 - 비-ASCII 경로를 못 여는 Windows 한정 버그로,
        # 파이썬 자체로는 같은 경로를 문제없이 읽을 수 있다. 그래서 파일을
        # 파이썬에서 직접 읽어 바이트로 넘기는 model_asset_buffer를 쓴다.
        with open(_ensure_face_model(), "rb") as f:
            face_model_bytes = f.read()
        # output_face_blendshapes / output_facial_transformation_matrixes는 같은
        # detect_for_video 호출이 이미 계산한 값을 반환할지만 정하는 옵션이다 -
        # 켜도 추론이 한 번 더 돌지 않는다.
        # (1) blendshape 52개 - eyeLook* 계열은 진단 전용(_eye_look_down)으로
        #     session_condition_stats에만 남고 4차원 모델 피처엔 안 들어간다.
        # (2) 메트릭 얼굴 변환행렬 - 머리자세(yaw/pitch)의 유일한 소스(아래
        #     _get_head_pose). solvePnP+RQDecomp3x3(branch flip 가능)를 대체해서
        #     그 폴백 경로 자체를 Phase 2에서 없앴다.
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=face_model_bytes),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.7,
                min_tracking_confidence=0.7,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        # 최근 프레임의 blendshape/변환행렬/랜드마크 - _detect_landmarks가 매 프레임 갱신.
        self.last_blendshapes = None
        self.last_matrix_pose = None
        self.last_landmarks = None
        self._warned_no_blendshape = False  # 경고를 한 번만 찍기 위한 플래그
        self._warned_no_matrix_pose = False
        self._feature_layout_checked = False
        # _detect_landmarks()가 쓰는 단조 증가 타임스탬프 카운터(절대값은
        # 무관, 0부터 시작 가능 - 상세 이유는 _detect_landmarks 참고).
        self._ts_ms = 0
        # observe()가 마지막으로 감지한 (frame, landmarks, w, h) - predict_from_last()/
        # collect_last()가 읽는다. observe() 없이 그 둘을 부르면 None 언패킹으로
        # TypeError가 나는데, 호출 순서 계약을 조용히 넘어가지 않도록 의도된 것이다.
        self._last_ctx = None

        # 진단 로그에 "어느 구역/단계에서 나온 프레임인지" 붙이는 문맥 -
        # collect_last()가 프레임마다 세팅하고, 실시간 예측(predict_from_last)
        # 에서는 zone이 None으로 남는다.
        self.diag_session_id = None
        self.diag_zone = None
        self.diag_phase = None
        # _get_features()가 프레임을 버린 마지막 사유(호출부가 None의 원인을 구분용).
        self.last_reject_reason = None

        # 랜드마크 인덱스 - _eye_open_ratio(블링크)/_get_face_position_features
        # (진단)/core.zone_model.extract_features(모델 피처, 눈꼬리만 재사용)가
        # 공유한다.
        self.LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155,
                               133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249,
                               263, 466, 388, 387, 386, 385, 384, 398]

        self.cal_features = []
        self.cal_labels   = []
        self.cal_groups   = []  # 같은 "수집 구간"끼리 묶는 id - LORO/train-test
                                 # 분할이 프레임이 아니라 이 구간 단위로 이뤄진다.
        # cal_features와 나란히 쌓는 머리자세(yaw,pitch) - 드리프트 보정(H)의
        # 입력일 뿐 모델 피처(cal_features)에는 안 들어간다(raw 랜드마크 기반
        # 피처라 머리자세는 보정에만 쓰고 피처로는 안 쓰는 GazeCtrl 설계).
        self.cal_head = []
        # 세션 조건 기록용(session_condition_stats) - 4차원 모델 피처엔 없는
        # 진단 전용 값(얼굴 위치/눈 크기/머리자세/눈꺼풀/eyeLookDown)을 채택된
        # 프레임마다 쌓는다. 순서는 session_condition_stats()의 `names`와 맞아야 한다.
        self._cal_cond = []
        self._cal_brightness  = []
        self._cal_frame_count = 0
        # SELECT_ROUNDS-1에서 시작 - 첫 자동증가 값이 SELECT_ROUNDS(=4)가 되어
        # 진짜 캘리브레이션 라운드(0..3)와 절대 안 겹친다(SELECT_ROUNDS 정의
        # 참고).
        self._next_group_id = SELECT_ROUNDS - 1
        self._last_cal_group_key = None  # (zone, segment) - round_group 없이 부를 때만 사용
        # 원본 캘리브레이션 데이터를 calibration_data_d4.csv에 남기기 위한 상태 -
        # finetune()이 한 캘리브레이션 안에서 여러 번 불려도 이미 기록한 샘플을
        # 중복으로 안 쓰게 지금까지 기록한 개수를 기억해둔다.
        self._raw_log_committed_count = 0
        self._cal_session_id = None

        # 이미지 기반 보조 신호(core/eye_image_model.py, 선택 사항) - torch가
        # 없거나 아직 학습/채택되지 않았으면 image_clf가 None인 채로 남고,
        # predict_from_last()는 랜드마크 전용 경로 그대로 동작한다(회귀 없음).
        self.cal_eye_crops = []       # cal_features와 나란히 쌓는 (2,32,32) 크롭
        self.image_clf = None         # 채택되면 core.eye_image_model.ImageZoneClassifier
        self.image_blend_accepted = False

        # 투표 버퍼 - None(얼굴 소실/블링크/거부)도 한 표로 세는 절대다수
        # 다수결이다(왜 그런지는 _vote() 참고). smooth_size=7, 절대다수(>=4) 요구.
        self.smooth_buffer = []
        self.smooth_size   = 7
        self.eye_open_baseline = None  # Phase 0에서 잰 "눈 뜬 상태" 평균 비율
        self.blink_threshold   = EYE_OPEN_RATIO_THRESHOLD  # baseline 재기 전까지의 기본값
        self.last_gaze_pos = None  # 가장 최근 predict_from_last() 호출의 화면 좌표 추정치(빨간 점 표시용)
        self.last_confidence = None  # 가장 최근 predict_from_last() 호출의 확신도(1위 확률)
        self.last_eye_open_ratio = None  # 가장 최근 관측의 눈 뜬 비율(블링크 토글용) - 얼굴 못 찾으면 None
        # 자리 맞추기 화면 미리보기에 겹쳐 그릴 눈 벡터 - get_face_guide_status가
        # 채운다(그 프레임의 유일한 detect 결과를 재사용). 얼굴을 못 찾으면 None.
        self.last_eye_overlay = None

        # 메트릭 변환행렬 머리 각도(yaw/pitch) 오프셋 - 웹캠이 화면 중앙이
        # 아닌 위치/각도에 달려있으면 정면(화면 중앙)을 봐도 yaw/pitch가 0이
        # 아닌 고정 편향으로 읽힌다. Phase 0(화면 중앙 응시)에서 이 값을 재서
        # 오프셋으로 등록하면 이후 모든 머리 각도 계산에서 뺄 수 있다(기본값 0).
        self.yaw_offset   = 0.0
        self.pitch_offset = 0.0

    # ---------------------------------------------------------- 실시간 상태 리셋

    def reset_kalman(self):
        """호출부 호환용 별칭(main.py 등 6곳) - Kalman은 Phase 2에서 삭제됐다
        (모듈 docstring 참고). 이 이름은 한 릴리스만 유지하고 실제 동작은
        reset_runtime()에 위임한다."""
        self.reset_runtime()

    def reset_runtime(self):
        """예측용 실시간 상태(투표 버퍼/좌표/확신도)를 초기화한다 - 새
        세션/Phase처럼 완전히 새로 시작하는 지점에서만 호출한다."""
        self.smooth_buffer = []
        self.last_gaze_pos = None
        self.last_confidence = None

    def clear_smooth_buffer(self):
        """다수결 투표 버퍼를 비운다 - Phase 3처럼 정답 구역이 갑자기
        바뀌는 지점에서 이전 구역의 표가 새 구역 판정에 섞이지 않게 한다.
        학습 데이터/재학습과는 무관한, 순수 실시간 표시용 상태라 호출해도
        정확도에 해가 없다."""
        self.smooth_buffer = []

    # ---------------------------------------------------------- 머리자세/랜드마크

    def _get_head_pose(self):
        """메트릭 변환행렬에서 머리자세(yaw, pitch)를 도 단위로 뽑는다(Phase 0
        오프셋을 뺀 값) - `_extract_matrix_pose`가 이미 계산해둔 값을 그대로
        읽는다(branch flip이 원리적으로 불가능한 이유는 그 메서드 docstring 참고).

        Phase 2에서 solvePnP 폴백을 삭제했다 - 변환행렬을 못 받으면(옵션
        미지원 mediapipe 등) (None, None)을 돌려주고 그 프레임은 버려진다
        (_get_features의 no_head_pose 사유)."""
        mp_pose = self.last_matrix_pose
        if mp_pose is None:
            if not self._warned_no_matrix_pose:
                self._warned_no_matrix_pose = True
                print("[gaze] 변환행렬을 못 받았어요 - "
                      "output_facial_transformation_matrixes 확인 필요.")
            return None, None
        yaw, pitch = mp_pose[0], mp_pose[1]
        return yaw - self.yaw_offset, pitch - self.pitch_offset

    def _eye_open_ratio(self, landmarks, indices):
        """눈 랜드마크 bounding box의 세로/가로 비율 - 감을수록 0에 가까워진다.
        정규화 좌표(0~1)로 계산하므로 프레임 크기와 무관하다."""
        xs = [landmarks[i].x for i in indices]
        ys = [landmarks[i].y for i in indices]
        width  = max(xs) - min(xs)
        height = max(ys) - min(ys)
        return height / width if width > 0 else 0.0

    def _detect_landmarks(self, frame):
        """VIDEO 모드 FaceLandmarker 호출 - 프레임 간 추적 상태를 유지하려면
        타임스탬프가 매 호출마다 단조 증가해야 한다. 이 제약 때문에 같은
        프레임에 두 번 부르면 안 된다(observe() 참고 - Phase 0에서 이 규칙을
        어기던 3곳을 고쳤다).

        타임스탬프는 벽시계 ms 대신 단조 증가 카운터를 쓴다 - 벽시계는
        밀리초 해상도라 같은 밀리초 안에 두 번 불리면 같은 타임스탬프가
        나가 VIDEO 모드가 조용히 오작동할 수 있다."""
        self._ts_ms = max(self._ts_ms + 1, int(time.perf_counter() * 1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, self._ts_ms)
        if not result.face_landmarks:
            self.last_blendshapes = None
            self.last_matrix_pose = None
            self.last_landmarks = None
            return None
        # 같은 호출이 이미 계산해둔 부산물을 챙긴다(__init__의 두 옵션 참고).
        # 진단/드리프트보정 전용이라 실패해도 파이프라인이 멈추지 않아야 한다.
        self.last_blendshapes = self._extract_blendshapes(result)
        self.last_matrix_pose = self._extract_matrix_pose(result)
        self.last_landmarks = result.face_landmarks[0]
        return self.last_landmarks

    @staticmethod
    def _extract_blendshapes(result):
        """{카테고리 이름: 점수} - 첫 호출에서 전체 이름 목록을 diagnostics에
        넘겨 프로브 컬럼을 확정시킨다. eyeLook*/eyeBlink* 같은 이름은 ARKit-52
        관례에서 온 것이고 공식 문서가 이름을 나열해주지 않아서, 코드에
        하드코딩하지 않고 모델이 실제로 내주는 이름을 그대로 쓴다."""
        blend = getattr(result, "face_blendshapes", None)
        if not blend:
            return None
        try:
            cats = blend[0]
            if diagnostics.probe_blend_names() is None:
                diagnostics.set_blend_names([c.category_name for c in cats])
            return {c.category_name: float(c.score) for c in cats}
        except Exception:
            return None

    def _eye_look_down(self):
        """blendshape의 eyeLookDown 좌우 평균 - **진단 전용**(Phase 2 이후
        모델 피처가 아니다, session_condition_stats에만 쓰인다). 눈꺼풀이
        얼마나 "열렸나"가 아니라 눈이 어느 방향으로 회전했나에 지도학습된
        값이라, 4차원 모델이 이 사용자의 세로를 못 잡을 때(§16 계획의 R1)
        재검토 재료로 값싸게 남겨둔다.

        blendshape을 못 받았으면 EYE_LOOK_DOWN_FALLBACK을 돌려준다."""
        blend = self.last_blendshapes
        if not blend:
            if not self._warned_no_blendshape:
                self._warned_no_blendshape = True
                print("[gaze] blendshape을 받지 못했다 - eyeLookDown 진단값이 "
                      "0으로 고정됩니다(모델 자체엔 영향 없음). "
                      "FaceLandmarkerOptions의 output_face_blendshapes 확인 필요.")
            return EYE_LOOK_DOWN_FALLBACK
        l = blend.get("eyeLookDownLeft")
        r = blend.get("eyeLookDownRight")
        if l is None or r is None:
            if not self._warned_no_blendshape:
                self._warned_no_blendshape = True
                print(f"[gaze] eyeLookDown 카테고리를 못 찾았다 - 사용 가능한 "
                      f"이름: {sorted(blend)[:8]}...")
            return EYE_LOOK_DOWN_FALLBACK
        return (float(l) + float(r)) / 2.0

    @staticmethod
    def _extract_matrix_pose(result):
        """메트릭 얼굴 변환행렬 -> (yaw, pitch, roll, R 9개, tx, ty, tz).

        pitch를 `atan2(-R20, hypot(R21, R22))`로 뽑는 이유: sqrt가 항상
        양수라 pitch가 [-90, +90]으로 **유일하게** 결정되고, RQDecomp3x3처럼
        수학적으로 동등한 두 분해 사이를 오가는 branch flip이 원리적으로
        불가능하다. ZYX(yaw-pitch-roll) 관례를 가정했는데 축/부호 관례가
        틀렸을 수 있으므로, 회전행렬 원소 9개를 로그에 그대로 남겨
        오프라인에서 다시 뽑을 수 있게 해둔다.
        """
        mats = getattr(result, "facial_transformation_matrixes", None)
        if not mats:
            return None
        try:
            m = np.asarray(mats[0], dtype=np.float64).reshape(4, 4)
            r = m[:3, :3]
            yaw   = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
            pitch = np.degrees(np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2])))
            roll  = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
            tx, ty, tz = m[0, 3], m[1, 3], m[2, 3]
            return (yaw, pitch, roll, r.reshape(-1).tolist(), tx, ty, tz)
        except Exception:
            return None

    def sample_baseline(self, frame):
        """Phase 0 기준값 측정용 - (1) 양쪽 눈 뜬 비율의 평균과 (2) 머리
        각도(yaw/pitch, 아직 오프셋 보정 전 raw 값 - 이 값 자체가 오프셋을
        재는 재료라 보정하면 안 됨)를 같이 계산한다. 이 시점엔 사용자가
        화면 중앙(정면)을 보고 있다고 가정하므로, 여기서 잰 yaw/pitch를
        set_headpose_baseline()에 등록하면 이후 모든 머리 각도 계산에서
        빼줄 수 있다. 얼굴을 못 찾으면 None, 머리 각도만 못 구했으면
        yaw/pitch가 None."""
        landmarks = self._detect_landmarks(frame)
        if landmarks is None:
            return None
        left  = self._eye_open_ratio(landmarks, self.LEFT_EYE_IDX)
        right = self._eye_open_ratio(landmarks, self.RIGHT_EYE_IDX)
        eye_open_ratio = (left + right) / 2.0
        raw_yaw, raw_pitch = self._get_head_pose()
        return eye_open_ratio, raw_yaw, raw_pitch

    def get_eye_open_ratio(self, frame):
        """블링크 기반 아이트래커 온/오프 토글용 - sample_baseline과 달리 머리
        각도는 계산하지 않고 눈 뜬 비율만 가볍게 구한다. 메뉴 화면처럼 그
        프레임에 predict_from_last()가 따로 불리지 않는 곳에서만 호출한다
        (둘 다 부르면 같은 프레임에 얼굴 인식을 두 번 돌리는 셈이라 VIDEO
        모드 제약에 어긋난다) - Home 이하 화면에서는 대신 predict_from_last가
        이미 채워둔 last_eye_open_ratio를 재사용한다. 얼굴을 못 찾으면 None."""
        landmarks = self._detect_landmarks(frame)
        if landmarks is None:
            return None
        left  = self._eye_open_ratio(landmarks, self.LEFT_EYE_IDX)
        right = self._eye_open_ratio(landmarks, self.RIGHT_EYE_IDX)
        return (left + right) / 2.0

    def set_eye_open_baseline(self, baseline_ratio):
        """Phase 0에서 측정한 '눈 뜬 상태' 평균 비율의 EYE_OPEN_BASELINE_
        BLINK_FRAC(50%) 미만을 블링크 임계값으로 삼는다."""
        self.eye_open_baseline = baseline_ratio
        self.blink_threshold = baseline_ratio * EYE_OPEN_BASELINE_BLINK_FRAC

    def set_headpose_baseline(self, yaw_offset, pitch_offset):
        """Phase 0에서 잰 "정면일 때의" yaw/pitch를 오프셋으로 등록한다 -
        웹캠이 화면 중앙이 아닌 다른 위치/각도에 있어서 생기는, 사람/웹캠
        배치마다 다른 고정 편향을 앞으로의 모든 머리 각도 계산에서 뺀다."""
        self.yaw_offset   = yaw_offset
        self.pitch_offset = pitch_offset

    def get_face_guide_status(self, frame):
        """자리 맞추기 화면(Phase 0 이전)에서 쓴다 - 캘리브레이션 전에 사용자가
        카메라 앞 표준 위치/거리에 앉았는지 확인한다. 이 메서드가 그 프레임의
        유일한 _detect_landmarks() 호출이어야 한다(VIDEO 모드 제약).

        얼굴 랜드마크 전체의 x/y 최소·최대로 중심(cx, cy)과 폭(width, 전부
        화면 대비 정규화 0~1)을 구한다.

        덤으로 `self.last_eye_overlay`에 미리보기용 눈 벡터 기하도 채운다
        (main.py의 _draw_face_guide가 읽는다) - 이 메서드가 그 프레임의
        유일한 detect 호출이라 여기서 채워야, 그리기 쪽이 detect를 한 번
        더 부르지 않는다."""
        landmarks = self._detect_landmarks(frame)
        if landmarks is None:
            self.last_eye_overlay = None
            return False, None, None, None
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        width = max(xs) - min(xs)
        self.last_eye_overlay = self._build_eye_overlay(landmarks, frame)
        return True, cx, cy, width

    def _build_eye_overlay(self, landmarks, frame):
        """자리 맞추기 미리보기에 겹쳐 그릴 눈 벡터 기하 - 좌표는 전부 프레임
        대비 정규화(0~1)라, 그리는 쪽이 미리보기 크기에 그대로 곱하면 된다.

        눈마다 눈꼬리 두 점(a, b)과 그 중점(mid), 홍채 중심(iris)을 준다 -
        core.zone_model._eye_features가 t(눈꼬리 벡터 a->b 위 홍채 위치 비율)와
        v(중점 대비 홍채의 세로 오프셋/눈 길이)를 재는 데 쓰는 바로 그 점들이다.
        즉 mid -> iris 화살표가 곧 모델이 보는 "눈 벡터"다.

        features는 정규화 좌표가 아니라 실제 프레임 크기로 뽑는다 - t/v는
        스케일 불변이지만 가로/세로 비율이 1:1이 아니면 값이 달라지므로,
        화면에 찍는 숫자를 실제 파이프라인(extract_features(landmarks, w, h))
        과 맞추려면 프레임 크기 그대로 써야 한다.

        진단/표시 전용이라 실패해도 앱이 죽으면 안 된다 - 예외는 삼키고 None."""
        try:
            h, w = frame.shape[:2]

            def pt(idx):
                p = landmarks[idx]
                return (float(p.x), float(p.y))

            eyes = []
            for (corner_a, corner_b), iris_idx in (
                    (EYE_A_CORNERS, IRIS_A_CENTER), (EYE_B_CORNERS, IRIS_B_CENTER)):
                ax, ay = pt(corner_a)
                bx, by = pt(corner_b)
                ix, iy = pt(iris_idx)
                eyes.append({
                    "a": (ax, ay), "b": (bx, by), "iris": (ix, iy),
                    "mid": ((ax + bx) / 2.0, (ay + by) / 2.0),
                })
            return {
                "eyes": eyes,
                "features": tuple(float(v) for v in extract_features(landmarks, w, h)),
            }
        except Exception:
            return None

    def _get_face_position_features(self, landmarks):
        """iTracker(Eye Tracking for Everyone, CVPR 2016)의 face grid
        아이디어를 3차원으로 축약한 것 - **진단 전용**(Phase 2 이후 모델
        피처가 아니다, session_condition_stats에만 쓰인다). 양 눈 중심의
        정규화 좌표(cx, cy)로 얼굴 위치를, 두 눈 사이 거리로 카메라와의
        거리(가까울수록 큼)를 근사한다."""
        lx = np.mean([landmarks[i].x for i in self.LEFT_EYE_IDX])
        ly = np.mean([landmarks[i].y for i in self.LEFT_EYE_IDX])
        rx = np.mean([landmarks[i].x for i in self.RIGHT_EYE_IDX])
        ry = np.mean([landmarks[i].y for i in self.RIGHT_EYE_IDX])
        cx = (lx + rx) / 2.0
        cy = (ly + ry) / 2.0
        eye_dist = float(np.hypot(rx - lx, ry - ly))
        return cx, cy, eye_dist

    def _reject(self, reason, **kw):
        """프레임을 버릴 때 사유를 기록한다(진단 전용, 동작 변화 없음).
        진단 코드가 앱을 죽이면 안 되니 예외는 삼킨다."""
        self.last_reject_reason = reason
        try:
            diagnostics.log_reject(self.diag_session_id, self.diag_zone,
                                    self.diag_phase, reason, **kw)
        except Exception:
            pass

    # ---------------------------------------------------------- 특징 추출

    def _is_blink(self, left_ratio, right_ratio):
        """양쪽 눈이 **둘 다** 기준 밑이어야 블링크로 보고 프레임을 버린다.

        예전엔 한쪽 눈만 기준 밑이어도 버렸다(or). 그런데 진짜 블링크는 두 눈이
        같이 감기는 반면, 화면 아래쪽을 볼 때는 눈꺼풀이 내려오면서 카메라
        각도상 한쪽 눈만 유독 작게 잡히는 경우가 흔하다 - 이걸 블링크로 착각해
        멀쩡한 응시 프레임을 버리고 있었다(2026-09-15 실측):

        - 캘리브레이션 25세션 누적, 블링크로 버려진 프레임의 구역별 비율:
          윗줄 좌상단 5.0% / 우상단 5.5%인데 아랫줄은 좌중하 15.8%,
          좌하단 16.4%, 우하단 35.3% - 아래를 볼수록 몰려서 버려진다.
        - 캘리브레이션 직후 실사용 135프레임이 블링크로 버려졌는데 그중
          왼눈만 기준 밑인 게 대부분(왼눈 기준미달 132 / 오른눈 50).

        실사용에서 프레임이 버려지면 None 표가 되고, 7프레임 절대다수 투표가
        None으로 끝나 구역이 아예 안 잡힌다 - "좌하단만 dwell이 안 찬다"는
        증상의 원인. 캘리브레이션은 버려지면 그냥 더 기다려서 40개를 채우니
        모델 자체는 멀쩡해 보여서(검증 100%) 원인이 가려져 있었다.

        수집(_get_features)과 예측(predict_from_last) 양쪽이 같은 판정을 써야
        학습 데이터와 실사용 입력의 분포가 어긋나지 않는다 - 그래서 한 곳에
        모았다."""
        return left_ratio < self.blink_threshold and right_ratio < self.blink_threshold

    def _get_features(self, frame, landmarks, w, h, for_collection=False):
        """4차원 홍채 피처(core.zone_model.extract_features) + 게이트
        (얼굴 소실/블링크/머리자세 없음). detect는 호출부(observe()를 거친
        predict_from_last()/collect_last())가 이미 했다 - 이 함수 자체는
        detect를 부르지 않는다.

        반환: `(features(4,) float32, (yaw, pitch))` 또는 `(None, None)`.
        head_pose는 드리프트 보정 입력(H)과 세션 조건 로깅에 쓰이고, 모델
        입력(features)에는 안 들어간다(GazeCtrl 설계)."""
        if landmarks is None:
            self.last_eye_open_ratio = None
            self._reject("no_landmarks")
            return None, None

        left_ratio  = self._eye_open_ratio(landmarks, self.LEFT_EYE_IDX)
        right_ratio = self._eye_open_ratio(landmarks, self.RIGHT_EYE_IDX)
        self.last_eye_open_ratio = (left_ratio + right_ratio) / 2.0
        if self._is_blink(left_ratio, right_ratio):
            # 눈 감은 프레임은 홍채 위치가 노이즈라 버린다(수집/예측 양쪽 적용,
            # 상세 이유는 _is_blink 참고).
            log_blink_removal(left_ratio, right_ratio, self.blink_threshold)
            self._reject("blink", left_ratio=left_ratio,
                          right_ratio=right_ratio,
                          blink_threshold=self.blink_threshold)
            return None, None

        yaw, pitch = self._get_head_pose()
        if yaw is None:
            self._reject("no_head_pose")
            return None, None

        features = extract_features(landmarks, w, h)
        if not np.all(np.isfinite(features)):
            self._reject("feature_nan")
            return None, None

        # 여기까지 왔으면 이 프레임은 어떤 필터에도 안 걸렸다.
        self.last_reject_reason = None

        # 조립 결과와 FEATURE_NAMES의 길이를 첫 프레임에 한 번 대조한다 -
        # core.zone_model.extract_features()의 반환 차원이 FEATURE_NAMES와
        # 어긋나면 session_condition_stats/pkl 배치 검증이 조용히 잘못된다
        # (031fd3b의 교훈, §15.19). 매 프레임 검사할 필요는 없으므로 한 번만.
        if not self._feature_layout_checked:
            self._feature_layout_checked = True
            if len(features) != len(FEATURE_NAMES):
                print(f"[gaze] !! 특징 벡터 길이({len(features)})와 "
                      f"FEATURE_NAMES({len(FEATURE_NAMES)})가 다릅니다 - "
                      f"core/zone_model.py를 확인하세요.")

        look_dn = self._eye_look_down()
        try:
            diagnostics.log_probe(
                self.diag_session_id, self.diag_zone, self.diag_phase,
                features=features, look_dn=look_dn,
                matrix_pose=self.last_matrix_pose,
                blendshapes=self.last_blendshapes,
            )
        except Exception:
            pass

        if for_collection:
            # 세션 조건 기록용 - 4차원 모델 피처엔 없는 진단 값들을 채택된
            # 프레임마다 쌓는다(session_condition_stats 참고).
            face_cx, face_cy, eye_dist = self._get_face_position_features(landmarks)
            self._cal_cond.append((
                face_cx, face_cy, eye_dist, yaw / 90.0, pitch / 90.0,
                left_ratio, right_ratio, look_dn,
            ))
            # 화면 밝기 표본 - 정확도가 세션마다 크게 널뛰는데(실측: 67세션
            # 평균 52%, 표준편차 28%p) 그 원인이 조명/자세 같은 촬영 조건인지
            # 확인할 데이터가 없었다. 몇 프레임에 한 번, 8픽셀 간격으로
            # 성기게 훑어서 평균만 낸다.
            self._cal_frame_count += 1
            if self._cal_frame_count % BRIGHTNESS_SAMPLE_EVERY == 0:
                self._cal_brightness.append(float(frame[::8, ::8].mean()))

        # 디버그 오버레이
        cv2.putText(frame,
            f"t/v: ({features[0]:.2f},{features[1]:.2f})/({features[2]:.2f},{features[3]:.2f})",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
        cv2.putText(frame,
            f"head: yaw={yaw:.1f} pitch={pitch:.1f}",
            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

        return features, (yaw, pitch)

    # ---------------------------------------------------------- 관찰/수집/예측

    def observe(self, frame):
        """MediaPipe 랜드마크 감지를 프레임당 정확히 한 번 호출하고 캐시한다.

        같은 프레임에서 예측과 수집을 모두 해야 하는 경로(Phase 3 cal_verify,
        Prediction 강제보정, dwell 온라인 보정 수집창)를 위한 것 - `observe(frame)`
        한 번 뒤 `predict_from_last()`와 `collect_last(zone)`으로 결과를 나눠 쓴다.
        `predict_zone()`/`collect_calibration()`은 프레임당 하나만 부르는 나머지
        호출부를 위해 남아있고, 내부적으로 이 세 메서드를 조합한 것뿐이라 그쪽
        호출부는 안 바뀐다."""
        landmarks = self._detect_landmarks(frame)
        h, w = frame.shape[:2]
        self._last_ctx = (frame, landmarks, w, h)
        return self._last_ctx

    def predict_zone(self, frame):
        """프레임당 detect가 하나만 필요한 일반적인 경우의 편의 래퍼."""
        self.observe(frame)
        return self.predict_from_last()

    def _vote(self, zone_or_none):
        """7프레임 창에서 절대다수를 요구하는 다수결 - `None`(얼굴 소실/
        블링크/미검출)도 똑같이 한 표로 센다.

        GazeCtrl은 `None`을 버리고 세서, `None` 6개 사이에 낀 확신 예측
        1개가 이겨서 dwell까지 발동시킬 수 있었다(ARCHITECTURE.md #16
        조사 결과의 "이식 시 고쳐야 할 그쪽 약점"). `None`도 포함시켜서,
        거부된 프레임이 대부분인 창에서는 실제로 아무 것도 확정되지
        않게 한다 - dwell UI에서 그 대가는 "진행바가 잠깐 안 참"뿐이다."""
        self.smooth_buffer.append(zone_or_none)
        if len(self.smooth_buffer) > self.smooth_size:
            self.smooth_buffer.pop(0)
        counts = Counter(self.smooth_buffer)
        winner, win_n = counts.most_common(1)[0]
        if winner is None:
            return None
        if win_n * 2 <= len(self.smooth_buffer):  # 절대다수(과반) 미달
            return None
        return winner

    def predict_from_last(self):
        """observe()가 마지막으로 감지한 결과로 구역을 예측한다 - detect를
        다시 부르지 않는다.

        순서가 계약이다: 얼굴 소실 -> last_eye_open_ratio=None 후 None 투표
        / 얼굴 있음 -> **게이트보다 먼저** last_eye_open_ratio 갱신 -> 블링크면
        None 투표 / 미학습이면 None을 그대로 반환(투표에도 안 들어감 - 판단할
        모델 자체가 없다). 미학습·거부 프레임에서도 눈뜬비율이 갱신돼야
        블링크 2.4초 토글(main.py)이 살아있다."""
        frame, landmarks, w, h = self._last_ctx
        if landmarks is None:
            self.last_eye_open_ratio = None
            self._reject("no_landmarks")
            self.last_gaze_pos = None
            self.last_confidence = None
            return self._vote(None)

        left_ratio  = self._eye_open_ratio(landmarks, self.LEFT_EYE_IDX)
        right_ratio = self._eye_open_ratio(landmarks, self.RIGHT_EYE_IDX)
        self.last_eye_open_ratio = (left_ratio + right_ratio) / 2.0
        if self._is_blink(left_ratio, right_ratio):
            log_blink_removal(left_ratio, right_ratio, self.blink_threshold)
            self._reject("blink", left_ratio=left_ratio,
                          right_ratio=right_ratio,
                          blink_threshold=self.blink_threshold)
            self.last_gaze_pos = None
            self.last_confidence = None
            return self._vote(None)

        if not self.is_trained:
            return None

        yaw, pitch = self._get_head_pose()
        if yaw is None:
            self._reject("no_head_pose")
            return self._vote(None)

        features = extract_features(landmarks, w, h)
        if not np.all(np.isfinite(features)):
            self._reject("feature_nan")
            return self._vote(None)
        self.last_reject_reason = None

        look_dn = self._eye_look_down()
        try:
            diagnostics.log_probe(
                self.diag_session_id, self.diag_zone, self.diag_phase,
                features=features, look_dn=look_dn,
                matrix_pose=self.last_matrix_pose,
                blendshapes=self.last_blendshapes,
            )
        except Exception:
            pass
        cv2.putText(frame,
            f"t/v: ({features[0]:.2f},{features[1]:.2f})/({features[2]:.2f},{features[3]:.2f})",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

        X = features.reshape(1, -1).astype(np.float32)
        H = np.array([[yaw, pitch]], dtype=np.float32)
        try:
            proba = self.ensemble.predict_proba(X, H)[0]
        except Exception as e:
            # 저장된 앙상블이 지금 코드와 안 맞는 등 예기치 못한 실패 -
            # save()/load()의 3중 가드가 이런 경우 대부분을 미리 막지만,
            # 방어적으로 한 번 더 잡는다.
            print(f"[gaze] 예측 실패({type(e).__name__}: {e}) — C로 다시 캘리브레이션 해주세요")
            self.is_trained = False
            return None

        # 이미지 기반 보조 신호(선택 사항) - 이번 세션 캘리브레이션에서 실측으로
        # 이겨서 채택됐을 때만 블렌딩한다(_try_image_blend 참고). 크롭/추론이
        # 실패해도 랜드마크 전용 확률(proba)을 그대로 쓴다 - 이 경로는 실패해도
        # 기존 동작을 절대 깨면 안 되는 순수 보조 신호다.
        if self.image_blend_accepted and self.image_clf is not None:
            try:
                crop = eye_image_model.crop_eye_pair(landmarks, frame, w, h)
                img_proba = self.image_clf.predict_proba(crop[None, ...])[0]
                proba = ((1 - eye_image_model.IMAGE_BLEND_WEIGHT) * proba
                         + eye_image_model.IMAGE_BLEND_WEIGHT * img_proba)
            except Exception as e:
                print(f"[gaze] 이미지 블렌드 예측 실패({type(e).__name__}: {e}) - 랜드마크 단독으로 대체")

        best_idx = int(proba.argmax())
        zone = best_idx  # ZoneEnsemble.predict_proba는 항상 폭 8(N_ZONES) 확률을 낸다.
        px = sum(p * self.zone_to_screen(z)[0] for z, p in enumerate(proba))
        py = sum(p * self.zone_to_screen(z)[1] for z, p in enumerate(proba))
        self.last_gaze_pos = (int(px), int(py))
        self.last_confidence = float(proba[best_idx])

        return self._vote(zone)

    def collect_calibration(self, frame, zone, segment=0, round_group=None):
        """프레임당 detect가 하나만 필요한 일반적인 경우의 편의 래퍼 -
        `observe(frame)` 후 `collect_last(zone, segment, round_group)`을
        그대로 호출한다. Phase 3 cal_verify처럼 같은 프레임에서
        predict_from_last()도 같이 불러야 하면 이 래퍼 대신 observe()/
        predict_from_last()/collect_last()를 직접 조합해서 쓴다."""
        self.observe(frame)
        return self.collect_last(zone, segment, round_group=round_group)

    def collect_last(self, zone, segment=0, round_group=None):
        """observe()가 마지막으로 감지한 결과로 캘리브레이션 표본을 쌓는다 -
        detect를 다시 부르지 않는다.

        `round_group`: 캘리브레이션 라운드 id(0..SELECT_ROUNDS-1)를 넘기면 그대로
        그룹으로 쓴다(SELECT_ROUNDS 정의 참고 - leave-one-round-out 전제).
        `None`(Phase 3 강제보정/온라인 보정 등)이면 (zone, segment)가 바뀔 때마다
        자동증가 id를 새로 매기는데, 이 id는 SELECT_ROUNDS 이상에서 시작해
        (__init__ 참고) 진짜 라운드와 안 겹친다."""
        frame, landmarks, w, h = self._last_ctx
        self.diag_zone = zone
        features, head_pose = self._get_features(frame, landmarks, w, h, for_collection=True)
        if features is None:
            return False

        if round_group is not None:
            group_id = round_group
        else:
            group_key = (zone, segment)
            if group_key != self._last_cal_group_key:
                self._last_cal_group_key = group_key
                self._next_group_id += 1
            group_id = self._next_group_id

        self.cal_features.append(features)
        self.cal_labels.append(zone)
        self.cal_groups.append(group_id)
        self.cal_head.append(head_pose)

        # 이미지 기반 보조 신호용 눈 크롭 - torch가 없으면 이 블록은 그냥
        # 스킵된다. 크롭이 실패해도(예외) 캘리브레이션 자체는 안 막는다 -
        # finetune()의 _try_image_blend가 cal_eye_crops 길이가 cal_features와
        # 안 맞으면 이미지 경로 전체를 건너뛴다.
        if eye_image_model is not None and eye_image_model.torch_available():
            try:
                self.cal_eye_crops.append(
                    eye_image_model.crop_eye_pair(landmarks, frame, w, h))
            except Exception:
                pass

        return True

    # ---------------------------------------------------------- 세션 조건/학습

    def session_condition_stats(self):
        """이번 캘리브레이션 세션의 "촬영 조건"을 요약해서 돌려준다.

        정확도가 왜 세션마다 다른지 데이터로 보려는 용도 - 모델 성능 지표
        (cv_acc 등)는 실제 정확도와 상관이 거의 없다는 게 실측으로 확인됐다
        (67세션 r=-0.11). 대신 사람이 어떻게 앉아 있었는지(거리/위치/머리
        흔들림/눈 크기)와 화면 밝기를 남긴다.

        4차원 모델 피처(cal_features)엔 이 값들이 없으므로 `_get_features`가
        채택 프레임마다 `_cal_cond`에 따로 쌓아둔 걸 쓴다 - `SESSION_CONDITION_
        FIELDS`(core/accuracy_log.py) 20개는 한 글자도 안 바뀐다(session_log.csv는
        파일이 없을 때만 헤더를 써서, 필드를 바꾸면 스키마가 들쭉날쭉해진다)."""
        if not self.cal_features:
            return {}
        cond = np.array(self._cal_cond, dtype=np.float64) if self._cal_cond else None
        names = ["face_cx", "face_cy", "eye_dist", "yaw_norm", "pitch_norm",
                 "left_ratio", "right_ratio"]  # look_dn(마지막 열)은 CSV로 안 내보낸다.
        out = {"n_frames": len(self.cal_features)}
        for i, name in enumerate(names):
            if cond is None or i >= cond.shape[1]:
                out[f"{name}_mean"] = None
                out[f"{name}_std"] = None
                continue
            col = cond[:, i]
            out[f"{name}_mean"] = float(col.mean())
            out[f"{name}_std"] = float(col.std())
        if self._cal_brightness:
            b = np.array(self._cal_brightness)
            out["brightness_mean"] = float(b.mean())
            out["brightness_std"] = float(b.std())
        else:
            out["brightness_mean"] = None
            out["brightness_std"] = None
        out["blink_threshold"] = float(self.blink_threshold)
        out["yaw_offset"] = float(self.yaw_offset)
        out["pitch_offset"] = float(self.pitch_offset)
        return out

    def _try_image_blend(self, X, y, groups, H, select_mask, chosen_head, chosen_mask):
        """이미지 기반 보조 신호(core/eye_image_model.py)를 랜드마크 전용
        분류기와 블렌딩했을 때 실제로 더 나은지 leave-one-round-out으로
        실측하고, 이겼을 때만 채택한다.

        `core/zone_model.py`의 변형(헤드/드리프트마스크) 선택과 같은 규율을
        재사용한다 - **모든 fold에서 이겨야** 하고 평균 이득이 `IMAGE_BLEND_
        MIN_GAIN` 이상이어야 채택(다중비교 우연 승을 개선으로 착각하지 않기
        위함, core/zone_model.py 340-355줄 참고). 실패/이득 불충분하면
        `self.image_clf`를 None으로 두고 조용히 포기한다 - 이 경로는 선택적
        보조 신호라 실패해도 기존 랜드마크 전용 동작에 영향 없어야 한다."""
        self.image_clf = None
        self.image_blend_accepted = False

        if eye_image_model is None or not eye_image_model.torch_available():
            return
        if len(self.cal_eye_crops) != len(X):
            # 세션 도중 torch 가용 여부가 바뀌었거나 일부 크롭이 실패한
            # 경우 - 안전하게 이번 세션은 이미지 경로를 건너뛴다.
            print("[gaze] 이미지 크롭 개수가 특징 개수와 안 맞아 이미지 블렌드를 건너뜁니다.")
            return

        crops = np.asarray(self.cal_eye_crops, dtype=np.float32)

        if getattr(eye_image_model, "IMAGE_BLEND_ALWAYS_ON", False):
            # 실측 게이트 없이 무조건 켠다(IMAGE_BLEND_ALWAYS_ON 주석 참고).
            # 아래 fold 검증은 채택 여부를 정하려고 CNN을 fold 수만큼 더
            # 학습하는 단계라, 결과를 안 쓰는 이상 재학습 대기 시간만 늘린다 -
            # 통째로 건너뛰고 전체 데이터로 최종 모델만 한 번 학습한다.
            t0 = time.time()
            try:
                final_img = eye_image_model.ImageZoneClassifier()
                final_img.fit(crops, y, N_ZONES)
            except Exception as e:
                print(f"[gaze] 이미지 모델 학습 실패({type(e).__name__}: {e}) - 랜드마크 단독으로 계속")
                return
            self.image_clf = final_img
            self.image_blend_accepted = True
            print(f"[gaze] 이미지 블렌드 강제 사용 - 이미지 모델 학습 {time.time() - t0:.1f}초 "
                  f"(가중치 {eye_image_model.IMAGE_BLEND_WEIGHT:.0%}, 실측 게이트 건너뜀)")
            try:
                # 비교 실측을 안 했으므로 정확도 칸은 nan으로 남긴다.
                log_image_blend_decision(True, float("nan"), float("nan"), float("nan"))
            except Exception:
                pass
            return

        Xs, ys, gs = X[select_mask], y[select_mask], groups[select_mask]
        Hs, cs = H[select_mask], crops[select_mask]
        uniq_groups = np.unique(gs)
        if len(uniq_groups) < 2:
            return

        try:
            from sklearn.model_selection import GroupKFold

            t0 = time.time()
            landmark_accs, blend_accs = [], []
            for train_idx, test_idx in GroupKFold(n_splits=len(uniq_groups)).split(Xs, ys, groups=gs):
                lm = ZoneEnsemble()
                lm.fit(Xs[train_idx], ys[train_idx], Hs[train_idx],
                       drift_mask=chosen_mask, head_kind=chosen_head,
                       n_seeds=FAST_ENSEMBLE_SEEDS)
                lm_proba = lm.predict_proba(Xs[test_idx], Hs[test_idx])

                img = eye_image_model.ImageZoneClassifier()
                img.fit(cs[train_idx], ys[train_idx], N_ZONES)
                img_proba = img.predict_proba(cs[test_idx])

                w = eye_image_model.IMAGE_BLEND_WEIGHT
                blend_proba = (1 - w) * lm_proba + w * img_proba
                landmark_accs.append(float((lm_proba.argmax(axis=1) == ys[test_idx]).mean()))
                blend_accs.append(float((blend_proba.argmax(axis=1) == ys[test_idx]).mean()))
            elapsed = time.time() - t0
        except Exception as e:
            print(f"[gaze] 이미지 블렌드 검증 실패({type(e).__name__}: {e}) - 랜드마크 단독으로 계속")
            return

        landmark_accs = np.array(landmark_accs)
        blend_accs = np.array(blend_accs)
        gain = float((blend_accs - landmark_accs).mean())
        all_fold_win = bool(np.all(blend_accs >= landmark_accs))
        accepted = all_fold_win and gain >= eye_image_model.IMAGE_BLEND_MIN_GAIN
        print(f"[gaze] 이미지 블렌드 검증 {elapsed:.1f}초 - 랜드마크 {landmark_accs.mean():.3f} "
              f"vs 블렌드 {blend_accs.mean():.3f} (이득 {gain:+.3f}) "
              f"-> {'채택' if accepted else '기각'}")
        try:
            log_image_blend_decision(accepted, float(landmark_accs.mean()),
                                      float(blend_accs.mean()), gain)
        except Exception:
            pass

        if not accepted:
            return

        # 채택 - fold 평가는 select_mask 안(진짜 캘리브레이션 라운드)만
        # 썼지만, 실제 배포 모델은 ZoneEnsemble.fit_with_report()와 같은
        # 패턴으로 전체 데이터(select_mask 밖 포함)로 한 번 더 학습한다.
        try:
            final_img = eye_image_model.ImageZoneClassifier()
            final_img.fit(crops, y, N_ZONES)
        except Exception as e:
            print(f"[gaze] 이미지 최종 모델 학습 실패({type(e).__name__}: {e}) - 랜드마크 단독으로 계속")
            return
        self.image_clf = final_img
        self.image_blend_accepted = True

    def finetune(self):
        """전체 학습 - core.zone_model.ZoneEnsemble에 위임한다.

        캘리브레이션당 최초 호출에서만 변형 선택(2헤드 x 4드리프트마스크
        leave-one-round-out)을 하고(`_variant_locked` 참고), 그 뒤(Phase 3
        세트 경계 등) 다시 불리면 이미 확정된 구성으로 빠르게 재적합만
        한다 - Phase 3 추가 샘플은 *어느* 변형이 옳은지를 바꾸지 않고
        얼마나 잘 맞느냐만 바꾼다는 전제(ARCHITECTURE.md #16 학습 비용
        실측)."""
        if len(self.cal_features) < 8:
            print("데이터 부족")
            return False

        t0 = time.time()
        X = np.array(self.cal_features, dtype=np.float32)
        y = np.array(self.cal_labels, dtype=int)
        groups = np.array(self.cal_groups, dtype=int)
        H = np.array(self.cal_head, dtype=np.float32)

        print(f"모델 학습 시작 — {len(X)}개 데이터 ({len(set(groups))}개 수집 구간)")
        counts = Counter(y)
        print("  구역별 샘플 수: " + ", ".join(
            f"{ZONE_NAMES[z]}={counts.get(z, 0)}" for z in range(len(ZONE_NAMES))
        ))
        # 구역별 샘플 수 + 특징별 평균/표준편차를 calibration_summary.csv에
        # 남긴다 - 캘리브레이션이 끝난 뒤에도 "구역별로 어떤 데이터가
        # 학습됐는지"를 나중에 확인할 수 있다.
        log_calibration_summary(X, y, ZONE_NAMES)

        if self._cal_session_id is None:
            self._cal_session_id = datetime.now().isoformat(timespec="seconds")
        log_raw_calibration_samples(
            self._cal_session_id, X, y, groups, ZONE_NAMES, self._raw_log_committed_count
        )
        self._raw_log_committed_count = len(X)

        # 진단 로그(core/diagnostics.py)는 프레임당 I/O로 웹캠 루프를 지연시켜
        # 캘리브레이션 품질 자체를 흔들지 않도록 메모리에 버퍼링된다 - 재학습
        # 시점은 그 단계의 수집이 모두 끝난 지점이라, 여기서 디스크로 내린다.
        try:
            diagnostics.flush_all()
        except Exception:
            pass

        # select_mask: 진짜 캘리브레이션 라운드만 변형 선택의 leave-one-round-out
        # fold 구성에 쓴다(SELECT_ROUNDS 정의 참고) - 최종 학습(fit_with_report/
        # fit의 X,y,H 전체)에는 Phase 3 강제보정 표본도 그대로 들어간다.
        select_mask = groups < SELECT_ROUNDS

        if not self._variant_locked:
            report = self.ensemble.fit_with_report(X, y, groups, H, select_mask=select_mask)
            self._variant_locked = True
            elapsed = time.time() - t0
            if report.get("fold_scores"):
                def _m(v):
                    return float(np.nanmean(v)) if v else float("nan")
                print("  변형 비교 (같은 CV 분할, 거리/오차는 구역 칸 단위 - 작을수록 좋음, 거리로 선택):")
                print(f"    {'변형':16s} {'정답률':>6s} {'거리':>6s} {'가로':>6s} {'세로':>6s}")
                for k, v in report["fold_scores"].items():
                    mark = " <- 현행" if k == "clf+none" else (" <- 채택" if k == report["chosen"] else "")
                    print(f"    {k:16s} {_m(v):6.3f} {_m(report['fold_dist'][k]):6.3f} "
                          f"{_m(report['fold_col_err'][k]):6.3f} {_m(report['fold_row_err'][k]):6.3f}{mark}")
                chosen = report["chosen"]
                z_acc, z_dist = report["zone_acc"][chosen], report["zone_dist"][chosen]
                print(f"  구역별 ({chosen}, 정답률 / 거리):")
                for r in range(0, len(ZONE_NAMES), 2):
                    print("    " + "   ".join(f"{ZONE_NAMES[z]} {z_acc[z]:.2f} / {z_dist[z]:.3f}"
                                              for z in (r, r + 1)))
            print(f"[finetune] 변형 선택 포함 {elapsed:.1f}초 - {report['chosen']} 채택 "
                  f"(기본 {report['acc_default']}, 채택 {report['acc_chosen']})")

            # 이미지 기반 보조 신호(선택 사항) - 변형 선택과 같은 주기로
            # (세션 첫 finetune()에서만) 시도한다. 실패/미채택이어도 위
            # 랜드마크 전용 학습 결과는 이미 끝나 있어 안전하다.
            self._try_image_blend(X, y, groups, H, select_mask,
                                   self.ensemble.head_kind, self.ensemble.drift_mask)
        else:
            self.ensemble.fit(X, y, H, drift_mask=self.ensemble.drift_mask,
                              head_kind=self.ensemble.head_kind)
            elapsed = time.time() - t0
            report = {"chosen": f"{self.ensemble.head_kind}+{self.ensemble.drift_mask}",
                      "acc_default": self.ensemble.acc_default,
                      "acc_chosen": self.ensemble.acc_chosen}
            print(f"[finetune] 재적합만({report['chosen']} 고정) {elapsed:.1f}초")

        self.is_trained = True
        self.save()
        # cv_acc 열엔 acc_default(비편향 LORO 평균), test_acc 열엔 acc_chosen
        # (8개 중 최댓값이라 낙관 편향)을 남긴다 - 어느 쪽도 "이 시스템의
        # 정확도"로 인용하지 않는다(그건 Phase 3 방문 단위의 몫,
        # ARCHITECTURE.md §15.15/§15.19). 재적합만 한 호출은 재평가를 안
        # 해서 마지막 선택 시점 값이 그대로 반복 기록되는데, model 컬럼의
        # 이름으로 "재적합만 했다"는 걸 구분할 수 있다.
        log_retrain(len(X), report["chosen"],
                    report["acc_default"] or 0.0, report["acc_chosen"] or 0.0)
        print(f"{report['chosen']} 학습 완료!")
        return True

    def zone_to_screen(self, zone):
        positions = [
            (0.25, 0.125), (0.75, 0.125),
            (0.25, 0.375), (0.75, 0.375),
            (0.25, 0.625), (0.75, 0.625),
            (0.25, 0.875), (0.75, 0.875),
        ]
        rx, ry = positions[zone]
        return (int(rx * self.screen_w), int(ry * self.screen_h))

    # ---------------------------------------------------------- 저장/불러오기

    def save(self):
        # cal_features/cal_labels(원본 캘리브레이션 데이터)는 저장하지 않는다 -
        # 세션이 끝나면 원본 데이터는 버리고 학습된 모델만 남긴다.
        # image_clf_blob은 numpy 배열만 담는다(eye_image_model.to_blob() 참고) -
        # torch.Tensor가 섞이면 불러오는 쪽에 torch가 없을 때 이 필드와 무관한
        # 나머지 전체(ensemble 포함)까지 pickle.load()가 실패한다.
        with open(self.save_path, 'wb') as f:
            pickle.dump({
                'format':               SAVE_FORMAT,
                'feature_names':        list(FEATURE_NAMES),
                'ensemble':             self.ensemble.to_blob(),
                'is_trained':           self.is_trained,
                'blink_threshold':      self.blink_threshold,
                'eye_open_baseline':    self.eye_open_baseline,
                'yaw_offset':           self.yaw_offset,
                'pitch_offset':         self.pitch_offset,
                'image_blend_accepted': self.image_blend_accepted,
                'image_clf_blob':       (self.image_clf.to_blob()
                                          if self.image_clf is not None else None),
            }, f)
        print(f"저장 완료! (이번 세션 데이터 {len(self.cal_features)}개로 학습된 모델)")

    def load(self):
        if not os.path.exists(self.save_path):
            print("저장된 모델 없음 — 새로 시작")
            return False
        with open(self.save_path, 'rb') as f:
            try:
                data = pickle.load(f)
            except (AttributeError, ModuleNotFoundError, pickle.UnpicklingError, EOFError) as e:
                # 예전 코드 버전에서 저장된 pkl이 그 사이 삭제/이름바뀐 클래스를
                # 참조하고 있으면(예: core.variants의 클래스들, Phase 2에서
                # 삭제됨) 여기서 터진다 - 크래시 대신 "모델 없음" 취급.
                print(f"저장된 모델을 불러올 수 없어요({e}) — C로 다시 캘리브레이션 해주세요")
                return False

        # 가드 1 - 저장 포맷 버전. 18차원 RandomForest 시절 pkl 등은 여기서
        # 걸린다(포맷 필드 자체가 없거나 다른 값).
        if data.get('format') != SAVE_FORMAT:
            print(f"저장된 모델이 예전 형식이에요(format={data.get('format')!r}) — "
                  f"C로 다시 캘리브레이션 해주세요")
            return False
        # 가드 2 - 특징 배치. 길이는 같은데 의미가 밀린 사고(031fd3b)를 다시
        # 막는다 - 가드 1이 포맷 버전 차이는 걸러내지만, 같은 SAVE_FORMAT 안에서
        # core/zone_model.py의 피처 조립 순서만 바뀌는 미래 실수까지 대비한다.
        saved_names = data.get('feature_names')
        if list(saved_names or []) != list(FEATURE_NAMES):
            print("저장된 모델의 특징 배치가 지금 코드와 달라요 — "
                  "C로 다시 캘리브레이션 해주세요")
            print(f"  저장된 모델: {saved_names}  지금 코드: {list(FEATURE_NAMES)}")
            return False
        try:
            ensemble = ZoneEnsemble.from_blob(data['ensemble'])
        except Exception as e:
            print(f"저장된 모델을 복원할 수 없어요({e}) — C로 다시 캘리브레이션 해주세요")
            return False
        # 가드 3 - 실제 학습된 모델의 입력 차원. feature_names가 우연히
        # 같아 보여도 MLP 자체의 입력 차원으로 한 번 더 확인한다.
        n_features_in = (getattr(ensemble.models[0], 'n_features_in_', None)
                          if ensemble.models else None)
        if n_features_in is not None and n_features_in != FEATURE_DIM:
            print(f"저장된 모델의 입력 차원({n_features_in})이 지금 코드"
                  f"({FEATURE_DIM})와 달라요 — C로 다시 캘리브레이션 해주세요")
            return False

        self.ensemble = ensemble
        self._variant_locked = True  # 불러온 모델은 이미 변형이 확정된 상태
        self.is_trained = data['is_trained']
        # Phase 0 개인화 값도 모델과 함께 복원한다 - 예전엔 이게 없어서 앱을
        # 재시작하면 blink_threshold가 기본값(EYE_OPEN_RATIO_THRESHOLD=0.12,
        # 사람에 따라 실제 감은 눈 비율이 여기까지 안 떨어질 만큼 엄격함)으로
        # 리셋돼 블링크 토글이 사실상 안 걸렸다.
        self.blink_threshold   = data.get('blink_threshold', self.blink_threshold)
        self.eye_open_baseline = data.get('eye_open_baseline', self.eye_open_baseline)
        # 저장된 blink_threshold는 "그 캘리브레이션 당시의 FRAC"으로 계산된
        # 값이라, EYE_OPEN_BASELINE_BLINK_FRAC를 바꿔도 재캘리브레이션 전까지는
        # 옛 비율이 그대로 쓰였다(2026-09-15 50%->40% 변경 때 확인: pkl에
        # 0.199 = 0.398 x 0.5가 박혀 있었다). 원재료인 눈 뜬 평균이 있으면
        # 현재 비율로 다시 계산해서, 비율 조정이 앱 재시작만으로 반영되게 한다.
        if self.eye_open_baseline:
            self.blink_threshold = self.eye_open_baseline * EYE_OPEN_BASELINE_BLINK_FRAC
        self.yaw_offset        = data.get('yaw_offset', self.yaw_offset)
        self.pitch_offset      = data.get('pitch_offset', self.pitch_offset)

        # 이미지 기반 보조 신호(선택 사항) - image_clf_blob은 numpy 배열만
        # 담아서(save() 참고) 여기서는 torch 없이도 문제없이 읽힌다. 텐서로
        # 되돌리는 건 predict_proba() 호출 시점이라, 여기서 torch_available()로
        # 미리 걸러 "이번 환경엔 torch가 없다"를 조용한 실패 대신 안내한다.
        image_blend_accepted = bool(data.get('image_blend_accepted', False))
        image_blob = data.get('image_clf_blob')
        self.image_clf = None
        self.image_blend_accepted = False
        if image_blend_accepted and image_blob is not None:
            if eye_image_model is not None and eye_image_model.torch_available():
                try:
                    self.image_clf = eye_image_model.ImageZoneClassifier.from_blob(image_blob)
                    self.image_blend_accepted = True
                except Exception as e:
                    print(f"[gaze] 이미지 블렌드 모델을 복원할 수 없어요({e}) - 랜드마크 단독으로 대체합니다.")
            else:
                print("[gaze] 이 모델은 이미지 블렌드가 채택된 상태인데 이번 실행 환경엔 "
                      "torch가 없어요 - 랜드마크 단독으로 대체합니다.")

        # cal_features/cal_labels는 일부러 복원하지 않는다 - 새로 캘리브레이션/
        # 학습/검증하는 데이터가 이전 실행의 원본 데이터와 섞이지 않고 항상
        # 빈 상태로 시작하게 하기 위함.
        print("불러오기 완료! (예측용 모델만 로드, 원본 데이터는 세션마다 새로 시작)")
        return True
