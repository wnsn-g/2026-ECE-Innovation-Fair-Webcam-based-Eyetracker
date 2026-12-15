"""세로(상하) 인접 구역 오분류 진단용 임시 계측 레이어 (2026-09-04~).

**이 모듈은 모델 동작을 바꾸지 않는다** - 특징 벡터/분류기/필터에 개입하지 않고
이미 계산되거나 버려지던 값들을 CSV로 남기기만 한다. 목적: 한 번의 캘리브레이션
세션으로 아래 가설들을 검증할 데이터를 모으는 것. 지금까지 세로 문제 대응(눈꺼풀
피처 추가/복제, 경계 포인트 추가, 관찰시간 연장)은 실측 없이 진행돼 개선인지
회귀인지 판별이 안 됐다.

검증하려는 가설:

1. **하단 구역 데이터 굶주림** - `_eye_open_ratio()`(눈 랜드마크 bbox 세로/가로
   비율)는 아래를 보면 위 눈꺼풀이 내려와 값이 떨어진다. 블링크 기준값은
   Phase 0(화면 중앙 응시) 평균의 50%라 하단 구역을 볼 때 그 기준에 더
   가까워져 블링크로 오판정 -> 프레임 폐기(`_get_features`가 `None` 반환).
   즉 하단 구역일수록 학습/예측 프레임이 더 많이 버려질 수 있다.
   ARCHITECTURE.md §15.11이 현상 자체는 관찰했지만 "구역별 데이터 손실"과는
   연결하지 않았다. `log_reject()`가 구역별 탈락 사유/횟수를 남긴다.

2. **`lid_ratio`의 8/8 단조성 실패는 피처 결함이 아니라 `abs()` 버그** -
   `_iris_lid_features()`의 `d_up = abs(iris_y - up_y)`가 부호를 접어서, 홍채가
   위 눈꺼풀 랜드마크를 넘어가면 음수 대신 값이 다시 커진다(교차점 기준으로
   접히며 단조성 붕괴, 교차점 위치가 사람/세션마다 달라 회차마다 방향이
   뒤집혀 보이는 것과 일치). 같은 함수의 `clip_up`이 1.0으로 포화하는 것이
   `d_up`이 0에 닿는다는 증거. 부호를 살린 `lid_ratio_signed`는 특징 벡터에
   넣지 않고 로그로만 남겨 단조성 회복 여부를 오프라인에서 먼저 확인한다.

3. **MediaPipe가 이미 내주는데 버리고 있던 두 신호** - 같은 FaceLandmarker
   호출에 옵션만 켜면 (a) blendshape 52개(`eyeLook*`는 눈꺼풀 "열림"이 아니라
   눈 회전에 지도학습된 신호로, OpenVINO 시선벡터의 pitch 둔감과 독립적),
   (b) 메트릭 얼굴 변환행렬(`solvePnP`+`RQDecomp3x3` 없이 얻는 머리자세)을
   같이 반환한다. 특징 벡터에 넣기 전에 "상/중상/중하/하단을 단조롭게
   가르는지"를 이 로그로 먼저 확인한다.

4. **`RQDecomp3x3` branch flip이 메트릭 행렬로 사라지는지** - 마지막 커밋은
   pitch가 90도를 넘어 눌러붙는 branch flip을 `HEAD_PITCH_MAX_ABS_DEG` 필터로
   프레임을 버려서 막았다. 변환행렬에서 `atan2(-R20, hypot(R21,R22))`로 뽑는
   pitch는 sqrt가 항상 양수라 [-90, +90]으로 유일하게 결정되어 branch flip이
   원리적으로 불가능하다. 두 경로의 pitch를 같은 프레임에 나란히 남겨
   확인한다(회전행렬 원소 9개도 남기므로 오일러 분해 관례가 틀렸어도 오프라인
   재계산 가능).

출력은 전부 `diagnostics/` 아래로 나간다 - 이 폴더만 `.gitignore` 예외라 계측
결과를 커밋해 공유할 수 있다(다른 사용자별 로그는 계속 gitignore 대상).
`collect_diagnostics.py`가 기존 gitignore된 CSV들도 여기로 모아준다.

성능 주의: 웹캠 루프는 프레임당 예산이 빡빡해 여기서 I/O 지연을 만들면
캘리브레이션 품질 자체가 흔들린다(측정 행위가 측정 대상을 오염시키는 꼴). 그래서
모든 기록은 메모리 버퍼에 쌓고 `FLUSH_EVERY`행마다 한 번만 디스크에 쓴다
(`flush_all()`로 세션 종료 시 강제 flush).

주의: `vertical_probe.csv`의 컬럼 수는 모델이 내주는 눈 관련 blendshape 개수에
따라 정해진다(못 받으면 그 컬럼들이 없다, `_ensure_probe_header`). 기존 파일에는
헤더를 다시 안 쓰고 이어붙이므로, mediapipe 버전 교체로 blendshape 동작 여부가
바뀌었다면 이 파일을 먼저 지우고 새로 받아야 컬럼이 안 어긋난다.
"""
import csv
import os
from datetime import datetime

from config import BASE_DIR

DIAG_DIR = os.path.join(BASE_DIR, "diagnostics")

# 버퍼가 이 행수를 넘으면 flush. 30fps 기준 약 4초치 - 앱 강제종료 시 손실을
# 적게 유지하면서 프레임당 I/O는 피하는 절충.
FLUSH_EVERY = 120

# {파일 경로: (헤더 리스트, [행, 행, ...])}
_buffers = {}


def _ensure_dir():
    os.makedirs(DIAG_DIR, exist_ok=True)


def _write(path, header, row):
    """행을 버퍼에 쌓고, 임계치를 넘으면 flush한다. 헤더는 파일이 아직 없을
    때만 첫 flush에서 기록된다."""
    buf = _buffers.get(path)
    if buf is None:
        buf = (header, [])
        _buffers[path] = buf
    buf[1].append(row)
    if len(buf[1]) >= FLUSH_EVERY:
        _flush(path)


def _flush(path):
    buf = _buffers.get(path)
    if not buf or not buf[1]:
        return
    header, rows = buf
    _ensure_dir()
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerows(rows)
    rows.clear()


def flush_all():
    """세션 종료/재학습 시점에 호출 - 버퍼에 남은 행을 전부 디스크로 내린다."""
    for path in list(_buffers):
        _flush(path)


def _ts():
    return datetime.now().isoformat(timespec="milliseconds")


# ---------------------------------------------------------------- 1. 탈락 사유

REJECT_PATH = os.path.join(DIAG_DIR, "reject_log.csv")
REJECT_HEADER = [
    "timestamp", "session_id", "zone", "row", "col", "phase", "reason",
    "left_ratio", "right_ratio", "blink_threshold", "pitch",
]


def log_reject(session_id, zone, phase, reason, left_ratio=None,
               right_ratio=None, blink_threshold=None, pitch=None):
    """`_get_features()`가 프레임을 버린 이유를 정답 구역과 함께 남긴다.

    가설 1의 핵심 계측 - 기존엔 블링크/블러/pitch 필터/랜드마크 실패를 전부
    `None`으로 뭉뚱그려 반환하고 호출부는 `False`만 돌려줘, 구역별 탈락 이유/
    빈도를 알 방법이 없었다(`blink_log.csv`도 비율/임계값만 남기고 구역은 안
    남김).

    `zone is None`(메뉴/콘텐츠/Prediction 등 정답 구역 없는 화면)은 기록하지
    않는다 - 구역을 모르면 가설 검증에 못 쓰고, 얼굴이 없을 때 no_landmarks가
    30fps로 찍혀 파일이 폭증한다(실사용 화면 체류 시간이 캘리브레이션보다 김).

    row/col은 2열x4행 배치 기준(`row = zone // 2`, `col = zone % 2`)으로 미리
    풀어 넣어 행별 집계를 바로 할 수 있게 한다.
    """
    if zone is None:
        return
    row = zone // 2
    col = zone % 2
    _write(REJECT_PATH, REJECT_HEADER, [
        _ts(), session_id or "", zone, row, col, phase or "", reason,
        "" if left_ratio is None else f"{left_ratio:.4f}",
        "" if right_ratio is None else f"{right_ratio:.4f}",
        "" if blink_threshold is None else f"{blink_threshold:.4f}",
        "" if pitch is None else f"{pitch:.2f}",
    ])


# ------------------------------------------- 2~4. 세로 후보 신호 프레임별 프로브

# _d4 접미사 = 4차원(GazeCtrl 이식) 스키마. 이전 vertical_probe.csv(18차원
# OpenVINO 스키마)와 컬럼 의미가 달라 이어붙이지 않도록 파일명을 바꿨다.
PROBE_PATH = os.path.join(DIAG_DIR, "vertical_probe_d4.csv")

# blendshape 컬럼은 모델이 실제로 내주는 카테고리 이름을 첫 프레임에서 보고
# 정한다 - `eyeLookUpLeft` 류는 ARKit-52 관례고 공식 문서가 이름을 나열하지
# 않으므로, 하드코딩하면 조용히 빈 컬럼이 될 수 있다. 이름에 "eye"가 들어간
# 것만 담는다(eyeLook*/eyeBlink*/eyeSquint*/eyeWide*).
_probe_blend_names = None
_probe_header = None

# 특징 벡터에 들어가는 값이 아니라 "들어갈지 판단하려고" 재는 값들.
# (2026-09-05, GazeCtrl 이식 Phase 2) 피처가 4차원(irisA_t/v, irisB_t/v)으로
# 바뀌며 헤더도 바뀌었다 - 옛 헤더(gaze_y/clip_up/lid_ratio_*)로 쌓인 파일과
# 컬럼 의미가 달라 이어붙일 수 없어 파일명을 바꿨다(calibration_data.csv ->
# calibration_data_d4.csv와 같은 이유).
_PROBE_BASE = [
    "timestamp", "session_id", "zone", "row", "col", "phase",
    # 지금 특징 벡터 그 자체(core/zone_model.FEATURE_NAMES와 같은 순서).
    "irisA_t", "irisA_v", "irisB_t", "irisB_v",
    # 메트릭 변환행렬에서 뽑은 머리자세 - 드리프트 보정(H)의 입력이지만 특징
    # 벡터엔 안 들어간다. 오일러 분해 관례가 틀렸을 경우를 대비해 회전행렬
    # 원소 9개와 평행이동 3개도 그대로 남긴다.
    "mat_yaw", "mat_pitch", "mat_roll",
    "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22",
    "tx", "ty", "tz",
    # eyeLookDown 등 - 4차원 모델엔 안 들어가지만, "4차원이 세로를 못 잡으면"
    # 재검토 재료로 R1(§16 계획)의 값싼 보험으로 계속 기록한다.
    "look_dn",
]


def probe_blend_names():
    """지금까지 관측된 눈 관련 blendshape 이름 목록(없으면 None)."""
    return _probe_blend_names


def set_blend_names(all_names):
    """첫 프레임에서 모델이 낸 전체 blendshape 카테고리 이름을 받아, 눈 관련
    컬럼만 골라 프로브 헤더를 확정한다. 한 번만 수행된다."""
    global _probe_blend_names, _probe_header
    if _probe_blend_names is not None:
        return
    _probe_blend_names = [n for n in all_names if n.lower().startswith("eye")]
    _probe_header = list(_PROBE_BASE) + _probe_blend_names
    # 이름을 하드코딩하지 않기로 했으니(위) 실제 이름을 로그로 남겨 컬럼 의미를 알 수 있게 한다.
    print(f"[diagnostics] blendshape 카테고리 {len(all_names)}개 중 "
          f"눈 관련 {len(_probe_blend_names)}개 기록: {_probe_blend_names}")


def _ensure_probe_header():
    """blendshape을 한 번도 못 받았어도 프로브 기록은 시작되게 한다.

    중요: 예전 구현은 `set_blend_names()` 호출 전엔 아무것도 기록하지 않았다
    - 그러면 정작 가장 확인하고 싶은 상황인 "blendshape 옵션이 기대대로
    동작하지 않는" 경우에 프로브 파일이 통째로 비어, 부호 살린 lid_ratio나
    메트릭 머리자세까지 같이 날아간다. blendshape 없이도 빈 목록으로 헤더를
    확정해 나머지는 남긴다.

    blendshape은 랜드마크와 같은 detect 호출에서 나오므로 첫 프레임에 없으면
    세션 내내 없다 - 그래서 첫 호출에서 헤더를 고정해도 안전하다(나중에
    컬럼이 늘면 CSV 컬럼 수가 중간에 바뀌어 깨진다)."""
    global _probe_blend_names, _probe_header
    if _probe_header is None:
        _probe_blend_names = []
        _probe_header = list(_PROBE_BASE)
        print("[diagnostics] blendshape 없이 프로브 기록 시작 - "
              "output_face_blendshapes가 이 mediapipe 버전에서 동작하지 "
              "않는지 확인이 필요하다.")


def log_probe(session_id, zone, phase, *, features, look_dn=0.0,
              matrix_pose=None, blendshapes=None):
    """프레임 하나의 특징 벡터 + 세로 진단용 부가 신호를 한 행에 남긴다.

    features: core/zone_model.extract_features()가 낸 (4,) - [irisA_t,
    irisA_v, irisB_t, irisB_v]. matrix_pose: `(yaw, pitch, roll,
    R(3x3 평탄화 9개), tx, ty, tz)` 또는 None. blendshapes: {카테고리
    이름: 점수} 또는 None(더 이상 특징 벡터엔 안 들어가지만 R1(§16 계획)의
    값싼 보험으로 계속 기록).

    `_get_features()`는 이 함수가 실패해도 멈추면 안 된다 - 진단 코드가
    앱을 죽이지 않도록 예외를 삼킨다.

    `zone is None`이면 기록하지 않는다 - "구역별로 신호가 단조롭게 움직이는가"가
    목적이라 정답 구역 없는 프레임은 못 쓰고, 실사용 화면에서 30fps로 쌓이면
    파일만 커진다.
    """
    if zone is None:
        return
    _ensure_probe_header()
    if matrix_pose is None:
        pose_cols = [""] * 15
    else:
        yaw, pitch, roll, r, tx, ty, tz = matrix_pose
        pose_cols = ([f"{yaw:.3f}", f"{pitch:.3f}", f"{roll:.3f}"]
                     + [f"{v:.6f}" for v in r]
                     + [f"{tx:.4f}", f"{ty:.4f}", f"{tz:.4f}"])
    blend = blendshapes or {}
    _write(PROBE_PATH, _probe_header, [
        _ts(), session_id or "", zone, zone // 2, zone % 2, phase or "",
    ] + [f"{v:.6f}" for v in features] + pose_cols + [f"{look_dn:.6f}"] + [
        f"{blend.get(n, 0.0):.6f}" for n in _probe_blend_names
    ])


# ------------------------------------------------------- 5. 축별 오차 분해

AXIS_ERR_PATH = os.path.join(DIAG_DIR, "axis_error.csv")
AXIS_ERR_HEADER = [
    "timestamp", "session_id", "true_zone", "pred_zone",
    "true_row", "true_col", "pred_row", "pred_col",
    "row_err", "col_err", "kind", "phase",
]


def log_axis_error(session_id, true_zone, pred_zone, phase=None):
    """Phase 3 채점 프레임(phase="cal_verify")과 Prediction 모드 "데드스팟"
    클릭 전후(phase="prediction", main.py의 pred_frame_history/dead_spot_*
    참고) 프레임마다 오차를 "행 오차 / 열 오차"로 분해해 남긴다.

    `confusion_log.csv`는 (정답 구역, 예측 구역, 횟수)만 남겨 "세로 오차가
    가로 오차보다 얼마나 큰가"를 양으로 다룰 수 없다(인접 여부를 사람이 매번
    재해석해야 하고 가중·임계·최적화 대상이 못 됨). 축별 숫자를 보고한
    프로젝트는 전부 축을 따로 모델링했기에 격차를 볼 수 있었는데 우리는 그
    숫자가 없다.

    kind: correct / vertical(같은 열, 다른 행) / horizontal(같은 행, 다른 열)
          / diagonal(둘 다 다름) - 대시보드에서 바로 묶을 수 있게 미리 분류.

    phase 컬럼은 2026-09-05 추가 - 이전 행은 비어 있다(파일이 이미 있으면
    헤더를 다시 안 쓰므로 예전 행은 컬럼 하나가 모자란 채 남는다; "phase"가
    맨 끝이라 앞의 kind까지는 위치가 안 바뀐다).
    """
    if pred_zone is None:
        return
    tr, tc = true_zone // 2, true_zone % 2
    pr, pc = pred_zone // 2, pred_zone % 2
    row_err, col_err = pr - tr, pc - tc
    if row_err == 0 and col_err == 0:
        kind = "correct"
    elif col_err == 0:
        kind = "vertical"
    elif row_err == 0:
        kind = "horizontal"
    else:
        kind = "diagonal"
    _write(AXIS_ERR_PATH, AXIS_ERR_HEADER, [
        _ts(), session_id or "", true_zone, pred_zone,
        tr, tc, pr, pc, row_err, col_err, kind, phase or "",
    ])
