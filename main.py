import os

# ── 스레드 수 제한 (반드시 cv2/numpy import보다 먼저) ────────────────
# OpenBLAS/OpenMP/MKL/OpenVINO는 CPU 코어 수만큼 워커 스레드를 만들고 각
# 스레드마다 큰 작업 버퍼를 "예약"한다. 실제로 쓰는 메모리(WorkingSet)는
# 얼마 안 되지만 예약분(커밋 메모리)이 어마어마해서, 실측으로 numpy+cv2+
# mediapipe+openvino만으로 커밋 684MB를 잡았다(제한을 걸면 170MB - 같은
# 조건에서 WorkingSet은 97MB로 동일, 즉 순수하게 예약만 줄어든다).
# 커밋 메모리가 시스템 한도에 가까워지면 물리 메모리가 남아 있어도 "페이징
# 파일이 너무 작습니다"로 새 프로세스 생성이 실패한다 - 이 PC에서 실제로
# 앱이 안 켜지고 터미널까지 먹통이 됐던 원인이다.
# 이 값들은 라이브러리가 import되는 순간 읽히므로 그 전에 설정해야 하고,
# 그래서 os를 제일 먼저 import한다 - 순서를 바꾸면 효과가 사라진다.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "2")

# torch(core/eye_image_model.py의 이미지 기반 보조 시선 신호)는
# cv2/mediapipe/PyQt5보다 먼저 import해야 한다 - 나중에(예: 캘리브레이션
# 도중 core/gaze_model.py가 처음 필요할 때) import하면 Windows에서 DLL
# 초기화 충돌이 난다(실측: "OSError: [WinError 1114] ... c10.dll" - cv2/
# mediapipe/PyQt5가 먼저 로드해둔 OpenMP/MKL류 런타임과 torch의 것이
# 충돌하는 것으로 보임). 한 번 여기서 import해두면 이후 core/eye_image_
# model.py가 다시 import할 때는 그냥 캐시된 모듈을 재사용하므로 문제없다.
# 그래서 자동 설치도 반드시 이 자리에서(=cv2 import 전에) 끝나야 한다.
import subprocess
import sys as _sys
import importlib as _importlib


def _ensure_torch():
    """torch를 불러오고, 아예 안 깔려 있으면 그 자리에서 설치한 뒤 다시 시도한다.

    "없음"(ModuleNotFoundError)과 "있는데 못 불러옴"(주로 위 WinError 1114
    DLL 충돌)을 구분한다 - 전자만 설치로 해결되고, 후자는 재설치해도 그대로라
    수백 MB를 다시 받으며 시간만 버리므로 이유만 알리고 설치는 시도하지 않는다.

    어느 쪽으로 실패하든 앱은 그대로 뜬다 - 이미지 블렌드 경로만 비활성화되고
    랜드마크 전용(core/zone_model.py)으로 동작한다. 시선 추적 자체는 torch와
    무관하므로, 설치 실패가 앱을 못 켜는 이유가 되면 안 된다."""
    try:
        import torch  # noqa: F401
        return True
    except ModuleNotFoundError:
        pass  # 아래에서 설치 시도
    except Exception as err:
        # 깔려는 있는데 못 불러오는 경우 - 설치로는 안 고쳐진다.
        print(f"[main] torch가 설치돼 있지만 불러오지 못했습니다"
              f"({type(err).__name__}: {err})")
        print("[main] 이미지 기반 보조 시선 신호 없이 랜드마크 전용으로 실행합니다.")
        return False

    print("[main] torch가 없습니다 - 이미지 기반 보조 시선 신호에 필요해서 지금 설치합니다.")
    print("[main] 용량이 커서(수백 MB) 처음 한 번은 몇 분 걸릴 수 있습니다. 그대로 두세요...")
    try:
        subprocess.check_call([_sys.executable, "-m", "pip", "install", "torch"])
    except Exception as err:
        print(f"[main] torch 자동 설치에 실패했습니다({type(err).__name__}: {err})")
        print("[main] 직접 설치하려면: pip install torch")
        print("[main] 일단 랜드마크 전용으로 실행합니다(시선 추적 자체는 정상 동작).")
        return False

    # 방금 설치된 패키지를 현재 프로세스가 찾으려면 import 캐시를 비워야 한다.
    _importlib.invalidate_caches()
    try:
        import torch  # noqa: F401
    except Exception as err:
        print(f"[main] 설치는 됐지만 불러오지 못했습니다({type(err).__name__}: {err})")
        print("[main] 앱을 한 번 껐다 켜면 대개 해결됩니다. 일단 랜드마크 전용으로 실행합니다.")
        return False

    print("[main] torch 설치 완료 - 이미지 기반 보조 시선 신호를 사용합니다.")
    return True


_ensure_torch()

import cv2
import math
import sys
import time
import random
import traceback
import threading
from collections import deque
from datetime import datetime

cv2.setNumThreads(2)  # OpenCV 자체 스레드 풀도 같은 이유로 제한

# Windows 콘솔 기본 코드페이지(cp949)는 "—" 같은 문자를 못 담아서, 그런 문자가
# 섞인 print()가 있으면 콘솔에서 실행할 때마다(또는 파일로 리다이렉트해도) 매번
# UnicodeEncodeError로 죽는다 - 스트림 인코딩을 UTF-8로 강제해서 어떤 문자를
# print해도 죽지 않게 한다 (다른 print 코드를 일일이 ASCII로 바꾸는 대신).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# 이 PC의 기본 Qt 멀티미디어 백엔드(DirectShow, dsengine.dll)가 영상 재생 시
# "재생 오류"(ResourceError, 에러 메시지도 빈 문자열)를 내며 아무것도 재생하지
# 못하는 상태였다 - 실제 유튜브 스트림뿐 아니라 확실히 정상인 공개 샘플 mp4로도
# 똑같이 실패해서 유튜브 URL 문제가 아니라 백엔드 자체 문제로 확인됨.
# Windows Media Foundation 백엔드(wmfengine.dll)로 강제 전환하면 같은 파일들이
# 정상 재생됐다 - QApplication 생성 전에 환경변수로 지정해야 적용된다.
os.environ.setdefault("QT_MULTIMEDIA_PREFERRED_PLUGINS", "windowsmediafoundation")


from importlib.machinery import ModuleSpec


class _BlockUnusedHeavyDeps:
    """이 앱이 안 쓰는데도 딸려 들어오는 무거운 라이브러리(TensorFlow,
    PyTorch)의 import를 막는 훅. 둘 다 "설치돼 있으면 쓰고 없으면 넘어가는"
    선택적 의존성이라, 없는 것처럼 만들면 각자의 fallback으로 정상 동작한다.

    ── TensorFlow (mediapipe가 끌어옴) ──

    mediapipe(tasks/python/core/optional_dependencies.py)는 문서 생성용
    데코레이터 하나(doc_controls) 때문에 TensorFlow 전체를 import한다.
    그 파일 주석이 직접 밝히듯 TF는 mediapipe pip 패키지의 의존성이 아니라
    docgen 파이프라인 전용이라 - TF가 없으면 no-op으로 대체하는 fallback
    (except ModuleNotFoundError)을 이미 갖고 있고, 이 앱은 TF를 직접 쓰는
    코드가 한 줄도 없다.

    그런데 이 PC엔 TF가 설치돼 있어서 매번 수백 MB짜리 런타임이 통째로
    올라왔고(실측: 얼굴 인식에 쓰는 mediapipe 자체는 45MB), 게다가 그
    TF 네이티브 DLL 초기화가 간헐적으로 실패해서(_pywrap_tensorflow_
    internal, "DLL 초기화 루틴을 실행할 수 없습니다") mediapipe import가
    통째로 죽고 앱이 아예 안 켜지는 일이 반복됐다.

    find_spec에서 ModuleNotFoundError를 그대로 올려서 "설치 안 된 것"과
    똑같은 상태로 만들면 mediapipe가 준비된 fallback을 타고 정상 동작한다
    (검증: mediapipe.tasks.python.vision.FaceLandmarker 정상 로드됨).

    ── PyTorch (예전 faster-whisper가 끌어옴, 2026-09-05 로컬 STT 교체로 해소) ──

    음성 인식이 faster-whisper였을 때는 추론 자체는 ctranslate2(자체 네이티브
    런타임)로 하면서도 import 과정에서 torch가 딸려 들어와 커밋 메모리를 약
    580MB 더 잡아서 여기서 같이 차단했었다. 이후 Vosk를 거쳐 지금의
    Sherpa-onnx(core/voice_recognition.py, onnxruntime만 의존)로 교체하면서
    torch를 끌어오는 의존성 자체가 없어져 더 이상 필요 없다.

    나중에 TF나 torch를 실제로 쓰게 되면 이 훅에서 해당 이름만 빼면 된다.

    ── find_spec에서 예외를 던지면 안 되는 이유 (2026-09-12 실측 버그) ──

    예전엔 find_spec이 그 자리에서 ModuleNotFoundError를 던졌다. 그런데
    find_spec의 계약은 "못 찾으면 None을 리턴"이지 예외가 아니다 - 설치 안
    된 모듈을 importlib.util.find_spec()으로 조회하면 예외 없이 None이
    돌아온다. 이 차이 때문에 "그냥 없는 것처럼" 대신 "조회만 해도 터지는"
    상태가 됐고, 실제로 torch를 깨뜨렸다:

        torch.optim.Adam(...) -> torch._compile -> import torch._dynamo
        -> trace_rules.py 모듈 로드 중 find_spec("tensorflow") 호출
        -> 여기서 예외 -> torch._dynamo import 전체가 실패
        -> Adam 생성 실패 -> ImageZoneClassifier.fit() 실패
        -> "[gaze] 이미지 블렌드 검증 실패(ModuleNotFoundError: tensorflow
           is intentionally blocked ...)" 가 매 캘리브레이션마다 출력

    즉 이미지 기반 보조 신호가 채택될 기회조차 없이 매번 기각되고 있었다.
    torch의 trace_rules.add()는 find_spec이 None을 주거나 spec.origin이
    None이면 그냥 건너뛴다 - 예외만 안 던지면 된다.

    그래서 지금은 조회는 조용히 통과시키되 실제로 import하면 그때
    ModuleNotFoundError를 내도록 바꿨다. origin=None인 spec을 돌려주므로
    torch의 조회는 무해하게 끝나고, mediapipe처럼 진짜로 import를 시도하는
    쪽은 아래 로더에서 ModuleNotFoundError를 받아 준비된 fallback을 탄다."""

    _BLOCKED = ("tensorflow",)

    class _RefuseToLoad:
        """실제 import 시점에만 "설치 안 됨"과 똑같이 실패하는 로더."""

        def create_module(self, spec):
            return None  # 기본 모듈 생성 방식 사용

        def exec_module(self, module):
            name = module.__name__
            raise ModuleNotFoundError(
                f"{name} is intentionally blocked (WBWI: 안 쓰는 무거운 런타임 로드 방지)",
                name=name,
            )

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in self._BLOCKED:
            # origin=None이 핵심 - torch._dynamo.trace_rules.add()가 이걸 보고
            # 아무것도 안 하고 돌아간다(위 주석 참고).
            return ModuleSpec(fullname, self._RefuseToLoad(), origin=None)
        return None


sys.meta_path.insert(0, _BlockUnusedHeavyDeps())

# core.voice_recognition은 import되는 순간 로컬 STT 모델을 로드한다. 예전
# faster-whisper 시절엔 이걸 QApplication 생성 "뒤"에 하면 100% 재현되는
# 세그폴트(exit code 139, ctranslate2와 Qt 네이티브 런타임의 초기화 순서
# 충돌로 추정)가 있어서 반드시 먼저 import해야 했다. 2026-09-05 Vosk를
# 거쳐 Sherpa-onnx로 교체하면서 그 원인(ctranslate2)은 사라졌지만, 이
# PC에서 같은 부류의 "네이티브 라이브러리+Qt 순서" 크래시를 실제로 겪은
# 적이 있어(ui_preview.py 주석 참고) 검증 없이 순서를 바꾸는 위험을
# 감수하지 않는다 - 아래 "QApplication은 ui.* 모듈보다 먼저" 규칙과 반대
# 방향이라 헷갈리기 쉬우니 순서를 바꾸지 말 것.
from core.voice_recognition import (
    VoiceListener, extract_search_query, NAV_COMMANDS, BUTTON_COMMANDS,
)

# 이 PC는 디스플레이 배율이 150%(물리 해상도 2560x1600)인데, 프로세스를
# DPI-aware로 선언하지 않으면 Windows가 "DPI 가상화"를 걸어 앱에는 축소된
# 논리 해상도(1707x1067)만 주고 그걸 물리 해상도로 비트맵 스트레칭한다 -
# 실제 해상도의 66%로 그려서 블러/뭉개짐이 생기고 "화면이 작다"는 인상을
# 준다("화면이 좀 작다 꽉채워라" 피드백의 원인). QApplication을 만들기 전에
# Per-Monitor DPI-aware로 선언하면 이 가상화가 꺼지고 진짜 물리 해상도
# (2560x1600)가 그대로 넘어온다.
if sys.platform == "win32":
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

from PyQt5.QtWidgets import QApplication, QWidget, QLineEdit

# QApplication은 다른 ui.* 화면 모듈(ui.theme 포함)을 먼저
# 만들어야 한다 - QFontDatabase.addApplicationFont를 QApplication 생성 전에
# 호출하면 죽는다. 그리고 "from ui.theme import FONT_FAMILY"는 import되는 순간의
# 값을 그대로 복사해가므로, load_custom_font()가 폰트 로드에 성공해 이 값을
# 바꾸더라도 그보다 먼저 import된 모듈에는 반영되지 않는다 - 그래서 아래
# ui.home/ui.documents/... import보다 반드시 앞서 있어야 한다.
app = QApplication(sys.argv)
from ui.theme import load_custom_font
load_custom_font()

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QFont, QPen, QColor, QImage, QMovie
from core.gaze_model import GazeTracker, ZONE_NAMES, SELECT_ROUNDS
from core.zone_model import (
    EYE_A_CORNERS, EYE_B_CORNERS, IRIS_A_CENTER, IRIS_B_CENTER, extract_features,
)
from core.accuracy_log import (
    log_verify_session, log_confusion_matrix,
    log_session_conditions,
)
from core import diagnostics
from config import SCREEN_W, SCREEN_H, BASE_DIR
from ui.home import HomeScreen
from ui.documents import DocumentsSelectScreen, DocumentsScreen
from ui.videos import VideosSelectScreen, VideosScreen
from ui.news import NewsCategoryScreen, NewsSelectScreen, NewsScreen

# 캘리브레이션/메뉴/예측 화면은 원래 Bauhaus 톤(굵은 검정 테두리 + 하드
# 섀도우 + 원색 블록)이었는데 홈/문서/영상/뉴스는 이미 종이 톤으로 재설계돼
# 두 디자인 언어가 섞여 있었다 - 옛 Bauhaus 이름(BG_COLOR/CARD_COLOR/
# BORDER_COLOR/ACCENT_COLOR/TEXT_COLOR/TEXT_MUTED/PRIMARY_RED)을 종이 톤
# 토큰에 별칭으로 매핑해서, 그 이름들을 쓰는 아래 수십 곳의 draw 메서드를
# 하나하나 고치지 않고도 색만 전부 종이 톤으로 넘어가게 했다.
# (하드 섀도우/두꺼운 테두리처럼 색만으론 못 고치는 구조적인 부분은 각
# draw 메서드에서 직접 손봤다 - _draw_hard_card 주석 참고.)
from ui.theme import (
    PAPER_BG as BG_COLOR, PAPER_CARD as CARD_COLOR, PAPER_BORDER as BORDER_COLOR,
    ACCENT_TERRACOTTA as ACCENT_COLOR,
    INK_COLOR as TEXT_COLOR, INK_MUTED as TEXT_MUTED,
    SUCCESS_COLOR, DANGER_COLOR,
    FONT_FAMILY, ACCENT_TERRACOTTA as PRIMARY_RED, ACCENT_TERRACOTTA, INK_COLOR, INK_MUTED,
    CARD_RADIUS, DWELL_BAR_RADIUS,
    SPACE_1, SPACE_2, SPACE_3, SPACE_4, SPACE_6, elide_text, CALIBRATION_BG_COLOR,
    CAL_TEXT_COLOR, CAL_TEXT_MUTED, VIDEO_BG_COLOR,
)
from ui.grid import search_input_rect

VOICE_CAPTION_HOLD_SECONDS = 4.0  # 좌하단 "들음: ..." 캡션이 사라지기까지 걸리는 시간(초)

# 캘리브레이션 타겟(점점 작아지는 원) 크기 - MainWindow._draw_shrink_target 참고.
CAL_TARGET_MAX_R = 26  # 응시를 막 시작했을 때(원이 가장 큼)
CAL_TARGET_MIN_R = 10  # 다 줄어들었을 때(원이 가장 작음)
CAL_TARGET_DOT_R = 3   # 중앙 대비 점 - 고정 크기

# 캘리브레이션 라운드(8구역 전체를 한 바퀴, GazeCtrl 이식) 타겟 - 한동안
# 링+점 대신 이루매 캐릭터를 썼었는데(마스코트가 화면을 가리고 산만하다는
# 피드백으로) 원래의 파란 점 방식으로 되돌렸다 - MainWindow._draw_target_character
# 참고. 정밀한 응시 지점 자체는 고정 크기 대비 점(CAL_ROUND_TARGET_DOT_R,
# 파란색 ACCENT_TERRACOTTA)이 맡는다.
#
# 크기는 고정이다 - 예전엔 응시 시작 직후 크게 떠 있다가 점점 작아졌는데,
# 대기 구간의 "언제 시작하나"는 이제 점 크기가 아니라 옆에 뜨는 카운트다운
# 숫자가, 수집 구간의 진행은 점을 두르는 진행 링이 각각 맡는다(GazeCtrl
# draw_fixation_point와 같은 구성).
CAL_CHAR_SIZE = CAL_TARGET_MAX_R * 2
# 수집 중 점을 두르는 진행 링의 반지름/두께.
CAL_PROGRESS_RING_R = CAL_CHAR_SIZE // 2 + 8
CAL_PROGRESS_RING_W = 4
# 대기(settle) 카운트다운 숫자를 점 중심에서 얼마나 옆으로 띄울지.
CAL_COUNTDOWN_GAP = CAL_CHAR_SIZE // 2 + 34
# 라운드 타겟의 파란 점 반지름 - 처음엔 CAL_TARGET_DOT_R(3px, Phase 0
# 전용 아주 작은 대비점)을 그대로 썼는데, "훨씬 더 키워라, GazeCtrl
# 점크기만큼"이라는 피드백으로 훨씬 크게 키웠다. GazeCtrl의
# draw_fixation_point는 점(반지름 r) 바깥에 진행 표시 원을 정확히 2r
# 반지름으로 그린다 - 그 비율을 그대로 따라서 이미 있는 진행 링
# (CAL_PROGRESS_RING_R)의 절반을 점 반지름으로 쓴다(링과 겹치지 않으면서
# 딱 그 비율대로 커진다).
CAL_ROUND_TARGET_DOT_R = CAL_PROGRESS_RING_R // 2

# Phase 0 — Phase 1보다 먼저, 딱 한 번 "눈을 뜬 상태"의 기준값을 잰다.
# 블링크(눈 감음) 판정 임계값을 사람마다 다른 눈 모양에 맞게 보정하기 위함 -
# 화면을 편하게(눈 감지 말고) 3초간 응시하게 하고 그동안 눈 뜬 비율의 평균을
# 재서, 그 값의 20%(core.gaze_model.EYE_OPEN_BASELINE_BLINK_FRAC) 밑으로
# 떨어지면 블링크로 판정하도록 GazeTracker에 등록한다. 같은 3초 동안 정면
# 응시 중의 raw yaw/pitch도 같이 재서 머리 각도 오프셋으로 등록한다.
CAL_BASELINE_SECONDS = 2.55  # (temp 브랜치 실험) 3.0에서 15% 단축 - 평균만 내는
# 구간이라 짧아져도 30fps 기준 여전히 ~76프레임 확보돼 안정성엔 영향 적음.

# (2026-09-05, GazeCtrl 이식 Phase 3) 캘리브레이션 수집 프로토콜 자체를
# GazeCtrl의 실제 캘리브레이션 루프와 동일하게 맞춘다 - 8구역을 한 바퀴
# 도는 것을 "라운드"라 부르고, 라운드마다 순서를 다시 섞어서 SELECT_ROUNDS
# (=4, core/gaze_model.py)번 돈다. 구역당 목표 샘플 수를 라운드 수로 나눠
# 라운드당 목표로 삼는다 - "시간"이 아니라 "유효 샘플(랜드마크 검출 성공)
# 개수"가 기준이라, 검출 실패가 잦은 조건에서는 그만큼 자동으로 더 오래
# 수집한다(GazeCtrl의 SAMPLES_PER_ZONE=40, CALIB_ROUNDS=4와 동일한 값).
CAL_SAMPLES_PER_ZONE = 40
CAL_SAMPLES_PER_ZONE_PER_ROUND = CAL_SAMPLES_PER_ZONE // SELECT_ROUNDS

# 새 구역이 뜨고 실제 수집이 시작되기 전 대기(settle) 시간 - 시선이 새
# 지점으로 옮겨오는 동안(saccade)의 프레임은 수집에서 제외한다(GazeCtrl의
# SETTLE_TIME_S와 동일한 값).
CAL_SETTLE_SECONDS = 1.5

# Phase 0(기준값 측정)이 끝나고 캘리브레이션 화면으로 넘어가기 전 대기 -
# GazeCtrl에는 없는 이 프로젝트만의 준비 단계(블링크 토글에 쓰는 기준값)라
# 별도 상수로 둔다.
PHASE_TARGET_DELAY_SECONDS = 2.0
PHASE_COLLECT_TRIM_SECONDS = 0.7

# 양쪽 눈의 평균 크기(Phase 0에서 잰 "눈 뜬 상태" 평균의
# BLINK_TOGGLE_BASELINE_FRAC 아래 참고) 밑으로 떨어진 시간이 이만큼
# 누적되면(다시 뜨기를 기다리지 않고 그 즉시) 아이트래커 on/off를
# 토글한다 - Space/음성 "온"/"오프"와 동일한 효과를 손 없이도 낼 수 있게.
# 예전엔 Home dwelling 총 소요시간(DWELL_GRACE_SECONDS 0.8 + 기본
# dwell_seconds 1.6 = 2.4초, ui/grid.py)과 맞췄으나, 사용자 요청으로
# 3초로 조정했다.
BLINK_TOGGLE_HOLD_SECONDS = 3.0

# 눈을 감고 있는 도중 랜드마크 노이즈 때문에 한두 프레임만 순간적으로
# 비율이 기준 위로 튀어 오르면(실제로 눈을 뜬 게 아닌데도) 감김 시간이
# 처음부터 다시 카운트돼서 토글이 사실상 거의 안 걸리는 문제가 있었다.
# 그래서 비율이 기준 위로 올라가도 이 시간 동안은 "진짜로 눈을 떴다"고
# 바로 확정하지 않고, 그 사이에 다시 기준 밑으로 떨어지면 감김이 계속
# 이어진 것으로 본다(노이즈에 대한 관용 구간).
BLINK_TOGGLE_REOPEN_GRACE_SECONDS = 0.3

# 토글 판정 전용 기준값 - core/gaze_model.py의 tracker.blink_threshold(학습
# 데이터 필터링용)와 별개다. 그 값은 2026-09-15에 baseline의 50%에서 40%로,
# 판정도 OR(한쪽 눈)에서 AND(양쪽 눈 다)로 빡빡해졌다(하단 구역 응시를
# 블링크로 오판하던 문제 수정) - 그런데 그 김에 손 없이 켜고 끄는 유일한
# 수단인 블링크 토글까지 같이 어려워졌다. 토글은 "눈을 감았는지"만 보면
# 되고 필터링처럼 학습 데이터 오염을 걱정할 필요가 없어서, 처음엔 예전
# 기준(50%)을 그대로 유지했다가, 실눈(완전히 감지 않은 상태)으로도 좀 더
# 쉽게 걸리도록 0.6으로 완화했다(2026-09-15, 실측 로그 없이 우선 한 단계만
# 올려본 값 - 너무 헐거우면(평소 눈 깜빡임에도 걸리면) 다시 낮춰야 한다).
BLINK_TOGGLE_BASELINE_FRAC = 0.6

# 콘텐츠 내비게이터(홈/문서/영상/뉴스) 화면이 바뀔 때마다(홈 최초 진입
# 포함) 이 시간만큼 아이트래커가 자동으로 꺼졌다가 스스로 다시 켜진다.
# 화면 전환 직후 시선이 아직 안 안정된 채로 새 화면의 버튼을 바로
# 인식해버리는 걸 막으면서도, 매번 손/음성/블링크로 다시 켜야 하는
# 불편함은 없애기 위함.
CONTENT_TRACKING_RESUME_SECONDS = 5.0

# "videos" 화면만 예외 - 영상 스트림 URL 추출(yt-dlp) + 로딩 시간이 길어서
# 일반 딜레이로는 화면 전환 시각 기준 타이머가 영상이 실제로 뜨기도 전에
# 이미 다 지나버려 체감상 꺼짐 구간이 없는 것처럼 보였다.
VIDEO_TRACKING_RESUME_SECONDS = 6.0

# "영상 시청" 아래 화면들(목록 + 재생)은 위 기본 딜레이에 이만큼을 더 준다.
# 목록은 유튜브 검색 + 썸네일 다운로드가, 재생은 스트림 추출/버퍼링이 끝나야
# 화면이 제대로 자리를 잡는데, 그 전에 아이트래커가 켜지면 아직 내용이 안 뜬
# 카드 위에서 dwell이 걸려버린다는 요청에 따른 것.
VIDEO_SCREENS = ("videos_select", "videos")
VIDEO_TRACKING_RESUME_EXTRA_SECONDS = 3.0

# (2026-09-05, GazeCtrl 이식 Phase 3) 예전엔 여기서 캘리브레이션 직후 자동
# 검증 단계(Phase 3/cal_verify - 앱이 정답 구역을 정해 보여주고 실시간
# 정답률을 채점)로 넘어갔다. GazeCtrl은 이런 검증 단계 자체가 없다(칼리브레이션
# 후 바로 실사용) - 캘리브레이션 프로토콜을 GazeCtrl과 동일하게 맞추기로
# 하면서 이 단계를 완전히 제거했다. 4라운드 수집이 끝나면 finetune() 한 번
# 후 곧바로 Home으로 들어간다(아래 "캘리브레이션 모드" 웹캠 루프 분기 참고).

# Prediction(P) 모드에서 화살표로 강제 보정한 직후, 실시간 예측이 곧바로
# 다음 프레임에서 다시 예전 구역을 표시해버리면 화면이 원래대로 튕겨 보인다.
# 그래서 보정 직후 이 시간 동안은 실시간 예측이 화면 표시를 덮어쓰지
# 않고, 방금 고른 구역을 그대로 유지한다.
PREDICTION_OVERRIDE_HOLD_SECONDS = 1.0

# 실시간 예측이 매 프레임 흔들리면 dwelling 도중 표시가 너무 자주/갑자기
# 바뀌어 보인다. 새 구역이 이 시간 이상 연속으로 나와야만 실제로 바뀐다
# (debounce) - 화살표/음성 강제 보정에는 적용 안 됨(그건 즉시 반영돼야 함).
PREDICTION_SWITCH_HOLD_SECONDS = 0.3

# Prediction 모드 조준점(초록 점 + 구역 이름 라벨) - 캘리브레이션 타겟과
# **똑같은 지점**(구역 정중앙, CAL_ZONE_POS_CENTER)에 놓는다. 한동안은
# "구역 중앙이 아니라 화면 좌우 끝쪽을 보면 세로(행) 구분이 더 명확하게
# 느껴진다"는 체감을 검증하려고 각 구역 가로폭을 5등분한 가장 바깥쪽
# 슬라이스에 찍었는데(PREDICTION_AIM_DOT_EDGE_FRAC/_zone_edge_slot_center_x,
# 지금은 삭제), 그러면 "학습할 때 본 지점"과 "검증할 때 맞춰야 하는 지점"이
# 서로 달라져서 Prediction 정확도가 모델 성능이 아니라 그 어긋남까지 같이
# 재게 된다 - 캘리브레이션 타겟을 전 라운드 구역 중앙으로 통일하면서
# 이쪽도 같은 표를 쓰도록 되돌렸다(_zone_target_center 참고).
PREDICTION_AIM_DOT_R = 10  # ui.grid의 옛 ZONE_AIM_DOT_R(현재는 ZONE_PROGRESS_RING_R=9)과 비슷한 크기

# "데드스팟" 진단 로깅(main.py의 pred_frame_history/dead_spot_* 참고) - 클릭
# 순간 프레임 한 장만 보면 우연히 그때만 튄 건지 계속 틀리고 있었는지 구분이
# 안 된다. 클릭 전 이만큼 되짚어보고, 클릭 후 이만큼 더 지켜보며 매 프레임을
# axis_error.csv에 남긴다.
DEAD_SPOT_LOG_BEFORE_SECONDS = 1.0
DEAD_SPOT_LOG_AFTER_SECONDS = 1.0

# (2026-09-05, GazeCtrl 이식) 화살표/음성 강제 보정과 dwell 온라인 보정이
# 각각 그 직후 프레임들을 학습 데이터로 모아 quick_refit()으로 즉시
# 재학습하던 경로(PREDICTION_CORRECTION_COLLECT_SECONDS/ONLINE_CAL_
# COLLECT_SECONDS로 그 수집 창 길이를 뒀었다)를 없앴다 - MLP 5개 앙상블은
# 재학습이 초 단위라 이런 즉석 온라인 학습에 못 쓴다(ARCHITECTURE.md #16
# 계획의 확정 결정, _apply_prediction_correction/_on_dwell_selected 참고).
# 화살표/음성 보정 자체(화면 표시 덮어쓰기)와 dwell 발동(카드/버튼 동작)은
# 이 결정과 무관하게 그대로 남아있다.

# 화살표 키 -> 방향 문자열 매핑. 음성 명령("up"/"down"/"left"/"right",
# core.voice_recognition의 COMMAND_KEYWORDS 참고)도 같은 방향 문자열을
# 쓰므로, 키보드/음성 두 입력 경로가 _move_zone()/_correct_prediction()
# 로직 하나를 그대로 공유한다.
_ARROW_KEY_DIRECTIONS = {
    Qt.Key_Up: "up", Qt.Key_Down: "down",
    Qt.Key_Left: "left", Qt.Key_Right: "right",
}

# 각 Phase가 시작되기 직전에 무엇을 해야 하는지 3초간 큰 글씨로 안내한다.
PHASE_INTRO_SECONDS = 3.0
PHASE0_INTRO_TEXT = (
    "Phase 0 — 블링크 기준 측정\n\n"
    "화면 중앙의 점을 편하게 바라보세요.\n"
    "잠시 후 자동으로 측정이 시작됩니다.\n"
    "(눈을 억지로 크게 뜰 필요는 없습니다)"
)

# 자리 맞추기(Phase 0 이전) - 캘리브레이션 시작 전에 카메라 대비 위치/거리를
# 표준화한다. 사람마다 웹캠과의 거리가 들쭉날쭉하면 같은 시선이라도 특징
# 벡터가 달라져(눈이 화면 위쪽 웹캠에서 먼 각도로 아래를 볼수록 눈꺼풀이
# 더 가려지는 등) 정확도가 흔들린다 - 논문(ETRA'22, Saxena et al.)에서도
# 사용자-화면 거리 표준화를 온라인 웹캠 아이트래킹의 핵심 전처리로 꼽는다.
FACE_GUIDE_CENTER_TOLERANCE = 0.15   # 얼굴 중심이 화면 중앙에서 이만큼 이내면 정렬
FACE_GUIDE_MIN_WIDTH_FRAC   = 0.22   # 너무 멀면(얼굴이 작으면) 재조정 요구
FACE_GUIDE_MAX_WIDTH_FRAC   = 0.48   # 너무 가까우면(얼굴이 크면) 재조정 요구 - 판정 로직 전용, 그리는 타원 크기엔 안 씀(아래 참고)
# 화면에 그리는 안내 타원의 크기 - FACE_GUIDE_MAX_WIDTH_FRAC(허용 최대치)를
# 그대로 쓰면 타원이 "이 안에 들어와도 되는 가장 큰 크기"라 정상 거리에서
# 앉은 머리보다 훨씬 커 보인다는 실측 피드백(스크린샷)이 있었다 - 순전히
# 그리기용 크기라 min/max 판정 자체(FACE_GUIDE_MIN/MAX_WIDTH_FRAC, 위)는
# 안 건드린다. min/max 중간값(0.35)에서 0.415, 0.44까지 순차로 실측
# 조정했고, 최종적으로 0.45로 확정했다.
FACE_GUIDE_OVAL_WIDTH_FRAC  = 0.45
FACE_GUIDE_HOLD_SECONDS     = 1.0    # 이만큼 연속으로 정렬돼야 확정(노이즈 방지)
# 화면이 뜨자마자 마침 자리가 맞아 있었다는 이유만으로 게이지가 바로 확
# 차버리면 정작 웹캠 화면을 보고 자리를 잡을 시간이 없다 - ui/grid.py의
# DWELL_GRACE_SECONDS(포커스는 바로 되지만 진행률 바는 유예시간 후에만
# 차기 시작)와 같은 패턴으로, 화면 진입 후 이 시간 동안은 정렬돼 있어도
# 게이지가 오르지 않는다.
FACE_GUIDE_GRACE_SECONDS    = 5.0
# 자리 맞추기 미리보기 위에 겹쳐 그리는 눈 벡터(눈꼬리 중점 -> 홍채 중심)를
# 몇 배로 늘려 그릴지. 실제 오프셋은 미리보기 크기에서 5~10px 남짓이라
# 그대로 그리면 눈에 안 띈다 - 방향/크기 변화가 읽히도록 증폭해서 그린다
# (홍채 중심 점 자체는 증폭 없이 진짜 위치에 찍으므로 기하는 안 속인다).
EYE_OVERLAY_VECTOR_GAIN = 4.0
FACE_GUIDE_INTRO_TEXT = (
    "자리 맞추기\n\n"
    "화면에 보이는 사각형 안에 얼굴이 들어오도록\n"
    "카메라 정면 중앙에 앉아주세요.\n"
    "맞춰지면 자동으로 다음 단계로 넘어갑니다.\n"
    "(스페이스바로 건너뛸 수 있습니다)"
)
FACE_GUIDE_CONFIRMED_TEXT = "✓ 좋습니다!\n\n잠시 후 캘리브레이션을 시작합니다."

# 캘리브레이션 완료 직후, Home 진입 전에 보여주는 온보딩(_do_finetune 참고).
# 시선만으로 조작하는 앱이라 "쳐다만 봐도 뭔가 선택돼버리는" 마이다스의 손
# (Midas touch) 문제가 항상 따라오는데, 그 탈출구인 실눈 유지 토글은 지금
# 화면 구석 상태 배지에만 조용히 떠 있어서 처음 쓰는 사람은 왜 이 표시가
# 있는지 스스로 알기 어렵다 - Home에 들어가기 전에 한 번 명시적으로 알려준다.
GAZE_TOGGLE_ONBOARD_TEXT = (
    "선택하고 싶은 곳을 응시하세요\n\n"
    f"실눈을 {BLINK_TOGGLE_HOLD_SECONDS:.0f}초 이상 유지하면\n"
    "아이트래커를 켜고 끌 수 있습니다"
)
# 온보딩 마지막 단계 - 실제로 해보게 한다. 성공 판정은 새로 만들지 않고
# 기존 _poll_blink_toggle이 tracking_on을 뒤집는 순간을 그대로 쓴다(웹캠
# 루프의 "toggle_practice" 분기, _finish_toggle_practice 참고).
BLINK_TOGGLE_PRACTICE_TEXT = f"{BLINK_TOGGLE_HOLD_SECONDS:.0f}초간 실눈을 유지하면 시작됩니다"
BLINK_TOGGLE_PRACTICE_TIP_TEXT = "tip: 중앙 상단에 아이트래커가 켜져 있다는 문구가 나오면 응시하세요"

# 재학습 중 화면(_draw_finetuning_screen) 하단에 보여주는 사용 팁.
FINETUNE_TIP_TEXT = "tip: 이동시 눈을 깜빡하고 움직이면 더 잘 선택됩니다!"

# 아래 웹캠 루프가 매 프레임 띄우는 디버그 창(EXT_FEAT_WINDOW_NAME)에
# ext_feat.py와 동일한 4차원 홍채 위치 특징 오버레이를 그린다 - 전시 데모에서
# 노트북 화면(PyQt5 앱, 실사용자 체험용)과 별개로 외부 모니터에 "지금 뭘
# 기준으로 시선이 판단되는지"를 관람객에게 보여주기 위함. 색(BGR)과 그리는
# 방식은 ext_feat.py의 COLOR_*/_draw_eye와 그대로 맞춘다(같은 화면으로 보이게
# 하는 게 목적이라 따로 재설계하지 않음).
EXT_FEAT_WINDOW_NAME = "ext_feat - 4dim iris feature visualizer"
_EXT_FEAT_COLOR_CORNER = (0, 0, 255)
_EXT_FEAT_COLOR_AXIS   = (255, 200, 0)
_EXT_FEAT_COLOR_IRIS   = (0, 255, 255)
_EXT_FEAT_COLOR_PROJ   = (255, 0, 255)


def _ext_feat_xy(landmarks, idx, w, h):
    p = landmarks[idx]
    return int(p.x * w), int(p.y * h)


def _draw_ext_feat_eye(frame, landmarks, corner_a_idx, corner_b_idx, iris_idx, w, h, t):
    ax, ay = _ext_feat_xy(landmarks, corner_a_idx, w, h)
    bx, by = _ext_feat_xy(landmarks, corner_b_idx, w, h)
    ix, iy = _ext_feat_xy(landmarks, iris_idx, w, h)

    cv2.line(frame, (ax, ay), (bx, by), _EXT_FEAT_COLOR_AXIS, 2)
    px = int(ax + t * (bx - ax))
    py = int(ay + t * (by - ay))
    cv2.line(frame, (ix, iy), (px, py), _EXT_FEAT_COLOR_PROJ, 1)
    cv2.circle(frame, (px, py), 4, _EXT_FEAT_COLOR_PROJ, -1)
    cv2.circle(frame, (ax, ay), 4, _EXT_FEAT_COLOR_CORNER, -1)
    cv2.circle(frame, (bx, by), 4, _EXT_FEAT_COLOR_CORNER, -1)
    cv2.circle(frame, (ix, iy), 5, _EXT_FEAT_COLOR_IRIS, -1)


_HEAD_POSE_NOSE_TIP_IDX = 1  # MediaPipe FaceMesh 478점 토폴로지의 코끝
_HEAD_POSE_AXIS_LEN_PX = 80


def _draw_head_pose_axes(frame, landmarks, rot_flat, w, h):
    """코끝(랜드마크 1번)을 원점으로 X(빨강)/Y(초록)/Z(파랑) 축을 그린다.

    rot_flat은 core.gaze_model._extract_matrix_pose가 만든 회전행렬 9개
    (행 우선 - r00,r01,r02,r10,r11,r12,r20,r21,r22). 카메라 초점거리를 쓰는
    완전한 3D 투영이 아니라, 회전행렬 각 열(카메라 좌표계에서 머리 로컬
    X/Y/Z축이 향하는 방향)의 x/y 성분을 화면 픽셀 방향으로 그대로 쓰는
    근사 투영이다(흔한 head-pose 데모 방식) - 그래서 길이 자체엔 의미가
    없고 방향만 참고용이다. 이미지 y축은 아래로 갈수록 커지는데 회전행렬은
    수학 관례(y축 위로 갈수록 +)라 y 성분은 부호를 뒤집어 화면에 맞춘다."""
    ox, oy = _ext_feat_xy(landmarks, _HEAD_POSE_NOSE_TIP_IDX, w, h)
    r = rot_flat
    size = _HEAD_POSE_AXIS_LEN_PX
    x_end = (int(ox + size * r[0]), int(oy - size * r[3]))  # 열0 = 머리 X축
    y_end = (int(ox + size * r[1]), int(oy - size * r[4]))  # 열1 = 머리 Y축
    z_end = (int(ox + size * r[2]), int(oy - size * r[5]))  # 열2 = 머리 Z축
    cv2.line(frame, (ox, oy), x_end, (0, 0, 255), 3)
    cv2.line(frame, (ox, oy), y_end, (0, 255, 0), 3)
    cv2.line(frame, (ox, oy), z_end, (255, 0, 0), 3)
    cv2.circle(frame, (ox, oy), 3, (255, 255, 255), -1)


def _draw_ext_feat_overlay(frame, landmarks, yaw=None, pitch=None, rot_flat=None):
    """frame(BGR, in-place)에 ext_feat.py와 같은 오버레이 + 헤더 텍스트를
    그린다. landmarks가 None이면(얼굴 미검출인 프레임도 창은 계속 떠 있어야
    하므로) 안내 텍스트만 남긴다.

    yaw/pitch(도 단위, Phase 0 오프셋 보정 완료 - core.gaze_model._get_head_pose와
    동일값)와 rot_flat(회전행렬 9개, 오프셋 보정 전 raw 값)은 모델 입력
    (4차원 홍채 특징)에는 안 들어가지만(드리프트 보정 전용, ARCHITECTURE.md
    #16), 데모에서 "머리 자세도 같이 보고 있다"를 보여주기 위해 참고용으로만
    글자 + 얼굴 위 축(X/Y/Z)을 그린다."""
    h, w = frame.shape[:2]
    if landmarks is not None:
        t_a, v_a, t_b, v_b = extract_features(landmarks, w, h).tolist()
        _draw_ext_feat_eye(frame, landmarks, EYE_A_CORNERS[0], EYE_A_CORNERS[1], IRIS_A_CENTER, w, h, t_a)
        _draw_ext_feat_eye(frame, landmarks, EYE_B_CORNERS[0], EYE_B_CORNERS[1], IRIS_B_CENTER, w, h, t_b)
        if rot_flat is not None:
            _draw_head_pose_axes(frame, landmarks, rot_flat, w, h)
        header = (f"irisA_t {t_a:+.3f}  irisA_v {v_a:+.3f}   "
                  f"irisB_t {t_b:+.3f}  irisB_v {v_b:+.3f}")
    else:
        header = "얼굴 인식 안됨"
    # y=30이 아니라 60 - 이 창은 모드별 진단 텍스트("Zone: X"/"Pred: X")도
    # 같이 그려지는데 그게 이미 (10, 30)을 쓰고 있어서, 겹치지 않게 한 줄
    # 아래에 그린다.
    cv2.putText(frame, header, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    pose_text = (f"yaw {yaw:+.1f}deg  pitch {pitch:+.1f}deg"
                 if yaw is not None and pitch is not None else "head pose 없음")
    cv2.putText(frame, pose_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
# (zone, rx, ry) - 8구역 타겟 정규화 좌표. 전 라운드가 구역 정중앙 하나만
# 쓴다.
#
# 한동안은 앞 절반 라운드는 구역 중앙, 뒤 절반은 화면 가장자리(구역 폭 1/10
# 지점 - Prediction 모드 조준점과 같은 자리)를 번갈아 보게 해서 두 위치의
# 데이터를 섞었었다. 같은 구역을 서로 다른 두 지점에서 보게 하면 그 클래스
# 안 특징 분산이 커지고(같은 라벨인데 t/v가 두 덩어리로 갈라짐), leave-one-
# round-out 교차검증에서도 "중앙 라운드로 학습, 가장자리 라운드로 평가"하는
# fold가 생겨 변형 선택 판단까지 흐려져서, 사용자 요청대로 구역 중앙 하나로
# 통일했다.
CAL_ZONES_CENTER = [
    (0, 0.25, 0.125),
    (1, 0.75, 0.125),
    (2, 0.25, 0.375),
    (3, 0.75, 0.375),
    (4, 0.25, 0.625),
    (5, 0.75, 0.625),
    (6, 0.25, 0.875),
    (7, 0.75, 0.875),
]
CAL_ZONE_POS_CENTER = {zone: (rx, ry) for zone, rx, ry in CAL_ZONES_CENTER}

# 고개 고정 튜토리얼("head_tutorial" 모드, 자리 맞추기 이후 Phase 0 이전) -
# 실제 무작위 사용자 테스트에서 "눈이 아니라 고개를 돌려서" 점을 따라가는
# 모습이 관찰됐다. 4차원 엔진은 눈 안에서 홍채가 얼마나 치우쳤는지만 보는데
# 고개를 돌리면 그 비율 자체가 눈만 움직였을 때와 달라져 학습 데이터 품질이
# 떨어진다 - 실제 32번 방문(4라운드) 전에 습관을 교정하는 게 목적이라 여기서
# 본 점은 학습 데이터로 전혀 안 쓰인다.
HEAD_TUTORIAL_ZONES = (0, 1, 6, 7)  # 네 모서리(좌상단/우상단/좌하단/우하단) - 고개를 돌리고 싶은 유혹이 가장 큰 지점들
HEAD_TUTORIAL_COUNTDOWN_SECONDS = 3.0  # 점이 뜨기 전 3-2-1 카운트다운(_draw_calibration의 countdown과 같은 표시 방식)
HEAD_TUTORIAL_POINT_SECONDS = 2.0   # 한 점마다 고개를 안 움직이고 이만큼 유지해야 통과
HEAD_DRIFT_WARN_DEG = 10.0  # 기준 yaw/pitch 대비 이만큼 벗어나면 "고개가 움직였다"고 판단 -
                             # head_tutorial과 실제 캘리브레이션(calibration) 방문 둘 다 이 값을 쓴다
HEAD_TUTORIAL_INTRO_TEXT = "고개는 그대로 두고, 눈으로만 점을 따라가 보세요"


class MainWindow(QWidget):
    def __init__(self, tracker):
        super().__init__()
        self.tracker       = tracker
        self.mode          = "menu"  # menu / phase_intro / face_guide / cal_baseline / calibration / prediction
        # 캘리브레이션 라운드 상태(GazeCtrl 이식 Phase 3) - 8구역을 한 바퀴
        # 도는 게 "라운드"고, cal_round_order가 이번 라운드의 방문 순서
        # (매 라운드 새로 셔플)다. cal_zone_samples는 지금 구역에서 이번
        # 라운드에 몇 개 유효 샘플(랜드마크 검출 성공)을 모았는지 - 시간이
        # 아니라 이 값이 CAL_SAMPLES_PER_ZONE_PER_ROUND에 도달해야 다음
        # 구역으로 넘어간다.
        self.cal_round       = 0
        self.cal_round_order = []
        self.cal_round_idx   = 0
        self.cal_zone_samples = 0
        # 얼굴이 잠깐 인식 안 되는 동안(자세 흐트러짐/화면 밖으로 벗어남 등)
        # settle/수집 타이머를 그대로 진행시키면 안 보이는 동안 시간만
        # 흘러버린다 - 얼굴이 없는 프레임에서는 True로 켜서 화면에 안내를
        # 보여주고 타이머를 멈춰두며, 다시 인식되면 그 즉시(별도 조작 없이)
        # 멈췄던 지점부터 캘리브레이션을 재개한다.
        self.cal_face_lost = False
        self.is_collecting = False
        self.collect_start = None
        self.collect_duration = CAL_BASELINE_SECONDS
        self.point_wait_start = None  # 새 지점(또는 Phase 0 기준값 측정)이 뜨고 자동 수집 시작 전 대기(settle) 시작 시각
        self.face_guide_aligned_since = None  # 자리 맞추기용 - 정렬 유지 시작 시각
        self.face_guide_entered_at = None  # 자리 맞추기용 - 화면 진입 시각(유예시간 기준)
        self.face_guide_status = (False, None, None, None)  # 자리 맞추기용 - 최근 프레임 판정 결과
        self.face_guide_frame = None  # 자리 맞추기용 - 미리보기에 그릴 최근 웹캠 프레임
        # 고개 고정 튜토리얼용(자리 맞추기 이후, Phase 0 이전) - 실제 캘리
        # 브레이션 데이터로는 전혀 안 쓰인다(collect_calibration/collect_last를
        # 호출하지 않음). head_tutorial_idx가 len(HEAD_TUTORIAL_ZONES)에
        # 도달하면 cal_baseline으로 넘어간다.
        self.head_tutorial_idx = 0
        self.head_tutorial_countdown_start = None  # 점이 뜨기 전 3-2-1 카운트다운 시작 시각(None이면 카운트다운 끝나고 점이 뜬 상태)
        self.head_tutorial_point_start = None  # 지금 포인트를 (재)시작한 시각
        self.head_tutorial_yaw0   = None  # 그 시작 시점의 yaw 기준값
        self.head_tutorial_pitch0 = None  # 그 시작 시점의 pitch 기준값
        self.head_tutorial_warn = False   # 방금 기준을 벗어나 재시작됐는지(경고 문구 표시용)
        self.finetuning    = False
        self._retrain_message = "재학습 중..."  # finetuning=True일 때 로딩 화면에 보여줄 문구
        # 학습 중 화면에 재생할 GIF - tracker.finetune()은 CPU 연산만 하고 Qt를
        # 건드리지 않아 백그라운드 스레드로 돌려도 안전하다(_finetune_worker
        # 참고). 이벤트 루프를 안 막아야 frameChanged로 매 프레임 update()가
        # 걸려 이 GIF가 실제로 움직인다 - 메인 스레드에서 동기 호출했다면
        # 학습이 끝날 때까지 화면 자체가 멈춰서 첫 프레임에 얼어붙어 보였을 것.
        self.nn_gif_movie = QMovie(os.path.join(BASE_DIR, "nn_animation.gif"))
        self.nn_gif_movie.frameChanged.connect(lambda _: self.update())
        self._finetune_done_event = threading.Event()
        self.cal_baseline_samples = []  # Phase 0용 — 눈 뜬 비율 샘플
        self.cal_baseline_yaw_samples   = []  # Phase 0용 — 정면 응시 중 raw yaw 샘플(오프셋 계산용)
        self.cal_baseline_pitch_samples = []  # Phase 0용 — 정면 응시 중 raw pitch 샘플(오프셋 계산용)
        # 실제 캘리브레이션(Phase 1/2) 방문 중 고개 움직임 경고용 - 수집
        # 로직/타이밍은 전혀 안 건드리고 화면에 경고문구만 띄운다(head_
        # tutorial과 달리 여기선 방문을 재시작하지 않는다 - 실제 학습
        # 데이터라 그 파이프라인을 건드리는 건 더 큰 변경이라 범위 밖).
        self.cal_head_warn  = False
        self.cal_head_yaw0   = None  # 이번 방문의 yaw 기준값(방문이 바뀔 때마다 재설정)
        self.cal_head_pitch0 = None
        self.cal_visit_start_len = 0  # 이번 방문 수집 시작 시점의 tracker.cal_features 길이(고개 경고 시 되돌릴 지점)

        # Prediction 모드용 — 예측 vs 실제 클릭 비교
        self.verify_pred    = None
        self.verify_pred_candidate       = None  # PREDICTION_SWITCH_HOLD_SECONDS debounce용 - 아직 확정 안 된 다음 후보 구역
        self.verify_pred_candidate_since = None
        self.verify_correct = 0
        self.verify_total   = 0
        self.verify_confusion = {}  # {true_zone: {pred_zone: count}}
        self.verify_override_until = None  # 화살표로 강제 보정한 직후 잠깐 유지할 시각(초 단위 time.time() 값)
        # "데드스팟"(Prediction 모드에서 dwell로 의도한 대로 안 잡히는 지점)
        # 진단용 - 클릭 한 프레임만 보면 그 찰나의 우연일 수 있어서, 클릭
        # 앞뒤로 몇 초치 프레임을 axis_error.csv에 남겨 흐름(계속 틀렸는지/
        # 잠깐 튄 건지)을 사후에 볼 수 있게 한다. (timestamp, zone) 튜플을
        # 매 프레임 쌓아두고, 클릭 시점에 최근 DEAD_SPOT_BEFORE_SECONDS치를
        # 되짚어 로깅한다 - deque maxlen은 프레임레이트가 흔들려도 그 시간을
        # 넉넉히 덮도록 넉넉히 잡은 안전판일 뿐, 실제 자르는 기준은 시간이다.
        self.pred_frame_history = deque(maxlen=200)
        self.dead_spot_true_zone   = None  # 클릭 직후 이 구역 라벨로 계속 로깅 중이면 설정됨
        self.dead_spot_log_until   = None  # 그 로깅을 언제까지 계속할지(초 단위 time.time() 값)

        # Phase 시작 전 3초 안내 화면용
        self.phase_intro_text      = ""
        self.phase_intro_next_mode = "menu"
        self.phase_intro_start     = None

        # 콘텐츠 내비게이터(홈/문서/영상/뉴스) 모드용
        self.screens = {
            "home": HomeScreen(),
            "documents_select": DocumentsSelectScreen(),
            "documents": DocumentsScreen(),
            "videos_select": VideosSelectScreen(),
            "videos": VideosScreen(),
            "news_category": NewsCategoryScreen(),
            "news_select": NewsSelectScreen(),
            "news": NewsScreen(),
        }
        self.selected_document = None
        self.selected_video    = None
        self.selected_article  = None
        self.next_screen       = None
        self.pending_click     = None
        self.content_zone      = None
        # Prediction 모드(verify_pred)와 똑같은 PREDICTION_SWITCH_HOLD_SECONDS
        # 디바운스를 콘텐츠 내비게이터에도 적용하는 데 쓰는 후보 상태 - 아래
        # content_zone_candidate/candidate_since 주석 참고.
        self.content_zone_candidate       = None
        self.content_zone_candidate_since = None
        self.gaze_pos          = None  # 실시간 시선 위치 추정치(빨간 점 표시용) - tracker.last_gaze_pos를 매 프레임 반영
        # 콘텐츠 화면 진입/전환 시 항상 잠깐 꺼진 상태로 시작 — 부주의로
        # 바로 시선 조작이 시작되지 않게 하려는 안전장치. CONTENT_TRACKING_
        # RESUME_SECONDS 후 자동으로 켜지고, 그 전에도 Space/음성/블링크로
        # 직접 켤 수 있다.
        self.tracking_on       = False
        self.content_tracking_resume_at = None  # 이 시각(time.time() 값)이 되면 자동으로 tracking_on = True
        self.eye_closed_since  = None  # 블링크 토글용 - 양쪽 눈이 연속으로 감겨 있기 시작한 시각
        self.eye_reopen_started = None  # 감긴 도중 비율이 기준 위로 올라간 시각(노이즈 관용 판정용)
        self.blink_toggle_fired = False  # 이번 감김에서 이미 토글을 실행했는지(같은 감김에서 중복 토글 방지)
        self.voice            = None  # main()에서 실제 VoiceListener 인스턴스를 넣어줌
        self.voice_command     = None
        self.voice_search_query = None
        self.voice_query_result = None
        self.voice_query_timeout = False
        self.voice_listening   = False

        # 검색어 키보드 입력 - QLineEdit이라야 한글 조합(IME)이 제대로 됨.
        # 음성이랑 동시에 켜둬서 마이크가 있어도 타이핑으로 검색할 수 있게 한다.
        self.search_input = QLineEdit(self)
        self.search_input.setStyleSheet(
            f"QLineEdit {{"
            f"  background: {CARD_COLOR.name()};"
            f"  border: 3px solid {BORDER_COLOR.name()};"
            f"  border-radius: 0px;"
            f"  padding: 6px 12px;"
            f"  font-size: 18px;"
            f"  font-weight: bold;"
            f"  color: {TEXT_COLOR.name()};"
            f"}}"
        )
        self.search_input.hide()
        self.search_input.returnPressed.connect(self._on_search_input_submit)
        self._search_input_screen = None  # 지금 입력을 기다리는 select 화면
        self._voice_interim_shown = None  # 검색창에 마지막으로 써넣은 음성 인식 결과

        # (2026-09-16) 이 창을 어느 모니터에 띄울지 한 번도 명시한 적이
        # 없었다 - showFullScreen()만 부르면 Qt/Windows가 "새 창의 기본
        # 화면"을 마우스 커서 위치나 마지막 활성 모니터 등 실행할 때마다
        # 달라질 수 있는 기준으로 고르는데, main()의 부 모니터 디버그 창
        # (ext_feat)은 반대로 "primaryScreen이 아닌 화면"을 명시적으로
        # 골라서 띄운다 - 두 창의 화면 배정 기준이 서로 달라서, 이 창이
        # primaryScreen이 아닌 곳에 뜨면 둘 다 같은 모니터로 몰리거나
        # 자리가 뒤바뀐 것처럼 보였다("메인 화면이 서브 모니터에 뜬다"는
        # 실측 버그). primaryScreen()으로 명시적으로 옮겨서 항상 그 창과
        # 같은 기준(주 모니터=이 창, 그 나머지=디버그 창)을 쓰게 한다.
        self.setGeometry(QApplication.primaryScreen().geometry())
        self.showFullScreen()
        self.setStyleSheet(f"background-color: {BG_COLOR.name()};")
        # QWidget의 기본 focusPolicy는 Qt.NoFocus라, 정책을 명시적으로 안 주면
        # setFocus()를 불러도 실제로 포커스를 받지 못해 keyPressEvent가 아예
        # 안 불린다 - 키보드 단축키(M/C/P/H/Q)가 안 먹던 원인.
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()

    # ── 캘리브레이션 ──────────────────────────────
    def is_cal_rounds_done(self):
        """4라운드(SELECT_ROUNDS) 수집이 전부 끝났는지 - GazeCtrl 이식
        Phase 3(라운드 프로토콜)의 완료 판정. Phase 0(cal_baseline)에서는
        cal_round가 항상 0이라 이 체크는 자연히 False다."""
        return self.cal_round >= SELECT_ROUNDS

    def start_collect(self):
        if self.is_cal_rounds_done():
            return
        self.is_collecting = True
        self.collect_start = time.time()
        # 이 방문 도중 고개가 움직여 다시 해야 할 때(_poll_cal_head_drift가
        # cal_head_warn을 켜는 경우), tracker.cal_features 등을 이 길이로
        # 되돌려서 이번 방문에서 이미 모은 샘플을 버린다.
        self.cal_visit_start_len = len(self.tracker.cal_features)

    def stop_collect(self):
        self.is_collecting = False

    def get_progress(self):
        """시간 기반 진행률 - Phase 0(cal_baseline)에서만 쓴다. 캘리브레이션
        라운드 수집(calibration 모드)은 시간이 아니라 유효 샘플 개수 기준이라
        _cal_round_progress()를 따로 쓴다."""
        if not self.is_collecting or self.collect_start is None:
            return 0.0
        return min((time.time() - self.collect_start) / self.collect_duration, 1.0)

    def _cal_round_progress(self):
        """지금 구역에서 이번 라운드 목표 샘플 수(CAL_SAMPLES_PER_ZONE_PER_ROUND)
        중 몇 %를 모았는지 - GazeCtrl의 진행 아크와 같은 역할이지만, 우리는
        기존 "점점 작아지는 캐릭터" 시각 언어를 그대로 쓴다(_draw_calibration)."""
        if not self.is_collecting:
            return 0.0
        return min(self.cal_zone_samples / CAL_SAMPLES_PER_ZONE_PER_ROUND, 1.0)

    def set_tracking(self, on):
        """아이트래커를 사용자가 "명시적으로" 켜거나 끈다 - Space, 음성
        "온"/"오프", 블링크 토글 세 경로가 전부 이걸 통해서만 상태를 바꾼다.

        핵심은 대기 중인 자동 재개(content_tracking_resume_at)를 같이
        취소하는 것이다. 예전엔 tracking_on만 뒤집고 타이머는 그대로 뒀는데,
        그러면 퍼즈 중에 내린 명령이 둘 다 어긋났다:

        - 퍼즈 중 "오프"로 껐는데도, 타이머가 만료되면 웹캠 루프가 다시
          tracking_on = True로 덮어써서 사용자가 명시적으로 끈 게 무시됐다.
        - 퍼즈 중 Space로 켜면 tracking_on만 True가 되고 타이머는 살아있어서,
          _poll_blink_toggle의 퍼즈 가드("아직 꺼져 있고 곧 자동으로 켜질
          예정이면 블링크 무시")가 tracking_on 조건 때문에 그대로 풀려버렸다.
          그 상태에서 눈을 오래 감으면 도로 꺼지는데, 배지는 타이머가 남아있어
          "꺼짐"이 아니라 "퍼즈"로 표시돼 무슨 일이 일어난 건지도 안 보였다.

        명시적 조작이 들어온 시점에서 "화면이 안정될 때까지 기다린다"는
        퍼즈의 목적은 이미 사용자 판단으로 대체된 것이라, 켜든 끄든 타이머는
        같이 없애는 게 맞다."""
        self.tracking_on = on
        self.content_tracking_resume_at = None

    def _poll_blink_toggle(self, ratio, tracker):
        """양쪽 눈의 평균 크기가 토글 기준(BLINK_TOGGLE_BASELINE_FRAC, 위
        상수 주석 참고 - blink_threshold와는 별개 기준) 밑으로 떨어진 시간이
        BLINK_TOGGLE_HOLD_SECONDS에 도달하면 그 즉시(다시 뜨기를 기다리지
        않고) 아이트래커 on/off를 토글한다 - Space/음성 "온"/"오프"와 동일한
        효과를 손도 목소리도 없이 낼 수 있게. menu/콘텐츠 내비게이터
        화면에서만 불린다(캘리브레이션류는 자체적으로 매 프레임 눈 상태를
        보고 있어서 여기서 또 얼굴 인식을 중복으로 돌릴 필요가 없다). ratio는
        호출부에서 이미 계산된 값을 넘긴다 - 콘텐츠 화면은 predict_zone()이
        방금 잰 tracker.last_eye_open_ratio를 재사용해서 얼굴 인식을 두 번
        돌리지 않는다.

        랜드마크 인식 노이즈로 감은 도중에도 비율이 한두 프레임 순간적으로
        기준 위로 튀는 경우가 있는데, 그때마다 감김 시간을 처음부터 다시
        세면 토글이 사실상 거의 안 걸린다(실제로 보고된 문제) - 그래서
        BLINK_TOGGLE_REOPEN_GRACE_SECONDS 동안은 "떴다"고 바로 확정하지 않고
        지켜보다가, 그 사이 다시 기준 밑으로 떨어지면 노이즈로 보고 감김을
        계속 이어간다.

        퍼즈(화면 전환/캘리브레이션 완료 직후 등으로 tracking_on=False +
        content_tracking_resume_at으로 곧 자동으로 켜질 예정인 상태) 중에는
        블링크를 아예 무시한다 - 캘리브레이션처럼 눈을 계속 움직이는 힘든
        과정 직후에는 눈을 쉬려고 오래 감고 있는 경우가 흔한데, 예전엔 이게
        Space/음성과 똑같이 "명시적 토글"로 취급돼 화면이 안정될 시간을
        주려는 자동 재개 대기를 건너뛰고 곧바로 다시 켜져버렸다(그 상태로
        아직 낯선 화면을 눈으로 훑다가 카드 위에 dwell이 걸리는 문제로
        이어짐). Space/음성 "온"은 사용자가 명시적으로 내린 명령이니 그대로
        즉시 통하게 두고, 의도치 않게 걸리기 쉬운 블링크만 이 대기 구간의
        예외로 둔다."""
        if ratio is None:
            return
        if not self.tracking_on and self.content_tracking_resume_at is not None:
            self.eye_closed_since = None
            self.eye_reopen_started = None
            self.blink_toggle_fired = False
            return
        now = time.time()
        toggle_threshold = (tracker.eye_open_baseline * BLINK_TOGGLE_BASELINE_FRAC
                             if tracker.eye_open_baseline else tracker.blink_threshold)
        if ratio < toggle_threshold:
            if self.eye_closed_since is None:
                self.eye_closed_since = now
                self.blink_toggle_fired = False
            self.eye_reopen_started = None  # 계속 감고 있는 중이니 재오픈 판정 취소
            if not self.blink_toggle_fired and \
                    now - self.eye_closed_since >= BLINK_TOGGLE_HOLD_SECONDS:
                # Space/음성 "온"/"오프"와 동일하게 무조건 토글한다(퍼즈 중이면
                # 위에서 이미 걸러졌으므로 여기 도달했다는 건 퍼즈가 아니라는 뜻).
                self.set_tracking(not self.tracking_on)
                self.blink_toggle_fired = True
        elif self.eye_closed_since is not None:
            if self.eye_reopen_started is None:
                self.eye_reopen_started = now
            elif now - self.eye_reopen_started >= BLINK_TOGGLE_REOPEN_GRACE_SECONDS:
                # 눈을 뜬 상태가 노이즈치고는 충분히 오래 지속됐다 - 진짜로
                # 다시 떴다고 보고 다음 감김을 위해 초기화한다.
                self.eye_closed_since = None
                self.eye_reopen_started = None
                self.blink_toggle_fired = False

    def _poll_cal_head_drift(self, tracker):
        """실제 캘리브레이션(calibration 모드) 방문 중 고개가 기준(이번
        방문 시작 시점의 yaw/pitch)에서 HEAD_DRIFT_WARN_DEG 이상 벗어났는지
        매 프레임 갱신해 self.cal_head_warn에 반영한다 - 판정만 하고, 방문을
        버리고 다시 하는 로직(웹캠 루프의 "calibration" 분기, cal_head_warn이
        True면 tracker.cal_features 등을 cal_visit_start_len까지 잘라내고
        settle부터 재시작)은 호출부에 있다. head_tutorial과 같은 이유(고개가
        움직인 채로 찍힌 프레임이 학습 데이터에 섞이는 것 방지)를 여기서도
        그대로 적용한 것."""
        mp_pose = tracker.last_matrix_pose
        if mp_pose is None:
            return
        if self.cal_head_yaw0 is None:
            self.cal_head_yaw0, self.cal_head_pitch0 = mp_pose[0], mp_pose[1]
            self.cal_head_warn = False
            return
        dyaw   = abs(mp_pose[0] - self.cal_head_yaw0)
        dpitch = abs(mp_pose[1] - self.cal_head_pitch0)
        self.cal_head_warn = dyaw > HEAD_DRIFT_WARN_DEG or dpitch > HEAD_DRIFT_WARN_DEG

    # ── 구역 계산 ──────────────────────────────────
    def get_zone_rect(self, zone, w, h):
        """구역 번호 → (x, y, w, h)"""
        col = zone % 2
        row = zone // 2
        zw  = w // 2
        zh  = h // 4
        return col * zw, row * zh, zw, zh

    def get_zone_from_pos(self, x, y, w, h):
        """마우스 클릭 위치 → 구역 번호"""
        col = 0 if x < w // 2 else 1
        row = min(y // (h // 4), 3)
        return row * 2 + col

    def _move_zone(self, zone, direction):
        """2열x4행 그리드에서 zone을 방향("up"/"down"/"left"/"right") 하나만큼
        옮긴다 - Prediction 모드에서 "모델이 딴 데를 가리키고 있을 때 화살표
        (또는 음성 "위쪽"/"아래쪽"/"왼쪽"/"오른쪽")로 바로잡기" 용. 경계를
        넘어가면 그 자리에서 멈춘다(클램프)."""
        row, col = (0, 0) if zone is None else (zone // 2, zone % 2)
        if direction == "up":
            row = max(0, row - 1)
        elif direction == "down":
            row = min(3, row + 1)
        elif direction == "left":
            col = 0
        elif direction == "right":
            col = 1
        return row * 2 + col

    def _correct_prediction(self, direction):
        """Prediction 모드에서 모델이 가리키는 구역을 direction 방향으로
        강제 이동시킨다. 키보드 화살표와 음성 명령("위쪽"/"아래쪽"/"왼쪽"/
        "오른쪽") 양쪽이 이 메서드 하나를 공유한다 - 손을 아예 못 쓰는
        사용자도 이 보정 기능을 쓸 수 있게 하려는 목적이라, 입력 경로가
        둘이어도 로직은 하나로 유지한다."""
        self._apply_prediction_correction(self._move_zone(self.verify_pred, direction))

    def _apply_prediction_correction(self, zone):
        """Prediction 모드에서 모델이 가리키는 구역을 zone으로 강제
        지정한다(화면 표시만 - 모델 재학습은 안 함). 방향 한 칸 이동
        (_correct_prediction)과 음성으로 구역 이름을 직접 부르는 경우(웹캠
        루프의 "zone_N" 명령) 양쪽이 이 메서드를 공유한다.

        (2026-09-05, GazeCtrl 이식) 예전엔 여기서 그 직후 프레임들을 학습
        데이터로 모아 quick_refit()으로 즉시 반영했는데, MLP 5개 앙상블은
        재학습이 초 단위라 이런 즉석 온라인 학습에 못 쓴다(ARCHITECTURE.md
        #16 계획의 확정 결정) - 그 수집/재학습 경로를 없앴다. 화살표/음성
        보정 자체(이 화면 표시 덮어쓰기)는 그대로 유지한다."""
        self.verify_pred = zone
        self.verify_override_until = time.time() + PREDICTION_OVERRIDE_HOLD_SECONDS
        self.update()

    def _on_dwell_selected(self, zone):
        """ui.grid.draw_and_dispatch가 순수 dwell 완주(강제 클릭/음성 아님)로
        카드/버튼을 발동시켰을 때 호출된다.

        (2026-09-05, GazeCtrl 이식) 예전엔 여기서 그 zone을 정답 삼아 잠깐
        학습 데이터를 모아 quick_refit()으로 반영했는데(§14.1 온라인 보정),
        _apply_prediction_correction과 같은 이유로 그 경로를 없앴다. 실제
        버튼 발동(ui/grid.py의 handler(btn.action))은 이 메서드와 무관하게
        항상 일어나므로, 지금은 아무 것도 하지 않는 빈 콜백이다 - 메서드
        자체는 ui/*.py 여러 곳이 on_dwell_fire로 참조하고 있어 남겨둔다."""
        pass

    def _leave_current_screen(self):
        """모드 전환 직전에 호출 - 현재 화면이 on_leave를 정의해뒀으면 실행한다.
        영상 화면처럼 QPainter 캔버스 위에 진짜 자식 위젯(QVideoWidget)을 올려둔
        화면은, 다른 화면으로 넘어갈 때 그 위젯을 직접 숨기지 않으면 계속 화면
        위에 남아있는다 - 키보드 단축키(M/C/P/H)는 goto()를 거치지 않고
        self.mode를 바로 바꾸므로 그 지점들에도 각각 호출해야 한다."""
        screen = self.screens.get(self.mode)
        if screen is not None:
            on_leave = getattr(screen, "on_leave", None)
            if on_leave is not None:
                on_leave(self)

    # ── paint ─────────────────────────────────────
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        w = self.width()
        h = self.height()

        # paintEvent를 오버라이드해서 매번 새로 그리기만 하고 지우지 않으면
        # stylesheet의 background-color가 자동 적용되지 않아(WA_StyledBackground를
        # 켜도 기본 페인트 경로를 안 타면 소용없음) 이전 프레임 글자 위에 새
        # 글자가 겹쳐 그려진다 - 그래서 매 프레임 배경을 확실히 지우고 시작한다.
        # 배경색은 모드별 피드백에 따라 다르다: 캘리브레이션류(Phase 0~라운드
        # 수집)는 흰 배경이 눈부시다는 피드백으로 검정(CALIBRATION_BG_COLOR).
        # prediction은 카드 자체가 흰색이라 검정/흰색과 부딪혀서 나머지 화면과
        # 같은 회색(BG_COLOR) - _draw_zone_grid의 흰 카드가 회색 바탕 위에서
        # 또렷이 구획된다. videos는 영상의 흰/검정 레터박스와 오프화이트가
        # 어긋나 보여서 순백(VIDEO_BG_COLOR) - 재학습 화면도 같은 이유로 모드와
        # 무관하게 순백을 우선한다.
        if self.finetuning:
            bg = VIDEO_BG_COLOR
        elif self.mode in ("cal_baseline", "calibration", "head_tutorial"):
            bg = CALIBRATION_BG_COLOR
        elif self.mode == "videos":
            bg = VIDEO_BG_COLOR
        else:
            bg = BG_COLOR
        painter.fillRect(self.rect(), bg)

        if self.mode == "menu":
            self._draw_menu(painter, w, h)
        elif self.mode == "phase_intro":
            self._draw_phase_intro(painter, w, h)
        elif self.mode == "toggle_practice":
            self._draw_toggle_practice(painter, w, h)
        elif self.mode == "head_tutorial":
            self._draw_head_tutorial(painter, w, h)
        elif self.mode == "face_guide":
            self._draw_face_guide(painter, w, h)
        elif self.mode == "cal_baseline":
            self._draw_cal_baseline(painter, w, h)
        elif self.mode == "calibration":
            self._draw_calibration(painter, w, h)
        elif self.mode == "prediction":
            self._draw_prediction(painter, w, h)
        elif self.mode in self.screens:
            self._draw_content(painter, w, h)

        # 빨간 점 표시는 잠시 꺼둔다(사용자 요청) - gaze_pos 계산/갱신 자체는
        # 그대로 두고 그리기만 건너뛰어서, 나중에 다시 켤 때 이 두 줄만
        # 복원하면 된다.
        # if self.gaze_pos is not None:
        #     self._draw_gaze_dot(painter, w, h)

    def _draw_gaze_dot(self, painter, w, h):
        """눈동자의 대략적인 실시간 위치를 빨간 점으로 표시 - 8구역 분류기라
        정확한 좌표는 못 내지만, 구역별 확률을 가중평균한 근사 위치라도
        보여주면 지금 어디를 보고 있다고 인식됐는지 눈으로 바로 확인할 수
        있다(캘리브레이션 진단에도 도움)."""
        gx = max(0, min(w, self.gaze_pos[0]))
        gy = max(0, min(h, self.gaze_pos[1]))
        r = 16
        painter.setPen(QPen(BORDER_COLOR, 2))
        painter.setBrush(QColor(DANGER_COLOR.red(), DANGER_COLOR.green(), DANGER_COLOR.blue(), 190))
        painter.drawEllipse(gx - r, gy - r, r * 2, r * 2)

    def _draw_paper_card(self, painter, x, y, w, h, fill=None):
        """종이 톤 카드 셸 - 하드 섀도우/두꺼운 검정 테두리 대신 라운드 +
        옅은 1px 테두리만 쓴다(홈/문서/영상/뉴스 화면, ui.grid.DwellButton과
        같은 시각 언어). 예전엔 Bauhaus 하드 섀도우 카드였다(_draw_hard_card)."""
        painter.setPen(Qt.NoPen)
        painter.setBrush(fill or CARD_COLOR)
        painter.drawRoundedRect(x, y, w, h, CARD_RADIUS, CARD_RADIUS)
        pen = QPen(BORDER_COLOR)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(x, y, w, h, CARD_RADIUS, CARD_RADIUS)

    def _draw_menu(self, painter, w, h):
        card_w = 640
        text_font = QFont(FONT_FAMILY, 15)
        lines = [
            "C  —  Calibration (블링크 기준 → 8구역 응시 → 실시간 보정)",
            "P  —  Prediction (예측 확인 + 정답 클릭/화살표로 채점·보정)",
            "H  —  Home (문서/영상/뉴스 콘텐츠 내비게이터)",
            "Q  —  종료",
        ]
        text_x_pad = 40
        text_w = card_w - text_x_pad * 2
        item_gap = 14

        # 항목마다 "58px이면 2줄도 충분하겠지"라고 어림짐작한 고정 높이를 썼더니,
        # 실제로는 이 폰트의 2줄짜리 항목이 82px가 필요해서 다음 항목과 24px씩
        # 겹쳐 보였다 - 어림값 대신 QFontMetrics로 실제 줄바꿈 결과의 높이를
        # 재서, 그 실측값만큼만 서로 띄워 그린다(항상 정확히 맞고, 폰트가
        # 바뀌어도 다시 깨지지 않는다).
        painter.setFont(text_font)
        metrics = painter.fontMetrics()
        item_heights = [
            metrics.boundingRect(0, 0, text_w, 10000, Qt.TextWordWrap, line).height()
            for line in lines
        ]
        list_h = sum(item_heights) + item_gap * (len(lines) - 1)

        title_area_h = 90
        bottom_pad = 30
        card_h = title_area_h + list_h + bottom_pad
        cx, cy = (w - card_w) // 2, (h - card_h) // 2
        self._draw_paper_card(painter, cx, cy, card_w, card_h)

        title_font = QFont(FONT_FAMILY, 28)
        title_font.setWeight(QFont.Black)
        painter.setPen(TEXT_COLOR)
        painter.setFont(title_font)
        painter.drawText(cx, cy + 30, card_w, 50, Qt.AlignHCenter, "Hands-Free Gaze Tracker")

        painter.setPen(TEXT_COLOR)
        painter.setFont(text_font)
        y = cy + title_area_h
        for line, item_h in zip(lines, item_heights):
            painter.drawText(
                cx + text_x_pad, y, text_w, item_h,
                Qt.AlignVCenter | Qt.TextWordWrap, line,
            )
            y += item_h + item_gap

    def _start_phase_intro(self, text, next_mode):
        """다음 Phase를 시작하기 전에 PHASE_INTRO_SECONDS 동안 큰 글씨로
        뭘 해야 하는지 안내한다 - 화면 구석의 작은 문구만 보고는 처음 쓰는
        사람이 미리 알기 어려워서, 실제로 그 Phase가 시작되기 전에 먼저
        보여준다."""
        self.phase_intro_text      = text
        self.phase_intro_next_mode = next_mode
        self.phase_intro_start     = time.time()
        self.mode = "phase_intro"

    def _draw_phase_intro(self, painter, w, h):
        card_w = 760
        pad_x, pad_y = 40, 40
        text_w = card_w - pad_x * 2

        font = QFont(FONT_FAMILY, 20)
        font.setBold(True)
        painter.setFont(font)
        # Phase별로 안내문 줄 수가 다르고(4~8줄), 고정 높이(320px)로 뒀더니
        # Phase 3처럼 긴 안내문은 실제로 690px가 필요해서 카드 밖으로 잘려
        # 절반도 안 보였다 - 실제 폰트로 측정한 높이에 맞춰 카드 자체를
        # 매번 필요한 만큼만 키운다(메뉴 화면과 같은 방식).
        metrics = painter.fontMetrics()
        text_h = metrics.boundingRect(
            0, 0, text_w, 10000, Qt.TextWordWrap, self.phase_intro_text,
        ).height()
        card_h = text_h + pad_y * 2

        cx, cy = (w - card_w) // 2, (h - card_h) // 2
        self._draw_paper_card(painter, cx, cy, card_w, card_h)

        painter.setPen(TEXT_COLOR)
        painter.setFont(font)
        painter.drawText(cx, cy, card_w, card_h, Qt.AlignCenter | Qt.TextWordWrap, self.phase_intro_text)

    def _draw_toggle_practice(self, painter, w, h):
        """온보딩 마지막 단계 - _draw_phase_intro와 같은 카드 스타일로
        BLINK_TOGGLE_PRACTICE_TEXT + 그 아래 작은 tip 한 줄을 보여주고,
        실눈을 감기 시작하면 카드 밖에 남은 시간을 카운트다운으로 보여준다
        (_draw_prediction의 눈 감김 카운트다운과 같은 형식)."""
        card_w = 760
        pad_x, pad_y = 40, 40
        text_w = card_w - pad_x * 2
        tip_gap = 12

        font = QFont(FONT_FAMILY, 20)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        text_h = metrics.boundingRect(
            0, 0, text_w, 10000, Qt.TextWordWrap, BLINK_TOGGLE_PRACTICE_TEXT,
        ).height()

        tip_font = QFont(FONT_FAMILY, 14)
        painter.setFont(tip_font)
        tip_metrics = painter.fontMetrics()
        tip_h = tip_metrics.boundingRect(
            0, 0, text_w, 10000, Qt.TextWordWrap, BLINK_TOGGLE_PRACTICE_TIP_TEXT,
        ).height()

        card_h = text_h + tip_gap + tip_h + pad_y * 2

        cx, cy = (w - card_w) // 2, (h - card_h) // 2
        self._draw_paper_card(painter, cx, cy, card_w, card_h)

        painter.setPen(TEXT_COLOR)
        painter.setFont(font)
        painter.drawText(cx, cy + pad_y, card_w, text_h,
                          Qt.AlignHCenter | Qt.TextWordWrap, BLINK_TOGGLE_PRACTICE_TEXT)

        painter.setPen(TEXT_MUTED)
        painter.setFont(tip_font)
        painter.drawText(cx, cy + pad_y + text_h + tip_gap, card_w, tip_h,
                          Qt.AlignHCenter | Qt.TextWordWrap, BLINK_TOGGLE_PRACTICE_TIP_TEXT)

        if self.eye_closed_since is not None:
            remaining = max(0.0, BLINK_TOGGLE_HOLD_SECONDS - (time.time() - self.eye_closed_since))
            count_font = QFont(FONT_FAMILY, 22)
            count_font.setBold(True)
            painter.setFont(count_font)
            painter.setPen(ACCENT_COLOR)
            painter.drawText(0, cy + card_h + 20, w, 40, Qt.AlignHCenter | Qt.AlignTop,
                              f"실눈 유지 중 - 약 {remaining:.0f}초 후 켜짐")

    def _draw_face_guide(self, painter, w, h):
        """Phase 0 이전 "자리 맞추기" 화면 - 웹캠 화면을 화면 전체가 아니라
        중앙의 작은 미리보기 박스 안에 보여주고, 그 위에 얼굴 모양 타원
        가이드선을 겹쳐 그린다(마치 신분증 사진 찍을 때처럼). 얼굴이 타원
        범위 기준(중심/폭 허용치) 안에 적당한 크기로 들어와 있으면 자동으로
        Phase 0으로 넘어간다(웹캠 루프의 face_guide 분기 참고)."""
        painter.fillRect(self.rect(), BG_COLOR)

        box_w, box_h = int(w * 0.4), int(h * 0.72)
        box_x, box_y = (w - box_w) // 2, int(h * 0.5 - box_h * 0.52)

        frame = self.face_guide_frame
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            fh, fw_px = rgb.shape[:2]
            qimg = QImage(rgb.data, fw_px, fh, rgb.strides[0], QImage.Format_RGB888).copy()
            scaled = qimg.scaled(box_w, box_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            px = box_x + (box_w - scaled.width()) // 2
            py = box_y + (box_h - scaled.height()) // 2
            painter.drawImage(px, py, scaled)
            # 엔진이 실제로 뽑고 있는 눈 벡터를 그 웹캠 화면 위에 그대로 겹쳐
            # 보여준다 - 자리를 맞추는 동안 "내 눈이 제대로 잡히고 있나"를
            # 눈으로 확인할 수 있다(랜드마크는 tracker가 이 프레임에서 이미
            # 뽑아둔 것을 재사용한다 - _build_eye_overlay 참고).
            self._draw_eye_overlay(painter, px, py, scaled.width(), scaled.height())

        # 이 프레임은 직각으로 남긴다 - 안쪽에 그리는 웹캠 이미지가 클리핑
        # 없이 사각형 그대로라, 라운드로 바꾸면 모서리에서 이미지가 테두리
        # 밖으로 삐져나와 보인다.
        box_pen = QPen(INK_MUTED)
        box_pen.setWidth(2)
        painter.setPen(box_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(box_x, box_y, box_w, box_h)

        status = getattr(self, "face_guide_status", (False, None, None, None))
        ok, fcx, fcy, fw = status
        aligned_hold = 0.0
        if self.face_guide_aligned_since is not None:
            aligned_hold = min(time.time() - self.face_guide_aligned_since, FACE_GUIDE_HOLD_SECONDS)
        aligned = aligned_hold > 0
        oval_color = SUCCESS_COLOR if aligned else ACCENT_COLOR

        oval_w = int(box_w * FACE_GUIDE_OVAL_WIDTH_FRAC)
        oval_h = int(oval_w * 1.3)
        oval_x = box_x + (box_w - oval_w) // 2
        oval_y = box_y + (box_h - oval_h) // 2

        pen = QPen(oval_color)
        pen.setWidth(4)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(oval_x, oval_y, oval_w, oval_h)

        header_font = QFont(FONT_FAMILY, 18)
        header_font.setBold(True)
        painter.setPen(TEXT_COLOR)
        painter.setFont(header_font)
        painter.drawText(20, 40, "자리 맞추기  |  Phase 0 이전 준비 단계")
        painter.setFont(QFont(FONT_FAMILY, 13))
        painter.setPen(TEXT_MUTED)
        painter.drawText(20, 70, "Space — 건너뛰기")

        status_font = QFont(FONT_FAMILY, 20)
        status_font.setBold(True)
        if aligned:
            status_text = "완료! 잠시 후 시작합니다"
            painter.setPen(SUCCESS_COLOR)
        elif not ok:
            status_text = "얼굴을 찾을 수 없어요 - 웹캠에 잘 보이도록 해주세요"
            painter.setPen(DANGER_COLOR)
        else:
            status_text = "타원 안에 얼굴이 들어오도록 자리를 맞춰주세요"
            painter.setPen(TEXT_COLOR)
        painter.setFont(status_font)
        painter.drawText(0, box_y + box_h + 20, w, 40, Qt.AlignCenter,
                          elide_text(painter, status_text, w - 40))

        self._draw_progress_bar(painter, w, h, aligned_hold / FACE_GUIDE_HOLD_SECONDS)

    def _draw_eye_overlay(self, painter, px, py, pw, ph):
        """자리 맞추기 미리보기(px, py, pw, ph 영역에 그려진 웹캠 화면) 위에
        엔진이 실제로 쓰는 눈 벡터를 겹쳐 그린다.

        core/zone_model.py의 특징 4개(irisA_t/v, irisB_t/v)가 그대로 보이게
        한다 - 눈꼬리 두 점을 잇는 축(t를 재는 기준선), 그 중점, 홍채 중심,
        중점에서 홍채로 향하는 벡터(=모델이 보는 시선 방향). 좌표는 tracker가
        이 프레임에서 이미 뽑아둔 정규화 값이라(_build_eye_overlay) detect를
        다시 부르지 않는다.

        임의의 웹캠 영상 위에 얹히므로 영상과 무관하게 보이는 흰색(축/눈꼬리)과
        초록(홍채/벡터)만 쓴다 - ui/theme.py의 INVERT_TRACK_* 계열이 영상 위
        진행바에 흰색을 쓰는 것과 같은 이유."""
        overlay = getattr(self.tracker, "last_eye_overlay", None)
        if not overlay:
            return

        def to_screen(point):
            return px + point[0] * pw, py + point[1] * ph

        painter.save()
        painter.setClipRect(px, py, pw, ph)
        for eye in overlay["eyes"]:
            ax, ay = to_screen(eye["a"])
            bx, by = to_screen(eye["b"])
            mx, my = to_screen(eye["mid"])
            ix, iy = to_screen(eye["iris"])

            # 눈꼬리 축 + 양 끝점 - t(축 위 홍채의 위치 비율)를 재는 기준선.
            painter.setPen(QPen(CARD_COLOR, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(int(ax), int(ay), int(bx), int(by))
            painter.setPen(Qt.NoPen)
            painter.setBrush(CARD_COLOR)
            for cx_, cy_ in ((ax, ay), (bx, by)):
                painter.drawEllipse(int(cx_) - 3, int(cy_) - 3, 6, 6)

            # 중점 -> 홍채 벡터(증폭) + 화살촉. 화살촉은 QPolygon 없이 짧은
            # 선 두 개로 그린다.
            vx, vy = (ix - mx) * EYE_OVERLAY_VECTOR_GAIN, (iy - my) * EYE_OVERLAY_VECTOR_GAIN
            tipx, tipy = mx + vx, my + vy
            painter.setPen(QPen(SUCCESS_COLOR, 3))
            painter.drawLine(int(mx), int(my), int(tipx), int(tipy))
            length = math.hypot(vx, vy)
            if length > 6:
                ux, uy = vx / length, vy / length
                head = 8
                for angle in (2.5, -2.5):  # 라디안 - 화살촉 양날개
                    cos_a, sin_a = math.cos(angle), math.sin(angle)
                    hx = tipx + head * (ux * cos_a - uy * sin_a)
                    hy = tipy + head * (ux * sin_a + uy * cos_a)
                    painter.drawLine(int(tipx), int(tipy), int(hx), int(hy))

            # 홍채 중심은 증폭 없이 진짜 위치에 - 어두운 눈동자 위에서도
            # 보이도록 흰 테두리를 두른다.
            painter.setPen(QPen(CARD_COLOR, 1))
            painter.setBrush(SUCCESS_COLOR)
            painter.drawEllipse(int(ix) - 4, int(iy) - 4, 8, 8)

        # 지금 뽑히고 있는 특징값 4개를 영상 위쪽에 얹는다 - 자리를 옮길 때
        # 이 값이 어떻게 움직이는지 보이면 "눈이 제대로 잡히고 있는지"를
        # 숫자로도 확인할 수 있다. 영상 위라 반투명 검정 띠를 깔고 흰 글씨로.
        features = overlay.get("features")
        if features and len(features) == 4:
            strip_h = SPACE_4
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawRect(px, py, pw, strip_h)
            painter.setPen(CARD_COLOR)
            painter.setFont(QFont(FONT_FAMILY, 12))
            t_a, v_a, t_b, v_b = features
            painter.drawText(
                px, py, pw, strip_h, Qt.AlignCenter,
                f"눈 벡터  왼쪽 t={t_a:+.2f} v={v_a:+.2f}   오른쪽 t={t_b:+.2f} v={v_b:+.2f}",
            )
        painter.restore()

    def _draw_shrink_target(self, painter, cx, cy, frac, ring_color):
        """캘리브레이션 타겟 - 논문(Stefanov, 2018, 웹캠 기반 아이트래킹
        석사논문)의 "점점 작아지는 캘리브레이션 점" 아이디어. 큰 원 안에
        고정 크기의 대비색 작은 점을 같이 그려서, 시선이 막연히 "이 근처" 큰
        원이 아니라 정확히 그 점 하나로 점점 모이도록 유도한다 - 큰 원이
        거의 다 줄어든 순간의 응시가 가장 정밀하게 겨냥한 표본이라는 전제.
        frac(1.0=응시 시작 직후 큰 원, 0.0=거의 다 줄어든 상태)."""
        frac = max(0.0, min(1.0, frac))
        r = int(CAL_TARGET_MIN_R + (CAL_TARGET_MAX_R - CAL_TARGET_MIN_R) * frac)
        painter.setBrush(ring_color)
        # 캘리브레이션 배경(CALIBRATION_BG_COLOR, 검정)에 대비돼야 하니
        # 옅은 카드 테두리색(BORDER_COLOR)이나 잉크색(INK_COLOR, 검정에 가까움)
        # 대신 밝은 CAL_TEXT_COLOR(흰색)를 쓴다.
        painter.setPen(QPen(CAL_TEXT_COLOR, 2))
        painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)
        # 중앙 대비 점 - 링 색과 뚜렷이 구분되는 고정 크기/고정색이라
        # 큰 원이 아무리 줄어들어도 시선이 최종적으로 모여야 할 지점이
        # 항상 명확하다.
        painter.setPen(Qt.NoPen)
        painter.setBrush(ACCENT_TERRACOTTA)
        painter.drawEllipse(cx - CAL_TARGET_DOT_R, cy - CAL_TARGET_DOT_R,
                             CAL_TARGET_DOT_R * 2, CAL_TARGET_DOT_R * 2)

    def _draw_target_character(self, painter, cx, cy, state_color,
                                progress=None, countdown=None):
        """캘리브레이션(구역 중앙점) 전용 타겟 - 고정 크기 파란 점
        (CAL_ROUND_TARGET_DOT_R, ACCENT_TERRACOTTA) 하나가 정밀 응시 지점을
        맡는다(한동안 이루매 캐릭터를 썼었는데, 화면을 가리고 산만하다는
        피드백으로 걷어내고 원래의 점 방식으로 되돌렸다).

        - `countdown`(대기 구간): 점 옆에 남은 초를 숫자로 띄운다. 수를
          읽는 동작 자체가 시선을 수집 시작 시점에 있어야 할 자리에
          붙들어둔다(GazeCtrl `draw_fixation_point`와 같은 논리).
        - `progress`(수집 구간): 점을 두르는 진행 링이 시계방향으로 찬다.

        `state_color`는 그 두 신호(진행 링/숫자)의 색이다 - 수집 중=초록/
        대기=파랑이라는 색 구분은 그대로 남는다."""
        if progress is not None:
            r = CAL_PROGRESS_RING_R
            painter.setBrush(Qt.NoBrush)
            # 안 찬 부분도 옅게 깔아둬야 "링이 있고 그게 차는 중"으로 읽힌다
            # - 검정 배경이라 INK_MUTED(어두운 톤) 대신 CAL_TEXT_MUTED(밝은 회색)를 쓴다.
            painter.setPen(QPen(CAL_TEXT_MUTED, CAL_PROGRESS_RING_W))
            painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)
            painter.setPen(QPen(state_color, CAL_PROGRESS_RING_W))
            # Qt의 각도 단위는 1/16도. 12시에서 시작해 시계방향으로 찬다.
            painter.drawArc(cx - r, cy - r, r * 2, r * 2,
                             90 * 16, -int(360 * 16 * max(0.0, min(1.0, progress))))

        painter.setPen(Qt.NoPen)
        painter.setBrush(ACCENT_TERRACOTTA)
        painter.drawEllipse(cx - CAL_ROUND_TARGET_DOT_R, cy - CAL_ROUND_TARGET_DOT_R,
                             CAL_ROUND_TARGET_DOT_R * 2, CAL_ROUND_TARGET_DOT_R * 2)

        if countdown is not None:
            font = QFont(FONT_FAMILY, 34)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(state_color)
            # 화면 가장자리 쪽 구역에서 숫자가 잘리지 않도록, 캐릭터가 화면
            # 중앙보다 오른쪽이면 왼쪽에 놓는다.
            side = -1 if cx > self.width() // 2 else 1
            box = 60
            painter.drawText(cx + side * CAL_COUNTDOWN_GAP - box // 2, cy - box // 2,
                              box, box, Qt.AlignCenter, str(countdown))

    def _draw_cal_baseline(self, painter, w, h):
        """Phase 0 — 눈 뜬 상태 기준값 측정 화면. 화면 중앙 점을 편하게
        응시하게 하고(눈을 억지로 크게 뜨거나 참을 필요 없음), 그동안 눈 뜬
        비율의 평균을 재서 이 사람 기준 블링크 임계값을 정한다."""
        cx, cy = w // 2, h // 2
        if self.is_collecting:
            frac = 1.0 - self.get_progress()
            self._draw_shrink_target(painter, cx, cy, frac, SUCCESS_COLOR)
        else:
            self._draw_shrink_target(painter, cx, cy, 1.0, ACCENT_COLOR)

        title_font = QFont(FONT_FAMILY, 20)
        title_font.setBold(True)
        painter.setPen(CAL_TEXT_COLOR)
        painter.setFont(title_font)
        painter.drawText(0, cy - 100, w, 50, Qt.AlignCenter,
            "화면 중앙을 편하게 응시해주세요")
        painter.setFont(QFont(FONT_FAMILY, 15))
        painter.setPen(CAL_TEXT_MUTED)
        painter.drawText(0, cy + 50, w, 30, Qt.AlignCenter,
            "평소처럼 눈을 뜬 상태면 됩니다 (억지로 크게 뜨지 않아도 돼요)")

        self._draw_progress_bar(painter, w, h, self.get_progress())

        header_font = QFont(FONT_FAMILY, 18)
        header_font.setBold(True)
        painter.setPen(CAL_TEXT_COLOR)
        painter.setFont(header_font)
        painter.drawText(20, 40, "Phase 0  |  블링크 기준 측정")
        painter.setPen(CAL_TEXT_MUTED)
        painter.setFont(QFont(FONT_FAMILY, 13))
        painter.drawText(20, 70,
            "빨간색: 곧 측정 시작 / 초록색: 측정 중 - 그대로 보고 계세요")

    def _draw_progress_bar(self, painter, w, h, progress, y_offset=60):
        """하단 진행률 바 - 종이 톤 트랙(테두리만 옅게) + 채워지는 초록 막대."""
        bw = int(w * 0.6)
        bx = (w - bw) // 2
        by = h - y_offset
        bh = 20
        radius = bh // 2
        painter.setPen(Qt.NoPen)
        painter.setBrush(CARD_COLOR)
        painter.drawRoundedRect(bx, by, bw, bh, radius, radius)
        pen = QPen(BORDER_COLOR)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(bx, by, bw, bh, radius, radius)
        if progress > 0.0:
            painter.setPen(Qt.NoPen)
            painter.setBrush(SUCCESS_COLOR)
            fill_w = max(int(bw * progress), bh)
            painter.drawRoundedRect(bx, by, min(fill_w, bw), bh, radius, radius)

    def _draw_finetuning_screen(self, painter, w, h, message):
        """재학습 중 화면 - nn_animation.gif의 현재 프레임을 중앙에 보여주고
        그 아래 문구를 그린다. GIF 자체는 _finish_calibration이 시작해둔
        self.nn_gif_movie가 백그라운드에서 프레임을 계속 넘기며 재생하고
        (frameChanged -> self.update()), 여기서는 그 최신 프레임만 그린다."""
        pix = self.nn_gif_movie.currentPixmap()
        if not pix.isNull():
            scaled = pix.scaledToWidth(int(w * 0.5), Qt.SmoothTransformation)
            gx = (w - scaled.width()) // 2
            gy = (h - scaled.height()) // 2 - 40
            painter.drawPixmap(gx, gy, scaled)
            text_y = gy + scaled.height() + 20
        else:
            text_y = h // 2 - 40

        font = QFont(FONT_FAMILY, 28)
        font.setBold(True)
        painter.setPen(ACCENT_COLOR)
        painter.setFont(font)
        painter.drawText(0, text_y, w, 80, Qt.AlignHCenter | Qt.AlignTop,
                          f"{message}\nPlease wait")

        tip_font = QFont(FONT_FAMILY, 16)
        painter.setFont(tip_font)
        # 이 화면 배경은 흰색(VIDEO_BG_COLOR)이라, 검정 배경용 CAL_TEXT_MUTED
        # (밝은 회색)이 아니라 밝은 배경용 TEXT_MUTED(어두운 회색)를 쓴다.
        painter.setPen(TEXT_MUTED)
        painter.drawText(0, text_y + 90, w, 30, Qt.AlignHCenter | Qt.AlignTop, FINETUNE_TIP_TEXT)

    def _draw_calibration(self, painter, w, h):
        if self.finetuning:
            self._draw_finetuning_screen(painter, w, h, "모델 학습 중...")
            return

        if self.is_cal_rounds_done():
            font = QFont(FONT_FAMILY, 28)
            font.setBold(True)
            painter.setPen(SUCCESS_COLOR)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter,
                "Calibration Done!\n\nM — 메뉴로 돌아가기")
            return

        if self.cal_face_lost:
            # settle/수집 타이머가 멈춰있는 동안(웹캠 루프 참고) 보여주는
            # 안내 - 별도 조작 없이 얼굴이 다시 인식되는 즉시 이 화면에서
            # 멈췄던 지점(같은 구역, 같은 진행률)부터 자동으로 재개된다.
            font = QFont(FONT_FAMILY, 24)
            font.setBold(True)
            painter.setPen(DANGER_COLOR)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter,
                "얼굴이 인식되지 않아요\n\n카메라에 얼굴을 비춰주세요\n"
                "(인식되면 자동으로 이어서 진행됩니다)")
            return

        # 그리드 - 검정 캘리브레이션 배경 위라 옅은 카드 테두리색 대신
        # 밝은 회색(CAL_TEXT_MUTED)으로 대비를 준다.
        painter.setPen(CAL_TEXT_MUTED)
        for i in range(1, 4):
            painter.drawLine(0, int(h*i/4), w, int(h*i/4))
        painter.drawLine(w//2, 0, w//2, h)

        zone = self.cal_round_order[self.cal_round_idx]
        rx, ry = CAL_ZONE_POS_CENTER[zone]
        tx, ty = int(rx * w), int(ry * h)

        # 타겟 위치는 라운드와 무관하게 항상 구역 정중앙 하나다(위
        # CAL_ZONES_CENTER 주석 - 예전의 "구역 안 무작위 위치로 점프" saccade
        # 시뮬레이션은 GazeCtrl 이식 Phase 3에서, "뒤 절반 라운드는 화면
        # 가장자리" 혼합은 그 뒤에 각각 걷어냈다). 수집 구간(is_collecting)에선
        # 이번 라운드에 모은 유효 샘플 수 비율로 진행 링이 차고, settle 구간
        # (대기, 아직 수집 전)엔 남은 초가 숫자로 뜬다 - 둘 다 타겟 점을
        # 가리거나 줄이지 않는 주변 신호다(_draw_target_character 참고).
        progress = countdown = None
        if self.is_collecting:
            progress = self._cal_round_progress()
        elif self.point_wait_start is not None:
            remaining = CAL_SETTLE_SECONDS - (time.time() - self.point_wait_start)
            # GazeCtrl과 같은 방식(int(remaining)+1) - 1.5초 대기면 "2" -> "1"로
            # 떨어지고 0은 안 보여준다("0"이 뜨는 순간엔 이미 수집이 시작돼 있다).
            countdown = max(1, int(remaining) + 1)
        else:
            countdown = max(1, int(CAL_SETTLE_SECONDS) + 1)

        # 파란 점 자체가 타겟이라 구역 이름 텍스트는 따로 안 띄운다.
        # 수집 중=초록(SUCCESS_COLOR)/대기=파랑(ACCENT_COLOR) - 검정 배경에서
        # 둘 다 대비가 충분해(오프스크린 렌더로 확인) _draw_cal_baseline과
        # 같은 색 규칙을 그대로 쓴다.
        color = SUCCESS_COLOR if self.is_collecting else ACCENT_COLOR
        self._draw_target_character(painter, tx, ty, color,
                                     progress=progress, countdown=countdown)

        # 하단 바는 이번 방문 하나가 아니라 캘리브레이션 전체(SELECT_ROUNDS ×
        # 8구역) 기준 진행률이다 - wonsang의 Phase 3-4 커밋(d417c9d)의
        # total_visits/done_visits 계산을 그대로 따랐다. 방문 하나가 끝나야
        # 채워지고(진행 중인 방문의 부분 진행은 반영 안 함), 그 방문 내
        # 진행은 타겟 캐릭터가 줄어드는 것(frac)으로 이미 보여준다.
        total_visits = SELECT_ROUNDS * 8
        done_visits = self.cal_round * 8 + self.cal_round_idx
        self._draw_progress_bar(
            painter, w, h, done_visits / total_visits if total_visits else 0.0)

        header_font = QFont(FONT_FAMILY, 18)
        header_font.setBold(True)
        painter.setPen(CAL_TEXT_COLOR)
        painter.setFont(header_font)
        header = (f"라운드 {self.cal_round+1}/{SELECT_ROUNDS}  |  "
                  f"구역 {self.cal_round_idx+1}/{len(self.cal_round_order)}")
        painter.drawText(20, 40, elide_text(painter, header, w - 40))
        painter.setPen(CAL_TEXT_MUTED)
        painter.setFont(QFont(FONT_FAMILY, 13))
        if self.is_collecting:
            hint = f"점을 가만히 응시해주세요 (수집 중 {self.cal_zone_samples}/{CAL_SAMPLES_PER_ZONE_PER_ROUND})"
        else:
            hint = "잠시 후 자동으로 측정이 시작됩니다"
        # 해상도가 작은 화면에서 이 안내 문장이 화면 오른쪽 밖으로 넘어가
        # 안 보이는 문제가 있었다 - 화면 폭에 맞춰 말줄임 처리.
        painter.drawText(20, 70, elide_text(painter, hint, w - 40))

        # 고개 움직임 경고 - head_tutorial과 같은 문구/위치. 웹캠 루프가
        # 이 값이 True인 프레임에 이미 이번 방문 샘플을 버리고 settle로
        # 되돌렸으므로, 여기서는 그 순간을 사용자에게 짧게 알려주는 것뿐이다
        # (다음 프레임이면 새 기준값이 잡히며 대부분 바로 꺼진다).
        if self.cal_head_warn:
            font = QFont(FONT_FAMILY, 22)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(DANGER_COLOR)
            painter.drawText(0, h - 80, w, 40, Qt.AlignHCenter | Qt.AlignTop,
                              "고개가 움직였어요 - 눈으로만 따라가 주세요")

    def _draw_head_tutorial(self, painter, w, h):
        """고개 고정 튜토리얼 - _draw_calibration과 같은 타겟 캐릭터/배경을
        재사용해 실제 캘리브레이션과 같은 화면처럼 보이게 하되, 여기서 본
        점은 학습 데이터로 전혀 안 쓰인다(웹캠 루프의 "head_tutorial" 분기
        참고 - collect_calibration을 호출하지 않는다).

        안내 문구는 화면 정중앙에 고정해두고(위치가 안 바뀌어야 매 포인트마다
        다시 읽지 않아도 됨), 점이 뜨기 전 3-2-1 카운트다운을 그 아래 보여준
        뒤에야 실제 타겟(화면 모서리 쪽)이 나타난다 - 카운트를 세는 동작
        자체가 아직 고개/눈을 움직일 필요 없는 "준비" 구간임을 분명히 한다."""
        font = QFont(FONT_FAMILY, 26)
        font.setBold(True)
        painter.setPen(CAL_TEXT_COLOR)
        painter.setFont(font)
        painter.drawText(0, h // 2 - 100, w, 60, Qt.AlignCenter, HEAD_TUTORIAL_INTRO_TEXT)

        painter.setPen(CAL_TEXT_MUTED)
        painter.setFont(QFont(FONT_FAMILY, 13))
        painter.drawText(20, 40, f"{self.head_tutorial_idx+1}/{len(HEAD_TUTORIAL_ZONES)}")

        if self.head_tutorial_countdown_start is not None:
            remaining = HEAD_TUTORIAL_COUNTDOWN_SECONDS - (time.time() - self.head_tutorial_countdown_start)
            countdown = max(1, int(remaining) + 1)  # _draw_calibration의 countdown과 동일한 방식(0은 안 보여줌)
            num_font = QFont(FONT_FAMILY, 64)
            num_font.setBold(True)
            painter.setFont(num_font)
            painter.setPen(ACCENT_COLOR)
            painter.drawText(0, h // 2 - 20, w, 120, Qt.AlignHCenter | Qt.AlignTop, str(countdown))
            return  # 카운트다운 중엔 타겟 점 자체가 아직 없다

        zone = HEAD_TUTORIAL_ZONES[self.head_tutorial_idx]
        rx, ry = CAL_ZONE_POS_CENTER[zone]
        tx, ty = int(rx * w), int(ry * h)

        progress = None
        if self.head_tutorial_point_start is not None:
            elapsed = time.time() - self.head_tutorial_point_start
            progress = elapsed / HEAD_TUTORIAL_POINT_SECONDS
        color = DANGER_COLOR if self.head_tutorial_warn else SUCCESS_COLOR
        self._draw_target_character(painter, tx, ty, color, progress=progress)

        if self.head_tutorial_warn:
            font = QFont(FONT_FAMILY, 22)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(DANGER_COLOR)
            painter.drawText(0, h - 80, w, 40, Qt.AlignHCenter | Qt.AlignTop,
                              "고개가 움직였어요 - 눈으로만 따라가 주세요")

    def _zone_target_center(self, zone, w, h):
        """그 구역에서 "봐야 하는 지점"의 화면 좌표 - 캘리브레이션 타겟과
        완전히 같은 표(CAL_ZONE_POS_CENTER)를 쓴다. Prediction 모드의
        조준점/라벨도 반드시 이걸 써야 하는 이유는 위 PREDICTION_AIM_DOT_R
        주석(_zone_edge_slot_center_x 사례) 참고."""
        rx, ry = CAL_ZONE_POS_CENTER[zone]
        return int(rx * w), int(ry * h)

    def _draw_zone_grid(self, painter, w, h, highlighted_zone=None, highlight_bg=None,
                         highlight_border=None):
        """8구역을 종이 톤 카드로 그리고, highlighted_zone만 강조색 꽉 찬
        배경으로 표시 - ui.grid.DwellButton의 "응시 중" 카드(강조색 풀
        채움 + 흰 글자)와 같은 시각 언어를 쓴다. 예전엔 옅은 톤 배경(당시
        ACCENT_BG=파스텔 페이퍼 톤)만 썼는데, 팔레트가 회색/흰색 4색 체계로
        바뀌면서 그 옅은 배경이 카드 바깥 배경(BG_COLOR)과 거의 같은
        회색이 돼 "봐야 할 구역"이 안 보인다는 피드백으로, 톤 차이 대신
        꽉 찬 강조색으로 확실하게 도드라지게 한다.

        구역 이름은 _draw_prediction_aim_dots의 조준점과 같은 위치
        (_zone_target_center = 구역 정중앙, 캘리브레이션 타겟과 동일한 지점)에
        놓는다(Prediction 모드 전용 호출)."""
        highlight_bg = highlight_bg or ACCENT_TERRACOTTA
        highlight_border = highlight_border or ACCENT_TERRACOTTA
        pad = 8
        for zone in range(8):
            zx, zy, zw, zh = self.get_zone_rect(zone, w, h)
            rx, ry = zx + pad, zy + pad
            rw, rh = zw - 2 * pad, zh - 2 * pad
            active = zone == highlighted_zone

            # 비활성 카드는 흰 배경 + 옅은 테두리만으로는 회색 배경과 명도
            # 차이가 작아 칸 경계가 잘 안 보인다는 피드백 - ui.grid.py의
            # DwellButton 대기 카드와 같은 옅은 3겹 반투명 그림자를 깔아
            # 카드가 배경 위에 떠 있는 느낌을 줘서 확실히 구분되게 한다.
            if not active:
                painter.setPen(Qt.NoPen)
                for i, alpha in ((6, 10), (4, 16), (2, 22)):
                    shadow = QColor(INK_COLOR)
                    shadow.setAlpha(alpha)
                    painter.setBrush(shadow)
                    painter.drawRoundedRect(rx - i // 2, ry - i // 2 + i, rw + i, rh + i,
                                             CARD_RADIUS, CARD_RADIUS)

            painter.setPen(Qt.NoPen)
            painter.setBrush(highlight_bg if active else CARD_COLOR)
            painter.drawRoundedRect(rx, ry, rw, rh, CARD_RADIUS, CARD_RADIUS)

            pen = QPen(highlight_border if active else BORDER_COLOR)
            pen.setWidth(2 if active else 1)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rx, ry, rw, rh, CARD_RADIUS, CARD_RADIUS)

            title_font = QFont(FONT_FAMILY, 18)
            title_font.setBold(True)
            # 활성 구역은 이제 강조색으로 꽉 차 있어서 기존 잉크색 글자는
            # 안 보인다 - 흰 카드 글자(CARD_COLOR)로 뒤집는다(DwellButton의
            # inverted_text 처리와 같은 패턴).
            painter.setPen(CARD_COLOR if active else TEXT_COLOR)
            painter.setFont(title_font)
            # 조준점과 같은 x(구역 중앙)에 라벨을 놓되, 좁은 폭 하나로는
            # "좌상단" 같은 3글자가 눌릴 수 있어 카드 폭의 40%를 라벨 박스로
            # 주고 그 중심을 조준점 x에 맞춘다.
            label_w = int(rw * 0.4)
            label_cx, _ = self._zone_target_center(zone, w, h)
            painter.drawText(label_cx - label_w // 2, ry, label_w, rh,
                              Qt.AlignCenter, ZONE_NAMES[zone])

    def _draw_prediction_aim_dots(self, painter, w, h):
        """각 구역에서 "여기를 보라"는 조준점 - 캘리브레이션 타겟과 같은
        지점(구역 정중앙, _zone_target_center)에 찍는다. 옛
        ui.grid._draw_zone_aim_dot과 같은 초록 반투명 점 스타일이고,
        _draw_zone_grid가 그리는 구역 이름 라벨도 같은 좌표를 써서 점과
        글자가 한자리에 모인다. 왜 반드시 구역 중앙이어야 하는지는 위
        PREDICTION_AIM_DOT_R 주석 참고."""
        dot_color = QColor(SUCCESS_COLOR)
        dot_color.setAlpha(128)
        painter.setPen(Qt.NoPen)
        painter.setBrush(dot_color)
        r = PREDICTION_AIM_DOT_R
        for zone in range(8):
            dot_x, dot_y = self._zone_target_center(zone, w, h)
            painter.drawEllipse(dot_x - r, dot_y - r, r * 2, r * 2)

    def _draw_prediction(self, painter, w, h):
        """모델 예측을 하이라이트 → 실제 보고 있는 구역을 클릭해서 채점.

        (2026-09-05, GazeCtrl 이식 Phase 3) 캘리브레이션 직후 자동 검증
        단계(Phase 3/cal_verify)를 완전히 제거하면서, 이 화면은 다시
        Prediction 전용이 됐다 - cal_verify와 공유하던 세트/목표 진행
        상황 표시는 없앴다."""
        if self.finetuning:
            self._draw_finetuning_screen(painter, w, h, self._retrain_message)
            return

        self._draw_zone_grid(painter, w, h, self.verify_pred)  # 모델 예측 = 강조색
        self._draw_prediction_aim_dots(painter, w, h)

        acc = (self.verify_correct / self.verify_total * 100) if self.verify_total else 0.0
        status_font = QFont(FONT_FAMILY, 18)
        status_font.setBold(True)
        painter.setPen(TEXT_COLOR)
        painter.setFont(status_font)

        painter.setFont(QFont(FONT_FAMILY, 15))
        # 이 도움말 줄들도 다 합치면 꽤 길어서(특히 두 번째 줄) 작은 해상도
        # 에서는 화면 밖으로 넘어갈 수 있다 - 폭에 맞춰 말줄임 처리.
        line1 = (f"정답률: {self.verify_correct}/{self.verify_total} ({acc:.1f}%)  |  "
                  "실제로 보고 있는 구역을 클릭 (빨간색=모델 예측)")
        line2 = ("모델이 다른 구역을 가리키면 방향키로 바로 그 자리에서 보정 "
                  f"(화면 표시만 - 재학습은 안 됨)  |  눈을 {BLINK_TOGGLE_HOLD_SECONDS:.0f}초 감으면 홈으로  |  "
                  "M — 메뉴 (나가면 이번 정답률이 기록됩니다)")
        painter.drawText(20, h - 60, elide_text(painter, line1, w - 40))
        painter.drawText(20, h - 30, elide_text(painter, line2, w - 40))

        # 눈을 감기 시작하면 홈으로 나가기까지 남은 시간을 크게 보여준다 -
        # 이게 없으면 화면이 아무 예고 없이 갑자기 홈으로 바뀌는 것처럼
        # 보이고, 반대로 잠깐 눈을 비비다 의도치 않게 나가버려도 왜 그런지
        # 알 수가 없다. 콘텐츠 화면 상태 배지의 카운트다운과 같은 역할.
        if self.eye_closed_since is not None:
            remaining = max(0.0, BLINK_TOGGLE_HOLD_SECONDS - (time.time() - self.eye_closed_since))
            font = QFont(FONT_FAMILY, 22)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(ACCENT_COLOR)
            painter.drawText(0, 20, w, 40, Qt.AlignHCenter | Qt.AlignVCenter,
                              f"눈 감는 중 - 약 {remaining:.0f}초 후 홈으로")

    def goto(self, screen_name):
        """홈/문서/영상/뉴스 화면들이 서로 전환할 때 호출 (dwell/클릭으로 트리거됨).

        "calibration"은 self.screens에 없는 특수 모드라, 그대로
        self.next_screen에 넘기면 _draw_content가 self.screens["calibration"]을
        찾다가 KeyError로 매 프레임 죽는다 (홈의 "캘리브레이션" 카드를 고르면
        화면이 멈춘 것처럼 보이고 그 여파로 키보드 입력까지 안 먹히던 원인).
        Key_C 핸들러와 동일하게 _start_calibration()으로 Phase 0부터 시작한다.

        (2026-09-05) 예전엔 이 블록이 _start_calibration()의 리셋 코드를
        그대로 복제해서 갖고 있었다 - 새 필드가 생길 때마다 두 곳에 추가해야
        했고, 실제로 세 필드(_log_verify_if_needed 호출, _noise_samples/
        _noise_group_key, diag_session_id/diag_zone/diag_phase)가 여기만
        빠진 채 방치돼 있었다(Key_C로 들어오면 멀쩡했지만 홈의 "캘리브레이션"
        카드로 들어오면 그 세 가지가 안 지워진 채로 시작했다). 복제를 없애
        이 종류의 드리프트를 구조적으로 막는다."""
        if screen_name == "calibration":
            self._start_calibration()
            return
        if screen_name == "prediction":
            # 홈 좌하단 Prediction 카드용 - "calibration"과 같은 이유로
            # self.screens에 없는 특수 모드라 여기서 가로채야 한다. Key_P와
            # 완전히 같은 경로(_start_prediction)를 탄다. 모델이 없으면
            # False가 돌아오는데, 홈 화면 자체가 학습된 모델이 있어야 들어올
            # 수 있는 화면이라(Key_H/캘리브레이션 종료 경로) 실사용에선
            # 일어나지 않는다 - 그냥 아무 일도 안 하고 홈에 머문다.
            self._start_prediction()
            return
        if screen_name == "quit":
            # Home 우하단 카드용 - Key_Q와 동일한 종료 동작(응시/클릭/음성으로도
            # 종료할 수 있게, 키보드를 아예 못 쓰는 사용자를 위한 경로).
            self._leave_current_screen()
            QApplication.quit()
            return
        self.next_screen = screen_name

    def _draw_content(self, painter, w, h):
        """홈/문서(선택·읽기)/영상(선택·재생)/뉴스(선택·읽기) 화면 공통 디스패치."""
        screen = self.screens[self.mode]
        mouse_click, self.pending_click = self.pending_click, None
        screen.draw(
            painter, w, h, self.content_zone, time.time(), self,
            mouse_click=mouse_click, voice_command=self.voice_command,
            voice_query_result=self.voice_query_result,
            voice_query_timeout=self.voice_query_timeout,
        )

        self._draw_status_bar(painter, w, h)

        if self.next_screen is not None:
            name = self.next_screen
            self.next_screen = None
            # 검색어를 기다리던 도중 다른 화면으로 넘어가면, 마이크가 계속
            # "다음 인식 결과 = 검색어"로 대기하다가 그다음에 실제로 말한 명령
            # (예: "아이트래커 온")을 검색어로 오인해서 삼켜버릴 수 있다. 화면이
            # 바뀌는 이 지점에서 확실히 취소한다.
            if getattr(screen, "awaiting_query", False):
                screen.awaiting_query = False
                if self.voice is not None:
                    self.voice.cancel_listening_for_query()
                self.hide_search_input()
            on_leave = getattr(screen, "on_leave", None)
            if on_leave is not None:
                on_leave(self)
            self.mode = name
            self.tracking_on = False
            # 뉴스 기사 읽기 화면("news")은 자동 재개를 안 건다 - 기사를
            # 열면 어차피 계속 읽어야 하는데, 몇 초 뒤 트래커가 도로 켜지면
            # 본문을 눈으로 따라 읽는 동작 자체가 스크롤/닫기 버튼 dwell을
            # 유발한다(_stop_tracking_for_reading이 스크롤 시점에 하던 걸
            # 진입 즉시로 당긴 것). 다시 켜려면 Space/음성/블링크로 직접.
            self.content_tracking_resume_at = (
                None if name == "news" else time.time() + self._tracking_resume_delay(name)
            )
            self.screens[self.mode].on_enter(self)
            self.update()

    def _tracking_resume_delay(self, screen_name):
        """화면에 막 들어갔을 때 아이트래커를 몇 초 동안 꺼둘지.
        영상 관련 화면은 로딩이 길어서 기본값에 여유를 더 준다
        (VIDEO_TRACKING_RESUME_EXTRA_SECONDS 주석 참고)."""
        base = (VIDEO_TRACKING_RESUME_SECONDS if screen_name == "videos"
                else CONTENT_TRACKING_RESUME_SECONDS)
        if screen_name in VIDEO_SCREENS:
            base += VIDEO_TRACKING_RESUME_EXTRA_SECONDS
        return base

    def show_search_input(self, screen):
        """검색어 대기 배너 위에 QLineEdit을 띄운다 - 음성과 동시에 타이핑도
        받기 위해 (한글 조합 때문에 직접 키 입력을 받지 않고 진짜 QLineEdit을 씀)."""
        self._search_input_screen = screen
        x, y, box_w, box_h = search_input_rect(self.width(), self.height())
        self.search_input.setGeometry(x, y, box_w, box_h)
        self.search_input.clear()
        self._voice_interim_shown = None
        self.search_input.show()
        self.search_input.setFocus()

    def _sync_search_input_with_voice(self):
        """검색창이 떠 있는 동안, 음성으로 들린 말을 그대로 검색창에 찍는다.

        인식은 발화 단위라(listen_in_background가 침묵으로 문장을 끊는다) 글자
        단위 실시간 받아쓰기는 아니지만, 한 마디가 인식될 때마다 그 자리에서
        바로 보인다 - 예전엔 말을 해도 화면이 그대로여서 인식이 되고 있는지
        알 수가 없었고, 그래서 "그냥 멀뚱멀뚱 기다리는" 시간이 됐다.
        같은 문장을 매 프레임 다시 써넣으면 한글 조합(IME)과 커서가 계속
        끊기므로, 새로 들린 것만 한 번씩 반영한다."""
        if self._search_input_screen is None or self.voice is None:
            return
        text = self.voice.query_interim_text
        if not text or text == self._voice_interim_shown:
            return
        self._voice_interim_shown = text
        self.search_input.setText(text)

    def hide_search_input(self):
        # 검색창이 실제로 떠 있던 경우에만(취소든 검색 완료든) 화면 전환과
        # 똑같이 잠깐 꺼졌다 자동으로 다시 켜지게 한다 - 검색 배너를 보다가
        # 바로 원래 화면으로 돌아오면 시선이 아직 배너 있던 자리에 남아있어서
        # 버튼을 바로 눌러버릴 수 있다.
        if self._search_input_screen is not None:
            self.tracking_on = False
            self.content_tracking_resume_at = time.time() + CONTENT_TRACKING_RESUME_SECONDS
        self.search_input.hide()
        self._search_input_screen = None
        # QLineEdit이 포커스를 갖고 있다가 숨겨지면 Qt가 포커스를 자동으로
        # MainWindow에 돌려주지 않는다 - 그대로 두면 이후 모든 키보드 입력
        # (Q 종료, Space, M/C/P/H 단축키 전부)이 아무 데도 전달되지 않고
        # 조용히 씹힌다. 검색을 한 번이라도 쓰면 그 뒤로 단축키가 안 먹히던
        # 원인이 이것이었다.
        self.setFocus()

    def _on_search_input_submit(self):
        """QLineEdit에서 Enter - 타이핑한 검색어를 그 화면에 바로 적용."""
        screen = self._search_input_screen
        text = self.search_input.text().strip()
        self.hide_search_input()
        if screen is None:
            return
        screen.awaiting_query = False
        if self.voice is not None:
            self.voice.cancel_listening_for_query()
        if text:
            screen._apply_query(text)
        self.update()

    def _draw_status_bar(self, painter, w, h):
        """상단 중앙에 아이트래커 on/off 상태, 그 옆에 음성 인식 중 스피너 표시.
        (temp 브랜치 실험) 원래 하단이었는데 상단으로 옮겼다 - 화면 아래쪽을
        보면 카메라 대비 눈이 아래를 내려다보는 각도가 돼서 눈꺼풀이 더 감긴
        것처럼 보이는 경향이 있어(눈뜬 비율이 줄어듦), 블링크 토글 판정용
        비율이 실제로 눈을 감지 않았는데도 임계값 밑으로 떨어지기 쉬웠다.
        상단으로 옮기면 이 상태를 확인하려고 볼 때의 시선 각도가 덜
        아래쪽이라 그 오탐 가능성이 줄어든다."""
        # 켜짐(초록)/퍼즈(강조색, 곧 자동으로 켜짐)/꺼짐(빨강) 세 상태만 보여준다 -
        # Space/음성/블링크 조작 방법 안내는 셋 다 지금은 그냥 무조건 토글이라
        # 상태별로 의미가 달라지지 않지만, 그래도 텍스트를 더 늘리지 않고
        # 지금 상태 자체만 명확히 전달한다.
        if self.tracking_on:
            status_text = "아이트래커 켜짐"
            status_color = SUCCESS_COLOR
        elif self.content_tracking_resume_at is not None:
            remaining = max(0.0, self.content_tracking_resume_at - time.time())
            status_text = f"아이트래커 퍼즈 (약 {remaining:.0f}초 후 켜짐)"
            status_color = ACCENT_COLOR
        else:
            status_text = "아이트래커 꺼짐"
            status_color = DANGER_COLOR

        if self.eye_closed_since is not None:
            # 블링크로 토글 중일 때도 위 퍼즈 문구와 같은 형식("약 N초 후
            # ~됨")으로 남은 시간을 보여준다 - 숫자만 따로 떼어 보여주면 뭘
            # 세는 숫자인지 매번 다시 떠올려야 하지만, 문장에 그대로 붙이면
            # 무엇을 위한 카운트다운이고 어느 방향(켜짐/꺼짐)인지 바로 읽힌다.
            remaining = max(0.0, BLINK_TOGGLE_HOLD_SECONDS - (time.time() - self.eye_closed_since))
            target = "꺼짐" if self.tracking_on else "켜짐"
            status_text += f" (약 {remaining:.0f}초 후 {target})"

        font = QFont(FONT_FAMILY, 14)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(status_text)

        # 배경 없는 맨 텍스트로 그리면 화면 맨 위 여백에 홈 헤더 카드 상단
        # 라운드 모서리와 겹쳐 잘린 것처럼 보인다 - 카드 모서리 배지(대기/
        # 인식 중)와 같은 pill 배경을 씌워서, 카드 위에 얹힌 배지로 읽히게
        # 한다(겹침 자체는 없애지 않고 의도된 레이어로 만드는 방식).
        pill_h = fm.height() + SPACE_1 * 2
        pill_w = text_w + SPACE_2 * 2
        pill_x = w // 2 - pill_w // 2
        pill_y = 14
        radius = pill_h // 2

        painter.setPen(Qt.NoPen)
        bg = QColor(CARD_COLOR)
        bg.setAlpha(235)
        painter.setBrush(bg)
        painter.drawRoundedRect(pill_x, pill_y, pill_w, pill_h, radius, radius)

        text_x = pill_x + SPACE_2
        text_y = pill_y + pill_h // 2 + fm.ascent() // 2 - fm.descent() // 2
        painter.setPen(status_color)
        painter.setFont(font)
        painter.drawText(text_x, text_y, status_text)

        if self.voice_listening:
            self._draw_spinner(painter, pill_x + pill_w + 22, pill_y + pill_h // 2, time.time())

        self._draw_voice_caption(painter, w, h)

    def _draw_voice_caption(self, painter, w, h):
        """좌하단 구석에 지금 듣고 있는 중인지/방금 무슨 말을 인식했는지
        보여준다 - voice는 win.mode와 상관없이 항상 백그라운드에서 계속
        듣고 있으므로(main()에서 한 번만 생성) 여기서도 win.mode 분기 없이
        self.voice를 직접 참조한다. 명령으로 안 잡힌 발화도(예: 잡음/못
        알아들음) 그대로 보여줘서, 음성 명령이 왜 안 먹히는지 사용자가 직접
        눈으로 확인할 수 있게 하는 게 목적 - 그래서 core.voice_recognition의
        명령 매칭 결과와 무관하게 last_heard_text를 그대로 쓴다."""
        voice = getattr(self, "voice", None)
        if voice is None or not voice.available:
            return

        now = time.time()
        if voice.recognizing:
            caption = "음성 인식 중..."
        elif voice.last_heard_text and voice.last_heard_at is not None \
                and now - voice.last_heard_at < VOICE_CAPTION_HOLD_SECONDS:
            caption = f'들음: "{voice.last_heard_text}"'
        else:
            return

        font = QFont(FONT_FAMILY, 13)
        painter.setFont(font)
        fm = painter.fontMetrics()
        max_text_w = int(w * 0.32)
        text = elide_text(painter, caption, max_text_w)
        text_w = fm.horizontalAdvance(text)
        box_w = text_w + SPACE_2 * 2
        box_h = fm.height() + SPACE_1 * 2
        box_x, box_y = SPACE_2, h - box_h - SPACE_6
        radius = box_h // 2

        painter.setPen(Qt.NoPen)
        bg = QColor(CARD_COLOR)
        bg.setAlpha(225)
        painter.setBrush(bg)
        painter.drawRoundedRect(box_x, box_y, box_w, box_h, radius, radius)

        painter.setPen(ACCENT_COLOR if voice.recognizing else TEXT_COLOR)
        painter.drawText(
            box_x, box_y, box_w, box_h, Qt.AlignCenter, text,
        )

    def _draw_spinner(self, painter, cx, cy, now, radius=9):
        """음성 인식(recognize_google 호출) 진행 중임을 보여주는 회전 화살표 스피너."""
        painter.save()
        painter.translate(cx, cy)
        painter.rotate((now * 260) % 360)
        pen = QPen(ACCENT_COLOR)
        pen.setWidth(3)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawArc(-radius, -radius, radius * 2, radius * 2, 0, 270 * 16)
        painter.restore()

    # ── 입력 처리 ──────────────────────────────────
    def _log_verify_if_needed(self):
        """Prediction 모드를 벗어날 때 그동안의 정답률/confusion matrix를 기록"""
        if self.mode == "prediction" and self.verify_total > 0:
            log_verify_session(self.verify_correct, self.verify_total)
            # 정확도만이 아니라 "그때 어떤 조건이었는지"도 같이 남긴다 -
            # 세션 간 편차가 코드 변경보다 훨씬 큰 게 실측으로 확인돼서
            # (67세션 표준편차 28%p), 조건 데이터가 있어야 원인을 추측이
            # 아니라 비교로 좁힐 수 있다. core/accuracy_log.py 참고.
            log_session_conditions(
                self.tracker._cal_session_id,
                self.verify_correct, self.verify_total,
                self.tracker.session_condition_stats(),
            )
            log_confusion_matrix(self.verify_confusion, ZONE_NAMES)
            self._print_confusion_matrix()
            self.verify_correct = 0
            self.verify_total   = 0
            self.verify_confusion = {}

    def _print_confusion_matrix(self):
        """콘솔에 실제 구역 vs 예측 구역 이름으로 오답만 정리해서 출력"""
        mistakes = []
        for true_zone, preds in self.verify_confusion.items():
            for pred_zone, count in preds.items():
                if pred_zone != true_zone:
                    mistakes.append((count, true_zone, pred_zone))
        if not mistakes:
            print("[Verify] 오답 없음")
            return
        mistakes.sort(reverse=True)
        print("[Verify] 오답 내역 (실제 구역 -> 예측 구역: 횟수)")
        for count, true_zone, pred_zone in mistakes:
            print(f"[Verify]   {ZONE_NAMES[true_zone]} -> {ZONE_NAMES[pred_zone]}: {count}회")

    def _start_calibration(self):
        """Phase 0(자리 맞추기)부터 캘리브레이션을 완전히 새로 시작한다 -
        Key_C 핸들러와 앱 시작 시 자동 실행(main()) 양쪽에서 공유한다."""
        self._log_verify_if_needed()
        self._leave_current_screen()
        self.hide_search_input()
        # 캘리브레이션~온보딩~재학습 구간은 poll()이 전혀 안 불려서 음성
        # 인식 큐만 계속 쌓인다 - Home 진입(_finish_toggle_practice)에서
        # resume()으로 다시 켠다(core/voice_recognition.py:pause 참고).
        if self.voice is not None:
            self.voice.pause()
        self.cal_baseline_samples = []
        self.cal_baseline_yaw_samples   = []
        self.cal_baseline_pitch_samples = []
        self.cal_head_warn  = False
        self.cal_head_yaw0   = None
        self.cal_head_pitch0 = None
        self.cal_visit_start_len = 0
        self.tracker.yaw_offset   = 0.0
        self.tracker.pitch_offset = 0.0
        self.collect_duration = CAL_BASELINE_SECONDS
        self.cal_round        = 0
        self.cal_round_order  = []
        self.cal_round_idx    = 0
        self.cal_zone_samples = 0
        self.cal_face_lost    = False
        self.is_collecting = False
        self.finetuning    = False
        self.nn_gif_movie.stop()  # 방어적 - 이전 학습 화면이 뭔가 비정상으로 남아있었다면 같이 정리
        self.tracker.reset_kalman()
        # 캘리브레이션을 새로 시작할 때마다 이전에 쌓인 원본 데이터를 전부
        # 버리고 완전히 새로 시작한다 - 여러 세션에 걸쳐 데이터를 누적하는
        # 대신, 이번 한 번의 캘리브레이션만으로 정확도가 나오게 하는 방향.
        self.tracker.cal_features = []
        self.tracker.cal_labels   = []
        self.tracker.cal_groups   = []
        self.tracker.cal_head     = []   # (yaw,pitch) - cal_features와 나란히, 드리프트 보정용
        # 이미지 블렌드용 눈 크롭도 cal_features와 1:1로 나란히 쌓이므로 같이
        # 비운다. 예전엔 이게 빠져 있어서, 앱을 켠 채로 캘리브레이션을 두 번째
        # 하면 크롭만 이전 세션 것까지 누적돼(예: 특징 320개 vs 크롭 640개)
        # finetune()의 _try_image_blend가 개수 불일치로 매번 이미지 블렌드를
        # 건너뛰었다.
        self.tracker.cal_eye_crops = []
        self.tracker._cal_cond    = []   # 세션 조건 진단 버퍼(session_condition_stats)
        self.tracker._cal_brightness  = []   # 세션 조건 기록용 - 새 캘리브레이션이면 같이 비운다
        self.tracker._cal_frame_count = 0
        # SELECT_ROUNDS-1에서 시작 - core/gaze_model.py __init__ 주석 참고
        # (round_group 0..3과 겹치지 않는 자동증가 id를 보장하기 위함).
        self.tracker._next_group_id = SELECT_ROUNDS - 1
        self.tracker._last_cal_group_key = None
        self.tracker._raw_log_committed_count = 0
        self.tracker._cal_session_id = None
        # 변형 선택도 세션 한정 - 새 캘리브레이션은 처음부터 8변형을 다시
        # 비교해야 한다(이전 세션에서 확정된 구성을 그대로 물려받으면 안 됨).
        self.tracker._variant_locked = False
        # 진단 로그용 세션 id는 여기서 미리 잡는다 - _cal_session_id는
        # finetune()에서 지연 생성되므로(Phase 0~2 수집 중에는 아직 None),
        # 그걸 쓰면 캘리브레이션 전반부 로그에 세션 구분이 안 붙는다.
        # 기존 _cal_session_id의 지연 생성 계약(_raw_log_committed_count와
        # 짝지어 동작)은 건드리지 않고 별도 필드로 둔다.
        self.tracker.diag_session_id = datetime.now().isoformat(timespec="seconds")
        self.tracker.diag_zone  = None
        self.tracker.diag_phase = None
        self.gaze_pos = None
        self.face_guide_aligned_since = None
        self.face_guide_entered_at = None
        self.face_guide_status = (False, None, None, None)
        self.face_guide_frame = None
        self.head_tutorial_idx = 0
        self.head_tutorial_countdown_start = None
        self.head_tutorial_point_start = None
        self.head_tutorial_yaw0 = self.head_tutorial_pitch0 = None
        self.head_tutorial_warn = False
        self._start_phase_intro(FACE_GUIDE_INTRO_TEXT, "face_guide")
        self.update()

    def _start_prediction(self):
        """Prediction 모드를 새로 시작한다 - Key_P 핸들러와 홈의 Prediction
        카드(goto("prediction"))가 공유한다. goto()가 "calibration"을
        _start_calibration()으로 넘기는 것과 같은 이유로 한 곳에만 둔다 -
        상태 리셋 목록을 두 곳에 복제하면 새 필드가 생길 때마다 한쪽만
        빠뜨리게 된다(goto 독스트링의 실제 사고 사례 참고).

        모델이 아직 없으면(캘리브레이션 전) 아무것도 바꾸지 않고 False -
        호출부가 안내를 띄우든 무시하든 알아서 한다."""
        if not self.tracker.is_trained:
            return False
        self._log_verify_if_needed()
        self._leave_current_screen()
        self.hide_search_input()
        self.mode          = "prediction"
        self.verify_pred   = None
        self.verify_pred_candidate       = None
        self.verify_pred_candidate_since = None
        self.verify_correct = 0
        self.verify_total  = 0
        self.verify_confusion = {}
        self.verify_override_until = None
        self.pred_frame_history.clear()
        self.dead_spot_true_zone = None
        self.dead_spot_log_until = None
        self.tracker.reset_kalman()
        # Prediction 화면은 tracking_on과 무관하게 매 프레임 예측을 돌린다 -
        # 그런데도 여기서 굳이 True로 맞추는 건, 눈 오래 감기(블링크 토글)가
        # 여기서 "끄기"로만 동작해야 하기 때문이다. 홈에서 Key_P로 들어오면
        # 직전 화면 전환 퍼즈(tracking_on=False + resume 타이머)가 그대로
        # 남아있을 수 있는데, prediction 분기엔 그 타이머를 만료시키는 코드가
        # 없어서 퍼즈가 영영 안 풀리고 _poll_blink_toggle의 퍼즈 가드가 블링크를
        # 계속 삼켜버린다(= 눈 감아도 홈으로 못 나감). set_tracking은 그
        # 타이머까지 같이 지운다.
        self.set_tracking(True)
        self.update()
        return True

    def _goto_home(self):
        """어느 모드에 있든 홈 화면으로 즉시 돌아간다 - Key_H와, Prediction
        모드에서 눈을 오래 감아 아이트래커를 끈 경우가 공유한다.

        goto("home")을 쓸 수 없는 게 핵심이다: goto는 next_screen만 세워두고
        실제 전환은 _draw_content가 하는데, _draw_content는 mode가
        self.screens 안에 있을 때만 불린다 - 즉 prediction 모드에서
        goto("home")을 부르면 예약만 되고 영원히 반영되지 않는다.

        tracking_on을 끄고 퍼즈 타이머를 거는 것도 의도적이다 - 방금 도착한
        홈 화면을 눈으로 훑는 동안 카드에 dwell이 걸리는 걸 막는다(화면 전환
        직후 공통 규칙)."""
        self._log_verify_if_needed()
        self._leave_current_screen()
        self.hide_search_input()
        self.mode          = "home"
        self.tracking_on   = False
        self.content_tracking_resume_at = time.time() + CONTENT_TRACKING_RESUME_SECONDS
        self.gaze_pos      = None
        self.tracker.reset_kalman()
        self.screens["home"].on_enter(self)
        self.update()

    def keyPressEvent(self, event):
        key = event.key()

        if key == Qt.Key_Q:
            self._leave_current_screen()
            QApplication.quit()

        elif key == Qt.Key_M:
            self._log_verify_if_needed()
            self._leave_current_screen()
            self.hide_search_input()
            self.mode = "menu"
            self.gaze_pos = None
            self.update()

        elif key == Qt.Key_C:
            self._start_calibration()

        elif key == Qt.Key_P:
            if not self._start_prediction():
                painter = QPainter(self)
                painter.setPen(DANGER_COLOR)
                painter.setFont(QFont(FONT_FAMILY, 24))
                painter.drawText(self.rect(), Qt.AlignCenter,
                    "모델이 없어요!\nC로 캘리브레이션 먼저 해주세요")
                return

        elif key in _ARROW_KEY_DIRECTIONS and self.mode == "prediction" and not self.finetuning:
            # Prediction 모드에서 모델이 딴 구역을 가리키고 있으면 화살표로
            # 바로 옆 구역으로 강제 이동시킨다(음성 "위쪽"/"아래쪽"/"왼쪽"/
            # "오른쪽"도 웹캠 루프에서 같은 _correct_prediction()을 부른다).
            # 화면 표시만 덮어쓸 뿐 모델 재학습은 안 한다 - 이유는
            # _apply_prediction_correction 참고.
            self._correct_prediction(_ARROW_KEY_DIRECTIONS[key])

        elif key == Qt.Key_H:
            if not self.tracker.is_trained:
                painter = QPainter(self)
                painter.setPen(DANGER_COLOR)
                painter.setFont(QFont(FONT_FAMILY, 24))
                painter.drawText(self.rect(), Qt.AlignCenter,
                    "모델이 없어요!\nC로 캘리브레이션 먼저 해주세요")
                return
            self._goto_home()

        elif key == Qt.Key_Space and self.mode == "face_guide":
            # 손 없이 진행이 원칙이지만(자동 정렬 감지로 넘어감), 얼굴 인식이
            # 잘 안 되는 환경에서 막힐 수 있어 키보드로도 바로 건너뛸 수 있게
            # 한다 - 이 프로젝트의 "모든 새 상호작용엔 비-시선 대안이 있어야
            # 한다" 원칙(CLAUDE.md) 적용.
            self.face_guide_aligned_since = None
            self.face_guide_entered_at = None
            self.face_guide_frame = None
            self._start_phase_intro(FACE_GUIDE_CONFIRMED_TEXT, "head_tutorial")
            self.update()

        elif key == Qt.Key_Space and self.mode == "head_tutorial":
            # face_guide와 같은 이유(CLAUDE.md 비-시선 대안 원칙)로 튜토리얼
            # 자체를 건너뛸 수 있게 한다 - 학습 데이터에 영향 없는 연습일
            # 뿐이라 건너뛰어도 캘리브레이션 자체의 무결성은 안 깨진다.
            self.head_tutorial_idx = 0
            self.head_tutorial_countdown_start = None
            self.head_tutorial_point_start = None
            self.head_tutorial_yaw0 = self.head_tutorial_pitch0 = None
            self.head_tutorial_warn = False
            self.mode = "cal_baseline"
            self.point_wait_start = time.time()
            self.update()

        elif key == Qt.Key_Space and self.mode in self.screens:
            # set_tracking으로 퍼즈 타이머까지 취소한다 - 퍼즈 중에 눌렀을 때
            # 표시만 켜지고 실제로는 다시 꺼지던 문제(set_tracking 주석 참고).
            self.set_tracking(not self.tracking_on)
            self.update()

    def mousePressEvent(self, event):
        """Prediction 모드에서 클릭 → 정답 레이블 입력해서 채점."""
        w = self.width()
        h = self.height()
        zone = self.get_zone_from_pos(event.x(), event.y(), w, h)

        if self.mode == "prediction" and not self.finetuning:
            self.verify_total += 1
            if zone == self.verify_pred:
                self.verify_correct += 1
            if self.verify_pred is not None:  # 예측 나오기 전 클릭은 이름 붙일 대상이 없어 confusion엔 제외
                self.verify_confusion.setdefault(zone, {})
                self.verify_confusion[zone][self.verify_pred] = \
                    self.verify_confusion[zone].get(self.verify_pred, 0) + 1

            # "데드스팟" 진단 - 방금 클릭한 위치(zone)를 정답 삼아, 클릭 전
            # DEAD_SPOT_LOG_BEFORE_SECONDS치 히스토리를 되짚어 axis_error.csv에
            # 남기고(클릭 한 프레임만 보면 우연인지 계속 틀린 건지 못 가림),
            # 클릭 후에도 DEAD_SPOT_LOG_AFTER_SECONDS 동안 웹캠 루프가 계속
            # 같은 라벨로 로깅하도록 예약한다(아래 dead_spot_true_zone/
            # dead_spot_log_until 참고).
            now = time.time()
            cutoff = now - DEAD_SPOT_LOG_BEFORE_SECONDS
            for ts, pred_zone in self.pred_frame_history:
                if ts >= cutoff:
                    diagnostics.log_axis_error(
                        self.tracker.diag_session_id, zone, pred_zone, phase="prediction")
            self.dead_spot_true_zone = zone
            self.dead_spot_log_until = now + DEAD_SPOT_LOG_AFTER_SECONDS

            self.update()

        elif self.mode in self.screens:
            self.pending_click = (event.x(), event.y())
            self.update()

    def _finish_calibration(self):
        """4라운드 수집이 끝난 시점(웹캠 루프의 "calibration" 분기)에 호출된다
        - 재학습 로딩 화면을 띄우고, 끝나면 곧바로 Home으로 들어간다.

        (2026-09-05, GazeCtrl 이식 Phase 3) 예전엔 여기서 자동 검증 단계
        (Phase 3/cal_verify)로 넘어갔다 - GazeCtrl은 캘리브레이션 후 바로
        실사용으로 가고 이런 검증 단계가 아예 없어서, 완전히 제거하고
        GazeCtrl처럼 재학습 한 번으로 곧장 실사용(Home)으로 들어간다."""
        self._retrain_message = "재학습 중..."
        self.finetuning = True
        self._finetune_done_event.clear()
        self.nn_gif_movie.start()
        self.update()
        threading.Thread(target=self._finetune_worker, daemon=True).start()

    def _finetune_worker(self):
        """백그라운드 스레드에서 실행 - tracker.finetune()은 numpy/sklearn
        연산만 하고 Qt 객체를 안 건드리므로 안전하다. 완료 후처리(모드 전환
        등 위젯 상태 변경)는 반드시 메인 스레드에서 해야 하므로 이 스레드는
        이벤트만 세팅하고, 실제 마무리는 웹캠 루프(update())가 그 이벤트를
        보고 _do_finetune()을 부르는 식으로 넘긴다."""
        self.tracker.finetune()
        self._finetune_done_event.set()

    def _do_finetune(self):
        """_finetune_worker가 끝났다고 신호를 준 뒤, 메인 스레드(웹캠 루프)에서
        호출된다 - 여기서부터는 위젯 상태를 건드리므로 메인 스레드여야 한다.

        곧장 Home으로 보내지 않고 온보딩(응시 선택 + 실눈 토글 안내 → 실제
        연습, GAZE_TOGGLE_ONBOARD_TEXT/_finish_toggle_practice 참고)을 먼저
        거친다 - Home 진입 전이라 아직 이 두 조작을 사용자가 스스로 알
        방법이 없었다. content_tracking_resume_at을 안 걸어두는 것도 의도적
        - 켜져있으면 _poll_blink_toggle의 퍼즈 가드에 걸려 practice 화면에서
        실눈을 감아도 아무 반응이 없게 된다.

        eye_closed_since(+eye_reopen_started/blink_toggle_fired)도 여기서
        같이 초기화한다(2026-09-15 실측 버그) - _poll_blink_toggle은 face_
        guide/head_tutorial/cal_baseline/calibration/phase_intro 동안 전혀
        안 불린다. 그 사이(보통 1~2분) 자연스럽게 눈을 감았던 시각이
        eye_closed_since에 남아있는 채로 toggle_practice에 처음 진입하면,
        마침 그 프레임에 눈이 감겨 있을 경우 이미 3초를 넘긴 묵은 시각
        기준으로 즉시 토글이 발동해 practice 화면에서 눈을 감은 적도 없는데
        Home 도착과 동시에 아이트래커가 켜져 있는 것처럼 보였다."""
        self.nn_gif_movie.stop()
        self.finetuning = False
        self.tracking_on = False
        self.content_tracking_resume_at = None
        self.eye_closed_since   = None
        self.eye_reopen_started = None
        self.blink_toggle_fired = False
        self.gaze_pos      = None
        self.tracker.reset_kalman()
        self._start_phase_intro(GAZE_TOGGLE_ONBOARD_TEXT, "toggle_practice")
        self.update()

    def _finish_toggle_practice(self):
        """실눈 연습 성공(_poll_blink_toggle이 실제로 tracking_on을 뒤집는
        순간) 시 그대로 Home으로 들어간다.

        (2026-09-15) 원래는 방금 성공한 토글을 그대로 살려서 Home에 켜진
        채로 진입했는데, practice 화면에서 감았던 눈을 채 다 뜨기도 전에
        Home 카드 위에서 바로 dwell이 시작되는 문제가 있었다(연습 마지막에
        눈을 감고 있다가 성공 직후 그대로 넘어가는 타이밍이라 시선이 아직
        안 안정됨) - 다른 화면 전환(hide_search_input 등)과 똑같이 일단
        꺼두고 CONTENT_TRACKING_RESUME_SECONDS 뒤 자동으로 켜지도록 통일했다."""
        self.mode = "home"
        self.tracking_on = False
        self.content_tracking_resume_at = time.time() + CONTENT_TRACKING_RESUME_SECONDS
        self.gaze_pos = None
        self.tracker.reset_kalman()
        # _start_calibration()에서 꺼둔 음성 인식을 여기서 다시 켠다 -
        # 그 사이 쌓인 큐는 pause()가 이미 비웠으므로 안심하고 재개.
        if self.voice is not None:
            self.voice.resume()
        self.screens["home"].on_enter(self)
        self.update()


def _excepthook(exc_type, exc_value, exc_tb):
    print("!!! 처리되지 않은 예외 발생 !!!")
    traceback.print_exception(exc_type, exc_value, exc_tb)

sys.excepthook = _excepthook


def main():
    print("main 시작")
    tracker = GazeTracker(SCREEN_W, SCREEN_H)
    tracker.load()
    voice = VoiceListener()

    cap = cv2.VideoCapture(0)
    # app은 모듈 맨 위에서 이미 만들어져 있다(폰트 로드 순서 때문 - 위 주석 참고).
    win = MainWindow(tracker)
    win.voice = voice
    win.show()
    # 키보드 없이 쓰는 실사용 시나리오라 C를 누를 방법이 없다 - 앱을 켜면
    # 자동으로 캘리브레이션이 시작되게 한다. M/H/P/Q 등 단축키는 디버깅용으로
    # 그대로 살아있어서 수동으로 다른 모드로 전환/재시작할 수 있다.
    win._start_calibration()

    # 전시 데모용 - 노트북(주 모니터, 위 PyQt5 앱)과 별개로 부 모니터에 홍채
    # 위치 특징 추출 과정을 보여주는 창을 띄운다. 노트북을 Windows 디스플레이
    # 설정에서 주 모니터로 맞춰두면(README 안내) 이 배치가 항상 재현된다 -
    # 모니터가 하나뿐이면(개발 중 테스트) 위치를 강제하지 않고 일반 창으로
    # 띄운다.
    cv2.namedWindow(EXT_FEAT_WINDOW_NAME, cv2.WINDOW_NORMAL)
    secondary_screen = next((s for s in app.screens() if s is not app.primaryScreen()), None)
    if secondary_screen is not None:
        geo = secondary_screen.geometry()
        cv2.moveWindow(EXT_FEAT_WINDOW_NAME, geo.x(), geo.y())
        cv2.setWindowProperty(EXT_FEAT_WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def update():
        try:
            # 재학습 중 - 실제 학습(finetune)은 백그라운드 스레드(_finetune_
            # worker)에서 돌고, 여기서는 그 스레드가 끝났다는 신호(이벤트)만
            # 확인한다. 이 프레임은 어차피 안 쓰므로 cap.read() 자체를 건너뛴다
            # (예전엔 finetune()이 메인 스레드를 그대로 막아서 이 타이머 콜백이
            # 아예 안 불렸는데, 백그라운드 스레드로 뺀 뒤로는 타이머가 계속
            # 돌아서 매 틱 웹캠을 읽어들이는 불필요한 일이 생기기 때문).
            if win.finetuning:
                if win._finetune_done_event.is_set():
                    win._do_finetune()
                return

            ret, frame = cap.read()
            if not ret:
                return

            frame = cv2.flip(frame, 1)

            # 메뉴 화면 - 눈을 일정 시간 감았다 뜨기로 아이트래커 on/off 토글만 감시한다
            # (다른 동작은 전부 키보드 단축키라 여기선 그 외엔 할 게 없다).
            if win.mode == "menu":
                win._poll_blink_toggle(tracker.get_eye_open_ratio(frame), tracker)

            # Phase 시작 전 3초 안내 (Phase 3 세트 사이의 결과 화면도 이 메커니즘을 재사용)
            elif win.mode == "phase_intro":
                if win.phase_intro_start is not None and \
                        time.time() - win.phase_intro_start >= PHASE_INTRO_SECONDS:
                    next_mode = win.phase_intro_next_mode
                    win.phase_intro_start = None
                    win.mode = next_mode
                    if next_mode in ("cal_baseline", "calibration"):
                        # Phase 0/캘리브레이션은 스페이스바 없이 자동으로
                        # 진행된다 - 화면이 뜨면 먼저 PHASE_TARGET_DELAY_SECONDS
                        # 동안 눈을 옮길 시간을 준 뒤 수집이 저절로 시작된다.
                        win.point_wait_start = time.time()
                win.update()

            # 온보딩 마지막 단계 - 실눈 토글을 실제로 성공시켜야 넘어간다.
            # 새 판정 로직 없이 menu/콘텐츠 화면과 똑같이 _poll_blink_toggle을
            # 그대로 쓴다 - 그게 tracking_on을 뒤집는 순간이 곧 성공이다.
            elif win.mode == "toggle_practice":
                was_tracking = win.tracking_on
                win._poll_blink_toggle(tracker.get_eye_open_ratio(frame), tracker)
                if win.tracking_on and not was_tracking:
                    win._finish_toggle_practice()
                else:
                    win.update()

            # 고개 고정 튜토리얼 - 자리 맞추기 이후, Phase 0 이전. 여기서 본
            # 점은 학습 데이터로 전혀 안 쓰인다(collect_calibration/collect_
            # last를 호출하지 않는다 - 순수하게 yaw/pitch만 감시한다).
            elif win.mode == "head_tutorial":
                tracker.get_eye_open_ratio(frame)  # tracker.last_matrix_pose 갱신용, 반환값은 안 씀
                mp_pose = tracker.last_matrix_pose
                now = time.time()
                # 새 포인트 진입(첫 포인트 포함) - 점을 보여주기 전 3-2-1
                # 카운트다운부터 시작한다.
                if win.head_tutorial_countdown_start is None and win.head_tutorial_point_start is None:
                    win.head_tutorial_countdown_start = now

                if win.head_tutorial_countdown_start is not None:
                    if now - win.head_tutorial_countdown_start >= HEAD_TUTORIAL_COUNTDOWN_SECONDS:
                        win.head_tutorial_countdown_start = None
                        win.head_tutorial_point_start = now
                        win.head_tutorial_yaw0 = win.head_tutorial_pitch0 = None
                        win.head_tutorial_warn = False
                elif mp_pose is not None:
                    if win.head_tutorial_yaw0 is None:
                        # 이 포인트의 기준값을 이제 막 잡았으니, 유지 시간도
                        # 여기서부터 다시 잰다(얼굴이 잠깐 안 보였다가 막 다시
                        # 보인 프레임에 기준값 없이 시간만 먼저 흐르는 것 방지).
                        win.head_tutorial_yaw0   = mp_pose[0]
                        win.head_tutorial_pitch0 = mp_pose[1]
                        win.head_tutorial_point_start = now
                    else:
                        dyaw   = abs(mp_pose[0] - win.head_tutorial_yaw0)
                        dpitch = abs(mp_pose[1] - win.head_tutorial_pitch0)
                        if dyaw > HEAD_DRIFT_WARN_DEG or dpitch > HEAD_DRIFT_WARN_DEG:
                            win.head_tutorial_yaw0   = mp_pose[0]
                            win.head_tutorial_pitch0 = mp_pose[1]
                            win.head_tutorial_point_start = now
                            win.head_tutorial_warn = True
                        elif now - win.head_tutorial_point_start >= HEAD_TUTORIAL_POINT_SECONDS:
                            win.head_tutorial_idx += 1
                            win.head_tutorial_point_start = None
                            win.head_tutorial_warn = False
                            if win.head_tutorial_idx >= len(HEAD_TUTORIAL_ZONES):
                                win.mode = "cal_baseline"
                                win.point_wait_start = time.time()
                            # else: 다음 프레임에 두 시작 시각이 전부 None이라
                            # 위 첫 if문이 다음 포인트의 카운트다운을 새로 연다.
                win.update()

            # 자리 맞추기 - Phase 0 시작 전에 카메라 대비 위치/거리를 표준화한다.
            elif win.mode == "face_guide":
                win.face_guide_frame = frame  # 그리기용 - 실제 웹캠 화면을 보여줘야 가이드 안에 들어왔는지 스스로 알 수 있음
                now = time.time()
                if win.face_guide_entered_at is None:
                    win.face_guide_entered_at = now

                ok, fcx, fcy, fw = tracker.get_face_guide_status(frame)
                win.face_guide_status = (ok, fcx, fcy, fw)
                aligned = False
                if ok:
                    centered = (abs(fcx - 0.5) <= FACE_GUIDE_CENTER_TOLERANCE and
                                abs(fcy - 0.5) <= FACE_GUIDE_CENTER_TOLERANCE)
                    sized = FACE_GUIDE_MIN_WIDTH_FRAC <= fw <= FACE_GUIDE_MAX_WIDTH_FRAC
                    aligned = centered and sized

                past_grace = now - win.face_guide_entered_at >= FACE_GUIDE_GRACE_SECONDS
                if aligned and past_grace:
                    if win.face_guide_aligned_since is None:
                        win.face_guide_aligned_since = now
                    elif now - win.face_guide_aligned_since >= FACE_GUIDE_HOLD_SECONDS:
                        win.face_guide_aligned_since = None
                        win.face_guide_entered_at = None
                        win._start_phase_intro(FACE_GUIDE_CONFIRMED_TEXT, "head_tutorial")
                else:
                    win.face_guide_aligned_since = None
                win.update()

            # Phase 0 — 블링크 기준값 + 정면 머리 각도(yaw/pitch) 오프셋 측정
            elif win.mode == "cal_baseline":
                if win.is_collecting and win.collect_start is not None:
                    elapsed = time.time() - win.collect_start
                    if PHASE_COLLECT_TRIM_SECONDS <= elapsed <= win.collect_duration - PHASE_COLLECT_TRIM_SECONDS:
                        sample = tracker.sample_baseline(frame)
                        if sample is not None:
                            ratio, yaw, pitch = sample
                            win.cal_baseline_samples.append(ratio)
                            if yaw is not None and pitch is not None:
                                win.cal_baseline_yaw_samples.append(yaw)
                                win.cal_baseline_pitch_samples.append(pitch)

                    if elapsed >= win.collect_duration:
                        win.is_collecting = False
                        if win.cal_baseline_samples:
                            avg = sum(win.cal_baseline_samples) / len(win.cal_baseline_samples)
                            tracker.set_eye_open_baseline(avg)
                            print(f"[Phase 0] 눈 뜬 비율 평균 {avg:.3f} -> "
                                  f"블링크 임계값 {tracker.blink_threshold:.3f}")
                        else:
                            print("[Phase 0] 얼굴 인식 실패 - 기본 블링크 임계값 사용")
                        if win.cal_baseline_yaw_samples:
                            avg_yaw   = sum(win.cal_baseline_yaw_samples) / len(win.cal_baseline_yaw_samples)
                            avg_pitch = sum(win.cal_baseline_pitch_samples) / len(win.cal_baseline_pitch_samples)
                            tracker.set_headpose_baseline(avg_yaw, avg_pitch)
                            print(f"[Phase 0] 정면 기준 yaw={avg_yaw:.1f} pitch={avg_pitch:.1f} -> 오프셋 등록")
                        # Phase 0 -> 캘리브레이션 라운드 수집 전환 화면 없이 바로
                        # 이어간다. 1라운드 방문 순서를 셔플해서 준비한다.
                        win.cal_round        = 0
                        win.cal_round_order  = list(range(8))
                        random.shuffle(win.cal_round_order)
                        win.cal_round_idx    = 0
                        win.cal_zone_samples = 0
                        win.mode = "calibration"
                        win.point_wait_start = time.time()
                        win.cal_head_yaw0 = win.cal_head_pitch0 = None
                        win.cal_head_warn = False

                elif win.point_wait_start is not None:
                    if time.time() - win.point_wait_start >= PHASE_TARGET_DELAY_SECONDS:
                        win.point_wait_start = None
                        win.start_collect()

                win.update()

            # 캘리브레이션 모드 (GazeCtrl 이식 Phase 3 - 라운드 프로토콜)
            elif win.mode == "calibration" and not win.finetuning:
                if win.is_collecting and not win.is_cal_rounds_done():
                    zone = win.cal_round_order[win.cal_round_idx]
                    tracker.diag_phase = "cal_collect"
                    # settle 중엔 여기 오지 않는다(point_wait_start 분기가
                    # 아직 진행 중) - 이 프레임은 항상 실제 수집 대상이다.
                    # round_group=라운드 번호를 그대로 넘긴다(GazeCtrl의
                    # "그룹 = 라운드" 전제, ARCHITECTURE.md #16) - 옛 16포인트
                    # 루프의 point_index%SELECT_ROUNDS 가짜 매핑은 이제 필요 없다.
                    got_sample = tracker.collect_calibration(
                        frame, zone, round_group=win.cal_round)
                    win._poll_cal_head_drift(tracker)
                    # 얼굴 자체가 안 보이는 경우(자세 흐트러짐/화면 밖으로
                    # 벗어남)만 "인식 안 됨"으로 본다 - 블링크는 정상적인
                    # 순간적 거부라 이 메시지를 띄우지 않는다.
                    win.cal_face_lost = (tracker.last_reject_reason == "no_landmarks")

                    if win.cal_head_warn:
                        # 고개가 기준치 이상 움직였다 - 이번 방문에서 이미
                        # 모은 샘플을 전부 버리고(고개가 움직인 채로 찍힌
                        # 프레임이 학습 데이터에 섞이면 안 되므로) settle부터
                        # 이 구역을 처음부터 다시 한다. cal_eye_crops는
                        # torch 없거나 크롭 실패 시 cal_features보다 짧을 수
                        # 있는데, 그보다 이른 지점까지 자르는 건 안전하다
                        # (Python 슬라이스 삭제는 범위를 벗어나도 예외 없음).
                        del tracker.cal_features[win.cal_visit_start_len:]
                        del tracker.cal_labels[win.cal_visit_start_len:]
                        del tracker.cal_groups[win.cal_visit_start_len:]
                        del tracker.cal_head[win.cal_visit_start_len:]
                        del tracker.cal_eye_crops[win.cal_visit_start_len:]
                        win.cal_zone_samples = 0
                        win.is_collecting = False
                        win.cal_head_yaw0 = win.cal_head_pitch0 = None
                        win.point_wait_start = time.time()
                        win.update()
                        return
                    if got_sample:
                        # GazeCtrl과 동일하게 "시간"이 아니라 "유효 샘플
                        # 개수"가 기준이다 - 랜드마크 검출에 실패한 프레임은
                        # 세지 않고 계속 같은 구역에서 더 기다린다.
                        win.cal_zone_samples += 1

                    if win.cal_zone_samples >= CAL_SAMPLES_PER_ZONE_PER_ROUND:
                        win.is_collecting = False
                        win.cal_zone_samples = 0
                        win.cal_round_idx += 1
                        print(f"라운드 {win.cal_round+1}/{SELECT_ROUNDS} - "
                              f"구역 {win.cal_round_idx}/{len(win.cal_round_order)} "
                              f"({ZONE_NAMES[zone]}) 수집 완료")

                        if win.cal_round_idx >= len(win.cal_round_order):
                            # 이번 라운드가 끝났다 - 다음 라운드로(순서 다시 셔플).
                            win.cal_round += 1
                            if win.is_cal_rounds_done():
                                win._finish_calibration()
                            else:
                                win.cal_round_order = list(range(8))
                                random.shuffle(win.cal_round_order)
                                win.cal_round_idx = 0
                                win.point_wait_start = time.time()
                        else:
                            win.point_wait_start = time.time()
                        # 다음 방문 - 고개 기준값을 새로 잡는다(_finish_
                        # calibration으로 갔으면 아래 값은 그냥 안 쓰이고 끝남).
                        win.cal_head_yaw0 = win.cal_head_pitch0 = None
                        win.cal_head_warn = False

                elif win.point_wait_start is not None and not win.is_cal_rounds_done():
                    # settle 중에도 detect를 계속 돌려서 (1) 얼굴이 잠깐이라도
                    # 안 보이면 그 즉시 안내로 전환하고 settle 타이머를 멈춰둘
                    # 수 있게 하고, (2) MediaPipe VIDEO 모드가 프레임을 오래
                    # 못 보다가 수집 시작 시점에야 재개되는 것을 막는다(그
                    # 경우 재개 직후 몇 프레임의 내부 추적 상태가 매 방문마다
                    # 들쭉날쭉해질 수 있음).
                    _, landmarks, _, _ = tracker.observe(frame)
                    win.cal_face_lost = landmarks is None
                    win._poll_cal_head_drift(tracker)
                    if not win.cal_face_lost and \
                            time.time() - win.point_wait_start >= CAL_SETTLE_SECONDS:
                        win.point_wait_start = None
                        win.start_collect()

                win.update()

            # Prediction 모드 — 예측 표시, 클릭으로 정답 확인, 화살표로 강제 보정
            elif win.mode == "prediction" and not win.finetuning:
                # 진단 로그용 - 이 경로는 정답 구역을 모르므로 zone을 비운다
                # (직전 캘리브레이션 수집의 값이 남아서 프레임이 잘못
                # 라벨링되는 것 방지).
                tracker.diag_phase = "prediction"
                tracker.diag_zone  = None
                zone = tracker.predict_zone(frame)

                # 눈을 BLINK_TOGGLE_HOLD_SECONDS 동안 감고 있으면 아이트래커가
                # 꺼지는데, Prediction 모드에서는 거기서 멈추지 않고 곧바로 홈으로
                # 나간다 - 이 화면엔 원래 M(메뉴) 키 말고 나갈 길이 없어서, 손을
                # 못 쓰는 사용자는 한 번 들어오면 갇히는 셈이었다(이 프로젝트의
                # "모든 상호작용엔 비-시선 대안이 있어야 한다" 원칙의 반대편 -
                # 여기선 키보드 전용 출구밖에 없던 쪽이 문제였다).
                # ratio는 방금 predict_zone이 채워둔 값을 재사용한다 - 얼굴 인식을
                # 프레임당 두 번 돌리지 않기 위해서(MediaPipe VIDEO 모드 제약).
                was_tracking = win.tracking_on
                win._poll_blink_toggle(tracker.last_eye_open_ratio, tracker)
                if was_tracking and not win.tracking_on:
                    # 이번 프레임의 나머지(예측 표시 갱신, 음성 보정 명령
                    # 소비)는 방금 떠난 화면 얘기라 통째로 건너뛴다 - 특히
                    # voice.poll()을 여기서 또 부르면 홈에서 쓰려던 명령을
                    # 이 죽은 화면이 한 번 삼켜버린다.
                    win._goto_home()
                else:
                    # "데드스팟" 진단용 히스토리 - 클릭 시점(mousePressEvent)에
                    # 되짚어볼 수 있게 매 프레임 쌓아둔다. 클릭 후 예약된 창
                    # (dead_spot_log_until) 안이면 같은 라벨로 계속 기록한다.
                    now = time.time()
                    win.pred_frame_history.append((now, zone))
                    if win.dead_spot_log_until is not None:
                        if now < win.dead_spot_log_until:
                            diagnostics.log_axis_error(
                                tracker.diag_session_id, win.dead_spot_true_zone, zone, phase="prediction")
                        else:
                            win.dead_spot_true_zone = None
                            win.dead_spot_log_until = None

                    # 음성 "위쪽"/"아래쪽"/"왼쪽"/"오른쪽"도 화살표 키와 똑같이
                    # 강제 보정을 트리거한다 - 손을 아예 못 쓰는 사용자도 이
                    # 보정 기능을 쓸 수 있게 하려는 목적.
                    voice_cmd, _voice_text = voice.poll()
                    if voice_cmd in ("up", "down", "left", "right"):
                        win._correct_prediction(voice_cmd)
                    elif voice_cmd is not None and voice_cmd.startswith("zone_"):
                        # "좌상단"처럼 8구역 이름을 직접 부르면 방향과 무관하게
                        # 그 구역으로 바로 이동 - core.voice_recognition의
                        # COMMAND_KEYWORDS에서 "zone_N"(N=0~7, ZONE_NAMES 순서)
                        # 로 정의해뒀다.
                        win._apply_prediction_correction(int(voice_cmd[len("zone_"):]))

                    # 화살표로 방금 강제 보정했으면 잠깐(PREDICTION_OVERRIDE_HOLD_
                    # SECONDS) 동안은 실시간 예측이 그 표시를 덮어쓰지 않는다 -
                    # 안 그러면 보정하자마자 모델이 다음 프레임에 다시 예전 구역을
                    # 예측해서 화면이 원래대로 튕겨 보인다.
                    win.gaze_pos = tracker.last_gaze_pos
                    if win.verify_override_until is None or time.time() >= win.verify_override_until:
                        now = time.time()
                        if zone == win.verify_pred:
                            win.verify_pred_candidate = None
                        elif zone != win.verify_pred_candidate:
                            win.verify_pred_candidate = zone
                            win.verify_pred_candidate_since = now
                        elif now - win.verify_pred_candidate_since >= PREDICTION_SWITCH_HOLD_SECONDS:
                            win.verify_pred = zone
                            win.verify_pred_candidate = None

                    # (2026-09-05, GazeCtrl 이식) 화살표/음성 강제 보정을 모델
                    # 재학습으로 반영하던 quick_refit() 온라인 보정 경로를
                    # 없앴다 - MLP 5개 앙상블은 재학습이 초 단위라 이 강제
                    # 보정처럼 몇 프레임마다 걸릴 수 있는 이벤트에는 못 쓴다
                    # (ARCHITECTURE.md #16 계획의 확정 결정). 화살표/음성 자체는
                    # 그대로 남아있다 - 위 verify_pred/verify_override_until
                    # 표시 보정은 이 온라인 학습과 무관하게 계속 동작한다.
                    win.update()
                    if zone is not None:
                        cv2.putText(frame, f"Pred: {ZONE_NAMES[zone]}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,150,0), 2)

            # 콘텐츠 내비게이터 모드 (홈/문서/영상/뉴스) — 8구역 dwell + 마우스/음성 클릭
            elif win.mode in win.screens:
                # 진단 로그용 - 실사용 화면은 정답 구역이 없다(dwell 발동
                # 시점의 온라인 보정만 라벨을 가진다). 스테일 zone 방지.
                tracker.diag_phase = "content"
                tracker.diag_zone  = None
                # observe(frame) 한 번 + predict_from_last() - dwell 온라인
                # 보정(§14.1)이 아래서 같은 프레임에 collect_last(...)도
                # 부를 수 있어서, prediction 분기와 같은 이유로
                # detect 중복을 막는다.
                tracker.observe(frame)
                zone = tracker.predict_from_last()
                win._poll_blink_toggle(tracker.last_eye_open_ratio, tracker)

                # voice.poll()로 on/off를 반영하는 걸 content_zone/gaze_pos 계산보다
                # 먼저 해야, 이번 프레임에 막 켜지거나 꺼진 게 한 프레임(약 33ms)
                # 늦게 반영되는 걸 막는다 - 예전엔 content_zone을 먼저 계산해서
                # 방금 "온" 명령이 와도 이번 프레임은 여전히 꺼진 상태로 그려졌다.
                voice_cmd, voice_text = voice.poll()
                if voice_cmd == "on":
                    win.set_tracking(True)
                elif voice_cmd == "off":
                    win.set_tracking(False)
                elif voice_cmd in NAV_COMMANDS:
                    # 홈 메뉴 이름("문서 리딩"/"영상 시청"/"뉴스 읽기"/"캘리브레이션")을
                    # 말하면 지금 어느 화면에 있든 그 카드를 dwell로 고른 것과
                    # 동일하게 바로 이동한다 - win.goto의 action 문자열과 명령
                    # id가 똑같이 맞춰져 있어 그대로 넘기면 된다.
                    win.goto(voice_cmd)

                # 화면 전환 직후 CONTENT_TRACKING_RESUME_SECONDS가 지나면 자동으로
                # 다시 켠다. 그 전에 Space/음성/블링크로 사용자가 직접 켜거나
                # 끈 경우엔 set_tracking이 이 타이머를 이미 지웠으므로 여기
                # 조건 자체가 성립하지 않는다 - 즉 명시적 조작이 자동 재개보다
                # 항상 우선한다(예전엔 여기서 사용자가 끈 걸 덮어썼다).
                if win.content_tracking_resume_at is not None and \
                        time.time() >= win.content_tracking_resume_at:
                    win.tracking_on = True
                    win.content_tracking_resume_at = None

                # 모델 원시 예측(zone)을 매 프레임 그대로 content_zone에 넣으면
                # 한두 프레임 튀는 노이즈까지 "완전히 다른 칸"으로 나타난다 -
                # Prediction 모드는 이미 verify_pred_candidate/PREDICTION_
                # SWITCH_HOLD_SECONDS로 걸러내는데 콘텐츠 화면(홈 등)만 이
                # 디바운스가 없어 실사용 중 엉뚱한 칸으로 튀어 보인다는 피드백의
                # 원인이었다 - 똑같은 디바운스를 적용해 새 구역이 SWITCH_HOLD_
                # SECONDS 동안 유지돼야만 하이라이트가 넘어가게 한다.
                # 블링크 토글 진행 중(eye_closed_since)에도 dwell을
                # tracking_on=False와 똑같이 멈춘다 - 필터링용 blink_threshold
                # (0.4, 양쪽눈 AND)와 토글용 BLINK_TOGGLE_BASELINE_FRAC(0.6)이
                # 달라서, 눈을 감아 토글하는 도중(0.4~0.6 사이)엔 필터링이 아직
                # 안 걸려 눈을 찡그린 채로 잡힌 엉뚱한 홍채 위치가 다른 카드로
                # dwell을 진행시켜버린 적이 있다(2026-09-16 실측 버그). 토글이
                # 끝나면 eye_closed_since가 None으로 돌아가 dwell이 재개된다.
                if not win.tracking_on or win.eye_closed_since is not None:
                    win.content_zone = None
                    win.content_zone_candidate = None
                else:
                    now = time.time()
                    if zone == win.content_zone:
                        win.content_zone_candidate = None
                    elif zone != win.content_zone_candidate:
                        win.content_zone_candidate = zone
                        win.content_zone_candidate_since = now
                    elif now - win.content_zone_candidate_since >= PREDICTION_SWITCH_HOLD_SECONDS:
                        win.content_zone = zone
                        win.content_zone_candidate = None
                win.gaze_pos = tracker.last_gaze_pos if win.tracking_on else None
                # "검색"/"클릭"뿐 아니라 버튼 이름 명령("이전 페이지", "음량
                # 높이기", "3번" 등)도 화면으로 그대로 흘려보낸다 - 실제로
                # 어느 버튼을 누를지는 ui.grid.draw_and_dispatch가 action
                # 문자열과 비교해서 정한다(그 화면에 없는 버튼이면 무시됨).
                win.voice_command = (voice_cmd
                                      if voice_cmd in ("search", "click") or voice_cmd in BUTTON_COMMANDS
                                      else None)
                win.voice_search_query = extract_search_query(voice_text) if voice_cmd == "search" else None
                win.voice_query_result = voice_text if voice_cmd == "query_result" else None
                win.voice_query_timeout = voice_cmd == "query_timeout"
                win.voice_listening = voice.recognizing
                # 들린 말을 검색창에 그대로 보여준다(검색창이 떠 있을 때만).
                win._sync_search_input_with_voice()

                # (2026-09-05, GazeCtrl 이식) dwell 발동 시 그 구역을 정답
                # 삼아 즉시 재학습하던 온라인 보정(§14.1, quick_refit) 경로를
                # 없앴다 - Prediction 모드 강제 보정과 같은 이유
                # (ARCHITECTURE.md #16 계획의 확정 결정, _on_dwell_selected
                # 참고). 실제 dwell 발동(카드/버튼 동작) 자체는 이 경로와
                # 무관하게 그대로 작동한다.
                win.update()
                if zone is not None:
                    cv2.putText(frame, f"Zone: {ZONE_NAMES[zone]}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            overlay_frame = frame.copy()
            mp_pose = tracker.last_matrix_pose
            if mp_pose is not None:
                yaw = mp_pose[0] - tracker.yaw_offset
                pitch = mp_pose[1] - tracker.pitch_offset
                rot_flat = mp_pose[3]
            else:
                yaw = pitch = rot_flat = None
            _draw_ext_feat_overlay(overlay_frame, tracker.last_landmarks, yaw, pitch, rot_flat)
            cv2.imshow(EXT_FEAT_WINDOW_NAME, overlay_frame)
            cv2.waitKey(1)
        except Exception:
            print("!!! update() 에러 발생 !!!")
            traceback.print_exc()

    timer = QTimer()
    timer.timeout.connect(update)
    timer.start(33)

    try:
        sys.exit(app.exec_())
    finally:
        # 진단 로그는 메모리에 버퍼링되므로(웹캠 루프 지연 방지), 종료 시
        # 남은 행을 반드시 내려야 마지막 구간 데이터가 사라지지 않는다.
        try:
            diagnostics.flush_all()
        except Exception:
            pass
        cap.release()
        voice.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
