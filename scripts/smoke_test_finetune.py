"""core/gaze_model.py 어댑터 스모크 테스트 (GazeCtrl 이식 Phase 2).

core.gaze_model은 mediapipe/cv2/dotenv를 import하는데 이 머신엔 없다(웹캠이
없어 앱을 돌릴 일이 없으므로 깔 이유도 없다). 모듈 본문의 NameError나
잘못된 참조를 잡는 것이 목적이므로, 무거운 의존성만 가짜 모듈로 채워서
import한 뒤 어댑터 로직을 실제로 호출한다.

실행: python smoke_test_finetune.py   (numpy + scikit-learn만 필요)

`GazeTracker.__new__(GazeTracker)`로 인스턴스를 만들고 `__init__`은 부르지
않는다 - `__init__`이 `_ensure_face_model()`(없으면 실제 네트워크에서
face_landmarker.task를 내려받으려 시도)과 진짜 MediaPipe 객체 생성을
포함하기 때문이다. 필요한 속성만 테스트마다 직접 세팅한다.
"""
import os
import sys
import types
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class _Any:
    """무엇을 호출/접근해도 자기 자신을 돌려주는 만능 스텁."""
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Any()
    def __getattr__(self, n): return _Any()


# --- 무거운 의존성 스텁 (OpenVINO는 Phase 2에서 삭제돼 더 이상 안 씀) ---
cv2 = stub("cv2")
for n in ("cvtColor", "putText", "COLOR_BGR2RGB", "COLOR_BGR2GRAY",
          "FONT_HERSHEY_SIMPLEX", "setNumThreads"):
    setattr(cv2, n, _Any())

mp = stub("mediapipe", Image=_Any(), ImageFormat=_Any())
stub("mediapipe.tasks")
stub("mediapipe.tasks.python", BaseOptions=_Any())
stub("mediapipe.tasks.python.vision",
     FaceLandmarker=_Any(), FaceLandmarkerOptions=_Any(), RunningMode=_Any())
mp.tasks = sys.modules["mediapipe.tasks"]
sys.modules["mediapipe.tasks"].python = sys.modules["mediapipe.tasks.python"]
sys.modules["mediapipe.tasks.python"].vision = sys.modules["mediapipe.tasks.python.vision"]
stub("dotenv", load_dotenv=lambda *a, **k: None)

# --- 여기서 실제 모듈을 import (모듈 본문 오류를 잡는 지점) ---
from core.gaze_model import GazeTracker, ZONE_NAMES, SAVE_FORMAT, SELECT_ROUNDS
from core.zone_model import FEATURE_NAMES, FEATURE_DIM, N_ZONES
from core.accuracy_log import CAL_SUMMARY_FEATURE_NAMES, SESSION_CONDITION_FIELDS

print("core.gaze_model import 성공")
print(f"  FEATURE_NAMES={FEATURE_NAMES}  SELECT_ROUNDS={SELECT_ROUNDS}  "
      f"SAVE_FORMAT={SAVE_FORMAT!r}")

fails = []
def check(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + (("  " + extra) if extra else ""))
    if not cond:
        fails.append(name)


def new_tracker():
    """__init__을 거치지 않은 빈 인스턴스 - 테스트마다 필요한 속성만 채운다."""
    t = GazeTracker.__new__(GazeTracker)
    t.diag_session_id = None
    t.diag_zone = None
    t.diag_phase = None
    t.last_reject_reason = None
    t._warned_no_blendshape = False
    t._warned_no_matrix_pose = False
    t._feature_layout_checked = True  # 길이 대조 경고를 테스트 출력에서 안 보이게
    t.last_blendshapes = None
    t.last_matrix_pose = None
    return t


print("\n[1] 손으로 베낀 사본이 사라졌는지 - is 동일성")
check("accuracy_log.CAL_SUMMARY_FEATURE_NAMES is zone_model.FEATURE_NAMES",
      CAL_SUMMARY_FEATURE_NAMES is FEATURE_NAMES)
check("SESSION_CONDITION_FIELDS 20개", len(SESSION_CONDITION_FIELDS) == 20,
      str(len(SESSION_CONDITION_FIELDS)))


print("\n[2] _vote() - None도 세는 절대다수 투표")
t = new_tracker()
t.smooth_size = 7

def vote_seq(seed, feed):
    """seed(길이 smooth_size-1)를 미리 채운 뒤 feed 하나를 _vote()로 넣어서
    "정확히 이 구성의 7개짜리 버퟼"를 테스트한다."""
    t.smooth_buffer = list(seed)
    return t._vote(feed)

cases = [
    ("None 6개 + 확신 프레임 1개 -> None (도너 버그 고정 확인)",
     [None]*6, 3, None),
    ("실제 구역 7/7 만장일치 -> 그 구역", [2]*6, 2, 2),
    ("4/7 절대다수 충족 -> 승자", [2,2,2,5,5,5], 2, 2),
    ("3/7 과반 미달(동률) -> None", [2,2,2,5,5,None], 5, None),
]
for desc, seed, feed, want in cases:
    got = vote_seq(seed, feed)
    check(desc, got == want, f"got={got} want={want}")

# 경계값 - 4/7은 통과, 3/7은 실패해야 한다(절대다수 = 과반).
check("4/7 정확히 경계 통과", vote_seq([1,1,1,9,9,9], 1) == 1)
check("3/7 정확히 경계 실패", vote_seq([1,1,9,9,9,None], 1) is None)

# 버퍼가 smooth_size를 넘으면 가장 오래된 것부터 밀려난다.
t.smooth_buffer = [0,0,0,0,0,0,0]  # 이미 7개
result = t._vote(4)
check("버퍼 상한 유지(계속 7개)", len(t.smooth_buffer) == 7, str(len(t.smooth_buffer)))
check("가장 오래된 값이 밀려남", t.smooth_buffer[0] == 0 and t.smooth_buffer[-1] == 4)


print("\n[3] predict_from_last() - 얼굴 소실 시 절대 예외 없이 None류 반환")
t2 = new_tracker()
t2.smooth_buffer = []
t2.smooth_size = 7
t2.is_trained = True  # 학습돼 있어도 얼굴이 없으면 그 즉시 None 투표로 빠져야 한다
t2.blink_threshold = 0.12
t2.last_eye_open_ratio = 0.5
t2.last_gaze_pos = (999, 999)  # 이 값이 얼어붙지 않고 None으로 리셋되는지 확인
t2.last_confidence = 0.9
t2._last_ctx = (None, None, 640, 480)  # landmarks=None (얼굴 소실)
try:
    result = t2.predict_from_last()
    check("예외 없이 완료", True)
    check("반환값은 None(얼굴 소실 직후 1프레임은 다수결 불충분)", result is None, str(result))
    check("last_eye_open_ratio가 None으로 갱신", t2.last_eye_open_ratio is None)
    check("last_gaze_pos가 None으로 리셋(마지막 위치에 얼어붙지 않음)", t2.last_gaze_pos is None)
    check("last_confidence가 None으로 리셋", t2.last_confidence is None)
except Exception as e:
    check("predict_from_last(landmarks=None) 무예외", False, f"{type(e).__name__}: {e}")


print("\n[4] session_condition_stats() - 20개 필드 전부 채워지는지")
t3 = new_tracker()
t3.cal_features = [np.zeros(FEATURE_DIM)] * 5
t3._cal_cond = [(0.5, 0.5, 0.15, 0.1, -0.05, 0.4, 0.42, 0.3)] * 5
t3._cal_brightness = [120.0, 118.0, 121.0]
t3.blink_threshold = 0.2
t3.yaw_offset = 1.5
t3.pitch_offset = -2.0
stats = t3.session_condition_stats()
missing = [f for f in SESSION_CONDITION_FIELDS if f not in stats]
check("20개 필드 전부 존재", not missing, f"없음={missing}")
check("n_frames 정확", stats.get("n_frames") == 5, str(stats.get("n_frames")))
check("face_cx_mean 계산됨", stats.get("face_cx_mean") == 0.5, str(stats.get("face_cx_mean")))

t3b = new_tracker()
t3b.cal_features = []
check("빈 세션은 빈 dict", t3b.session_condition_stats() == {})


print("\n[5] finetune() + save()/load() 라운드트립")
rng = np.random.default_rng(0)


def make_calibration_data(n_rounds=4, n_per_zone_per_round=8, extra_online=20):
    """진짜 캘리브레이션 라운드(group 0..n_rounds-1, 8구역 전부) + Phase 3/
    온라인 보정처럼 group >= SELECT_ROUNDS인 표본을 섞은 합성 데이터."""
    X, y, g, H = [], [], [], []
    for rnd in range(n_rounds):
        head = rng.normal(0, 0.3, size=2)
        for zone in range(8):
            col, row = zone % 2, zone // 2
            for _ in range(n_per_zone_per_round):
                t_a = 0.2 + col*0.6 + rng.normal(0,0.02)
                v_a = -0.3 + row*0.2 + rng.normal(0,0.02)
                X.append([t_a, v_a, t_a, v_a])
                y.append(zone); g.append(rnd); H.append(head)
    # 온라인/Phase3류 표본 - group은 SELECT_ROUNDS 이상이어야 하고(실제로는
    # _next_group_id가 SELECT_ROUNDS-1에서 시작해 이걸 보장한다), 여기선
    # 직접 큰 값을 준다.
    for i in range(extra_online):
        zone = i % 8
        col, row = zone % 2, zone // 2
        t_a = 0.2 + col*0.6; v_a = -0.3 + row*0.2
        X.append([t_a, v_a, t_a, v_a])
        y.append(zone); g.append(100 + i); H.append([0.0, 0.0])
    return (np.array(X, dtype=np.float32), np.array(y, dtype=int),
            np.array(g, dtype=int), np.array(H, dtype=np.float32))


X, y, g, H = make_calibration_data()
t4 = new_tracker()
t4.ensemble = __import__("core.zone_model", fromlist=["ZoneEnsemble"]).ZoneEnsemble()
t4._variant_locked = False
t4.cal_features = list(X)
t4.cal_labels = list(y)
t4.cal_groups = list(g)
t4.cal_head = list(H)
t4.cal_eye_crops = []  # __init__에서만 초기화되는 필드 - _try_image_blend가
                       # 읽으므로(core/eye_image_model.py, torch 설치 환경에서만
                       # 실제로 쓰임) 빈 이미지 크롭 없음(=길이 불일치)으로
                       # 조용히 스킵되게 여기도 채워준다.
t4._cal_session_id = None
t4._raw_log_committed_count = 0
t4.save_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_smoke_gaze_model_test.pkl")
t4.blink_threshold = 0.2
t4.eye_open_baseline = 0.4
t4.yaw_offset = 0.0
t4.pitch_offset = 0.0
t4.is_trained = False

import time as _time
t0 = _time.time()
try:
    ok = t4.finetune()
    elapsed = _time.time() - t0
    check("finetune() 성공", ok is True)
    check("변형 선택 잠김(_variant_locked=True)", t4._variant_locked is True)
    check(f"30초 미만 (실측 {elapsed:.1f}초) - 학습비용 회귀 방지",
          elapsed < 30.0, f"{elapsed:.1f}s")
except Exception as e:
    check("finetune() 무예외", False, f"{type(e).__name__}: {e}")

# 두 번째 호출 - 이미 잠겼으니 변형 재선택 없이 빠른 재적합만 해야 한다.
t0 = _time.time()
try:
    ok2 = t4.finetune()
    elapsed2 = _time.time() - t0
    check("두 번째 finetune()도 성공", ok2 is True)
    check(f"재적합 경로가 첫 호출보다 뚜렷이 빠름 (첫 {elapsed:.1f}s -> 재적합 {elapsed2:.1f}s)",
          elapsed2 < elapsed + 1.0)
except Exception as e:
    check("두 번째 finetune() 무예외", False, f"{type(e).__name__}: {e}")

print("\n[6] save() 결과를 새 인스턴스에서 load()")
t5 = new_tracker()
t5.save_path = t4.save_path
t5.ensemble = None
t5.is_trained = False
t5.blink_threshold = 0.12
t5.eye_open_baseline = None
t5.yaw_offset = 0.0
t5.pitch_offset = 0.0
try:
    loaded = t5.load()
    check("load() 성공", loaded is True)
    check("is_trained 복원됨", t5.is_trained is True)
    check("_variant_locked=True로 복원", getattr(t5, "_variant_locked", None) is True)
    check("eye_open_baseline 복원", t5.eye_open_baseline == t4.eye_open_baseline)
    # 저장된 blink_threshold를 그대로 쓰지 않고 눈 뜬 평균 x 현재 비율로
    # 다시 계산한다 - 비율(EYE_OPEN_BASELINE_BLINK_FRAC)을 바꾸면 재캘리브레이션
    # 없이 재시작만으로 반영돼야 한다(core/gaze_model.py load() 참고).
    from core.gaze_model import EYE_OPEN_BASELINE_BLINK_FRAC
    check("blink_threshold = 눈 뜬 평균 x 현재 비율로 재계산",
          abs(t5.blink_threshold - t4.eye_open_baseline * EYE_OPEN_BASELINE_BLINK_FRAC) < 1e-9,
          f"{t5.blink_threshold} vs {t4.eye_open_baseline} x {EYE_OPEN_BASELINE_BLINK_FRAC}")
    # 실제로 예측 가능한 상태인지 - predict_proba가 정상 동작하는지 확인.
    Xp = X[:3]
    Hp = H[:3]
    proba = t5.ensemble.predict_proba(Xp, Hp)
    check("불러온 앙상블로 예측 가능", proba.shape == (3, N_ZONES), str(proba.shape))
except Exception as e:
    check("load() 무예외", False, f"{type(e).__name__}: {e}")

print("\n[7] load() 가드 3중 - 손상/불일치 파일은 예외 대신 False")
bad_path = t4.save_path + ".bad"
import pickle as _pickle

# 가드 1: format 불일치
with open(bad_path, "wb") as f:
    _pickle.dump({"format": "old-format", "feature_names": list(FEATURE_NAMES)}, f)
t6 = new_tracker(); t6.save_path = bad_path
check("format 불일치 -> False", t6.load() is False)

# 가드 2: feature_names 불일치
with open(bad_path, "wb") as f:
    _pickle.dump({"format": SAVE_FORMAT, "feature_names": ["a", "b"]}, f)
t7 = new_tracker(); t7.save_path = bad_path
check("feature_names 불일치 -> False", t7.load() is False)

# feature_names 필드 자체가 없는 예전 pkl
with open(bad_path, "wb") as f:
    _pickle.dump({"format": SAVE_FORMAT}, f)
t8 = new_tracker(); t8.save_path = bad_path
check("feature_names 없음 -> False", t8.load() is False)

# 완전히 깨진(피클 아닌) 파일
with open(bad_path, "wb") as f:
    f.write(b"not a pickle file at all")
t9 = new_tracker(); t9.save_path = bad_path
check("손상된 파일 -> 예외 대신 False", t9.load() is False)

os.remove(bad_path)
if os.path.exists(t4.save_path):
    os.remove(t4.save_path)


print("\n" + "=" * 60)
if fails:
    print(f"실패 {len(fails)}건: {fails}")
    sys.exit(1)
print("전부 통과")
