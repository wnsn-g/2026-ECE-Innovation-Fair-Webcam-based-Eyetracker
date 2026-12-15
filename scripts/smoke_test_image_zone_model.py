"""core/eye_image_model.py 스모크 테스트 - FocusCam 스타일 이미지 기반
보조 시선 신호(PyTorch)의 크롭/학습/추론/직렬화를 웹캠 없이 검증한다.

실행: python smoke_test_image_zone_model.py

torch가 설치되어 있지 않으면 이 테스트는 (실패가 아니라) 스킵하고 exit 0으로
끝난다 - core/eye_image_model.py 자체가 torch를 선택 사항으로 설계했으므로
(모듈 최상단에서 torch를 import하지 않는다), CI/다른 개발 환경에 torch가
없어도 기존 smoke_test_zone_model.py/smoke_test_finetune.py 스위트를 깨지
않아야 한다.
"""
import sys
import time

import numpy as np

import core.eye_image_model as eim

fails = []
def check(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + (("  " + extra) if extra else ""))
    if not cond:
        fails.append(name)


print("[0] torch 가용성 확인")
if not eim.torch_available():
    print("  torch가 설치되어 있지 않습니다 - 이미지 블렌드 경로는 선택 사항이므로 "
          "스킵하고 정상 종료합니다(exit 0).")
    print("  (설치하려면: pip install torch)")
    sys.exit(0)
print("  torch 사용 가능 - 계속 진행")


def make_landmarks(w=640, h=480):
    """478x3 정규화 좌표 ndarray - crop_eye_pair가 실제로 읽는 4개 인덱스
    (양쪽 눈의 눈꼬리 2개씩)만 채우고 나머지는 화면 중앙 근처에 둔다.
    smoke_test_zone_model.py의 make_landmarks와 같은 스타일."""
    from core.zone_model import EYE_A_CORNERS, EYE_B_CORNERS
    lm = np.full((478, 3), 0.5, dtype=np.float64)
    lm[EYE_A_CORNERS[0]] = [0.30, 0.50, 0]
    lm[EYE_A_CORNERS[1]] = [0.40, 0.50, 0]
    lm[EYE_B_CORNERS[0]] = [0.60, 0.50, 0]
    lm[EYE_B_CORNERS[1]] = [0.70, 0.50, 0]
    return lm


print("\n[1] crop_eye_pair - 기본 형상/범위 (torch 불필요)")
frame = (np.random.default_rng(0).uniform(0, 255, size=(480, 640, 3))).astype(np.uint8)
lm = make_landmarks()
crop = eim.crop_eye_pair(lm, frame, 640, 480)
check("형상 (2, CROP_SIZE, CROP_SIZE)", crop.shape == (2, eim.CROP_SIZE, eim.CROP_SIZE),
      str(crop.shape))
check("dtype float32", crop.dtype == np.float32, str(crop.dtype))
check("0~1 범위", crop.min() >= 0.0 and crop.max() <= 1.0, f"{crop.min():.3f}..{crop.max():.3f}")

print("\n[2] crop_eye_pair - 랜드마크가 프레임 밖이어도 예외 없이 고정 shape")
lm_oob = make_landmarks()
from core.zone_model import EYE_A_CORNERS
lm_oob[EYE_A_CORNERS[0]] = [-5.0, -5.0, 0]  # 화면 밖으로 크게 벗어난 좌표
lm_oob[EYE_A_CORNERS[1]] = [-4.9, -5.0, 0]
try:
    crop_oob = eim.crop_eye_pair(lm_oob, frame, 640, 480)
    check("예외 없이 고정 shape 반환", crop_oob.shape == (2, eim.CROP_SIZE, eim.CROP_SIZE))
except Exception as e:
    check("랜드마크 프레임 밖 처리", False, f"{type(e).__name__}: {e}")


def make_synthetic_dataset(n_per_zone=15, n_zones=8, seed=0):
    """구역마다 밝기 패턴이 살짝 다른 합성 크롭 - 실제 눈 이미지가 아니라
    fit()/predict_proba()/직렬화 왕복이 깨지지 않는지만 확인하는 용도.
    학습이 "잘 되는지"(정확도)는 이 테스트의 관심사가 아니다 - 그건 실제
    웹캠 세션에서 core/gaze_model.py의 _try_image_blend가 판단한다."""
    rng = np.random.default_rng(seed)
    crops, labels = [], []
    for z in range(n_zones):
        base = z / n_zones
        for _ in range(n_per_zone):
            img = np.clip(base + rng.normal(0, 0.05, size=(2, eim.CROP_SIZE, eim.CROP_SIZE)), 0, 1)
            crops.append(img.astype(np.float32))
            labels.append(z)
    return np.array(crops, dtype=np.float32), np.array(labels, dtype=int)


print("\n[3] ImageZoneClassifier.fit/predict_proba - 형상/확률 합/학습 시간 예산")
crops, labels = make_synthetic_dataset(n_per_zone=15, n_zones=8, seed=1)
clf = eim.ImageZoneClassifier()
t0 = time.time()
clf.fit(crops, labels, n_zones=8)
elapsed = time.time() - t0
check("합성 120샘플 학습이 10초 미만", elapsed < 10.0, f"{elapsed:.2f}초")

proba = clf.predict_proba(crops[:10])
check("확률 형상 (10, 8)", proba.shape == (10, 8), str(proba.shape))
check("확률 합이 1에 가까움", np.allclose(proba.sum(axis=1), 1.0, atol=1e-4))
check("확률이 전부 [0,1]", bool(np.all(proba >= 0) and np.all(proba <= 1)))

print("\n[4] to_blob/from_blob 왕복 - numpy만 담고 예측 결과가 동일해야 함")
blob = clf.to_blob()
check("state_arrays가 전부 numpy(ndarray)",
      all(isinstance(v, np.ndarray) for v in blob["state_arrays"].values()),
      "torch.Tensor가 섞이면 안 됨 - core/eye_image_model.py 모듈 독스트링 참고")
import pickle
blob_roundtrip = pickle.loads(pickle.dumps(blob))
clf2 = eim.ImageZoneClassifier.from_blob(blob_roundtrip)
proba2 = clf2.predict_proba(crops[:10])
check("직렬화 왕복 후 확률 동일", np.allclose(proba, proba2, atol=1e-6))

print("\n[5] fit()이 매번 새 CNN을 만드는지(사전학습 없음 - GazeCtrl과 같은 전제)")
crops2, labels2 = make_synthetic_dataset(n_per_zone=15, n_zones=8, seed=2)
clf3 = eim.ImageZoneClassifier()
clf3.fit(crops2, labels2, n_zones=8)
proba3 = clf3.predict_proba(crops[:10])
check("다른 시드로 학습한 모델은 확률이 다름(같은 초기화가 아님)",
      not np.allclose(proba, proba3, atol=1e-3))

print("\n" + "=" * 60)
if fails:
    print(f"실패 {len(fails)}건: {fails}")
    sys.exit(1)
print("전부 통과")
