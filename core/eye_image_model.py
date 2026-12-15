"""FocusCam(Executioner501/FocusCam, TensorFlow) 스타일 이미지 기반 보조
시선 신호 - PyTorch 재구현.

FocusCam은 눈 사이 크롭 이미지를 5방향으로 분류하는 Keras CNN을 랜드마크
규칙(70%)과 블렌딩(30%)한다. TensorFlow는 이 프로젝트의 Python 3.14용
Windows 휠이 없어서(2026-09-11 확인, TF 2.21.0은 cp313까지) 대신 cp314
휠이 있는 PyTorch 2.14.0을 쓴다.

core/zone_model.py의 4차원 랜드마크 경로는 건드리지 않는다 - 완전히 별도의
선택적 신호이며, 블렌딩 채택 여부(실측으로 이겨야만 채택)는
core/gaze_model.py의 `GazeTracker._try_image_blend`가 결정한다.

torch 없이도 안 깨진다: `crop_eye_pair`는 cv2/numpy만 써서 단독 동작하고,
학습/추론 함수는 `torch_available() == False`일 때 그냥 아무 것도 안 한다.
`import torch`는 반드시 함수/메서드 내부에서만 한다 - 모듈 최상단에 두면
torch 미설치 환경에서 core/gaze_model.py import 자체가 깨지고, 스모크
테스트(numpy+sklearn만 가정 - CLAUDE.md)도 같이 깨진다.

`ImageZoneClassifier.to_blob()`은 가중치를 torch.Tensor가 아니라 numpy로
담는다 - gaze_model.pkl 전체가 pickle.load() 한 번으로 복원되므로,
torch.Tensor가 섞이면 torch 없는 환경에서 이미지 필드와 무관한 나머지
전체(앙상블 포함)까지 로드가 실패한다. numpy만 담아두면 pickle 자체는
문제없이 열리고, gaze_model.py의 load()가 "torch 없으면 이미지 필드만
무시"하는 열화를 실제로 할 수 있다.
"""
import numpy as np

from core.zone_model import EYE_A_CORNERS, EYE_B_CORNERS

# 눈 하나당 CROP_SIZE x CROP_SIZE 그레이스케일 - 세션당 300~500장으로
# 사전학습 없이 처음부터 학습하므로(ZoneEnsemble과 같은 전제) 해상도를
# 낮게 유지해 과적합/학습시간을 줄인다.
CROP_SIZE = 32
# 눈꼬리 사이 거리(eye_len) 대비 크롭 여백 비율 - 위아래 눈꺼풀/눈썹까지
# 살짝 포함되게 눈 길이의 35%를 여유로 둔다.
PAD_FRAC = 0.35

# 블렌드 가중치 - FocusCam의 OPENCV_WEIGHT=0.70/DL_WEIGHT=0.30을 시작값으로
# 채택. core/gaze_model.py의 `_try_image_blend`(fold 평가)와
# `predict_from_last`(실시간 예측) 둘 다 이 값을 써야 한다 - 어긋나면
# 실측과 실제 배포 동작이 달라지는 조용한 버그가 된다.
IMAGE_BLEND_WEIGHT = 0.3
# core/zone_model.py의 VARIANT_MIN_GAIN과 같은 값 - "모든 fold 승리" 조건도
# 그대로 재사용해서(_try_image_blend), 다중비교 잡음을 개선으로 착각하지
# 않게 한다.
IMAGE_BLEND_MIN_GAIN = 0.02
# True면 위 실측 게이트(모든 fold 승리 + MIN_GAIN)를 건너뛰고, torch만 있으면
# 매 캘리브레이션마다 이미지 모델을 학습해 무조건 블렌딩한다(사용자 요청,
# 2026-09-15). 게이트를 둔 이유는 "해가 되는 세션 방지"였지만, 실측상
# 캘리브레이션 LORO 정확도가 이미 95~100%라 이득이 구조적으로 +0.000이라
# 한 번도 채택된 적이 없었다 - 사실상 기능을 꺼버리고 있었던 셈. 실측
# 게이트로 되돌리려면 False.
IMAGE_BLEND_ALWAYS_ON = True

_TORCH_CHECKED = False
_TORCH_OK = False


def torch_available():
    """torch가 import 가능한지 한 번만 확인하고 캐시한다. import 실패 외의
    예외까지 전부 삼킨다 - 이 값으로 호출부(core/gaze_model.py)가 이미지
    경로 전체를 켜고 끄므로, 여기서 예외가 새면 그 판단 자체가 깨진다."""
    global _TORCH_CHECKED, _TORCH_OK
    if not _TORCH_CHECKED:
        _TORCH_CHECKED = True
        try:
            import torch  # noqa: F401
            _TORCH_OK = True
        except Exception:
            _TORCH_OK = False
    return _TORCH_OK


def _landmark_xy(landmarks, idx, w, h):
    """core.zone_model._landmark_xy와 같은 두 입력 형태(list-of-.x/.y 또는
    (478,3) ndarray)를 받는다 - 크롭도 같은 랜드마크 소스(core/gaze_model.py가
    이미 한 번의 detect_for_video로 얻어둔 결과)를 재사용하므로 호환을
    맞춘다."""
    if isinstance(landmarks, np.ndarray):
        x, y = float(landmarks[idx, 0]), float(landmarks[idx, 1])
    else:
        p = landmarks[idx]
        x, y = float(p.x), float(p.y)
    return x * w, y * h


def _crop_one_eye(frame_gray, landmarks, corners, w, h):
    """corners(눈꼬리 랜드마크 인덱스 쌍) 중심으로 정사각형 영역을 잘라
    CROP_SIZE x CROP_SIZE로 리사이즈한다. 프레임 경계를 벗어나면 잘린
    만큼만 가져와 결과 크기는 항상 고정이다. 영역이 아예 비면(랜드마크가
    프레임 밖) 검은 이미지를 반환한다 - 학습/추론이 항상 같은 shape을
    받게 하려는 것으로, 이런 프레임은 보통 `_get_features`의 블링크/
    랜드마크 게이트를 이미 통과 못 했을 것이다."""
    import cv2

    ax, ay = _landmark_xy(landmarks, corners[0], w, h)
    bx, by = _landmark_xy(landmarks, corners[1], w, h)
    cx, cy = (ax + bx) / 2.0, (ay + by) / 2.0
    eye_len = float(np.hypot(bx - ax, by - ay)) + 1e-6
    half = eye_len * (0.5 + PAD_FRAC)
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    crop = frame_gray[y0:y1, x0:x1]
    resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def crop_eye_pair(landmarks, frame, w, h):
    """양쪽 눈을 각각 크롭해 (2, CROP_SIZE, CROP_SIZE) float32(0~1 정규화)
    배열로 반환한다. cv2/numpy만 써서 torch 미설치 환경에서도 단독 호출
    가능하다.

    `landmarks`/`frame`/`w`/`h`는 core/gaze_model.py가 같은 프레임에서 이미
    한 번의 detect_for_video로 얻어둔 것을 그대로 받는다 - mediapipe VIDEO
    모드는 프레임당 한 번만 detect 가능하므로 이 함수는 새로 detect하지
    않는다."""
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    a = _crop_one_eye(gray, landmarks, EYE_A_CORNERS, w, h)
    b = _crop_one_eye(gray, landmarks, EYE_B_CORNERS, w, h)
    return np.stack([a, b], axis=0)  # (2, CROP_SIZE, CROP_SIZE)


# 학습 시간 예산 - finetune() 전체가 smoke_test_finetune.py 기준 30초
# 미만이어야 한다(CLAUDE.md).
MAX_EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


def _build_cnn_class():
    """conv 2개 + FC 1개짜리 얕은 CNN 클래스를 정의해 반환한다. 세션당
    300~500장으로 사전학습 없이 학습하므로(ZoneEnsemble과 같은 전제)
    파라미터 수를 작게 유지한다 - FocusCam(64x64 컬러, 5클래스)보다
    입력은 작고(32x32 그레이스케일 2채널) 출력 클래스는 많다(8구역).

    torch는 이 함수 안에서만 import한다 - 호출 전 torch_available() 확인
    필수."""
    import torch.nn as nn

    class EyeCNN(nn.Module):
        def __init__(self, n_zones):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32->16
                nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16->8
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(16 * 8 * 8, 32), nn.ReLU(), nn.Dropout(0.5),
                nn.Linear(32, n_zones),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return EyeCNN


class ImageZoneClassifier:
    """세션마다 처음부터 학습하는 이미지 기반 구역 분류기 - ZoneEnsemble처럼
    사전학습 없음(fit()마다 새 CNN 생성).

    fold 분할(leave-one-round-out)은 호출부(core/gaze_model.py의
    `_try_image_blend`)가 맡는다 - 이 클래스는 fit/predict만 한다."""

    def __init__(self):
        self.n_zones = None
        self._state_arrays = None  # numpy만 - to_blob()/from_blob() 참고
        self._state_dict_cache = None  # predict_proba가 매번 텐서 변환 안 하려고 캐시

    def fit(self, crops, y, n_zones):
        """crops: (N, 2, CROP_SIZE, CROP_SIZE) float32, y: (N,) int."""
        import torch
        import torch.nn as nn

        self.n_zones = n_zones
        EyeCNN = _build_cnn_class()
        model = EyeCNN(n_zones)
        opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        loss_fn = nn.CrossEntropyLoss()

        X = torch.from_numpy(np.asarray(crops, dtype=np.float32))
        Y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        n = len(X)

        model.train()
        for _epoch in range(MAX_EPOCHS):
            perm = torch.randperm(n)
            for i in range(0, n, BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                opt.zero_grad()
                loss = loss_fn(model(X[idx]), Y[idx])
                loss.backward()
                opt.step()
        model.eval()

        self._state_dict_cache = model.state_dict()
        self._state_arrays = {k: v.detach().cpu().numpy()
                               for k, v in self._state_dict_cache.items()}
        return self

    def predict_proba(self, crops):
        """(N, n_zones) softmax 확률. fit()/from_blob() 전에 부르면 state가
        없어 예외가 난다 - 호출부가 순서를 보장해야 한다."""
        import torch
        import torch.nn.functional as F

        if self._state_dict_cache is None:
            self._state_dict_cache = {
                k: torch.from_numpy(v) for k, v in self._state_arrays.items()
            }
        EyeCNN = _build_cnn_class()
        model = EyeCNN(self.n_zones)
        model.load_state_dict(self._state_dict_cache)
        model.eval()

        X = torch.from_numpy(np.asarray(crops, dtype=np.float32))
        with torch.no_grad():
            proba = F.softmax(model(X), dim=1)
        return proba.numpy()

    def to_blob(self):
        """pickle 가능한 순수 dict - numpy 배열만 담는다(모듈 독스트링의
        "저장 형식에 torch 객체를 넣지 않는다" 참고). torch 미설치 환경에서도
        `gaze_model.pkl` 전체의 pickle.load()가 깨지지 않게 하기 위함."""
        return {"n_zones": self.n_zones, "state_arrays": dict(self._state_arrays)}

    @classmethod
    def from_blob(cls, blob):
        """numpy 배열만 읽어들인다 - 실제 torch 텐서 변환은 predict_proba()
        호출 시점까지 미룬다(그 시점엔 호출부가 이미 torch_available()을
        확인했을 것으로 기대)."""
        obj = cls()
        obj.n_zones = blob["n_zones"]
        obj._state_arrays = dict(blob["state_arrays"])
        obj._state_dict_cache = None
        return obj
