"""GazeCtrl 이식 - 4차원 홍채 피처 + MLP 앙상블 시선추정 엔진.

`core/gaze_model.py`(`GazeTracker`)에서 MediaPipe/OpenVINO/PyQt5 의존을
걷어내고 남긴 "순수 계산" 층이다 - numpy + scikit-learn만 있으면 웹캠 없이
전부 테스트된다(`smoke_test_zone_model.py`). §15.17이 "검증 환경엔
numpy/sklearn밖에 없다"고 기록한 제약을 이 모듈은 처음부터 설계 전제로
반영한다 - `smoke_test_finetune.py`가 무거운 모듈 4개를 가짜로 채워야
`_build_variant`에 겨우 도달했던 것과 달리, 엔진 코어 전체가 스텁 없이
직접 검증된다.

## 출처
`GrzegorzOle/GazeCtrl`(MIT). ARCHITECTURE.md §15.13/§16 참고 - 4차원
피처만으로 12구역(3x4)을 해내고, 도너 자신도 세로(행) 판별이 병목
(68.5%)이었다가 머리자세 드리프트 보정으로 88.8%까지 올린 실측이 있다.
우리가 겪는 문제와 같은 축이라 이식 대상으로 골랐다.

## 이 모듈이 하지 않는 것
MediaPipe 호출, OpenVINO 추론, Kalman 스무딩(이산 라벨엔 스무딩할 궤적이
없다 - §16 계획), UI/PyQt5. 이런 것들은 `core/gaze_model.py`(어댑터)와
`main.py`의 몫이다.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

# ---------------------------------------------------------------- 피처

FEATURE_NAMES = ["irisA_t", "irisA_v", "irisB_t", "irisB_v"]
FEATURE_DIM = len(FEATURE_NAMES)

# 랜드마크 인덱스 - core/gaze_model.py의 기존 상수와 정확히 같다(GazeCtrl과도
# 같다 - 우연이 아니라 MediaPipe FaceLandmarker의 468개 기본 랜드마크 +
# refine_landmarks의 홍채 10개가 어차피 고정된 스킴이라 다른 프로젝트도
# 같은 인덱스를 쓴다). A/B는 좌/우가 아니라 "첫 번째/두 번째 눈"이라는
# 뜻으로만 쓴다 - main.py가 프레임을 좌우 반전하므로(§16 조사 결과)
# "왼쪽 눈"이라는 이름 자체가 모호하다.
EYE_A_CORNERS = (33, 133)     # 기존 LEFT_EYE_IDX[0], LEFT_EYE_IDX[8]
EYE_B_CORNERS = (362, 263)    # 기존 RIGHT_EYE_IDX[0], RIGHT_EYE_IDX[8]
IRIS_A_CENTER = 468
IRIS_B_CENTER = 473


def _landmark_xy(landmarks, idx, w, h):
    """랜드마크 객체(list of .x/.y, 정규화 좌표)와 (478,3) ndarray(정규화
    좌표) 양쪽을 받는다 - 오프라인 재현 경로(저장된 (n,478,3) 배열을 다시
    특징으로 뽑는 것, §16의 "나중 후보")가 여기 달려 있다."""
    if isinstance(landmarks, np.ndarray):
        x, y = float(landmarks[idx, 0]), float(landmarks[idx, 1])
    else:
        p = landmarks[idx]
        x, y = float(p.x), float(p.y)
    return x * w, y * h


def _eye_features(landmarks, corner_a, corner_b, iris_center, w, h):
    """한쪽 눈의 (t, v) - t는 눈꼬리 벡터 위 홍채의 위치 비율(가로),
    v는 눈꼬리 중점 대비 홍채의 세로 오프셋(세로)."""
    ax, ay = _landmark_xy(landmarks, corner_a, w, h)
    bx, by = _landmark_xy(landmarks, corner_b, w, h)
    ix, iy = _landmark_xy(landmarks, iris_center, w, h)
    ex, ey = bx - ax, by - ay
    eye_len_sq = ex * ex + ey * ey
    if eye_len_sq < 1e-9:
        return 0.5, 0.0
    # t = 홍채 중심을 눈꼬리 벡터(a->b)에 투영한 비율 - **눈길이의 제곱**으로
    # 나눈다. 도너(GazeCtrl)의 주석은 "/eye_len"이라 적혀 있지만 그건 주석
    # 오류이고 실제 코드(내적을 제곱노름으로 나눔)가 맞다 - 제곱으로 나눠야
    # 정사영 계수(0~1 범위, 안쪽 눈꼬리 근방=0·바깥쪽 근방=1)가 나온다.
    # eye_len으로만 나누면 차원이 안 맞아 값이 눈 길이에 비례해서 커진다.
    t = ((ix - ax) * ex + (iy - ay) * ey) / eye_len_sq
    eye_len = np.sqrt(eye_len_sq)
    mid_x, mid_y = (ax + bx) / 2.0, (ay + by) / 2.0
    # v = 눈꼬리 중점 대비 홍채 세로 오프셋 / 눈 길이 - **화면 좌표계의 y
    # 오프셋**이다. 눈이 기울어도(roll) 회전시키지 않는다 - 삭제 예정인
    # core/gaze_model.py의 `_iris_lid_features`는 roll 불변성을 위해 일부러
    # 눈 로컬 좌표로 회전시켰는데, 도너는 그렇게 하지 않는다. 그 차이를
    # 그대로 옮긴다(눈 로컬 v로 바꾸는 실험은 §16의 "나중 후보" - 이번
    # 이식의 일부가 아니다).
    v = (iy - mid_y) / eye_len
    return float(t), float(v)


def extract_features(landmarks, w, h):
    """(4,) float32 - [irisA_t, irisA_v, irisB_t, irisB_v].

    `landmarks`는 MediaPipe 랜드마크 리스트(정규화 좌표, `.x`/`.y` 속성)
    또는 (478,3) ndarray(정규화 좌표) 둘 다 받는다. t/v는 눈 길이로 나눠
    스케일·평행이동 불변이라 `w`/`h`는 좌표계를 통일하는 역할만 한다.

    주의: `main.py`가 프레임을 좌우 반전한다. 이 함수는 반전 여부를 모르고
    넘어온 좌표를 그대로 쓴다 - 수집과 예측이 항상 같은 반전을 거치는 한
    무해하지만, 그 반전을 "고치면" 이 피처로 학습된 기존 모델이 조용히
    무효가 된다.
    """
    t_a, v_a = _eye_features(landmarks, EYE_A_CORNERS[0], EYE_A_CORNERS[1], IRIS_A_CENTER, w, h)
    t_b, v_b = _eye_features(landmarks, EYE_B_CORNERS[0], EYE_B_CORNERS[1], IRIS_B_CENTER, w, h)
    return np.array([t_a, v_a, t_b, v_b], dtype=np.float32)


def rotation_to_yaw_pitch(matrix_4x4):
    """MediaPipe 메트릭 변환행렬 -> (yaw_deg, pitch_deg).

    `core/gaze_model.py`의 `_extract_matrix_pose`와 같은 공식
    (`atan2(-R20, hypot(R21,R22))` 형태 - branch flip이 원리적으로
    불가능하다, ARCHITECTURE.md §15.4/§15.18-1)을 쓰되 **도(度)**로
    반환한다. GazeCtrl 원본은 라디안을 쓰는데, 우리는 도를 유지해야
    `session_log.csv`에 이미 쌓인 `yaw_offset`/`pitch_offset`(전부 도
    단위)과 단위가 안 어긋난다 - 드리프트 보정의 `lstsq`는 단위에 무관
    하므로(선형 스케일링일 뿐) 도/라디안 어느 쪽을 써도 보정 자체의
    정확도엔 차이가 없다.
    """
    m = np.asarray(matrix_4x4, dtype=np.float64).reshape(4, 4)
    r = m[:3, :3]
    yaw   = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    pitch = np.degrees(np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2])))
    return float(yaw), float(pitch)


# ---------------------------------------------------------------- 상수

N_COLS, N_ROWS = 2, 4
N_ZONES = N_COLS * N_ROWS
ENSEMBLE_SEEDS = 5          # 최종(배포) 모델의 시드 수
FAST_ENSEMBLE_SEEDS = 2     # 변형 채점(LORO 8변형)에 쓰는 축소 시드 수
MLP_HIDDEN = (24, 16)
REGRESSOR_SIGMA = 0.45

# 변형 채점을 GazeCtrl 기본값(max_iter=2000, tol=기본 1e-4) 그대로 8번 x
# fold 수만큼 돌리면 캘리브레이션 1회에 4분이 "재학습 중" 화면으로 날아간다
# (실측 표 - ARCHITECTURE.md §16 학습 비용 실측 참고). tol을 완화하고
# 시드를 줄여서 채점만 가볍게 하고, 채택된 구성으로 최종 모델을 학습할
# 때만 GazeCtrl 기본값(느리지만 한 번만 돈다)을 쓴다. early_stopping은
# 캘리브레이션 규모(수백 샘플)에서 검증셋이 너무 작아 학습이 무너지는 게
# 실측됐으므로(train acc 0.671까지 붕괴) 쓰지 않는다.
FAST_TOL = 1e-3

# 지금 방식(head="clf", drift_mask="none")을 항상 후보에 넣고, 모든 fold에서
# 이겨야만 그리고 평균 이득이 이 값 이상이어야만 다른 변형으로 갈아탄다.
# GazeCtrl은 평균 이득만 보는데, 우리는 §15.17에서 무작위 라벨에 대해
# ordinal 변형이 +0.030으로(=이 값을 넘겨서) 채택되는 걸 실측으로 확인했다
# - "모든 fold에서 이겨야 한다"는 조건을 반드시 추가로 요구하는 이유다.
VARIANT_MIN_GAIN = 0.02

# 변형 채점은 구역 정답률이 아니라 연속 좌표 거리(구역 칸 단위)로 한다 -
# 8구역 정답률은 캘리브레이션 표본에서 reg 변형 전부가 1.000으로 천장에
# 닿아 변형 간 비교가 불가능했다. 거리 기준에서의 최소 이득(칸 단위)이
# 이 값이고, 위 VARIANT_MIN_GAIN과 같은 방식으로 sqrt(도전자 수)만큼
# 올려서 쓴다. 가로·세로 오차는 보고용이다.
VARIANT_MIN_DIST_GAIN = 0.03
# "모든 fold에서 이겨야 한다" 조건의 거리 버전 허용치(칸 단위). 정답률은
# 이미 완벽한 fold끼리 정확히 동점(1.0 대 1.0)이 되지만 거리는 소수점
# 잡음이 남아서, 이만큼까지 지는 건 동점으로 본다.
VARIANT_FOLD_TIE_TOL = 0.02

# 드리프트 보정을 적용할 피처 컬럼의 마스크 4종. "horizontal"/"vertical"은
# t(가로)/v(세로) 계열에 대응한다(§16 계획의 "가로 `t`만/세로 `v`만").
DRIFT_MASKS = {
    "none":       (),
    "horizontal": (0, 2),   # irisA_t, irisB_t
    "vertical":   (1, 3),   # irisA_v, irisB_v
    "all":        (0, 1, 2, 3),
}


def zone_to_colrow(zones):
    """구역 번호 -> (col, row). 2열 x 4행이라 col = z % 2, row = z // 2."""
    z = np.asarray(zones, dtype=int)
    return np.column_stack([z % N_COLS, z // N_COLS]).astype(float)


def _mlp_classifier(seed, fast):
    return MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, random_state=seed,
                          max_iter=2000, tol=(FAST_TOL if fast else 1e-4))


def _mlp_regressor(seed, fast):
    return MLPRegressor(hidden_layer_sizes=MLP_HIDDEN, random_state=seed,
                         max_iter=2000, tol=(FAST_TOL if fast else 1e-4))


def _fit_drift(X, H, y, mask):
    """구역 내부 잔차만으로 head-pose -> feature[mask] 선형 야코비안을
    추정한다. 구역별로 `X[:, mask]`와 `H`에서 각자의 평균을 뺀 뒤 최소제곱을
    풀어서, 구역 사이를 가르는 신호(=지키고 싶은 판별 정보)가 보정량 계산에
    섞이지 않는다 - `core/variants.py`의 `HeadDriftCorrector`(삭제 예정,
    §15.18)와 같은 원리를 마스크 4종으로 일반화해 여기 흡수했다.

    표본이 2개 미만인 구역은 중심화 자체가 무의미하므로(자기 평균을 빼면
    정확히 0) 최소제곱에서 제외한다 - 남겨두면 그 행의 구역 간 오프셋이
    그대로 섞여 이 기법의 전제를 위반한다(§15.18에서 실제로 고친 구멍).

    **호출부가 train fold만으로 불러야 한다** - 이 함수 자체는 넘겨받은
    데이터를 그대로 쓸 뿐 분할을 모른다. `ZoneEnsemble.fit_with_report()`가
    이 계약을 지킨다.

    반환: `(k, ref)` - `k`는 `None`이면 보정 없음, 아니면 `(2, len(mask))`
    형상. `ref`는 예측 시 뺄 머리자세 기준점(`H.mean(axis=0)`)이고 `mask`가
    비어 있어도(즉 `k is None`이어도) 항상 계산해 돌려준다.
    """
    ref = H.mean(axis=0) if len(H) else np.zeros(2)
    if not mask:
        return None, ref
    mask = list(mask)
    Xc = X[:, mask].copy()
    Hc = H.copy()
    usable = np.zeros(len(y), dtype=bool)
    for z in np.unique(y):
        m = y == z
        if m.sum() < 2:
            continue
        Xc[m] -= X[m][:, mask].mean(axis=0)
        Hc[m] -= H[m].mean(axis=0)
        usable |= m
    if usable.sum() < 2:
        return None, ref
    Xc, Hc = Xc[usable], Hc[usable]
    if not np.all(np.std(Hc, axis=0) > 1e-9):
        return None, ref
    try:
        k, *_ = np.linalg.lstsq(Hc, Xc, rcond=None)
    except np.linalg.LinAlgError:
        return None, ref
    if not np.all(np.isfinite(k)):
        return None, ref
    return k, ref


class ZoneEnsemble:
    """분류(MLP 5시드 앙상블) 또는 회귀(MLP 앙상블 -> 연속 (col,row) ->
    구역 중심에 가우시안 커널로 확률화) 헤드 + 선택적 머리자세 드리프트
    보정을 하나로 감싼 추정기.

    핵심 설계는 `fit_with_report()`다 - 2헤드 x 4드리프트마스크 = 8변형을
    leave-one-round-out(`groups`=라운드 번호)으로 채점해서, 지금 방식
    (`clf`+`none`)을 항상 후보에 넣고 **모든 fold에서 이겼고 평균 이득이
    `VARIANT_MIN_GAIN` 이상**인 변형만 채택한다(`core/gaze_model.py`의
    `_select_variant`가 §15.17에서 이미 검증한 것과 같은 규칙 - 평균
    이득만 보면 무작위 라벨에서도 변형이 채택되는 걸 실측으로 확인했다).
    """

    def __init__(self):
        self.head_kind = None       # "clf" | "reg"
        self.drift_mask = None      # DRIFT_MASKS의 키
        self.models = []            # 시드별 학습된 MLP 리스트
        self.scaler = None          # head_kind=="reg"일 때만(StandardScaler)
        self.drift_k = None         # (2, len(mask)) 야코비안, None=보정 없음
        self.drift_ref = None       # (2,) 예측 시 뺄 머리자세 기준점
        self.acc_default = None     # 기본 변형(clf+none) LORO 평균 - 비편향
        self.acc_chosen  = None     # 채택된 변형의 LORO 평균 - 8개 중 max, 낙관 편향

    # ---------------------------------------------------------- 내부

    def _apply_drift(self, X, H):
        if self.drift_k is None or not DRIFT_MASKS.get(self.drift_mask):
            return X
        mask = list(DRIFT_MASKS[self.drift_mask])
        Xc = X.copy()
        dH = H - self.drift_ref
        Xc[:, mask] = Xc[:, mask] - dH @ self.drift_k
        return Xc

    @staticmethod
    def _fit_head(kind, X, y, n_seeds, fast):
        if kind == "clf":
            models = [_mlp_classifier(s, fast).fit(X, y) for s in range(n_seeds)]
            return models, None
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        colrow = zone_to_colrow(y)
        models = [_mlp_regressor(s, fast).fit(Xs, colrow) for s in range(n_seeds)]
        return models, scaler

    @staticmethod
    def _predict_proba_with(kind, models, scaler, X):
        if kind == "clf":
            probs = np.mean([m.predict_proba(X) for m in models], axis=0)
            classes = models[0].classes_
            full = np.zeros((len(X), N_ZONES))
            full[:, classes] = probs
            return full
        Xs = scaler.transform(X)
        colrow_pred = np.mean([m.predict(Xs) for m in models], axis=0)
        centers = zone_to_colrow(np.arange(N_ZONES))
        d2 = ((colrow_pred[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-d2 / (2.0 * REGRESSOR_SIGMA ** 2))
        s = w.sum(axis=1, keepdims=True)
        bad = (s <= 0) | ~np.isfinite(s)
        w = np.where(bad, 1.0, w)
        s = np.where(bad, w.shape[1], s)
        return w / s

    @staticmethod
    def _predict_colrow_with(kind, models, scaler, X):
        """연속 (col, row) 예측 - reg는 회귀 출력 그대로, clf는 확률로 가중한
        기대 좌표. 둘 다 같은 칸 단위라 변형 채점에서 거리로 바로 비교된다."""
        if kind == "clf":
            proba = ZoneEnsemble._predict_proba_with(kind, models, scaler, X)
            return proba @ zone_to_colrow(np.arange(N_ZONES))
        Xs = scaler.transform(X)
        return np.mean([m.predict(Xs) for m in models], axis=0)

    # ---------------------------------------------------------- 공개 API

    def fit_with_report(self, X, y, groups, H, select_mask=None,
                         fast_seeds=FAST_ENSEMBLE_SEEDS, final_seeds=ENSEMBLE_SEEDS):
        """전체 학습 + 변형 선택(LORO) + 보고서.

        `select_mask`: `True`인 표본만 변형 선택의 fold 구성에 쓴다 - Phase 3
        pass 2가 기준 미달 구역만 재측정한 표본을 그대로 넣으면 2구역짜리
        fold가 나와 변형 선택이 오염되므로(§16 계획), 그 표본은 fold에서
        빼고 **최종 학습에는 넣는다**. `None`이면 전부 사용.

        반환하는 `report` dict의 `acc_default`/`acc_chosen`은 어느 쪽도
        "이 시스템의 정확도"로 인용하지 않는다 - `acc_default`는 채택
        여부와 무관한 기본 변형의 비편향 LORO 평균이고, `acc_chosen`은
        8개 중 최댓값이라 낙관 편향이 있다. 실제 정확도는 Phase 3 방문
        단위 채점의 몫이다(ARCHITECTURE.md §15.15/§15.19).
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        groups = np.asarray(groups, dtype=int)
        H = np.asarray(H, dtype=np.float32)
        if H.ndim == 1:
            H = H.reshape(-1, 1) if len(H) else H.reshape(0, 2)
        mask = np.ones(len(y), dtype=bool) if select_mask is None else np.asarray(select_mask, dtype=bool)

        Xs, ys, gs, Hs = X[mask], y[mask], groups[mask], H[mask]
        uniq_groups = np.unique(gs) if len(gs) else np.array([])

        variant_keys = [(head, dm) for head in ("clf", "reg") for dm in DRIFT_MASKS]
        default_key = ("clf", "none")
        fold_scores = {}    # 구역 정답률(보고·CSV용)
        fold_dist = {}      # 연속 좌표 거리(칸 단위, 작을수록 좋음) - 변형 선택 기준
        fold_col = {}       # 가로(열) 오차
        fold_row = {}       # 세로(행) 오차
        zone_stats = {}     # 변형별 구역 집계: (적중 수, 표본 수, 거리 합) 각 (N_ZONES,)

        if len(uniq_groups) >= 2:
            splits = list(GroupKFold(n_splits=len(uniq_groups)).split(Xs, ys, groups=gs))
            for head, dm in variant_keys:
                accs, dists, col_errs, row_errs = [], [], [], []
                z_hit, z_n, z_dist = np.zeros(N_ZONES), np.zeros(N_ZONES), np.zeros(N_ZONES)
                for train_idx, test_idx in splits:
                    X_tr, y_tr, H_tr = Xs[train_idx], ys[train_idx], Hs[train_idx]
                    X_te, y_te, H_te = Xs[test_idx], ys[test_idx], Hs[test_idx]
                    if len(np.unique(y_tr)) < 2:
                        for lst in (accs, dists, col_errs, row_errs):
                            lst.append(np.nan)
                        continue
                    k, ref = _fit_drift(X_tr, H_tr, y_tr, DRIFT_MASKS[dm])
                    X_tr_d, X_te_d = X_tr.copy(), X_te.copy()
                    if k is not None:
                        cols = list(DRIFT_MASKS[dm])
                        X_tr_d[:, cols] = X_tr_d[:, cols] - (H_tr - ref) @ k
                        X_te_d[:, cols] = X_te_d[:, cols] - (H_te - ref) @ k
                    models, scaler = self._fit_head(head, X_tr_d, y_tr, fast_seeds, fast=True)
                    proba = self._predict_proba_with(head, models, scaler, X_te_d)
                    hit = proba.argmax(axis=1) == y_te
                    accs.append(float(hit.mean()))
                    err = np.abs(self._predict_colrow_with(head, models, scaler, X_te_d)
                                 - zone_to_colrow(y_te))
                    dist = np.hypot(err[:, 0], err[:, 1])
                    dists.append(float(dist.mean()))
                    col_errs.append(float(err[:, 0].mean()))
                    row_errs.append(float(err[:, 1].mean()))
                    np.add.at(z_hit, y_te, hit)
                    np.add.at(z_n, y_te, 1)
                    np.add.at(z_dist, y_te, dist)
                key = (head, dm)
                fold_scores[key] = np.array(accs)
                fold_dist[key] = np.array(dists)
                fold_col[key] = np.array(col_errs)
                fold_row[key] = np.array(row_errs)
                zone_stats[key] = (z_hit, z_n, z_dist)

            default_accs = fold_scores[default_key]
            acc_default = float(np.nanmean(default_accs))

            # 도전자가 7개(2헤드 x 4마스크 - 기본 제외)라, 각각을 독립적으로
            # VARIANT_MIN_GAIN 하나로만 판정하면 "적어도 하나가 우연히
            # 통과할" 가족단위 확률이 원래 목표보다 훨씬 커진다(다중비교
            # 문제) - 무작위 라벨 스모크 테스트로 실측: 보정 없이 8시드 중
            # 4개(50%)가 "모든 fold에서 이겼다"는 조건까지 우연히 만족했다.
            # sqrt(도전자 수)만큼 기준을 올리는 Bonferroni 스타일 보정으로
            # 8시드 중 1개(12.5%)까지 줄었다 - 완전히 없어지진 않는다(진짜
            # 신호와 우연한 잡음이 이 표본 규모에서 크기가 겹칠 수 있다,
            # smoke_test_zone_model.py [10] 참고). 이 잔여 위험은 받아들인다
            # - 최악의 경우가 "약간 다르게 편향된 그럴듯한 모델을 고른다"
            # 정도이지(§15.15/§15.19처럼 측정 자체가 안 되는 문제와 달리),
            # all-fold-win 조건이 이미 "일부 fold에서 극단적으로 실패하는"
            # 위험한 변형(예: 3개 라운드로 학습한 드리프트 보정이 4번째
            # 라운드의 낯선 머리자세에 잘못 외삽하는 경우)은 확실히 걸러낸다.
            # 판정은 거리 기준이다(VARIANT_MIN_DIST_GAIN 주석 참고) - 이득 =
            # 기본 변형 거리 - 도전자 거리(양수면 도전자가 더 가깝다).
            n_challengers = max(1, len(fold_dist) - 1)
            effective_min_gain = VARIANT_MIN_DIST_GAIN * np.sqrt(n_challengers)
            default_dist = fold_dist[default_key]

            best_key, best_gain = default_key, 0.0
            for key, dists in fold_dist.items():
                if key == default_key:
                    continue
                valid = ~np.isnan(dists) & ~np.isnan(default_dist)
                if valid.sum() < 2:
                    continue
                diff = default_dist[valid] - dists[valid]
                gain = float(diff.mean())
                if gain >= effective_min_gain and np.all(diff >= -VARIANT_FOLD_TIE_TOL) and gain > best_gain:
                    best_key, best_gain = key, gain
            chosen_head, chosen_mask = best_key
            acc_chosen = float(np.nanmean(fold_scores[best_key]))
        else:
            # 라운드가 2개 미만이면 leave-one-round-out 자체가 안 되므로
            # 기본 변형으로 고정한다.
            chosen_head, chosen_mask = default_key
            acc_default = acc_chosen = float("nan")

        # 최종 학습 - select_mask 밖까지 포함한 전체 데이터, 채택된 변형,
        # 정식 시드 수(final_seeds). select_mask는 fold 구성에서만 썼다.
        k, ref = _fit_drift(X, H, y, DRIFT_MASKS[chosen_mask])
        X_d = X.copy()
        if k is not None:
            cols = list(DRIFT_MASKS[chosen_mask])
            X_d[:, cols] = X_d[:, cols] - (H - ref) @ k
        models, scaler = self._fit_head(chosen_head, X_d, y, final_seeds, fast=False)

        self.head_kind, self.drift_mask = chosen_head, chosen_mask
        self.drift_k, self.drift_ref = k, ref
        self.models, self.scaler = models, scaler
        self.acc_default, self.acc_chosen = acc_default, acc_chosen

        return {
            "chosen": f"{chosen_head}+{chosen_mask}",
            "acc_default": acc_default,
            "acc_chosen": acc_chosen,
            "fold_scores": {f"{h}+{m}": v.tolist() for (h, m), v in fold_scores.items()},
            "fold_dist": {f"{h}+{m}": v.tolist() for (h, m), v in fold_dist.items()},
            "fold_col_err": {f"{h}+{m}": v.tolist() for (h, m), v in fold_col.items()},
            "fold_row_err": {f"{h}+{m}": v.tolist() for (h, m), v in fold_row.items()},
            # 구역별: 정답률, 평균 거리 (표본 없는 구역은 nan)
            "zone_acc": {f"{h}+{m}": np.where(n > 0, hit / np.maximum(n, 1), np.nan).tolist()
                         for (h, m), (hit, n, _) in zone_stats.items()},
            "zone_dist": {f"{h}+{m}": np.where(n > 0, d / np.maximum(n, 1), np.nan).tolist()
                          for (h, m), (_, n, d) in zone_stats.items()},
        }

    def fit(self, X, y, H=None, drift_mask="none", head_kind="clf", n_seeds=ENSEMBLE_SEEDS):
        """변형 선택 없이 지정한 구성으로 바로 학습한다 - 구성을 고정하고
        싶은 테스트, 또는 (나중에 필요해지면) 가벼운 재적합 경로용."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        H = np.zeros((len(y), 2), dtype=np.float32) if H is None else np.asarray(H, dtype=np.float32)
        k, ref = _fit_drift(X, H, y, DRIFT_MASKS[drift_mask])
        X_d = X.copy()
        if k is not None:
            cols = list(DRIFT_MASKS[drift_mask])
            X_d[:, cols] = X_d[:, cols] - (H - ref) @ k
        models, scaler = self._fit_head(head_kind, X_d, y, n_seeds, fast=False)
        self.head_kind, self.drift_mask = head_kind, drift_mask
        self.drift_k, self.drift_ref = k, ref
        self.models, self.scaler = models, scaler
        return self

    def predict_proba(self, X, H=None):
        X = np.asarray(X, dtype=np.float32)
        H = np.zeros((len(X), 2), dtype=np.float32) if H is None else np.asarray(H, dtype=np.float32)
        return self._predict_proba_with(self.head_kind, self.models, self.scaler, self._apply_drift(X, H))

    def predict(self, X, H=None):
        return self.predict_proba(X, H).argmax(axis=1)

    def to_blob(self):
        """pickle 가능한 순수 dict - `core/gaze_model.py`의 `save()`가
        그대로 pkl에 넣는다."""
        return {
            "head_kind": self.head_kind, "drift_mask": self.drift_mask,
            "models": self.models, "scaler": self.scaler,
            "drift_k": self.drift_k, "drift_ref": self.drift_ref,
            "acc_default": self.acc_default, "acc_chosen": self.acc_chosen,
        }

    @classmethod
    def from_blob(cls, blob):
        e = cls()
        e.head_kind = blob["head_kind"]
        e.drift_mask = blob["drift_mask"]
        e.models = blob["models"]
        e.scaler = blob["scaler"]
        e.drift_k = blob["drift_k"]
        e.drift_ref = blob["drift_ref"]
        e.acc_default = blob.get("acc_default")
        e.acc_chosen = blob.get("acc_chosen")
        return e
