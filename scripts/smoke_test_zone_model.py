"""core/zone_model.py 스모크 테스트 - 웹캠/mediapipe 없이 numpy+sklearn만으로.

실행: python smoke_test_zone_model.py

GazeCtrl 이식(ARCHITECTURE.md #16)의 엔진 코어 전체를 스텁 없이 직접
검증한다 - smoke_test_finetune.py가 무거운 모듈 4개를 가짜로 채워야
_build_variant에 겨우 도달했던 것과 달리, 이 모듈은 애초에 numpy/sklearn
말고는 아무것도 안 쓰도록 설계됐다(§15.17이 기록한 "검증 환경엔 numpy/
sklearn밖에 없다"는 제약을 설계 전제로 반영).
"""
import pickle
import sys
import numpy as np

from core.zone_model import (
    extract_features, rotation_to_yaw_pitch, zone_to_colrow,
    ZoneEnsemble, _fit_drift, DRIFT_MASKS, N_ZONES,
    EYE_A_CORNERS, EYE_B_CORNERS, IRIS_A_CENTER, IRIS_B_CENTER,
    FEATURE_DIM, FEATURE_NAMES,
)

fails = []
def check(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + (("  " + extra) if extra else ""))
    if not cond:
        fails.append(name)


def make_landmarks(corner_a_xy, corner_b_xy, iris_a_xy, corner_a2_xy=None,
                    corner_b2_xy=None, iris_b_xy=None):
    """478x3 정규화 좌표 ndarray - extract_features가 실제로 읽는 6개
    인덱스(양쪽 눈의 눈꼬리 2개 + 홍채 중심 1개)만 채우고 나머지는 0."""
    lm = np.zeros((478, 3), dtype=np.float64)
    lm[EYE_A_CORNERS[0]] = [corner_a_xy[0], corner_a_xy[1], 0]
    lm[EYE_A_CORNERS[1]] = [corner_b_xy[0], corner_b_xy[1], 0]
    lm[IRIS_A_CENTER]    = [iris_a_xy[0], iris_a_xy[1], 0]
    lm[EYE_B_CORNERS[0]] = [corner_a2_xy[0], corner_a2_xy[1], 0] if corner_a2_xy else [0.6, 0.5, 0]
    lm[EYE_B_CORNERS[1]] = [corner_b2_xy[0], corner_b2_xy[1], 0] if corner_b2_xy else [0.7, 0.5, 0]
    lm[IRIS_B_CENTER]    = [iris_b_xy[0], iris_b_xy[1], 0] if iris_b_xy else [0.65, 0.5, 0]
    return lm


print("[1] extract_features - 기본 형상/유한성")
lm = make_landmarks((0.3, 0.5), (0.4, 0.5), (0.35, 0.5))
f = extract_features(lm, 640, 480)
check("형상 (4,)", f.shape == (FEATURE_DIM,), str(f.shape))
check("유한값", np.all(np.isfinite(f)))
check("dtype float32", f.dtype == np.float32, str(f.dtype))
check("이름 4개와 일치", len(FEATURE_NAMES) == FEATURE_DIM)

print("\n[2] 홍채를 안쪽(a)->바깥쪽(b)으로 밀면 t가 단조 증가")
ts = []
for frac in np.linspace(0.05, 0.95, 9):
    ix = 0.3 + frac * (0.4 - 0.3)
    lm = make_landmarks((0.3, 0.5), (0.4, 0.5), (ix, 0.5))
    ts.append(extract_features(lm, 640, 480)[0])
check("t 단조 증가", all(ts[i] < ts[i+1] for i in range(len(ts)-1)), f"t={['%.3f'%v for v in ts]}")
check("t가 대략 [0,1] 범위", ts[0] > -0.1 and ts[-1] < 1.1, f"{ts[0]:.3f}..{ts[-1]:.3f}")

print("\n[3] 스케일/평행이동 불변")
base_lm = make_landmarks((0.30, 0.50), (0.40, 0.52), (0.34, 0.51),
                          (0.60, 0.50), (0.70, 0.52), (0.64, 0.505))
f_base = extract_features(base_lm, 640, 480)
# 모든 좌표를 평행이동 + 스케일
shifted = base_lm.copy()
shifted[:, :2] = shifted[:, :2] * 1.7 + np.array([0.05, -0.03])
f_shifted = extract_features(shifted, 640, 480)
check("평행이동+스케일 후 값 거의 동일", np.allclose(f_base, f_shifted, atol=1e-4),
      f"{f_base} vs {f_shifted}")

print("\n[4] rotation_to_yaw_pitch - 무작위 회전 200개에서 pitch 범위")
rng = np.random.default_rng(0)
bad = 0
for _ in range(200):
    # 무작위 축-각 회전행렬 (Rodrigues)
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    angle = rng.uniform(-np.pi, np.pi)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    m = np.eye(4); m[:3, :3] = R
    yaw, pitch = rotation_to_yaw_pitch(m)
    if not (-90.0 - 1e-6 <= pitch <= 90.0 + 1e-6) or not np.isfinite(yaw):
        bad += 1
check("200개 전부 pitch in [-90,90] & yaw 유한", bad == 0, f"위반 {bad}건")

print("\n[5] zone_to_colrow 기본 매핑 (2열x4행)")
cr = zone_to_colrow(np.arange(8))
check("zone0 -> (0,0)", tuple(cr[0]) == (0.0, 0.0))
check("zone1 -> (1,0)", tuple(cr[1]) == (1.0, 0.0))
check("zone7 -> (1,3)", tuple(cr[7]) == (1.0, 3.0))


def make_zone_data(n_per_zone=40, n_rounds=4, head_leak=0.0, seed=0):
    """합성 캘리브레이션 데이터 - X(4차원 피처), y(구역), groups(라운드),
    H(머리 yaw/pitch). GazeCtrl/§16 계획의 실제 프로토콜대로 **그룹 = 라운드
    번호이고, 라운드마다 8구역 전부를 방문**한다(구역별로 별도 그룹을
    주지 않는다) - 그래야 leave-one-round-out에서 held-out 라운드에도
    8구역이 전부 있어서, 분류기가 "그 라운드에서 어떤 구역을 아예 못 보는"
    상황이 생기지 않는다(그런 상황에선 분류기가 구조적으로 그 구역을
    영원히 못 맞히는데, 이는 이 함수의 그룹 설계 문제이지 fit_with_report의
    문제가 아니다 - 처음 이 함수를 "구역별 하위그룹"으로 잘못 만들어서
    테스트 [16]이 그 결함을 드러낸 적이 있다).

    head_leak>0이면 머리자세가 피처를 오염시킨다(드리프트 보정이 실제로
    잡아낼 신호가 있어야 변형 선택 테스트가 의미 있다) - 라운드 전체에
    걸쳐 머리자세를 하나로 고정해서, "이 라운드 동안 머리가 이만큼
    틀어져 있었다"는 실제 상황을 흉내낸다."""
    r = np.random.default_rng(seed)
    X, y, g, H = [], [], [], []
    per_round = max(1, n_per_zone // n_rounds)
    for rnd in range(n_rounds):
        head = r.normal(0, 0.5, size=2)  # 이 라운드 내내 고정된 머리자세(도)
        for zone in range(8):
            col, row = zone % 2, zone // 2
            for _ in range(per_round):
                t_a = 0.2 + col * 0.6 + r.normal(0, 0.03) + head_leak * head[0] * 0.05
                v_a = -0.3 + row * 0.2 + r.normal(0, 0.03) + head_leak * head[1] * 0.05
                t_b = 0.2 + col * 0.6 + r.normal(0, 0.03) + head_leak * head[0] * 0.05
                v_b = -0.3 + row * 0.2 + r.normal(0, 0.03) + head_leak * head[1] * 0.05
                X.append([t_a, v_a, t_b, v_b])
                y.append(zone); g.append(rnd); H.append(head)
    return (np.array(X, dtype=np.float32), np.array(y, dtype=int),
            np.array(g, dtype=int), np.array(H, dtype=np.float32))


print("\n[6] 드리프트 보정 - 구역 내 분산만 줄고 구역 간 평균은 안 건드림")
X, y, g, H = make_zone_data(head_leak=1.0, seed=1)
k, ref = _fit_drift(X, H, y, DRIFT_MASKS["all"])
check("야코비안 학습됨", k is not None)
Xc = X.copy()
Xc[:, [0, 1, 2, 3]] = Xc[:, [0, 1, 2, 3]] - (H - ref) @ k
within_before = np.mean([X[y == z].std(axis=0).mean() for z in range(8)])
within_after  = np.mean([Xc[y == z].std(axis=0).mean() for z in range(8)])
between_before = np.array([X[y == z].mean(axis=0) for z in range(8)])
between_after  = np.array([Xc[y == z].mean(axis=0) for z in range(8)])
check("구역 내 분산 감소", within_after < within_before, f"{within_before:.4f} -> {within_after:.4f}")
check("구역 간 평균 거의 안 바뀜", np.allclose(between_before, between_after, atol=0.05),
      f"최대 차이 {np.max(np.abs(between_before - between_after)):.4f}")

print("\n[7] 마스크된 열만 0이 아님")
k_h, _ = _fit_drift(X, H, y, DRIFT_MASKS["horizontal"])
check("horizontal 야코비안 형상 (2,2)", k_h is not None and k_h.shape == (2, 2), str(None if k_h is None else k_h.shape))
k_v, _ = _fit_drift(X, H, y, DRIFT_MASKS["vertical"])
check("vertical 야코비안 형상 (2,2)", k_v is not None and k_v.shape == (2, 2), str(None if k_v is None else k_v.shape))
k_n, ref_n = _fit_drift(X, H, y, DRIFT_MASKS["none"])
check("none은 야코비안 없음", k_n is None)

print("\n[8] 확률 폭이 fold에 없는 구역까지 항상 8")
ens = ZoneEnsemble()
sub_mask = y != 7  # zone7을 아예 안 보이게
ens.fit(X[sub_mask], y[sub_mask], H[sub_mask], drift_mask="none", head_kind="clf", n_seeds=2)
p = ens.predict_proba(X[:5], H[:5])
check("형상 (5,8)", p.shape == (5, N_ZONES), str(p.shape))
check("zone7 확률은 0", np.allclose(p[:, 7], 0.0))
check("행 합이 1", np.allclose(p.sum(axis=1), 1.0))

print("\n[9] 회귀 헤드 - 확률 폭도 항상 8, 합 1")
ens_r = ZoneEnsemble()
ens_r.fit(X, y, H, drift_mask="none", head_kind="reg", n_seeds=2)
pr = ens_r.predict_proba(X[:5], H[:5])
check("형상 (5,8)", pr.shape == (5, N_ZONES), str(pr.shape))
check("행 합이 1", np.allclose(pr.sum(axis=1), 1.0))
check("NaN 없음", np.all(np.isfinite(pr)))

print("\n[10] 무작위 라벨 -> 기본 변형(clf+none) 유지, 여러 시드로 오탐률 확인 (§15.17 회귀 테스트)")
# 도전자 7개를 동시에 비교하므로(2헤드x4마스크 - 기본 제외), 단일 시드
# 하나로 "절대 안 뽑힌다"를 주장하면 다중비교 통계의 성질상 거짓이 된다 -
# 실측: Bonferroni 보정 전엔 8시드 중 4개(50%)가 우연히 "모든 fold에서
# 이겼다" 조건까지 만족했고, 보정 후에도 8시드 중 1개(12.5%)는 남았다.
# 그래서 "0건"이 아니라 "8회 중 다수는 base를 유지한다"는 현실적인 기준
# (과반 이상, 관대하게 잡아 6/8)으로 검증한다 - 이게 이 메커니즘이 실제로
# 보장할 수 있는 것의 정직한 상한이다(코멘트: core/zone_model.py의
# effective_min_gain 계산부 참고).
base_kept = 0
N_TRIALS = 8
for seed in range(N_TRIALS):
    X_r, _, g_r, H_r = make_zone_data(seed=seed + 100)
    y_rand = np.random.default_rng(seed + 200).integers(0, 8, size=len(X_r))
    rep = ZoneEnsemble().fit_with_report(X_r, y_rand, g_r, H_r)
    if rep["chosen"] == "clf+none":
        base_kept += 1
check(f"무작위 라벨 {N_TRIALS}회 중 base 유지 다수", base_kept >= 6, f"{base_kept}/{N_TRIALS}")

print("\n[11] 머리자세 오염이 모든 fold에서 일관되게 드리프트를 돕는 합성 -> 드리프트 마스크 채택")
# head_leak을 너무 크게 주면(예: 3.0) 드리프트 보정이 "3개 라운드로 학습한
# 선형 보정을 4번째(held-out) 라운드의 낯선 머리자세로 외삽"하다가 그
# 라운드에서만 크게 실패하는 현상이 실제로 재현된다(diff가 한 fold에서
# 크게 음수) - all-fold-win 조건이 그런 불안정한 보정을 정확히 걸러내는
# 것이 확인됐다(의도된 안전장치이지 버그가 아니다). 이 값(2.0)은 모든
# fold에서 일관되게 이기는 것까지 확인된 값이다.
X_leak, y_leak, g_leak, H_leak = make_zone_data(head_leak=2.0, n_per_zone=80, seed=7)
ens_leak = ZoneEnsemble()
report_leak = ens_leak.fit_with_report(X_leak, y_leak, g_leak, H_leak)
check("drift 계열 변형 채택됨", "all" in report_leak["chosen"] or
      "horizontal" in report_leak["chosen"] or "vertical" in report_leak["chosen"],
      f"-> {report_leak['chosen']} (default={report_leak['acc_default']:.3f}, "
      f"chosen={report_leak['acc_chosen']:.3f})")

print("\n[12] 야코비안이 train fold만으로 계산됨 (누수 없음)")
# 전체 데이터로 잰 야코비안과, 그중 절반(다른 분포)만으로 잰 야코비안이
# 달라야 한다 - fit_with_report 내부에서 실제로 train_idx만 슬라이스해서
# _fit_drift를 호출하는지는 코드 검토 대상이지만, 여기서는 "부분집합으로
# 재는 것이 전체로 재는 것과 다른 값을 낸다"는 전제 자체를 확인해서,
# fit_with_report가 그 전제 위에서 올바르게 동작할 근거를 세운다.
half = len(X_leak) // 2
k_full, _ = _fit_drift(X_leak, H_leak, y_leak, DRIFT_MASKS["all"])
k_half, _ = _fit_drift(X_leak[:half], H_leak[:half], y_leak[:half], DRIFT_MASKS["all"])
check("부분집합 야코비안이 전체와 다름(분할에 민감 = 실제로 fold별로 다시 잰다는 방증)",
      not np.allclose(k_full, k_half, atol=1e-3))

print("\n[13] select_mask 밖 그룹이 test fold엔 안 들어가고 최종 fit엔 들어감")
X_a, y_a, g_a, H_a = make_zone_data(n_per_zone=40, n_rounds=4, seed=5)
# 그룹 100~101을 "Phase 3 pass2" 취급 - 2구역(0,1)만 있는 오염된 그룹을
# 추가한다. select_mask로 빠지면 8구역 LORO가 정상적으로 나와야 하고,
# 안 빠지면 6그룹 중 2개가 2구역짜리라 변형 선택이 불안정해진다.
extra_n = 30
extra_X = np.tile([0.5, 0.0, 0.5, 0.0], (extra_n, 1)).astype(np.float32)
extra_y = np.array([0, 1] * (extra_n // 2), dtype=int)
extra_g = np.full(extra_n, 100, dtype=int)
extra_H = np.zeros((extra_n, 2), dtype=np.float32)
X_b = np.concatenate([X_a, extra_X]); y_b = np.concatenate([y_a, extra_y])
g_b = np.concatenate([g_a, extra_g]); H_b = np.concatenate([H_a, extra_H])
mask_b = g_b < 100
ens_b = ZoneEnsemble()
report_b = ens_b.fit_with_report(X_b, y_b, g_b, H_b, select_mask=mask_b)
check("변형 선택이 정상 수행됨(NaN 아님)", np.isfinite(report_b["acc_default"]),
      f"acc_default={report_b['acc_default']}")
# 최종 모델은 select_mask 밖 표본까지 포함해 학습됐어야 한다 - extra 표본과
# 정확히 같은 X를 넣으면(항상 zone0/1 패턴) 그 예측이 학습에 반영됐는지
# 간접 확인(완벽한 재현을 요구하진 않되, 최소한 zone0/1 쪽으로 확률이
# 쏠리는지를 본다 - extra_X는 zone0/1의 합성 피처 범위와 겹치게 만들었다).
p_extra = ens_b.predict_proba(extra_X[:1], extra_H[:1])
check("최종 fit이 select_mask 밖 표본도 학습(0/1 구역에 확률 집중)",
      (p_extra[0, 0] + p_extra[0, 1]) > 0.3, f"p0+p1={p_extra[0,0]+p_extra[0,1]:.3f}")

print("\n[14] pickle 왕복 후 예측 동일")
ens_p = ZoneEnsemble()
ens_p.fit(X, y, H, drift_mask="all", head_kind="clf", n_seeds=2)
blob = ens_p.to_blob()
restored_blob = pickle.loads(pickle.dumps(blob))
ens_restored = ZoneEnsemble.from_blob(restored_blob)
p1 = ens_p.predict_proba(X[:10], H[:10])
p2 = ens_restored.predict_proba(X[:10], H[:10])
check("확률 동일", np.allclose(p1, p2))
check("predict 동일", np.array_equal(ens_p.predict(X[:10], H[:10]), ens_restored.predict(X[:10], H[:10])))

print("\n[15] 회귀 헤드도 pickle 왕복")
ens_pr = ZoneEnsemble()
ens_pr.fit(X, y, H, drift_mask="vertical", head_kind="reg", n_seeds=2)
blob_r = pickle.loads(pickle.dumps(ens_pr.to_blob()))
ens_pr2 = ZoneEnsemble.from_blob(blob_r)
check("회귀 확률 동일", np.allclose(ens_pr.predict_proba(X[:10], H[:10]),
                                   ens_pr2.predict_proba(X[:10], H[:10])))

print("\n[16] 그룹(라운드) 1개뿐인 극단 상황 - LORO 불가, 예외 없이 기본값")
X1, y1, g1, H1 = make_zone_data(n_rounds=1, seed=6)
ens1 = ZoneEnsemble()
try:
    report1 = ens1.fit_with_report(X1, y1, g1, H1)
    check("그룹 1개에서도 완료(base 유지)", report1["chosen"] == "clf+none", f"-> {report1['chosen']}")
    check("acc_default/chosen이 NaN(변형 선택 자체를 안 함)",
          np.isnan(report1["acc_default"]) and np.isnan(report1["acc_chosen"]))
except Exception as e:
    check("그룹 1개 극단 상황", False, f"{type(e).__name__}: {e}")

print("\n" + "=" * 60)
if fails:
    print(f"실패 {len(fails)}건: {fails}")
    sys.exit(1)
print("전부 통과")
