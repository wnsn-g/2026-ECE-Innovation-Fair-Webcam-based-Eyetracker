import csv
import os
from datetime import datetime

from config import BASE_DIR

# 상대 경로는 cwd 기준이라 다른 폴더에서 실행하면(VS Code 등) 로그가 엉뚱한 곳에 생긴다 -
# config.BASE_DIR(프로젝트 루트)/logs 기준으로 고정한다.
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_PATH = os.path.join(LOG_DIR, "accuracy_log.csv")
FIELDS = ["timestamp", "event", "n_samples", "model", "cv_acc", "test_acc",
          "verify_correct", "verify_total", "verify_acc"]

CONFUSION_LOG_PATH = os.path.join(LOG_DIR, "confusion_log.csv")
CONFUSION_FIELDS = ["timestamp", "true_zone", "true_zone_name",
                     "pred_zone", "pred_zone_name", "count"]

BLINK_LOG_PATH = os.path.join(LOG_DIR, "blink_log.csv")
BLINK_FIELDS = ["timestamp", "ratio", "threshold", "left_ratio", "right_ratio"]

# Phase 3(cal_verify)는 매 프레임 정답 구역을 이미 알고 있어 판단 보류 임계값을
# 실측으로 정할 수 있다 - 정답/오답 여부까지 같이 남겨 "맞았을 때"와 "틀렸을 때"
# 확신도 분포를 비교해 경계값을 고른다.
CONFIDENCE_LOG_PATH = os.path.join(LOG_DIR, "confidence_log.csv")
CONFIDENCE_FIELDS = ["timestamp", "true_zone", "true_zone_name",
                      "pred_zone", "pred_zone_name", "confidence", "correct"]


def log_blink_removal(left_ratio, right_ratio, threshold):
    """blink_threshold 밑이라 버려진 프레임 기록 - 실제로 어느 정도 비율에서
    걸리는지 사후 확인용(블링크 필터링이 제대로 작동하는지 검증)."""
    write_header = not os.path.exists(BLINK_LOG_PATH)
    with open(BLINK_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BLINK_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "ratio": f"{min(left_ratio, right_ratio):.4f}",
            "threshold": f"{threshold:.4f}",
            "left_ratio": f"{left_ratio:.4f}",
            "right_ratio": f"{right_ratio:.4f}",
        })


CAL_SUMMARY_PATH = os.path.join(BASE_DIR, "calibration_summary.csv")
# (2026-09-05, GazeCtrl 이식 Phase 2) 예전엔 18차원 피처 목록을 여기 손으로 복제해뒀는데,
# 그게 실제 사고(커밋 031fd3b - 조립 순서를 바꾸고 이 목록을 안 고쳐서 길이는 같은데
# 의미가 밀렸음)의 근본 원인이었다. 이제 core.zone_model.FEATURE_NAMES를 **참조**해서
# core/zone_model.py를 고치면 자동으로 같이 바뀐다(smoke_test_finetune.py가 `is` 동일성으로 고정).
from core.zone_model import FEATURE_NAMES as CAL_SUMMARY_FEATURE_NAMES  # noqa: E402

# _d4 접미사 = 4차원(GazeCtrl 이식) 스키마. 헤더는 파일 없을 때만 쓰므로, 예전
# 12/15/18차원 행이 섞인 calibration_data.csv에 이어붙이면 헤더-데이터가 어긋난다
# (§15.16의 그 버그를 반복하지 않으려 파일명 자체를 바꿨다).
RAW_CAL_DATA_PATH = os.path.join(BASE_DIR, "calibration_data_d4.csv")


def log_retrain(n_samples, model, cv_acc, test_acc):
    _append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event": "retrain",
        "n_samples": n_samples,
        "model": model,
        "cv_acc": f"{cv_acc:.4f}",
        "test_acc": f"{test_acc:.4f}",
        "verify_correct": "",
        "verify_total": "",
        "verify_acc": "",
    })


IMAGE_BLEND_LOG_PATH = os.path.join(LOG_DIR, "image_blend_log.csv")
IMAGE_BLEND_FIELDS = ["timestamp", "accepted", "landmark_acc", "blend_acc", "gain"]


def log_image_blend_decision(accepted, landmark_acc, blend_acc, gain):
    """세션마다 이미지 기반 보조 신호(core/eye_image_model.py, FocusCam 스타일
    PyTorch CNN 블렌드) 채택 여부를 기록한다 - "실측으로 이기면만 쓴다" 원칙이
    몇 세션에서 이겼는지 추적용."""
    write_header = not os.path.exists(IMAGE_BLEND_LOG_PATH)
    with open(IMAGE_BLEND_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=IMAGE_BLEND_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "accepted": int(accepted),
            "landmark_acc": f"{landmark_acc:.4f}",
            "blend_acc": f"{blend_acc:.4f}",
            "gain": f"{gain:+.4f}",
        })


def log_verify_session(correct, total):
    if total == 0:
        return
    _append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event": "verify_session",
        "n_samples": "",
        "model": "",
        "cv_acc": "",
        "test_acc": "",
        "verify_correct": correct,
        "verify_total": total,
        "verify_acc": f"{correct / total:.4f}",
    })


# 세션 하나(캘리브레이션 + Phase 3 검증)의 촬영 조건과 정확도를 한 줄에 남긴다.
# accuracy_log.csv는 정확도만 남겨 "이 세션은 왜 나빴나"를 답할 수 없었다 - 실측상
# 세션 간 편차가 크고(67세션 평균 52%, 표준편차 28%p), cv_acc는 실제 정확도와
# 거의 무관했다(r=-0.11). 그래서 자세/조명 조건을 같은 행에 붙여 조건별 비교가
# 가능하게 한다. 기존 형식을 건드리면 plot_accuracy.py가 깨지므로 별도 파일로 둔다.
SESSION_LOG_PATH = os.path.join(LOG_DIR, "session_log.csv")
SESSION_CONDITION_FIELDS = [
    "n_frames",
    "brightness_mean", "brightness_std",     # 조명 - 밝기와 그 변동
    "eye_dist_mean", "eye_dist_std",         # 카메라와의 거리, 그 흔들림
    "face_cx_mean", "face_cx_std",           # 화면 대비 얼굴 좌우 위치/흔들림
    "face_cy_mean", "face_cy_std",           # 상하 위치/흔들림
    "yaw_norm_mean", "yaw_norm_std",         # 머리 좌우 회전과 그 안정성
    "pitch_norm_mean", "pitch_norm_std",     # 머리 상하 회전과 그 안정성
    "left_ratio_mean", "left_ratio_std",     # 눈 크기(졸림/찡그림)와 변동
    "right_ratio_mean", "right_ratio_std",
    "blink_threshold", "yaw_offset", "pitch_offset",  # Phase 0에서 잡은 기준값
]
SESSION_FIELDS = (["timestamp", "session_id", "verify_correct", "verify_total", "verify_acc"]
                   + SESSION_CONDITION_FIELDS)


def log_session_conditions(session_id, correct, total, stats):
    """Phase 3 검증 결과와 그 세션의 촬영 조건을 session_log.csv에 한 줄로
    남긴다. stats는 GazeTracker.session_condition_stats()의 반환값."""
    if total == 0:
        return
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id or "",
        "verify_correct": correct,
        "verify_total": total,
        "verify_acc": f"{correct / total:.4f}",
    }
    for name in SESSION_CONDITION_FIELDS:
        v = (stats or {}).get(name)
        row[name] = "" if v is None else (v if isinstance(v, int) else f"{v:.4f}")
    write_header = not os.path.exists(SESSION_LOG_PATH)
    with open(SESSION_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SESSION_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def log_calibration_summary(X, y, zone_names):
    """finetune()에 실제로 들어간 원본 캘리브레이션 데이터(X: 특징 배열, y: 구역
    라벨 배열)를 구역별로 요약해 calibration_summary.csv에 남긴다. 매번 덮어쓴다 -
    캘리브레이션 데이터는 세션 한정(새 캘리브레이션 시작 시 초기화)이라 "가장 최근
    학습에 쓰인 데이터"의 스냅샷만 의미가 있다."""
    with open(CAL_SUMMARY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["zone", "zone_name", "n_samples"]
            + [f"{name}_mean" for name in CAL_SUMMARY_FEATURE_NAMES]
            + [f"{name}_std" for name in CAL_SUMMARY_FEATURE_NAMES]
        )
        for zone in range(len(zone_names)):
            mask = y == zone
            n = int(mask.sum())
            if n == 0:
                writer.writerow([zone, zone_names[zone], 0] +
                                 [""] * (len(CAL_SUMMARY_FEATURE_NAMES) * 2))
                continue
            means = X[mask].mean(axis=0)
            stds  = X[mask].std(axis=0)
            writer.writerow(
                [zone, zone_names[zone], n]
                + [f"{v:.4f}" for v in means]
                + [f"{v:.4f}" for v in stds]
            )


def log_raw_calibration_samples(session_id, X, y, groups, zone_names, start_idx):
    """원본 캘리브레이션 특징벡터(X)와 정답 구역(y)을 프레임 단위로
    calibration_data.csv에 이어붙인다(append) - gaze_model.pkl은 학습된 가중치만
    저장하고 원본은 세션 종료 시 버려지는데, "여러 세션을 풀링하면 기본 모델
    정확도가 더 나은지" 나중에 비교하려면 원본이 세션을 넘어 남아있어야 한다.

    finetune()은 한 세션 안에서도 여러 번 불린다(Phase 1 종료 시, Phase 3 세트
    경계마다, 재캘리브레이션 등) - 매번 self.cal_features 전체를 다시 쓰면 앞부분
    샘플이 중복 기록된다. start_idx(이미 기록한 개수)부터만 새로 기록해 중복을
    막는다. session_id는 한 캘리브레이션 시도 내내 동일한 값이라, 나중에 어떤
    행이 같은 시도에서 나왔는지 구분할 수 있다."""
    new_X = X[start_idx:]
    if len(new_X) == 0:
        return
    new_y = y[start_idx:]
    new_groups = groups[start_idx:]
    write_header = not os.path.exists(RAW_CAL_DATA_PATH)
    ts = datetime.now().isoformat(timespec="milliseconds")
    with open(RAW_CAL_DATA_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["timestamp", "session_id", "group", "zone", "zone_name"]
                + CAL_SUMMARY_FEATURE_NAMES
            )
        for feat, label, group in zip(new_X, new_y, new_groups):
            writer.writerow(
                [ts, session_id, int(group), int(label), zone_names[int(label)]]
                + [f"{v:.6f}" for v in feat]
            )


def _append(row):
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def log_confusion_matrix(confusion, zone_names):
    """confusion: {true_zone: {pred_zone: count}} — 세션당 한 번, 0이 아닌 칸만 기록.
    zone_names: 구역 인덱스 -> 사람이 읽을 이름 (예: "좌상단") 리스트."""
    if not confusion:
        return
    ts = datetime.now().isoformat(timespec="seconds")
    write_header = not os.path.exists(CONFUSION_LOG_PATH)
    with open(CONFUSION_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CONFUSION_FIELDS)
        if write_header:
            writer.writeheader()
        for true_zone in sorted(confusion):
            for pred_zone, count in sorted(confusion[true_zone].items()):
                writer.writerow({
                    "timestamp": ts,
                    "true_zone": true_zone,
                    "true_zone_name": zone_names[true_zone],
                    "pred_zone": pred_zone,
                    "pred_zone_name": zone_names[pred_zone],
                    "count": count,
                })


def log_confidence_sample(true_zone, pred_zone, confidence, zone_names):
    """Phase 3(cal_verify)에서 프레임마다 호출 - 그 순간의 확신도와 정답/오답
    여부를 그대로 남긴다. pred_zone이 None(얼굴 인식 실패 등)이면 기록하지
    않는다."""
    if pred_zone is None:
        return
    write_header = not os.path.exists(CONFIDENCE_LOG_PATH)
    with open(CONFIDENCE_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CONFIDENCE_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "true_zone": true_zone,
            "true_zone_name": zone_names[true_zone],
            "pred_zone": pred_zone,
            "pred_zone_name": zone_names[pred_zone],
            "confidence": f"{confidence:.4f}" if confidence is not None else "",
            "correct": int(true_zone == pred_zone),
        })
