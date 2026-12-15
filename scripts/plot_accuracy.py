import csv
import os
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BASE_DIR

plt.rcParams["font.family"] = "Malgun Gothic"  # Windows 한글 폰트
plt.rcParams["axes.unicode_minus"] = False

# 상대 경로는 실행 시점의 현재 작업 디렉터리 기준으로 풀려서, 다른 폴더를
# cwd로 두고 실행하면(VS Code 등) 실제로는 로그가 있는데도 못 찾을 수 있다 -
# core/accuracy_log.py와 같은 이유로 BASE_DIR 기준 절대경로로 고정한다.
LOG_PATH = os.path.join(BASE_DIR, "logs", "accuracy_log.csv")


def load_log(path):
    retrains = []  # (index, n_samples, model, cv_acc, test_acc, timestamp)
    verifies = []  # (index, correct, total, acc, timestamp)

    if not os.path.exists(path):
        print(f"로그 파일이 없습니다: {path}")
        print("앱에서 학습(S)이나 검증(V) 모드를 한 번 이상 사용한 뒤 다시 실행해주세요.")
        sys.exit(1)

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["event"] == "retrain":
                retrains.append({
                    "timestamp": row["timestamp"],
                    "n_samples": int(row["n_samples"]),
                    "model": row["model"],
                    "cv_acc": float(row["cv_acc"]),
                    "test_acc": float(row["test_acc"]),
                })
            elif row["event"] == "verify_session":
                verifies.append({
                    "timestamp": row["timestamp"],
                    "correct": int(row["verify_correct"]),
                    "total": int(row["verify_total"]),
                    "acc": float(row["verify_acc"]),
                })

    return retrains, verifies


def plot(retrains, verifies):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # ── 재학습(retrain) CV/Test 정확도 추이 ──
    ax = axes[0]
    if retrains:
        x = list(range(1, len(retrains) + 1))
        cv  = [r["cv_acc"]  for r in retrains]
        tst = [r["test_acc"] for r in retrains]
        ax.plot(x, cv,  marker="o", label="CV accuracy")
        ax.plot(x, tst, marker="s", label="Test accuracy")
        for i, r in enumerate(retrains):
            ax.annotate(r["model"], (x[i], tst[i]), fontsize=8,
                        textcoords="offset points", xytext=(0, 8))
        ax.set_xticks(x)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("재학습 회차")
        ax.set_ylabel("정확도")
        ax.set_title("재학습(retrain)마다의 모델 정확도")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "재학습 기록 없음 (S로 학습해보세요)",
                ha="center", va="center", transform=ax.transAxes)

    # ── 검증(verify) 모드 실사용 정답률 추이 ──
    ax = axes[1]
    if verifies:
        x = list(range(1, len(verifies) + 1))
        acc = [v["acc"] for v in verifies]
        ax.plot(x, acc, marker="o", color="tab:orange")
        for i, v in enumerate(verifies):
            ax.annotate(f"{v['correct']}/{v['total']}", (x[i], acc[i]),
                        fontsize=8, textcoords="offset points", xytext=(0, 8))
        ax.set_xticks(x)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("검증 세션 회차")
        ax.set_ylabel("정답률")
        ax.set_title("검증(V) 모드 실사용 정답률 추이")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "검증 기록 없음 (V 모드로 정답을 클릭해보세요)",
                ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    retrains, verifies = load_log(LOG_PATH)
    plot(retrains, verifies)
