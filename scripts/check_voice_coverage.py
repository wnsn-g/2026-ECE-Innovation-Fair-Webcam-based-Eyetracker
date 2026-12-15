"""화면 버튼 라벨과 음성 키워드가 어긋나 있는지 점검한다.

이 프로젝트에서 반복해서 터진 버그 유형이 하나 있다: 화면 라벨을 고치거나
버튼을 새로 넣으면서 core/voice_recognition.py의 COMMAND_KEYWORDS와
BUTTON_COMMANDS를 같이 안 고치는 것. 증상이 "그 버튼만 음성으로 안 됨"이라
눈으로는 거의 안 보이고, 손을 못 쓰는 사용자한테는 그 기능이 통째로
사라지는 것과 같다(실제로 홈 카드 제목을 영문화했을 때, 영상 상세의
"10초 앞으로"/"다음 추천 동영상"을 넣었을 때, 뉴스 카테고리 6개를 넣었을
때 전부 이렇게 빠졌다).

ui/*.py에서 (라벨, action) 쌍을 긁어서
  - 그 action에 음성 키워드가 있는지
  - main.py가 화면으로 흘려보내는 집합(BUTTON_COMMANDS/NAV_COMMANDS)에 있는지
를 대조하고, 빠진 게 있으면 0이 아닌 코드로 끝난다.

실행: python scripts/check_voice_coverage.py
"""

import glob
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.voice_recognition import BUTTON_COMMANDS, COMMAND_KEYWORDS, NAV_COMMANDS

# ("라벨", "action") - 버튼 스펙의 가장 흔한 형태
SPEC_RE = re.compile(r'\(\s*"([^"]*)"\s*,\s*"([a-z_][a-z0-9_]*)"')
# f"cat_{c}" 처럼 키를 붙여 만드는 action - 뉴스 카테고리가 이 형태다
CATEGORY_KEY_RE = re.compile(r'^\s*"([a-z_]+)":\s*"', re.M)

# 음성으로 누를 일이 없는 자리표시자
IGNORED_ACTIONS = {"noop"}


def collect_actions():
    """ui/*.py에서 (action -> 화면 라벨들)을 모은다."""
    actions = {}
    for path in sorted(glob.glob("ui/*.py")):
        text = io.open(path, encoding="utf-8").read()
        for label, action in SPEC_RE.findall(text):
            if label and action not in IGNORED_ACTIONS:
                actions.setdefault(action, set()).add(label)
        # 뉴스 카테고리: CATEGORY_LABELS의 키마다 cat_<키> 버튼이 만들어진다
        if 'f"cat_{' in text:
            block = text.split("CATEGORY_LABELS = {", 1)[1].split("}", 1)[0]
            for key in CATEGORY_KEY_RE.findall(block):
                actions.setdefault("cat_" + key, set()).add(key)
    return actions


def main():
    routed = set(BUTTON_COMMANDS) | set(NAV_COMMANDS) | {"search", "click"}
    actions = collect_actions()
    missing = []
    for action in sorted(actions):
        problems = []
        if action not in COMMAND_KEYWORDS:
            problems.append("음성 키워드 없음")
        if action not in routed:
            problems.append("BUTTON_COMMANDS/NAV_COMMANDS 미등록")
        if problems:
            missing.append((action, sorted(actions[action]), problems))

    print(f"화면 버튼 action {len(actions)}개 점검")
    if not missing:
        print("전부 음성으로 누를 수 있습니다.")
        return 0
    print()
    for action, labels, problems in missing:
        print(f"  [{action}] 라벨 {labels} - " + ", ".join(problems))
    print()
    print(f"{len(missing)}개 버튼이 음성으로 동작하지 않습니다 - "
          "core/voice_recognition.py를 고쳐주세요.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
