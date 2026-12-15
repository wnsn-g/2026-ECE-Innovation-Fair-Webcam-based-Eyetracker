"""앱 전체가 공유하는 Bauhaus(구성주의) 톤 팔레트.

순색 원색(빨강/파랑/노랑) + 새까만 테두리/그림자 + 직각-원 이분법이 핵심이다.
웹 Tailwind용 Bauhaus 디자인 시스템 스펙을 그대로 옮길 순 없어서(그라디언트 없는
QPainter 도형, 한글 폰트 제약 등) 토큰 단위로 재해석했다:
  - 'Outfit' 지오메트릭 산세리프는 한글 글리프가 없어서 못 쓴다 - 기존에 쓰던
    Apple SD Gothic Neo(둥글고 기하학적인 형태 + Bold 웨이트 보유)를 그대로 쓰되,
    스펙의 "굵은 제목 vs 일반 본문" 극단적 대비만 크기/굵기로 최대한 살린다.
  - CSS box-shadow의 하드 오프셋 그림자는 카드 뒤에 검정 사각형을 오프셋만큼
    밀려서 먼저 그리는 방식으로 흉내낸다 (ui.grid의 _draw_hard_shadow 참고).
  - border-radius의 rounded-none/rounded-full 이분법은 직각(drawRect)과
    원(drawEllipse)만 쓰는 것으로 옮겼다 - 중간 둥근 모서리는 전부 없앴다.
"""

import os

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFontMetrics

# Pretendard - 홈 화면 재설계(2026-09)로 Apple SD Gothic Neo에서 교체. 로드 실패
# 시에만(파일이 없거나 깨졌을 때) Windows 기본 한글 폰트로 대체한다.
FONT_FAMILY = "맑은 고딕"

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_FONT_DIR = os.path.join(os.path.dirname(_BASE_DIR), "assets", "fonts")


def load_custom_font():
    """번들된 Pretendard TTF를 로드해서 FONT_FAMILY를 그 폰트 이름으로 바꾼다.
    Regular/Bold 둘 다 등록해야 .setBold(True)를 쓰는 곳(카드 제목 등)이 Qt가
    임의로 합성한 가짜 굵게가 아니라 진짜 Bold 글리프로 렌더링된다.

    QFontDatabase는 QApplication이 만들어지기 전에 쓰면 죽는다 - 그래서 main.py가
    QApplication을 만든 직후, 다른 ui.* 화면 모듈을 import하기 전에 이 함수를
    호출해야 한다. "from ui.theme import FONT_FAMILY"는 import되는 그 순간의
    값을 복사해가는 것이라, 이 함수가 그 import보다 늦게 불리면 반영되지 않는다."""
    global FONT_FAMILY
    from PyQt5.QtGui import QFontDatabase

    regular = os.path.join(_FONT_DIR, "Pretendard-Regular.ttf")
    bold = os.path.join(_FONT_DIR, "Pretendard-Bold.ttf")
    if not os.path.exists(regular):
        return
    font_id = QFontDatabase.addApplicationFont(regular)
    if os.path.exists(bold):
        QFontDatabase.addApplicationFont(bold)
    families = QFontDatabase.applicationFontFamilies(font_id)
    if families:
        FONT_FAMILY = families[0]

# ── Bauhaus 원색 팔레트 - 이 세 색만 "장식/강조"에 쓴다 ──────────────
PRIMARY_RED    = QColor(0xD0, 0x20, 0x20)  # 닫기/경고 등 - 예전 DANGER_COLOR 자리
PRIMARY_BLUE   = QColor(0x10, 0x40, 0xC0)  # 기본 강조(dwell 진행/링크) - 예전 ACCENT_COLOR 자리
PRIMARY_YELLOW = QColor(0xF0, 0xC0, 0x20)  # "지금 응시 중" 포커스 배경 - 시선이 가장 먼저 가야 할 색

BG_COLOR      = QColor(0xF0, 0xF0, 0xF0)  # 오프화이트 캔버스
# 캘리브레이션(Phase 0/cal_baseline부터 라운드 기반 calibration까지 - 점을
# 계속 눈으로 따라가는 화면들)만 쓰는 배경. 흰 배경을 오래 응시하면 눈이
# 부시다는 피드백으로 처음엔 채도 낮은 연두색(#a3cca2 -> #6e9c6d)을 썼다가,
# 이후 아예 검정으로 바꿨다 - 이 화면에 얹히는 글자/타겟 색은 검정 배경
# 기준으로 밝은 톤(CAL_TEXT_COLOR/CAL_TEXT_MUTED, main.py의 _draw_cal_baseline/
# _draw_calibration/_draw_shrink_target 참고)을 새로 써야 한다 - 예전 잉크색
# (#121212) 계열은 검정 위에서 거의 안 보인다.
CALIBRATION_BG_COLOR = QColor(0x00, 0x00, 0x00)  # 검정
# 재학습(모델 학습 중) 화면 전용 배경 - nn_animation.gif가 흰 배경 위에
# 그려진 애니메이션이라, 오프화이트 BG_COLOR나 캘리브레이션 검정 위에
# 올리면 GIF 사각형 경계가 그대로 드러난다. 순백으로 맞춰서 GIF가
# 배경에 녹아들게 한다(팀원 커밋 6f6bcb9에서 가져옴 - 원래는 영상 재생
# 화면 배경용으로 도입된 토큰이라 이름이 VIDEO_*다).
VIDEO_BG_COLOR = QColor(0xFF, 0xFF, 0xFF)
CARD_COLOR    = QColor(0xFF, 0xFF, 0xFF)  # 카드/버튼 배경(흰색 - 원색과 대비)
BORDER_COLOR  = QColor(0x12, 0x12, 0x12)  # 모든 테두리는 두꺼운 새까만색 하나로 통일
TEXT_COLOR    = QColor(0x12, 0x12, 0x12)  # 기본 텍스트 - 순수 검정에 가깝게
TEXT_MUTED    = QColor(0x3A, 0x3A, 0x3A)  # 보조 텍스트 - Bauhaus는 흐릿한 회색 대신
                                           # 여전히 어두운 톤으로 굵고 또렷하게 유지
# 캘리브레이션 화면 전용 텍스트 색 - CALIBRATION_BG_COLOR(검정) 위에 얹히는
# 글자라 TEXT_COLOR/TEXT_MUTED(잉크색 계열)를 그대로 쓰면 거의 안 보인다.
CAL_TEXT_COLOR  = QColor(0xFF, 0xFF, 0xFF)  # 검정 배경용 기본 텍스트 - 흰색
CAL_TEXT_MUTED  = QColor(0xB0, 0xB0, 0xB0)  # 검정 배경용 보조 텍스트 - 밝은 회색
ACCENT_COLOR  = PRIMARY_BLUE              # dwell 진행바/포커스 링/링크
ACCENT_BG     = PRIMARY_YELLOW            # 포커스(응시 중)된 카드 배경 - "지금 여기" 강조
# 켜짐/정답 - 장식 팔레트와 분리된 상태 표시용 초록. 강조색(ACCENT_TERRACOTTA)이
# 그린이었던 잠깐 동안(2026-08-31) 이 색과 캘리브레이션 화면 여러 곳(정렬됨/
# 안 됨, 수집 중/대기 등 반대 상태 표시)에서 충돌해 파란 계열로 바꿨었는데,
# 강조색이 다시 파랑(하늘색/파랑/회색/흰색 4색 체계)으로 바뀌면서 그 충돌이
# 사라져 원래 초록으로 되돌린다.
SUCCESS_COLOR = QColor(0x1B, 0x8C, 0x5A)
DANGER_COLOR  = PRIMARY_RED               # 꺼짐/오답

# 카드 뒤에 깔리는 하드 오프셋 그림자 - box-shadow의 blur 없는 버전.
# 그라데이션/블러 없이 그냥 검정 사각형을 오른쪽 아래로 밀어서 그린다.
SHADOW_COLOR      = QColor(0x12, 0x12, 0x12)
SHADOW_OFFSET      = 6   # 기본 카드 그림자 오프셋(px)
SHADOW_OFFSET_SM   = 4   # 작은 요소(버튼, 배지)용
SHADOW_OFFSET_LG   = 8   # 큰 패널(종이 카드, 헤더 배너)용

BORDER_WIDTH    = 3  # 카드/버튼 기본 테두리 두께
BORDER_WIDTH_LG = 4  # 헤더/구분선 등 큰 요소 테두리 두께

# 8pt 그리드 - 모든 여백/간격은 이 배수만 쓴다 (디자인 전체에 일관된 리듬을 준다).
SPACE_1 = 8    # 아이콘-텍스트처럼 아주 좁은 간격
SPACE_2 = 16   # 카드 안쪽 기본 패딩
SPACE_3 = 24   # 카드 사이 간격, 섹션 안쪽 여백
SPACE_4 = 32   # 섹션 사이 간격
SPACE_5 = 40
SPACE_6 = 48   # 화면 여백처럼 큰 간격


# ── 카드 팔레트 (홈 화면 재설계 2026-08-20 → 강조색 그린 전환 2026-08-31 →
# 하늘색/파랑/회색/흰색 4색 체계 전환 2026-08-31 → 배경/테두리 재조정 2026-09-06)
# Bauhaus 원색·두꺼운 검정 테두리·하드 그림자를 걷어낸 뒤로도 몇 차례
# 강조색을 바꿔왔는데, 이번엔 사용자가 정확히 4가지 헥스값을 지정해서
# 그대로 옮겼다: 칸 밖 바탕은 회색(PAPER_BG), 칸 자체는 흰색(PAPER_CARD),
# 아이콘 뒤 배지(아이콘 상자) 배경은 하늘색(ICON_BACKDROP), 아이콘 선/강조는
# 파랑(ACCENT_TERRACOTTA) - 예전처럼 배경을 강조색에서 자동으로 유도하지
# 않고 4색을 각각 고정값으로 쓴다. 카드 구획은 테두리 대신 여백(CARD_INSET)과
# 라운드(CARD_RADIUS)로 만든다. 응시/발동 상태(카드가 통째로 강조색 파랑으로
# 바뀜, DwellButton.draw 참고)는 그대로 유지.
#
# 사용자가 파워포인트 목업으로 직접 색을 골라 지정한 배경(PAPER_BG)/테두리
# (PAPER_BORDER) - 이 둘은 이제 더 이상 같은 값이 아니다(예전엔 "테두리는
# 배경과 같은 회색"이었으나, 사용자가 배경만 더 진한 회색으로 바꾸고
# 테두리는 그보다 옅은 별도 값을 지정했다).
ACCENT_TERRACOTTA = QColor(0x00, 0x5E, 0xB8)  # 유일한 강조색 - 파랑 (아이콘 선, 응시/발동 카드 배경, 진행바)
ICON_BACKDROP   = QColor(0xDE, 0xED, 0xFF)  # 아이콘 상자(뒤 배지) 배경 - 하늘색
PAPER_BG        = QColor(0xD7, 0xDD, 0xE5)  # 칸 외의 바탕 - 회색
PAPER_CARD      = QColor(0xFF, 0xFF, 0xFF)  # 칸(카드) 배경 - 흰색
PAPER_BORDER    = QColor(0xE3, 0xE5, 0xEC)  # 카드 얇은 테두리 - PAPER_BG보다 옅은 회색(흰 카드 위에 구획만 표시)
PILL_BG_IDLE    = QColor(0xF2, 0xF3, 0xF7)  # "대기" 상태 배지 배경 - 고정 회색(PAPER_BG 변경과 무관하게 유지)
SUMMARY_BG      = QColor(0xEC, 0xEE, 0xF2)  # 뉴스 기사 화면의 AI 요약 박스 배경 - 흰 종이 카드 위에서 본문과 구분되는 밝은 회색
INK_COLOR       = QColor(0x22, 0x1F, 0x1C)  # 잉크 텍스트(기본)
INK_MUTED       = QColor(0x5A, 0x54, 0x4E)  # 잉크 텍스트(보조)
DIVIDER_COLOR   = QColor(0x80, 0x80, 0x80)  # 카드 제목/부제 사이 구분선

# 반전(invert) 스타일 카드(영상 전체화면 오버레이 등, 배경이 임의 프레임)의
# 진행바 - 어떤 영상 위에서도 보이도록 항상 흰색 계열을 쓴다.
INVERT_TRACK_BASE = QColor(0xFF, 0xFF, 0xFF, 70)  # 빈 트랙
INVERT_TRACK_FILL = QColor(0xFF, 0xFF, 0xFF)      # 채움

# 조절 가능한 값(Tweaks) - 홈 화면 카드 컴포넌트
CARD_RADIUS = 24  # 카드 코너 반경(px)
CARD_INSET  = 12  # 셀 경계 안쪽으로 카드를 들이는 여백(상하좌우 동일, px)
DWELL_BAR_RADIUS = 2  # 하단 진행바 라운드 반경(px, 바 높이의 절반)


def elide_text(painter, text, max_width_px):
    """(x, y) 좌표 하나로만 그리는 한 줄짜리 drawText는 폭 제한이 없어서,
    영상 제목·파일명·검색어처럼 길이가 정해지지 않은 문자열이 길면 카드/화면
    경계를 넘어가 다른 글자나 버튼과 겹쳐 안 보이게 되는 문제가 있었다.
    painter에 지금 설정된 폰트 기준으로 max_width_px를 넘으면 끝을 "…"로
    잘라, 항상 한 줄 안에 들어가게 보장한다."""
    metrics = QFontMetrics(painter.font())
    return metrics.elidedText(text, Qt.ElideRight, max_width_px)
