"""홈 화면. 6개 카드를 8구역 중 2/3/4행(zone 2~7 중 zone 6 제외)에 배치한다 -
zone 0/1(맨 위 행)은 카드를 아예 그리지 않고(spec=None) 그 자리에 타이틀
배너를 직접 그린다(카드가 있으면 불투명 배경이 텍스트보다 나중에 그려져서
타이틀을 덮어버리는 문제가 있었다).

홈 화면 재설계(2026-09, 사용자가 파워포인트 목업으로 직접 시안 검토 후 반영):
카드 제목을 영문 단어(Document/Youtube/News/Calibration/Quit/Prediction)로,
그 아래 한글 설명을 부제로 바꾸고 둘 사이에 구분선을 그었다. 헤더는 아이콘/
마스코트를 빼고 영문 태그라인 + 한글 설명 두 줄(구분선 포함)로 바꾸고,
그 자리를 대신 차지하던 서울시립대 로고는 헤더 우하단 구석으로 옮겼다.
비어있던 zone 6(좌하단)엔 로고 대신 카드를 새로 넣었다(처음엔 About us
소개 PDF였고, 이후 Prediction 화면 진입 카드로 교체 - LEFT_SPECS 주석 참고)."""

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QPen

from ui.grid import (
    build_fullscreen_grid, draw_and_dispatch, load_icon, FONT_FAMILY,
)
from ui.theme import (
    PAPER_CARD, PAPER_BORDER, INK_COLOR, INK_MUTED, DIVIDER_COLOR,
    CARD_RADIUS, CARD_INSET, SPACE_2, SPACE_3, SPACE_5,
)

HEADER_LOGO_MAX_HEIGHT_FRAC = 0.19  # 헤더 카드 높이 대비 로고 최대 높이 비율 - 사용자가 pptx에서 더 작게 줄임
HEADER_SCAN_MASCOT_HEIGHT_FRAC = 0.95  # 헤더 카드 높이 대비 시선추적 일러스트 최대 높이 비율 - 헤더 높이에 거의 꽉 차게
HEADER_TAGLINE = "Hands-Free Contents Platform"
APP_TITLE = "웹캠 기반 시선 추적 및 음성 인식을 이용한 콘텐츠 플랫폼"

LEFT_SPECS = [
    None,
    ("Document", "documents_select", "서재에 저장된 PDF 문서를 열어서 페이지를 넘기며 읽고, 필요한 자료를 찾아볼 수 있습니다."),
    ("News", "news_category", "카테고리별 최신 헤드라인 기사를 읽고 AI가 요약한 핵심 내용을 확인하며 빠르게 파악할 수 있습니다."),
    # 예전엔 이 자리가 About us(소개 PDF를 여는 카드)였는데, 시선 예측이
    # 지금 어느 칸을 가리키는지 확인/보정하는 Prediction 화면을 키보드(P) 없이도
    # 들어갈 수 있어야 한다는 요청으로 교체했다 - 손을 못 쓰는 사용자에게는
    # 키보드 단축키만 있는 기능은 없는 기능이나 마찬가지다.
    ("Prediction", "prediction", "시선이 지금 어느 칸을 가리키는지 확인하고, 틀리면 바로 바로잡을 수 있습니다."),
]
RIGHT_SPECS = [
    None,
    ("Youtube", "videos_select", "유튜브에서 인기 급상승 동영상과 원하는 영상을 검색해 편하게 시청할 수 있습니다."),
    ("Calibration", "calibration", "화면을 8개 구역으로 나눠 시선 위치를 다시 맞추는 보정을 진행해 정확도를 높입니다."),
    ("Quit", "quit", "지금 실행 중인 프로그램을 안전하게 종료해서 진행하던 모든 작업을 깔끔하게 마무리합니다."),
]

HOME_TITLE_FONT_SIZE = 32
HEADER_TAGLINE_FONT_SIZE = 50  # 헤더의 영문 태그라인만 카드 제목보다 더 크게


# 사용자가 직접 고른 아이콘(assets/icons) - 카드 action 이름 -> 파일명.
_CARD_ICON_FILES = {
    "documents_select": "독서이루매.png",
    "videos_select": "유튜브이루매.png",
    "news_category": "뉴스이루매.png",
    "calibration": "settings.png",
    "quit": "power.png",
    "prediction": "vision-target.png",
}
# 이루매 캐릭터 아이콘(위 세 개)은 이미 완성된 원색 일러스트라, 다른 카드처럼
# 단색화(tinted_icon)하거나 뒤에 하늘색 배경 상자를 깔지 않고 원색 그대로
# 비율만 맞춰서 그린다 - DwellButton.icon_raw 참고.
_RAW_ICON_ACTIONS = {"documents_select", "videos_select", "news_category"}


class HomeScreen:
    def __init__(self):
        self.cards = None
        self._logo_pixmap = None
        self._scan_mascot_pixmap = None

    def on_enter(self, parent):
        self.cards = None
        self._logo_pixmap = None
        self._scan_mascot_pixmap = None

    def _handle_action(self, parent, action):
        parent.goto(action)

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        if self.cards is None:
            self.cards = build_fullscreen_grid(
                w, h, LEFT_SPECS, RIGHT_SPECS,
                title_font_size=HOME_TITLE_FONT_SIZE, show_divider=True,
            )
            for btn in self.cards:
                filename = _CARD_ICON_FILES.get(btn.action)
                if filename:
                    btn.icon_pixmap = load_icon(filename)
                    btn.icon_raw = btn.action in _RAW_ICON_ACTIONS
                # 왼쪽 열(zone 짝수)은 아이콘을 카드 왼쪽에 두고 글자를 그
                # 오른쪽에 쓴다 - 오른쪽 열(글자 왼쪽 + 아이콘 오른쪽)과
                # 화면 중앙 기준 거울상이 되어, 아이콘은 양쪽 다 화면
                # 바깥쪽에 글자는 안쪽에 모인다(DwellButton.icon_left).
                btn.icon_left = btn.zone % 2 == 0
                # 제목을 왼쪽 정렬(기본값)로 두면 아이콘이 있는 쪽 반대편
                # 글자 영역 안에서도 그냥 왼쪽부터 채워써서, 오른쪽 열(아이콘이
                # 카드 오른쪽에 있어 글자 영역이 카드 왼쪽에 붙는 배치)은
                # 제목이 카드 왼쪽 가장자리에 바짝 붙고 아이콘까지 빈 공간만
                # 커 보였다. center_title(아이콘 뺀 글자 영역 안 가운데)로는
                # 부족했다 - 요청은 "아이콘 무관하게 칸(카드) 자체의 정가운데"라,
                # title_center_full로 부제 위치는 그대로 두고 제목만 카드 전체
                # 폭 기준으로 다시 센터링한다.
                btn.title_center_full = True

        self._draw_header(painter, w, h)

        draw_and_dispatch(
            self.cards, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )

    def _draw_header(self, painter, w, h):
        header_h = h // 4  # 맨 위 행(카드 없는 행) 높이
        bx, by = CARD_INSET, CARD_INSET
        bw, bh = w - CARD_INSET * 2, header_h - CARD_INSET * 2

        painter.setPen(Qt.NoPen)
        painter.setBrush(PAPER_CARD)
        painter.drawRoundedRect(bx, by, bw, bh, CARD_RADIUS, CARD_RADIUS)
        pen = QPen(PAPER_BORDER)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(bx, by, bw, bh, CARD_RADIUS, CARD_RADIUS)

        tagline_font = QFont(FONT_FAMILY, HEADER_TAGLINE_FONT_SIZE)
        tagline_font.setBold(True)
        painter.setFont(tagline_font)
        tagline_metrics = painter.fontMetrics()
        tagline_w = tagline_metrics.horizontalAdvance(HEADER_TAGLINE)
        tagline_h = tagline_metrics.height()

        subtitle_font = QFont(FONT_FAMILY, 14)
        painter.setFont(subtitle_font)
        subtitle_metrics = painter.fontMetrics()
        subtitle_w = subtitle_metrics.horizontalAdvance(APP_TITLE)
        subtitle_h = subtitle_metrics.height()

        # 구분선+한글 설명은 카드 거의 맨 아래에 붙이고, 제목은 "구분선 위
        # 남은 공간" 기준이 아니라 카드 전체 높이 기준으로 세로 중앙에
        # 오도록 배치한다 - 남은 공간 기준으로는 여전히 위로 치우쳐
        # 보인다는 피드백이라, 카드 전체(bh) 기준 중앙으로 바꿨다.
        text_x = bx + SPACE_3  # 왼쪽 정렬 - 사용자가 목업에서 지정한 대로 카드 왼쪽에 붙인다
        title_x = text_x + 4  # 영문 타이틀만 살짝 더 오른쪽으로(구분선/한글 설명은 그대로)
        subtitle_y = by + bh - SPACE_3 - subtitle_h
        divider_y = subtitle_y - SPACE_2  # 설명-구분선 간격을 조금 더 넓힘(기존 SPACE_1)
        title_y = by + (bh - tagline_h) // 2

        painter.setPen(INK_COLOR)
        painter.setFont(tagline_font)
        painter.drawText(title_x, title_y, tagline_w, tagline_h,
                          Qt.AlignLeft | Qt.AlignVCenter, HEADER_TAGLINE)

        divider_w = max(tagline_w, subtitle_w)
        pen = QPen(DIVIDER_COLOR)
        pen.setWidth(1)
        painter.setPen(pen)
        painter.drawLine(text_x, divider_y, text_x + divider_w, divider_y)

        painter.setPen(INK_MUTED)
        painter.setFont(subtitle_font)
        painter.drawText(text_x, subtitle_y, subtitle_w, subtitle_h,
                          Qt.AlignLeft | Qt.AlignVCenter, APP_TITLE)

        if self._logo_pixmap is None:
            raw = load_icon("uos_logo.png")
            self._logo_pixmap = raw.scaledToHeight(
                int(bh * HEADER_LOGO_MAX_HEIGHT_FRAC), Qt.SmoothTransformation,
            ) if raw is not None else False

        # 서울시립대 로고는 헤더 우하단 구석(작게), 시선추적 일러스트는 그
        # 왼쪽에 헤더 높이에 거의 꽉 차게 배치한다 - 사용자가 파워포인트로
        # 직접 잡은 배치(홈화면_수정용_v5.pptx)를 그대로 옮김.
        logo_x = bx + bw - SPACE_3
        logo_y = by + bh - SPACE_3
        if self._logo_pixmap:
            logo_x = bx + bw - SPACE_3 - self._logo_pixmap.width()
            logo_y = by + bh - SPACE_3 - self._logo_pixmap.height()
            painter.drawPixmap(logo_x, logo_y, self._logo_pixmap)

        if self._scan_mascot_pixmap is None:
            raw = load_icon("header_scan_mascot.png")
            if raw is not None:
                # 높이만 보고 scaledToHeight()로 키우면(예전 방식) 이미지 폭이
                # 태그라인/한글 설명 텍스트 오른쪽 끝을 덮어버릴 수 있었다
                # (실측 버그 - 헤더 맨 위 줄 텍스트가 일러스트에 가려짐).
                # 텍스트 블록 오른쪽 끝(text_x + divider_w)과 로고 왼쪽 끝
                # 사이의 실제 남는 폭을 예산으로 잡고, 그 폭과 목표 높이 둘
                # 다에 KeepAspectRatio로 맞춰서(둘 중 더 작게 나오는 쪽을
                # 따름) 절대 텍스트를 침범하지 않게 한다.
                target_h = int(bh * HEADER_SCAN_MASCOT_HEIGHT_FRAC)
                text_right_edge = text_x + divider_w
                logo_w = self._logo_pixmap.width() if self._logo_pixmap else 0
                available_w = (bx + bw - SPACE_3 - logo_w
                               - SPACE_5) - (text_right_edge + SPACE_3)
                self._scan_mascot_pixmap = raw.scaled(
                    max(available_w, 1), target_h,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation,
                ) if available_w > 0 else False
            else:
                self._scan_mascot_pixmap = False

        if self._scan_mascot_pixmap:
            mascot_x = logo_x - SPACE_5 - self._scan_mascot_pixmap.width()
            mascot_y = by + bh - self._scan_mascot_pixmap.height()  # 카드 맨 아랫단에 여백 없이 딱 맞춘다
            painter.drawPixmap(mascot_x, mascot_y, self._scan_mascot_pixmap)
