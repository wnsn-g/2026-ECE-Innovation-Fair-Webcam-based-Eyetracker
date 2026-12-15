"""PyQt5용 8구역(2열×4행) dwell 버튼 그리드 - home/documents/videos/news 화면이 공유.

구역 번호 규칙: 행 i, 열(왼쪽=0/오른쪽=1) 기준 zone = i*2 + col
(0=좌상단, 1=우상단, 2=좌중상, 3=우중상, 4=좌중하, 5=우중하, 6=좌하단, 7=우하단).
main.py의 get_zone_rect/get_zone_from_pos와 동일한 규칙이라 캘리브레이션/검증
모드에서 학습한 8구역 경계와 어긋나지 않는다.

모든 여백/간격은 ui.theme의 8pt 그리드(SPACE_1=8, SPACE_2=16, ...)만 쓴다 -
디자인 전체에 일관된 리듬을 준다는 요청에 맞춘 것.
"""

import math
import os
import time

from PyQt5.QtGui import QFont, QPen, QPixmap, QColor, QPainter, QFontMetrics
from PyQt5.QtCore import Qt

from core.voice_recognition import command_candidates
from ui.theme import (
    FONT_FAMILY,
    SPACE_1, SPACE_2, SPACE_3, SPACE_4, SPACE_5, SPACE_6,
    PAPER_CARD, PAPER_BORDER, PILL_BG_IDLE,
    INK_COLOR, INK_MUTED, ACCENT_TERRACOTTA, SUCCESS_COLOR, ICON_BACKDROP, DIVIDER_COLOR,
    CARD_RADIUS, CARD_INSET, DWELL_BAR_RADIUS,
)
from config import BASE_DIR

ICON_DIR = os.path.join(BASE_DIR, "assets", "icons")
_ICON_CACHE = {}


def load_icon(filename):
    """assets/icons/<filename>을 한 번만 읽어 QPixmap으로 캐싱해 반환한다.
    (매 프레임 파일에서 새로 읽으면 낭비라, 화면 전체에서 재사용한다.)"""
    if filename not in _ICON_CACHE:
        pix = QPixmap(os.path.join(ICON_DIR, filename))
        _ICON_CACHE[filename] = pix if not pix.isNull() else None
    return _ICON_CACHE[filename]


_TINTED_ICON_CACHE = {}
_SCALED_THUMB_CACHE = {}


def _scaled_thumbnail(pixmap, w, h):
    """영상 썸네일을 (원본 id, 목표 폭, 높이) 키로 캐싱해서 스케일한
    QPixmap을 반환한다 - tinted_icon()과 같은 패턴. 캐싱 전에는
    _draw_thumbnail_card가 매 draw() 호출(프레임)마다 QPixmap.scaled()를
    다시 돌려서 불필요한 렌더 부하가 있었다(impeccable audit P2)."""
    key = (id(pixmap), w, h)
    cached = _SCALED_THUMB_CACHE.get(key)
    if cached is not None:
        return cached
    scaled = pixmap.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    _SCALED_THUMB_CACHE[key] = scaled
    return scaled


def tinted_icon(pixmap, color, size):
    """다색 아이콘(icons8 PNG)을 카드 톤에 맞는 단색으로 칠해 size×size로
    스케일한 QPixmap을 반환한다. 원본 알파(모양)는 그대로 두고 색만
    CompositionMode_SourceIn으로 덮어써서, 카드마다 제각각인 원색 아이콘
    대신 배경(잉크색/발동 시 흰색)에 녹아드는 단색 아이콘을 쓴다. (아이콘
    객체 id, 색상, 크기) 키로 캐싱해 매 프레임 재계산하지 않는다."""
    if pixmap is None:
        return None
    key = (id(pixmap), color.rgba(), size)
    cached = _TINTED_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    scaled = pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    result = QPixmap(scaled.size())
    result.fill(Qt.transparent)
    p = QPainter(result)
    p.drawPixmap(0, 0, scaled)
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(result.rect(), color)
    p.end()
    _TINTED_ICON_CACHE[key] = result
    return result


# documents/videos/news 화면이 공통으로 쓰는 액션 이름 -> 아이콘 파일명.
# 문서/영상/뉴스 화면 전부에서 같은 의미(검색/닫기/이전/이후/정렬 등)의
# 버튼은 항상 같은 아이콘을 쓰도록 한곳에 모아둔다.
COMMON_ICON_FILES = {
    "search": "search.png",
    "close": "close.png",
    "prev_page": "angle-left.png",
    "next_page": "angle-right.png",
    "prev": "angle-left.png",
    "next": "angle-right.png",
    "toggle_sort": "sort-alt.png",
    "seek_back": "seek-back.png",
    "seek_fwd": "seek-forward.png",
    "vol_up": "volume-up.png",
    "vol_down": "volume-down.png",
    "toggle": "play.png",
    "next_video": "quality-badge.png",
}


def apply_common_icons(buttons):
    """buttons(DwellButton 리스트)에서 COMMON_ICON_FILES에 등록된 action을
    가진 것마다 대응하는 아이콘을 붙인다. 등록 안 된 action(예: 카드 자체,
    페이지 고유 버튼)은 그대로 텍스트만 유지된다."""
    for btn in buttons:
        filename = COMMON_ICON_FILES.get(btn.action)
        if filename:
            btn.icon_pixmap = load_icon(filename)


def set_fast_dwell(buttons, seconds=0.8, exclude_actions=("close",)):
    """상세/재생 화면(문서 읽기·영상 재생·뉴스 읽기)에서 닫기를 제외한
    버튼들의 진행바 채워지는 시간을 줄인다 - 페이지 넘기기/탐색/음량 조절처럼
    반복적으로 자주 쓰는 조작이라, 실수로 닫히는 위험이 큰 "닫기"만 기본
    속도(느리게)로 남기고 나머지는 더 빠르게 반응하게 한다."""
    for btn in buttons:
        if btn.action not in exclude_actions:
            btn.dwell_seconds = seconds

# 시선 인식 구역(zone)은 셀 전체 크기 그대로 유지하고, 눈에 보이는 카드만
# CARD_INSET(ui.theme, 상하좌우 균일)만큼 안쪽으로 들여 그린다. dwell 판정은
# btn.zone(캘리브레이션 구역)만 보고 이 시각적 rect는 안 쓰므로 셀 크기 자체엔
# 영향이 없다 - 마우스 클릭만 이 rect를 hit-test에 쓴다.

ZONE_LABEL_ROW_H = 30  # 카드 상단 상태 배지 줄 높이 - 홈 화면 재설계(2026-09)로 배지를 키움(기존 24)

# 카드를 보기 시작한 뒤 이 시간(초) 동안은 진행바가 안 움직인다 - 스쳐
# 지나가는 시선까지 매번 반응하지 않도록 하는 웜업 구간. 이 시간이 지난
# 뒤에도 계속 같은 카드를 보고 있어야 DwellButton.dwell_seconds짜리
# 진행바가 실제로 차오르기 시작한다.
DWELL_GRACE_SECONDS = 0.8

# focused는 매 프레임 raw 예측 구역(zone_index)과 그대로 비교돼서, 분류기가
# 어쩌다 한 프레임만 옆 구역으로 튀어도 바로 focused=False가 된다. 예전엔
# 그 즉시 진행 타이머(_enter_time)를 통째로 리셋해버려서, 실제로는 같은
# 카드를 계속 보고 있었는데도 진행바가 처음부터 다시 차는 문제가 있었다
# (Prediction 모드 화면은 verify_pred 표시 자체에 이미 PREDICTION_SWITCH_
# HOLD_SECONDS 유예가 걸려 있어 이런 튐이 안 보이는데, 그리드는 무방비였음).
# 이 시간 이내로만 포커스가 끊기면 타이머를 유지하고, 이보다 길게 다른
# 데를 보고 있어야만 진짜로 리셋한다.
FOCUS_FLICKER_TOLERANCE_SECONDS = 0.25

# 아이트래커가 켜져 있을 때만(tracking_on) 화면 가장자리 쪽에 그리는 원형
# dwell 게이지 - 예전엔 카드 정중앙에 작은 점을 찍어 "여기를 보면 된다"는
# 기준점만 줬는데, 체감상 화면 중앙보다 좌우 가장자리를 볼 때 인식이 더 잘
# 된다는 관찰이 있어(당시 main.py의 PREDICTION_AIM_DOT_EDGE_FRAC 조준점
# 실험과 같은 문제의식 - 그쪽은 학습 지점과 검증 지점이 어긋난다는 이유로
# 나중에 구역 중앙으로 되돌렸다) 기준점 자체를 그쪽으로 옮겼다. 점 대신 진행률을 보여주는 링
# (main.py의 예전 blink toggle 진행률 표시와 같은 트랙 링 + 시계 방향 호
# 스타일)으로 바꿔서 "여기를 보면 된다"는 기준점과 dwell 진행률 표시(예전
# 카드 하단 바)를 하나로 합쳤고, 색도 카드가 응시 중일 때 배경으로 쓰는
# 것과 같은 ACCENT_TERRACOTTA 하나로 통일한다. 트래커가 꺼지면
# (tracking_on=False) 어차피 dwell이 전혀 안 걸리니 게이지도 같이 사라져야
# 헷갈리지 않는다.
#
# 크기는 Home 카드 제목("뉴스" 등, ui.home.HOME_TITLE_FONT_SIZE=30, Dwell
# Button.draw가 항상 적용하는 -2 보정, title_extra_bold의 Black 굵기)과
# 같은 폰트로 쟀을 때 글자 하나 높이 정도로 잡는다(_progress_ring_radius
# 참고) - 예전 반지름 9px보다 커져서 카드 안쪽(CARD_INSET 여백)만으로는
# 다 안 들어가므로, 카드 콘텐츠(아이콘/제목/부제) 쪽에서 그만큼 안쪽으로
# 자리를 비켜준다(DwellButton.draw의 ring_reserve 참고).
_HOME_TITLE_REF_PT = 30 - 2  # ui.home을 직접 import하면 순환참조라 스펙만 복제
ZONE_PROGRESS_RING_R = 9         # 폰트metrics 계산 실패 시 최소값으로만 씀
ZONE_PROGRESS_RING_EDGE_PAD = 4  # 화면 가장자리 ~ 링 테두리 사이 여백(px)
_ring_radius_cache = None


def _progress_ring_radius():
    """Home 카드 제목과 같은 폰트로 잰 글자 하나 높이의 절반을 링 반지름으로
    쓴다. 매 프레임 QFont/QFontMetrics를 새로 만들면 낭비라 한 번만 재고
    캐싱한다(tinted_icon 등 다른 캐시들과 같은 패턴)."""
    global _ring_radius_cache
    if _ring_radius_cache is None:
        font = QFont(FONT_FAMILY, _HOME_TITLE_REF_PT)
        font.setWeight(QFont.Black)
        char_h = QFontMetrics(font).boundingRect("뉴").height()
        _ring_radius_cache = max(char_h // 2, ZONE_PROGRESS_RING_R)
    return _ring_radius_cache


class DwellButton:
    """일정 시간 같은 구역에 포커스가 유지되면 자동 실행되는 버튼(둥근 카드)."""

    def __init__(self, rect, label, action, zone, dwell_seconds=1.6,
                 subtitle=None, thumbnail=None, badge=None,
                 title_font_size=None, title_extra_bold=False, icon_pixmap=None,
                 icon_raw=False, invert=False, show_divider=False,
                 center_title=False, icon_left=False):
        self.rect = rect  # (x, y, w, h)
        self.label = label
        self.subtitle = subtitle    # 카드용 한줄 설명(채널명, 뉴스 요약 등) - 있으면 제목 아래에 그린다
        self.thumbnail = thumbnail  # 영상 카드용 썸네일(QPixmap) - 있으면 위쪽에, 글자는 그 아래에
        self.badge = badge          # 썸네일 위 우하단에 얹는 짧은 표시(영상 길이 등)
        self.action = action
        self.zone = zone
        self.dwell_seconds = dwell_seconds
        self._enter_time = None
        self._focus_lost_since = None  # 포커스가 끊긴 시각 - 짧으면 진행 유지(FOCUS_FLICKER_TOLERANCE_SECONDS)
        self._flash_until = 0.0
        self.last_progress = 0.0          # 외부(zone 6 상태 패널)에서 읽는 최근 진행률
        self.last_grace_remaining = 0.0   # 외부에서 읽는 최근 그레이스 잔여시간(초)
        # 홈 화면만 카드 제목을 더 크고 굵게 보여달라는 요청 - 다른 화면(뉴스/
        # 영상 카드)은 같은 subtitle 렌더링 경로를 공유해서, 기본값(None/False)이면
        # 예전과 동일하게 그려지고 이 두 값을 넘긴 화면만 커스텀된다.
        self.title_font_size = title_font_size
        self.title_extra_bold = title_extra_bold
        # 버튼에 얹는 아이콘(QPixmap) - subtitle이 있는 카드는 오른쪽 배지로,
        # 없는 카드(margin 버튼 등)는 라벨 위에 그린다. None이면 예전처럼
        # 아이콘 없이 텍스트만(다른 화면은 이 값을 안 넘기므로 영향 없음).
        self.icon_pixmap = icon_pixmap
        # True면 단색으로 칠하는 tinted_icon()과 아이콘 뒤 하늘색 배경 상자를
        # 둘 다 건너뛰고, 원색 그대로 비율만 맞춰서 그린다 - 홈 화면의 이루매
        # 캐릭터 아이콘(문서/영상/뉴스)처럼 그 자체가 이미 완성된 원색
        # 일러스트라 단색화/배경 상자가 오히려 망가뜨리는 경우에 쓴다.
        self.icon_raw = icon_raw
        # 영상 재생 화면 전체화면 모드처럼, 배경이 흰 카드가 아니라 임의의
        # 영상 프레임일 때 쓰는 반전 스타일 - 대기 상태를 흰 카드 대신 검정
        # 바탕+흰 테두리/글자로 그려서 어떤 영상 위에서도 잘 보이게 한다.
        # 포커스(응시 중) 상태는 다른 화면과 동일한 노란 강조를 그대로 써서
        # "지금 여기 보고 있다"는 신호의 일관성은 유지한다.
        self.invert = invert
        # 제목과 부제 사이에 얇은 구분선을 그린다 - 홈 화면 재설계(2026-09)에서
        # 사용자가 파워포인트 목업에 직접 그어 요청한 것. 기본값 False라
        # subtitle을 쓰는 다른 화면(뉴스/영상 카드 등)은 영향받지 않는다.
        self.show_divider = show_divider
        # True면 제목만 카드 가운데에 그린다(부제는 그대로 왼쪽 정렬).
        # 뉴스 카테고리 화면용 - 오른쪽 열 카드인데 제목이 카드 왼쪽 끝에
        # 붙어 있으면 그 제목을 읽는 시선이 화면 중앙(좌/우 열 경계)에
        # 가까워져서 왼쪽 칸으로 오분류되기 쉽다는 실사용 피드백에서 나왔다.
        # 제목을 칸 한가운데로 옮기면 좌우 열이 대칭이 되면서, 읽는 시선도
        # 그 칸 안쪽에 머문다. (오른쪽 정렬까지 밀어봤지만 보기 안 좋다는
        # 피드백으로 가운데로 정착.)
        self.center_title = center_title
        # True면 아이콘을 카드 오른쪽이 아니라 왼쪽에 두고, 제목/부제를 그
        # 오른쪽에 쓴다. 홈 화면 왼쪽 열 전용 - 왼쪽 열과 오른쪽 열이 화면
        # 중앙을 기준으로 거울상이 되어(아이콘은 양쪽 다 화면 바깥쪽, 글자는
        # 안쪽), 카드마다 눈이 가야 할 자리가 좌우 대칭으로 잡힌다.
        self.icon_left = icon_left
        # True면 제목을 부제/아이콘 배치와 무관하게 카드(분할 화면) 전체
        # 폭 기준 정가운데에 그린다. center_title은 "아이콘을 뺀 글자
        # 영역" 안에서만 가운데였는데, 홈 화면처럼 아이콘이 좌/우 열마다
        # 반대쪽에 있는 경우(icon_left) 그 글자 영역 자체가 카드 안에서
        # 한쪽으로 치우쳐 있어 "글자 영역 안 가운데"가 "카드 안 가운데"와
        # 달라 보였다(실사용 피드백 - 오른쪽 열만 안 맞아 보임). 부제
        # 위치/폭은 그대로(text_x/text_w, 아이콘 기준) 두고 제목만 이걸로
        # 카드 전체 폭 기준으로 다시 센터링한다.
        self.title_center_full = False

    def update_focused(self, focused, now, force_fire=False):
        if not focused and not force_fire:
            if self._enter_time is None:
                self.last_progress = 0.0
                self.last_grace_remaining = 0.0
                return 0.0, False
            if self._focus_lost_since is None:
                self._focus_lost_since = now
            elif now - self._focus_lost_since >= FOCUS_FLICKER_TOLERANCE_SECONDS:
                # 관용 구간을 넘도록 계속 다른 데를 보고 있었다 - 진짜로 떠난 것으로 보고 리셋.
                self._enter_time = None
                self._focus_lost_since = None
                self.last_progress = 0.0
                self.last_grace_remaining = 0.0
                return 0.0, False
            # 관용 구간 이내의 짧은 이탈 - _enter_time을 그대로 둬서 진행률이
            # 끊기지 않고 이어지게 한다(아래 progress 계산에 그대로 흘러감).
        else:
            self._focus_lost_since = None
            if self._enter_time is None:
                self._enter_time = now

        # 시선이 스쳐 지나가기만 해도 바로 진행률이 움직이기 시작하면 원치
        # 않는 카드가 자꾸 반응했다 - 처음 DWELL_GRACE_SECONDS(1초) 동안은
        # 진행률을 0에 묶어두고(웜업/무시 구간), 그 이후에도 계속 같은 자리를
        # 보고 있어야만 dwell_seconds짜리 진행바가 실제로 채워지기 시작한다
        # (기본 2초 - 총 1초+2초 = 3초. 상세/재생 화면은 닫기를 제외한 버튼만
        # set_fast_dwell()로 1초를 줘서 총 2초로 더 빠르게 반응한다). 포커스
        # 자체(노란 하이라이트)는 이 웜업과 무관하게 보자마자 바로 표시된다
        # (draw()의 focused 인자) - 진행바만 지연될 뿐이다.
        elapsed = now - self._enter_time
        active_elapsed = max(0.0, elapsed - DWELL_GRACE_SECONDS)
        progress = min(1.0, active_elapsed / self.dwell_seconds)
        # 상태 배지의 "감지 0.4s" 유예 카운트다운 표시용 - 진행바가 실제로
        # 채워지기 전(그레이스 구간)에는 이 값을, 그 이후엔 0을 남긴다.
        self.last_grace_remaining = max(0.0, DWELL_GRACE_SECONDS - elapsed)
        fired = False
        if progress >= 1.0 or force_fire:
            fired = True
            progress = 1.0
            self._enter_time = now  # 재응시 시 재실행 가능하도록 리셋
            self._focus_lost_since = None
            self._flash_until = now + 0.4
        self.last_progress = progress
        return progress, fired

    def _draw_thumbnail_card(self, painter, rx, ry, rw, label_h):
        """썸네일을 칸 왼쪽에 잘리지 않게 통째로 보여주고(가로/세로 비율
        유지, 남는 공간은 가운데 정렬), 그 오른쪽에 제목 + 채널명을 배치한다.
        카드 자체가 가로로 넓은 비율(2열×4행 그리드)이라 위/아래 쌓는 배치보다
        왼쪽 썸네일 + 오른쪽 텍스트가 더 잘 어울린다는 피드백으로 바꿨다.
        이전엔 카드 폭을 꽉 채우려고 위아래를 크롭했는데, 그러면 썸네일
        위쪽/아래쪽이 잘려 보인다는 피드백이 있어 크롭 없이 통째로 보이게 한
        방식은 그대로 유지한다."""
        painter.save()
        painter.setClipRect(rx, ry, rw, label_h)

        thumb_band_w = int(rw * 0.4)
        scaled = _scaled_thumbnail(self.thumbnail, thumb_band_w, label_h)
        thumb_x = rx + (thumb_band_w - scaled.width()) // 2
        thumb_y = ry + (label_h - scaled.height()) // 2
        painter.drawPixmap(thumb_x, thumb_y, scaled)

        if self.badge:
            badge_font = QFont(FONT_FAMILY, 11)
            badge_font.setBold(True)
            painter.setFont(badge_font)
            metrics = painter.fontMetrics()
            badge_w = metrics.horizontalAdvance(self.badge) + SPACE_1 * 2
            badge_h = SPACE_2
            badge_x = thumb_x + scaled.width() - badge_w - SPACE_1
            badge_y = thumb_y + scaled.height() - badge_h - SPACE_1
            # 종이 톤 배지 - 강조색 채움 + 종이색 글자(그라데이션/투명도 없이 직접적으로).
            painter.setPen(Qt.NoPen)
            painter.setBrush(ACCENT_TERRACOTTA)
            painter.drawRoundedRect(badge_x, badge_y, badge_w, badge_h, DWELL_BAR_RADIUS, DWELL_BAR_RADIUS)
            painter.setPen(PAPER_CARD)
            painter.drawText(badge_x, badge_y, badge_w, badge_h, Qt.AlignCenter, self.badge)

        text_x = rx + thumb_band_w + SPACE_2
        text_w = rw - thumb_band_w - SPACE_2 - SPACE_2
        title_h = int(label_h * 0.62)

        title_font = QFont(FONT_FAMILY, 16)
        title_font.setBold(True)
        painter.setPen(INK_COLOR)
        painter.setFont(title_font)
        painter.drawText(
            text_x, ry, text_w, title_h,
            Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap, self.label,
        )

        if self.subtitle:
            sub_y = ry + title_h
            sub_h = label_h - title_h
            painter.setPen(INK_MUTED)
            painter.setFont(QFont(FONT_FAMILY, 13))  # 기존 11
            painter.drawText(
                text_x, sub_y, text_w, sub_h,
                Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, self.subtitle,
            )
        painter.restore()

    def draw(self, painter, now, progress=0.0, focused=False):
        x, y, w, h = self.rect
        rx, ry = x + CARD_INSET, y + CARD_INSET
        rw, rh = w - 2 * CARD_INSET, h - 2 * CARD_INSET

        # 화면 가장자리의 원형 dwell 게이지(_draw_zone_progress_ring,
        # draw_and_dispatch에서 그림)가 이제 카드 안쪽까지 걸쳐 들어오는
        # 크기라, 그 자리에 있던 콘텐츠(제목/부제/아이콘)를 게이지 지름만큼
        # 안쪽으로 밀어서 겹치지 않게 한다. 트래커가 꺼져 게이지가 안 그려질
        # 때도 항상 이만큼 예약해둔다 - 켜고 끌 때마다 글자 줄바꿈이 바뀌면
        # 더 헷갈린다(grace_reserve와 같은 이유).
        ring_reserve = 2 * _progress_ring_radius() + SPACE_1

        # "밝아짐"(lit) 판정은 focused(응시/클릭 즉시)만 본다 - progress는
        # DWELL_GRACE_SECONDS가 지나야 움직이기 시작하므로, 예전처럼
        # "focused or progress > 0.0"으로 같이 보면 그레이스가 막 끝난
        # 순간 다른 카드가 아직 남은 진행률 잔상으로 동시에 밝아 보이는
        # 버그가 있었다(ARCHITECTURE.txt 잔상 이슈). fired 직후 짧은
        # flash 구간은 lit을 유지해 "눌렸다"는 피드백을 잠깐 남긴다.
        fired_flash = now < self._flash_until
        lit = focused or fired_flash

        # 대기 카드에 아주 옅은 소프트 섀도우를 준다 - 예전엔 그림자가
        # 전혀 없어서 카드가 배경과 같은 평면에 눌러 붙은 것처럼 밋밋해
        # 보인다는 피드백("너무 단조로워")이 있었다. QPainter엔 실제
        # 블러가 없어서, 점점 커지고 옅어지는 반투명 레이어 3장을 겹쳐
        # 흉내낸다 - 예전 Bauhaus의 하드 오프셋 그림자(딱 붙은 검정
        # 사각형)와는 달리 부드럽게 번지는 느낌만 살짝 남기는 정도.
        # 응시/발동 중인 카드는 채움 자체가 이미 강한 대비라 그림자를
        # 안 더한다.
        if not lit:
            painter.setPen(Qt.NoPen)
            for i, alpha in ((6, 10), (4, 16), (2, 22)):
                shadow = QColor(INK_COLOR)
                shadow.setAlpha(alpha)
                painter.setBrush(shadow)
                painter.drawRoundedRect(rx - i // 2, ry - i // 2 + i, rw + i, rh + i,
                                         CARD_RADIUS, CARD_RADIUS)

        painter.setPen(Qt.NoPen)
        if lit:
            # 응시 중이든(포커스만) 막 발동했든(fired_flash) 카드 전체를
            # 빨간계열(테라코타)로 - 예전엔 응시만으로는 흰색으로만 밝아지고
            # 진짜 발동 때만 빨개졌는데, "시선이 온 칸도 빨간계열로 보이게
            # 해달라"는 요청으로 둘을 통일했다. 응시/발동 구분은 우측 상태
            # pill 문구("인식 중"/"실행")로 유지.
            painter.setBrush(ACCENT_TERRACOTTA)
        elif self.invert:
            painter.setBrush(INK_COLOR)
        else:
            painter.setBrush(PAPER_CARD)
        painter.drawRoundedRect(rx, ry, rw, rh, CARD_RADIUS, CARD_RADIUS)

        # 대기 상태의 카드만 옅은 테두리로 구획을 한 번 더 보강한다(응시/발동
        # 중인 카드는 채움 자체가 이미 충분한 대비를 준다).
        if not lit and not self.invert:
            pen = QPen(PAPER_BORDER)
            pen.setWidth(1)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rx, ry, rw, rh, CARD_RADIUS, CARD_RADIUS)

        inverted_text = lit or self.invert
        ink = PAPER_CARD if inverted_text else INK_COLOR
        ink_muted = PAPER_CARD if inverted_text else INK_MUTED

        # 하단 진행 트랙(bar)은 없앴다 - dwell 진행률은 이제 화면 가장자리의
        # 원형 게이지(_draw_zone_progress_ring, draw_and_dispatch에서 그림)로만
        # 보여준다. 그 바가 쓰던 세로 공간을 라벨 영역이 그대로 돌려받는다.
        label_h = rh - SPACE_2
        # 카드 자체(배경/테두리/클립 영역)는 rx/rw 그대로 두고, 그 안의
        # 콘텐츠(썸네일/아이콘/제목/부제)만 이 좁혀진 영역 기준으로 그려서
        # 화면 가장자리의 원형 게이지와 겹치지 않게 한다. 게이지는 열(col)의
        # 바깥쪽 가장자리에만 그려지지만(_draw_zone_progress_ring), 제목은
        # 항상 콘텐츠 왼쪽에 고정으로 그려지기 때문에 왼쪽 열에서만 게이지
        # 쪽(왼쪽)을 밀어내면 왼쪽 열 카드만 제목이 더 안쪽으로 밀려
        # 오른쪽 열과 다르게 보이는 문제가 있었다 - 양쪽 열 모두 좌우
        # 대칭으로 똑같이 밀어서, 어느 열이든 제목/아이콘 위치가 동일하게
        # 보이게 한다(그만큼 콘텐츠 폭은 좁아지지만 일관성이 우선). 다만 이
        # 좌우 대칭 예약은 제목+부제가 있는 카드(홈/뉴스/영상 목록)에만
        # 적용한다 - 닫기/이전/이후처럼 부제 없는 좁은 여백 버튼까지 양쪽
        # 다 줄이면 콘텐츠 폭이 모자라 아이콘과 글자가 겹치는 문제가
        # 있었다. 그런 버튼은 원래대로 열(col)의 바깥쪽 한쪽만 예약한다.
        if self.subtitle or self.thumbnail is not None:
            content_rx = rx + ring_reserve
            content_rw = rw - 2 * ring_reserve
        else:
            col = self.zone % 2
            content_rx = rx + (ring_reserve if col == 0 else 0)
            content_rw = rw - ring_reserve
        if self.thumbnail is not None:
            self._draw_thumbnail_card(painter, content_rx, ry, content_rw, label_h)
        elif self.subtitle:
            # drawText(rect, ...)는 rect를 줄바꿈 폭 계산에만 쓰고 실제로 그
            # 영역 밖으로 넘치는 걸 막아주진 않는다 - 긴 제목/요약이 카드 밖
            # (버튼 칸이나 옆/아래 카드)으로 새지 않도록 명시적으로 클립한다.
            painter.save()
            painter.setClipRect(rx, ry, rw, label_h)

            # 우측 상태 배지(대기/인식 중/실행) - 카드 자체가 응시 중에도
            # 빨개지므로(위 lit 분기), 인식 중/실행 둘 다 흰 바탕+빨간 글자로
            # 그려서 빨간 카드 위에서도 또렷하게 보이게 하고 문구로만 구분한다.
            if lit:
                pill_bg, pill_fg = PAPER_CARD, ACCENT_TERRACOTTA
                pill_text = "실행" if fired_flash else "인식 중"
            else:
                pill_bg, pill_fg, pill_text = PILL_BG_IDLE, INK_MUTED, "대기"
            pill_font = QFont(FONT_FAMILY, 14)
            pill_font.setBold(True)
            painter.setFont(pill_font)
            pill_w = painter.fontMetrics().horizontalAdvance(pill_text) + SPACE_2 * 2
            pill_h = ZONE_LABEL_ROW_H - 4
            pill_x = rx + rw - SPACE_3 - pill_w
            pill_y = ry + SPACE_2
            painter.setPen(Qt.NoPen)
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(pill_x, pill_y, pill_w, pill_h, pill_h // 2, pill_h // 2)
            painter.setPen(pill_fg)
            painter.drawText(pill_x, pill_y, pill_w, pill_h, Qt.AlignCenter, pill_text)

            # 아이콘이 있으면 옛 Bauhaus 레이아웃처럼 카드 오른쪽에 크게
            # 배치한다(우하단 작은 배지가 아니라) - 제목/부제 텍스트 폭은
            # 그만큼 줄여서 아이콘 밑으로 안 깔리게 한다.
            content_top = ry + ZONE_LABEL_ROW_H + SPACE_2
            content_h = label_h - ZONE_LABEL_ROW_H - SPACE_2
            icon_size = int(min(content_rw * 0.22, content_h * 0.62)) if self.icon_pixmap else 0
            # 이루매 캐릭터(icon_raw)는 배경 상자 없이 원색 그대로만 떠 있어서,
            # 상자로 감싸인 다른 아이콘(캘리브레이션/종료 등)과 같은 크기로
            # 그리면 상대적으로 존재감이 작아 보인다는 피드백에 조금 더 크게
            # 그린다 - text_w/icon_reserve도 이 커진 크기 기준으로 예약해야
            # 부제 텍스트가 커진 아이콘 밑으로 안 깔린다.
            display_icon_size = int(icon_size * 1.3) if self.icon_raw else icon_size
            # 응시(포커스) 중엔 아이콘 왼쪽에 그레이스 카운트다운("감지 0.8s")이
            # 추가로 뜨는데, 이 폭을 미리 안 빼두면 부제 2번째 줄이 그 자리까지
            # 채워졌다가 카운트다운 문구와 겹쳐 보인다(포커스 시에만 나타나는
            # 문구라 실사용 중 우연히 발견하기 쉬운 버그). DWELL_GRACE_SECONDS가
            # 항상 한 자리 초(0.0~0.9s)라 문구 길이가 고정이므로, 상시로 이만큼을
            # 더 예약해서 포커스 여부와 무관하게 부제 줄바꿈이 일정하게 한다.
            grace_reserve = 0
            if self.icon_pixmap:
                grace_metrics = QFontMetrics(QFont(FONT_FAMILY, 14, QFont.Bold))
                grace_reserve = grace_metrics.horizontalAdvance("감지 0.0s") + SPACE_1 * 2
            icon_reserve = display_icon_size + SPACE_3 + grace_reserve if self.icon_pixmap else 0
            text_w = content_rw - 2 * SPACE_3 - icon_reserve
            # 아이콘이 왼쪽이면(icon_left) 글자 블록을 아이콘 폭만큼 오른쪽으로
            # 밀어서 시작한다 - 폭(text_w)은 그대로라 줄바꿈 결과는 동일하다.
            text_x = content_rx + SPACE_3 + (icon_reserve if self.icon_left else 0)
            # 제목만 가운데로 갈 수 있다(center_title) - 부제는 항상 왼쪽.
            title_align = Qt.AlignHCenter if self.center_title else Qt.AlignLeft
            # title_center_full이면 제목을 아이콘 반영 없이 카드 전체 폭
            # (content_rx/content_rw) 기준으로 그린다 - center_title(text_x/
            # text_w, 아이콘 뺀 글자 영역 안 가운데)과 다른 기준점. 부제는
            # 이 분기와 무관하게 항상 text_x/text_w를 그대로 쓴다.
            if self.title_center_full:
                title_x, title_w, title_align = content_rx, content_rw, Qt.AlignHCenter
            else:
                title_x, title_w = text_x, text_w

            # 제목이 한 줄로 끝나는 짧은 라벨(홈)이든 여러 줄로 감싸지는 긴
            # 제목(뉴스 헤드라인 등)이든, 실제 줄바꿈된 높이를 boundingRect로
            # 미리 재서 title_h/sub_h를 정확히 잡는다 - 예전엔 한 줄 높이로
            # 고정해서 2줄 이상으로 감싸지는 제목의 아랫줄이 클립되어 잘려
            # 보이는 버그가 있었다(뉴스 카드에서 "글자가 깨진다"는 증상).
            title_font = QFont(FONT_FAMILY, (self.title_font_size or 26) - 2)
            if self.title_extra_bold:
                title_font.setWeight(QFont.Black)  # 일반 Bold보다 한 단계 더 굵게
            else:
                title_font.setBold(True)
            painter.setFont(title_font)
            title_h = painter.fontMetrics().boundingRect(
                0, 0, title_w, 10000, Qt.TextWordWrap, self.label,
            ).height() + SPACE_1

            sub_font = QFont(FONT_FAMILY, 15)
            painter.setFont(sub_font)
            sub_line_h = painter.fontMetrics().height()
            sub_h = painter.fontMetrics().boundingRect(
                0, 0, text_w, 10000, Qt.TextWordWrap, self.subtitle,
            ).height()

            # 제목+부제 블록은 콘텐츠 영역 세로 중앙에 오도록 배치한다 -
            # 예전엔 블록을 아래쪽 기준으로 배치해서(content_h - block_h),
            # 제목이 한 줄이냐 두 줄 이상으로 감싸이냐에 따라 block_h가
            # 달라져 카드마다 제목 시작 위치가 들쭉날쭉해 보였다(뉴스 카드
            # 피드백). 맨 위 고정으로 한 번 바꿨더니 이번엔 상태 배지 바로
            # 밑에 붙어 카드 전체(특히 아이콘이 세로 중앙에 있는 홈 카드)
            # 기준으로 너무 높아 보인다는 피드백이 나왔다. 세로 중앙 정렬은
            # 아이콘 중앙 정렬(icon_y, 아래)과 기준점이 같아 시각적으로도
            # 자연스럽고, 맨 아래 기준 배치보다 제목 길이에 따른 위치 편차도
            # 절반으로 줄어든다.
            # 사용자 요청: 제목과 부제 사이에 빈 줄 여백을 두고 구분선을 그
            # 중간에 놓는다 - 고정 SPACE_2 대신 부제 폰트의 실제 한 줄
            # 높이(sub_line_h)를 빈 줄 몫으로 쓴다. 빈 줄 1개 -> 여백을 더
            # 늘려 3개 -> 부제를 한 줄 올려달라는 요청으로 다시 2개로 조정.
            divider_reserve = sub_line_h * 2 if self.show_divider else 0
            block_h = title_h + divider_reserve + sub_h
            title_y = content_top + max(0, (content_h - block_h) // 2)

            painter.setPen(ink)
            painter.setFont(title_font)
            painter.drawText(
                title_x, title_y, title_w, title_h,
                title_align | Qt.AlignVCenter | Qt.TextWordWrap, self.label,
            )

            sub_y = title_y + title_h + divider_reserve
            if self.show_divider:
                line_y = title_y + title_h + divider_reserve // 2
                pen = QPen(DIVIDER_COLOR)
                pen.setWidth(1)
                painter.setPen(pen)
                painter.drawLine(text_x, line_y, text_x + text_w, line_y)
            painter.setPen(ink_muted)
            painter.setFont(sub_font)
            painter.drawText(
                text_x, sub_y, text_w, sub_h,
                Qt.AlignLeft | Qt.TextWordWrap, self.subtitle,
            )

            if self.icon_pixmap:
                # 카드 오른쪽(icon_left면 왼쪽)에 크게, 콘텐츠 영역(상태 배지
                # 줄 밑 ~ 진행바 위) 전체를 기준으로 세로 정중앙에 배치한다 -
                # 이전엔 제목 블록 위 좁은 틈 안에서만 중앙을 잡아서 카드
                # 전체로 보면 여전히 위쪽에 몰려 보였다("이게 어떻게 중간이야"
                # 피드백).
                icon_y = content_top + max(0, (content_h - display_icon_size) // 2)

                if self.icon_raw:
                    # 원색 캐릭터 일러스트 그대로 - 배경 상자/단색화 없이
                    # 비율만 유지해서 칸에 맞춘다(상자가 없어 카드 모서리
                    # 클리핑 여지가 없으므로 여백은 기존과 동일하게 유지).
                    if self.icon_left:
                        icon_x = content_rx + SPACE_3 + SPACE_1
                    else:
                        icon_x = content_rx + content_rw - display_icon_size - SPACE_3 - SPACE_1
                    scaled = _scaled_thumbnail(self.icon_pixmap, display_icon_size, display_icon_size)
                    if scaled is not None:
                        px = icon_x + (display_icon_size - scaled.width()) // 2
                        # display_icon_size(정사각형 박스 기준 값)가 아니라
                        # 실제 렌더 높이(scaled.height())로 세로 중앙을 잡는다
                        # - 정사각형에 가까운 아이콘은 둘이 거의 같아서 기존과
                        # 동일하게 보이지만, 가로로 긴 이미지는 이 값이 크게
                        # 달라서 display_icon_size로 잡으면 카드 밖으로 넘친다.
                        py = content_top + (content_h - scaled.height()) // 2
                        painter.drawPixmap(px, py, scaled)
                else:
                    # 대기 상태 아이콘 뒤에 "아이콘 상자" 배경(하늘색, ICON_BACKDROP)을
                    # 깔아준다 - 흰 카드 위에 아이콘만 덩그러니 떠 있어 밋밋해
                    # 보인다는 피드백("너무 단조로워")에 대한 대응. 응시/발동
                    # 중엔 카드 자체가 이미 강조색으로 꽉 차서 배경 상자를 더하지
                    # 않는다. 완전한 원이 아니라 모서리가 약간 둥근 사각형으로
                    # 그린다(요청 반영).
                    #
                    # 이 상자는 아이콘보다 1.44배 커서(box), 예전처럼 아이콘
                    # 자체 크기만 기준으로 오른쪽 여백을 잡으면 상자의 오른쪽
                    # 절반이 카드의 둥근 모서리 밖으로 삐져나가 잘려 보인다
                    # ("아이콘 박스가 잘리는 느낌" 피드백). 상자의 오른쪽 끝이
                    # 카드 오른쪽 안쪽 여백(SPACE_2)에 오도록 아이콘 중심을
                    # 상자 절반 폭만큼 미리 왼쪽으로 물려서 계산한다.
                    box = int(icon_size * 1.44)
                    if self.icon_left:
                        # 같은 논리를 왼쪽으로 뒤집은 것 - 상자의 **왼쪽** 끝이
                        # 카드 왼쪽 안쪽 여백(SPACE_2)에 오도록 맞춘다.
                        icon_x = content_rx + SPACE_2 + (box - icon_size) // 2
                    else:
                        icon_x = content_rx + content_rw - SPACE_2 - (box + icon_size) // 2
                    box_x = icon_x + icon_size // 2 - box // 2
                    box_y = icon_y + icon_size // 2 - box // 2
                    if not lit:
                        painter.setPen(Qt.NoPen)
                        painter.setBrush(ICON_BACKDROP)
                        painter.drawRoundedRect(box_x, box_y, box, box,
                                                 int(box * 0.28), int(box * 0.28))

                    # 대기 상태에서도 아이콘을 강조색(빨강)으로 그려서 카드마다
                    # 포인트가 상시로 보이게 한다 - 응시/발동 중엔 카드 자체가
                    # 이미 빨간색이라 아이콘은 대비를 위해 흰색으로 뒤집는다.
                    icon_color = PAPER_CARD if lit else ACCENT_TERRACOTTA
                    scaled = tinted_icon(self.icon_pixmap, icon_color, icon_size)
                    if scaled is not None:
                        px = icon_x + (icon_size - scaled.width()) // 2
                        py = icon_y + (icon_size - scaled.height()) // 2
                        painter.drawPixmap(px, py, scaled)

                # 그레이스 구간("감지 0.4s") - 진행바가 실제로 채워지기 전,
                # 응시가 감지되고 있다는 걸 짧은 카운트다운 문구로 알려준다.
                if focused and self.last_grace_remaining > 0.0:
                    grace_font = QFont(FONT_FAMILY, 14)  # 예전 11pt는 고정폭 70px 상자에 잘려서 13→14pt로 키움
                    grace_font.setBold(True)
                    painter.setFont(grace_font)
                    painter.setPen(ink_muted)
                    grace_text = f"감지 {self.last_grace_remaining:.1f}s"
                    # 고정폭 상자 대신 실제 렌더 폭(QFontMetrics)만큼 상자를 잡아서
                    # 글자가 잘리지 않게 한다(예전엔 70px로 고정해서 이 폭보다
                    # 넓은 텍스트가 clip돼 잘려 보였다).
                    grace_w = painter.fontMetrics().horizontalAdvance(grace_text) + SPACE_1
                    # 카운트다운은 아이콘 바깥쪽이 아니라 글자 쪽(아이콘과 글자
                    # 사이)에 둔다 - icon_reserve에 이 폭을 이미 예약해뒀으므로
                    # 어느 쪽이든 제목/부제와 겹치지 않는다.
                    if self.icon_left:
                        grace_x, grace_align = icon_x + display_icon_size + SPACE_1, Qt.AlignLeft
                    else:
                        grace_x, grace_align = icon_x - grace_w - SPACE_1, Qt.AlignRight
                    painter.drawText(
                        grace_x, icon_y, grace_w, display_icon_size,
                        grace_align | Qt.AlignVCenter, grace_text,
                    )

            painter.restore()
        else:
            # 여기도 clip을 안 걸면(과거처럼) 긴 라벨("다음 추천 동영상" 등
            # 좁은 여백 버튼용 라벨)이 카드 폭을 넘어 옆 카드/버튼 위에 겹쳐
            # 그려질 수 있다 - TextWordWrap으로 2줄까지는 자연스럽게 감싸고,
            # 그래도 넘치면 clip으로 잘라서 항상 이 카드 영역 안에만 보이게 한다.
            painter.save()
            painter.setClipRect(rx, ry, rw, label_h)
            painter.setPen(ink)
            button_font = QFont(FONT_FAMILY, self.title_font_size or 16)
            button_font.setBold(True)
            painter.setFont(button_font)
            if self.icon_pixmap:
                # 아이콘+라벨을 한 덩어리로 보고, 그 덩어리 자체를 칸
                # 세로 중앙에 오도록 배치한다. 실제 줄바꿈된 텍스트 높이를
                # 재서(어림값 대신) 정확히 중앙 정렬한다.
                icon_size = int(min(content_rw * 0.5, label_h * 0.34))
                icon_color = ink if inverted_text else ACCENT_TERRACOTTA
                scaled = tinted_icon(self.icon_pixmap, icon_color, icon_size)
                icon_gap = SPACE_5  # 아이콘-글자 간격 - 좁아서 겹쳐 보인다는 피드백으로 SPACE_2->3->4->5로 키움
                text_w = content_rw - 2 * SPACE_1
                text_h = painter.fontMetrics().boundingRect(
                    0, 0, text_w, 10000, Qt.TextWordWrap, self.label,
                ).height()

                block_h = icon_size + icon_gap + text_h
                # 라벨이 길어 두 줄로 감싸이면 block_h가 label_h보다 커질 수
                # 있는데, 그때 (label_h-block_h)//2가 음수가 되면 아이콘이
                # 카드 위쪽 경계 밖(바로 위 요소)까지 밀려 올라가 글자와
                # 겹쳐 보였다 - 0 미만으로는 안 밀리게 고정한다.
                block_top = ry + max(0, (label_h - block_h) // 2)

                icon_x = content_rx + (content_rw - scaled.width()) // 2

                # 제목+부제 카드와 같은 "아이콘 상자" 배경(하늘색) - 검색/닫기/
                # 스크롤/탐색처럼 라벨만 있는 버튼도 같은 시각 언어로 통일한다.
                # 완전한 원이 아니라 모서리가 약간 둥근 사각형으로 그린다.
                if not inverted_text:
                    box = int(icon_size * 1.44)
                    bcx = icon_x + scaled.width() // 2
                    bcy = block_top + scaled.height() // 2
                    box_x = bcx - box // 2
                    box_y = bcy - box // 2
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(ICON_BACKDROP)
                    painter.drawRoundedRect(box_x, box_y, box, box,
                                             int(box * 0.28), int(box * 0.28))
                    # drawText는 현재 pen 색으로 글자를 칠하는데, 위 배경
                    # 사각형을 그리며 pen을 NoPen으로 바꿔둔 채 복원을 안 해서
                    # 라벨("검색"/"닫기" 등)이 투명하게 그려져 안 보이는
                    # 버그가 있었다 - 라벨을 그리기 전에 다시 ink로 되돌린다.
                    painter.setPen(ink)

                painter.drawPixmap(icon_x, block_top, scaled)

                text_y = block_top + icon_size + icon_gap
                painter.drawText(
                    content_rx + SPACE_1, text_y, text_w, text_h,
                    Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.label,
                )
            else:
                painter.drawText(
                    content_rx + SPACE_1, ry, content_rw - 2 * SPACE_1, label_h,
                    Qt.AlignCenter | Qt.TextWordWrap, self.label,
                )
            painter.restore()


def build_fullscreen_grid(w, h, left_specs, right_specs, rows=4,
                           title_font_size=None, title_extra_bold=False, invert=False,
                           show_divider=False):
    """화면 전체를 2열×rows행으로 나눈다. spec은 (label, action) /
    (label, action, subtitle) / (label, action, subtitle, thumbnail) /
    (label, action, subtitle, thumbnail, badge) 중 하나 - subtitle이 있으면
    제목+한줄설명을, thumbnail(QPixmap)까지 있으면 위쪽에 썸네일도 같이
    그리고, badge가 있으면 썸네일 우하단에 짧은 표시(영상 길이 등)를 얹는다.
    spec 자리에 None을 넣으면 그 구역엔 카드를 아예 그리지 않는다(dwell도
    안 됨) - 화면 자체에서 커스텀 배너(홈 화면 타이틀 등)를 직접 그릴 자리를
    비워둘 때 쓴다. title_font_size/title_extra_bold를 주면 이 호출로 만든
    카드들의 제목만 더 크고/굵게 그려진다(다른 화면의 카드는 영향 없음).
    invert=True면 이 호출로 만든 버튼 전부 DwellButton의 반전 스타일(영상
    재생 화면 전체화면 오버레이용)로 그려진다. show_divider=True면 제목과
    부제 사이에 구분선을 그린다(홈 화면 전용). 반환값: [DwellButton, ...]"""
    cell_w = w // 2
    cell_h = h // rows
    items = []
    for i in range(rows):
        y = i * cell_h
        if i < len(left_specs) and left_specs[i] is not None:
            spec = left_specs[i]
            label, action = spec[0], spec[1]
            subtitle = spec[2] if len(spec) > 2 else None
            thumbnail = spec[3] if len(spec) > 3 else None
            badge = spec[4] if len(spec) > 4 else None
            items.append(DwellButton((0, y, cell_w, cell_h), label, action, i * 2,
                                      subtitle=subtitle, thumbnail=thumbnail, badge=badge,
                                      title_font_size=title_font_size, title_extra_bold=title_extra_bold,
                                      invert=invert, show_divider=show_divider))
        if i < len(right_specs) and right_specs[i] is not None:
            spec = right_specs[i]
            label, action = spec[0], spec[1]
            subtitle = spec[2] if len(spec) > 2 else None
            thumbnail = spec[3] if len(spec) > 3 else None
            badge = spec[4] if len(spec) > 4 else None
            x = w - cell_w
            items.append(DwellButton((x, y, cell_w, cell_h), label, action, i * 2 + 1,
                                      subtitle=subtitle, thumbnail=thumbnail, badge=badge,
                                      title_font_size=title_font_size, title_extra_bold=title_extra_bold,
                                      invert=invert, show_divider=show_divider))
    return items


def build_margin_grid(w, h, left_specs, right_specs, rows=4, margin_frac=0.18, invert=False):
    """컨텐츠 읽기/재생 화면용 레이아웃 - 버튼을 양쪽 가장자리 여백에만 배치하고
    가운데는 컨텐츠 표시 전용으로 비워둔다. spec 자리에 None을 넣으면 그
    구역엔 버튼을 아예 그리지 않는다(build_fullscreen_grid와 동일한 규칙) -
    쓰지 않는 칸을 빈 버튼으로 남기지 않고 완전히 없애고 싶을 때 쓴다.
    invert=True면 DwellButton의 반전 스타일(영상 재생 전체화면용)로 그려진다.
    반환값: (items, content_rect)."""
    margin_w = int(w * margin_frac)
    cell_h = h // rows
    items = []
    for i in range(rows):
        y = i * cell_h
        if i < len(left_specs) and left_specs[i] is not None:
            label, action = left_specs[i]
            items.append(DwellButton((0, y, margin_w, cell_h), label, action, i * 2, invert=invert))
        if i < len(right_specs) and right_specs[i] is not None:
            label, action = right_specs[i]
            x = w - margin_w
            items.append(DwellButton((x, y, margin_w, cell_h), label, action, i * 2 + 1, invert=invert))
    content_rect = (margin_w, 0, w - margin_w, h)
    return items, content_rect


def _rect_contains(rect, point):
    x, y, w, h = rect
    px, py = point
    return x <= px < x + w and y <= py < y + h


def _draw_zone_progress_ring(painter, rect, progress):
    """카드 바깥쪽(화면 가장자리 여백)에 그리는 원형 dwell 게이지. rect는
    build_fullscreen_grid가 만든 셀 전체 rect라 x==0이면 왼쪽 열(화면 왼쪽
    가장자리 쪽), 아니면 오른쪽 열(화면 오른쪽 가장자리 쪽)이다 - 카드 자체는
    그보다 CARD_INSET만큼 안쪽에서 시작하므로 이 게이지는 카드 안 아이콘/
    글자와 절대 겹치지 않는다. main.py의 예전 blink toggle 진행률 표시(지금은
    상태 문구에 남은 시간 텍스트로 흡수됨)와 같은 스타일(트랙 링 + 시계
    방향으로 채워지는 호)이다."""
    x, y, w, h = rect
    r = _progress_ring_radius()
    stroke = max(3, r // 4)
    edge = r + ZONE_PROGRESS_RING_EDGE_PAD
    cx = x + edge if x == 0 else x + w - edge
    cy = y + h // 2
    # PAPER_BORDER는 PAPER_BG와 같은 회색이라(흰 카드 위에서만 옅게 보이도록
    # 고른 색) 이 게이지가 앉는 회색 여백 위에서는 안 보인다 - main.py의
    # 예전 blink toggle 진행률 표시가 같은 이유로 BORDER_COLOR 대신 INK_MUTED를
    # 쓴 것과 동일하게 트랙 링 색을 INK_MUTED로 쓴다.
    pen = QPen(INK_MUTED)
    pen.setWidth(stroke)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)
    if progress > 0.0:
        pen = QPen(SUCCESS_COLOR)
        pen.setWidth(stroke)
        painter.setPen(pen)
        painter.drawArc(cx - r, cy - r, r * 2, r * 2,
                         90 * 16, int(-min(progress, 1.0) * 360 * 16))


def draw_and_dispatch(items, painter, zone_index, now, handler, mouse_click=None, voice_command=None,
                       on_dwell_fire=None, tracking_on=False):
    """items의 각 DwellButton을 그리고, zone_index와 일치하는 버튼만 dwell을
    진행시켜 완료 시 handler(action)을 호출한다. mouse_click=(x,y)면 그 좌표를
    포함하는 버튼을, voice_command=="click"이면 포커스된 버튼을, voice_command가
    어떤 버튼의 action과 같으면 그 버튼을 dwell과 무관하게 즉시 실행한다.

    on_dwell_fire(zone)는 force_fire(마우스 클릭/음성 "선택")가 아니라 순수하게
    시선이 dwell_seconds 동안 그 자리에 머물러서 발동된 경우에만 호출된다 -
    이건 WebGazer(Papoutsaki et al., 2016)가 마우스 클릭 위치를 "그 순간
    사용자가 실제로 보고 있던 지점"의 근사 정답으로 삼아 계속 자가보정하는
    것과 같은 원리를 우리 dwell 방식에 적용한 것이다. 강제 실행(마우스/음성)은
    시선 예측과 무관하게 트리거될 수 있어 정답 신호로 못 쓰지만, 순수 dwell
    완주는 모델이 그 구역을 dwell_seconds(웜업 포함 보통 2~3초) 내내 흔들림
    없이 예측했다는 뜻이라 정답으로 볼 만하다(사용자가 원치 않는 카드였다면
    그 몇 초 사이 눈을 돌려 발동을 피할 여지가 충분히 있었다).

    tracking_on=True면 각 버튼이 있는 화면 가장자리 여백에 원형 dwell 게이지
    (_draw_zone_progress_ring)를 같이 그린다 - 아이트래커가 꺼져 있으면(dwell
    자체가 안 걸리는 상태) 게이지도 같이 사라진다."""
    for btn in items:
        focused = zone_index is not None and btn.zone == zone_index
        mouse_hit = mouse_click is not None and _rect_contains(btn.rect, mouse_click)
        # voice_command가 버튼의 action과 같으면("이전 페이지", "음량 높이기",
        # "3번" 등) 시선이 어디 있든 그 버튼을 바로 누른다 - 명령 id를 action
        # 문자열과 똑같이 맞춰둬서(core/voice_recognition.py의 BUTTON_COMMANDS)
        # 여기서 별도 매핑 없이 비교만 하면 된다. 그 화면에 없는 버튼 이름을
        # 말하면 어느 버튼과도 안 맞아 아무 일도 일어나지 않는다.
        #
        # command_candidates()는 한 말이 화면에 따라 다른 action을 가리키는
        # 경우를 풀어준다("이전 페이지" -> 목록 화면의 prev_page / 문서 뷰어의
        # prev). 후보를 늘어놓고 이 화면에 실제로 있는 버튼이 이긴다.
        voice_hit = btn.action in command_candidates(voice_command)
        force_fire = mouse_hit or voice_hit or (voice_command == "click" and focused)
        progress, fired = btn.update_focused(focused, now, force_fire=force_fire)
        btn.draw(painter, now, progress, focused=focused)
        if tracking_on:
            _draw_zone_progress_ring(painter, btn.rect, progress)
        if fired:
            handler(btn.action)
            if not force_fire and on_dwell_fire is not None:
                on_dwell_fire(btn.zone)


def search_input_rect(w, h):
    """검색어 대기 배너 위에 얹는 QLineEdit의 위치/크기 - MainWindow가 실제
    위젯을 이 좌표로 옮겨서 보여준다. 배너 레이아웃과 한 곳에서만 계산해야
    QLineEdit이 텍스트/스피너와 안 겹친다."""
    box_w = int(w * 0.34)
    box_h = SPACE_6
    x = w // 2 - box_w // 2
    y = int(h * 0.46)
    return x, y, box_w, box_h


def _draw_mic_spinner(painter, cx, cy, now, radius=SPACE_1 + SPACE_1 // 2):
    painter.save()
    painter.translate(cx, cy)
    painter.rotate((now * 260) % 360)
    pen = QPen(ACCENT_TERRACOTTA)
    pen.setWidth(3)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawArc(-radius, -radius, radius * 2, radius * 2, 0, 270 * 16)
    painter.restore()


def _draw_waveform(painter, cx, cy, now, bar_count=5, bar_w=5, gap=4, max_h=SPACE_4, active=True):
    """마이크 아이콘 옆에 그리는 작은 음성 파형 - VoiceListener가 실시간 음량
    레벨을 안 주기 때문에(listen_in_background는 문장 단위 콜백만 준다) 진짜
    음량 기반은 아니고, 막대마다 위상/속도를 다르게 준 시간 기반 애니메이션
    이다. 그래도 여러 막대가 제각각 출렁이면 "지금 목소리를 듣고 있다"는
    느낌은 충분히 준다. active=False(인식 처리 중이라 더 이상 안 듣는 상태)면
    출렁임을 멈추고 낮은 고정 높이로 표시해 상태 차이를 눈으로 구분되게 한다."""
    total_w = bar_count * bar_w + (bar_count - 1) * gap
    x0 = cx - total_w // 2
    painter.setPen(Qt.NoPen)
    painter.setBrush(ACCENT_TERRACOTTA if active else INK_MUTED)
    for i in range(bar_count):
        if active:
            level = 0.35 + 0.65 * abs(math.sin(now * 5.0 + i * 0.9))
        else:
            level = 0.22
        bar_h = max(4, int(max_h * level))
        bx = x0 + i * (bar_w + gap)
        by = cy - bar_h // 2
        painter.drawRoundedRect(bx, by, bar_w, bar_h, 2, 2)


def draw_awaiting_query_banner(painter, w, h, elapsed=None, time_limit=None, recognizing=False):
    """음성으로 검색어를 기다리는 중임을 화면 정중앙에 크게 표시한다.
    예전에 쓰던 키보드 입력창(다이얼로그)만큼 눈에 띄어야, "검색이 활성화
    안 되는" 것처럼 보이지 않는다 - 구석의 작은 글씨로는 놓치기 쉬웠다.

    elapsed/time_limit(초)을 주면 한 발화당 녹음 가능 시간(phrase_time_limit)이
    얼마나 남았는지 줄어드는 막대 + 숫자로 보여준다. recognizing=True면
    (recognize_google 호출 중) "인식 처리 중"으로, 아니면 "듣고 있어요"로
    문구를 바꿔서 마이크가 계속 살아있다는 걸 보여준다 - 이 표시가 예전엔
    화면 맨 아래 구석에 잠깐 스쳐 지나가서 있는지도 모르고 지나치기 쉬웠다."""
    title_font = QFont(FONT_FAMILY, 28)
    title_font.setBold(True)
    painter.setPen(INK_COLOR)
    painter.setFont(title_font)
    painter.drawText(0, 0, w, int(h * 0.36), Qt.AlignCenter, "검색어를 말씀하거나 입력하세요")

    now = time.time()
    mic_cy = int(h * 0.40)
    icon_size = SPACE_6
    wave_bar_count, wave_bar_w, wave_gap = 5, 5, 4
    wave_w = wave_bar_count * wave_bar_w + (wave_bar_count - 1) * wave_gap
    group_gap = SPACE_2
    group_w = icon_size + group_gap + wave_w
    icon_cx = w // 2 - group_w // 2 + icon_size // 2
    wave_cx = icon_cx + icon_size // 2 + group_gap + wave_w // 2

    # 마이크가 계속 살아있다는 걸 보여주는 회전 링(장식) + 실제 마이크 아이콘
    # (종이 배경에 바로 얹으니 다색 원본 대신 잉크색 단색 틴트로).
    _draw_mic_spinner(painter, icon_cx, mic_cy, now, radius=icon_size // 2 + SPACE_1)
    mic_pix = load_icon("icons8-mic-96.png")
    if mic_pix:
        scaled = tinted_icon(mic_pix, ACCENT_TERRACOTTA, icon_size)
        if scaled is not None:
            painter.drawPixmap(icon_cx - scaled.width() // 2, mic_cy - scaled.height() // 2, scaled)

    # recognizing(인식 처리 중)일 땐 더 이상 듣고 있는 게 아니므로 파형을 멈춘다.
    _draw_waveform(painter, wave_cx, mic_cy, now,
                   bar_count=wave_bar_count, bar_w=wave_bar_w, gap=wave_gap,
                   max_h=SPACE_4, active=not recognizing)

    painter.setPen(ACCENT_TERRACOTTA if recognizing else INK_MUTED)
    painter.setFont(QFont(FONT_FAMILY, 15))
    status = "인식 처리 중..." if recognizing else "듣고 있어요..."
    # 아이콘/파형 바로 아래에 텍스트가 붙어서 겹쳐 보였던 문제 - 아이콘
    # 하단(mic_cy + icon_size//2)에서 SPACE_2만큼 띄우고 위쪽 정렬로 그린다.
    text_y = mic_cy + icon_size // 2 + SPACE_2
    painter.drawText(0, text_y, w, SPACE_4, Qt.AlignHCenter | Qt.AlignTop, status)

    if not time_limit:
        return
    elapsed = max(0.0, min(elapsed or 0.0, time_limit))
    remaining = time_limit - elapsed
    frac_left = remaining / time_limit

    bar_w = int(w * 0.3)
    bar_h = SPACE_2
    bx = w // 2 - bar_w // 2
    by = int(h * 0.58)

    painter.setPen(Qt.NoPen)
    painter.setBrush(PAPER_BORDER)
    painter.drawRoundedRect(bx, by, bar_w, bar_h, DWELL_BAR_RADIUS, DWELL_BAR_RADIUS)
    painter.setBrush(ACCENT_TERRACOTTA)
    painter.drawRoundedRect(bx, by, max(int(bar_w * frac_left), bar_h), bar_h,
                             DWELL_BAR_RADIUS, DWELL_BAR_RADIUS)

    painter.setPen(INK_MUTED)
    painter.setFont(QFont(FONT_FAMILY, 15))
    painter.drawText(0, by + bar_h + SPACE_2, w, SPACE_4, Qt.AlignCenter, f"{remaining:.1f}초 남음")
