"""뉴스 검색 + 읽기 화면. 진입 시 백그라운드 스레드로 (1) 네이버 미러 페이지에서
기사를 원문 순서 그대로 텍스트/사진 블록으로 가져오고 (2) 사진 바이트를 내려받고
(3) 그 본문으로 Gemini API 요약을 생성한다 (원래 eyetracker 프로젝트의 Claude
요약을 Gemini로 교체 - GEMINI_API_KEY 없으면 원문 그대로 표시) - 메인 루프(시선
추적)를 네트워크 응답 대기로 멈추지 않기 위함."""

import threading
import time

from PyQt5.QtCore import Qt, QRect
from PyQt5.QtGui import QFontMetrics, QFont, QPixmap

from ui.grid import (
    build_fullscreen_grid, build_margin_grid, draw_and_dispatch, apply_common_icons, set_fast_dwell,
    draw_awaiting_query_banner, FONT_FAMILY,
)
from ui.theme import (
    SPACE_1, SPACE_2, SPACE_6, elide_text,
    PAPER_CARD, INK_COLOR, INK_MUTED, CARD_RADIUS, SUMMARY_BG,
)
from api.news import (
    search_news, fetch_article_blocks, fetch_image, summarize_article,
    fetch_category_headlines,
)
from core.voice_recognition import QUERY_WAIT_TIMEOUT
from config import PAGE_TURN_TRACKING_RESUME_SECONDS

# 검색 모드는 카드 3개 + 정렬 토글 버튼 1개로 좌우 4행(총 8구역)을 채운다 - 8구역
# dwell 그리드 규칙(zone = i*2+col)은 캘리브레이션과 맞물려 있어 행 수를 못
# 늘리므로, 정렬 버튼 자리를 만들려고 페이지당 카드 수를 4 -> 3으로 줄였다.
# 카테고리(헤드라인) 모드는 정렬이 없어 그 자리까지 카드로 써서 4개씩 보여준다.
PAGE_SIZE = 3
PAGE_SIZE_CATEGORY = 4
SORT_LABELS = {"date": "정렬: 최신순", "sim": "정렬: 관련도순"}

# 네이버 뉴스 사이트의 섹션 구성과 동일 - 카테고리 선택 화면 8구역 중
# "검색/닫기"를 뺀 나머지 6구역(2열x3행)에 배치한다.
CATEGORY_LABELS = {
    "politics": "정치",
    "economy": "경제",
    "society": "사회",
    "culture": "생활문화",
    "it_science": "IT과학",
    "world": "세계",
}
# 카테고리 버튼이 라벨 한 줄만 덩그러니 있어 카드가 허전해 보인다는 피드백 -
# 다른 카드들처럼 제목+부제 레이아웃(상태 배지/그림자 포함)을 쓰도록 한 줄
# 설명을 덧붙인다.
CATEGORY_SUBTITLES = {
    "politics": "국회, 정부, 선거 등 국내외 정치 관련 소식을 모아서 보여주며 주요 이슈를 놓치지 않게 정리해 알려드리고 정치권 동향까지 폭넓게 살펴봅니다",
    "economy": "주식, 금융, 부동산 등 경제 전반의 최신 뉴스를 확인하고 시장 흐름을 파악할 수 있도록 정리해 보여주며 관심 있는 기업 소식도 함께 전합니다",
    "society": "사건사고, 교육, 노동 등 우리 사회의 다양한 이슈를 다루며 생활과 밀접한 소식을 빠짐없이 전하고 법원 판결 등 주요 소식도 함께 다룹니다",
    "culture": "일상생활과 문화, 예술, 연예 관련 소식을 살펴보며 요즘 트렌드를 놓치지 않도록 도와드리고 공연, 전시 소식까지 폭넓게 담았습니다",
    "it_science": "인공지능, 신기술, 과학 연구 등 IT/과학 최신 뉴스를 모아 빠르게 흐름을 확인할 수 있게 정리하고 기업 동향과 연구 성과까지 다룹니다",
    "world": "해외 각국의 주요 사건과 국제 정세 관련 소식을 전하며 세계 흐름을 폭넓게 파악하도록 돕고 주요국 외교 소식까지 함께 전합니다",
}
CATEGORY_LEFT_ORDER = ["politics", "society", "it_science"]
CATEGORY_RIGHT_ORDER = ["economy", "culture", "world"]
LINE_HEIGHT = SPACE_6  # 줄 간격을 더 넓혀달라는 피드백으로 확대 (기존 32 -> 8pt 그리드 48)
SCROLL_PX_STEP = 520  # 한 번에 너무 조금씩 움직인다는 피드백으로 기존 260의 2배로 확대
FONT = QFont(FONT_FAMILY, 17)  # 눈으로 오래 읽는 화면이라 13pt는 너무 작다는 피드백으로 확대
# 기사 제목 줄만 볼드로 - _wrap_text_px의 줄바꿈 폭 계산은 FONT(Regular) 기준이라
# 폰트 크기까지 키우면 Bold 글리프가 더 넓어서 줄바꿈 계산과 실제 렌더 폭이
# 어긋나 잘려 보일 수 있다. 크기는 그대로 두고 굵기만 바꿔서 그 오차를 최소화한다.
BOLD_TITLE_FONT = QFont(FONT_FAMILY, 17)
BOLD_TITLE_FONT.setBold(True)

CARD_TITLE_MAX = 60
CARD_SUMMARY_MAX = 90

# 본문을 배경과 분리된 "종이" 카드 위에 그려서 가독성(가시성)을 높인다.
# 모든 여백은 8pt 그리드(SPACE_1=8, SPACE_6=48)를 따른다.
PAPER_PAD = SPACE_1
TEXT_PAD_X = SPACE_6   # 기사 좌우 여백 (기존 22에서 확대)
TEXT_PAD_Y = SPACE_6 + SPACE_1 * 4  # 기사 위아래 여백 - 좌우보다 더 넓혀달라는 피드백으로 별도 확대(80)


def _wrap_text_px(text, max_width_px):
    """글자 수 대신 실제 렌더 폭(QFontMetrics) 기준으로 줄바꿈한다."""
    metrics = QFontMetrics(FONT)
    words = text.split(" ")
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and metrics.horizontalAdvance(candidate) > max_width_px:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _truncate(text, limit):
    text = (text or "").strip()
    if len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


class NewsCategoryScreen:
    """뉴스 진입 시 처음 보이는 카테고리 선택 화면 - 네이버 뉴스 사이트의 섹션
    구성(정치/경제/사회/생활문화/IT과학/세계)을 그대로 따른다. 카테고리를
    고르면 그 카테고리의 헤드라인 뉴스를(NewsSelectScreen의 카테고리 모드)
    보여주고, 자유 검색은 검색 버튼을 통해서만 한다."""

    def __init__(self):
        self.buttons = None
        self.awaiting_query = False
        self.awaiting_query_started_at = None
        self._parent = None

    def on_enter(self, parent):
        self.buttons = None
        self.awaiting_query = False
        self._parent = parent

    def _apply_query(self, query):
        """main.py의 QLineEdit 제출(_on_search_input_submit)이 screen._apply_query(text)
        형태로 호출한다 - 검색어가 확정되면 news_select를 검색 모드로 초기화하고
        그쪽으로 넘어간다."""
        target = self._parent.screens["news_select"]
        target.category = None
        target.query = query
        target.items = search_news(target.query, sort=target.sort)["articles"]
        target.page = 0
        target.buttons = None
        target._skip_refetch_once = True  # 바로 위에서 이미 새로 불러왔으니 on_enter가 또 부르지 않게
        self._parent.goto("news_select")

    def _handle_action(self, parent, action):
        if action == "close":
            parent.goto("home")
        elif action == "search":
            self.awaiting_query = True
            self.awaiting_query_started_at = time.time()
            if parent.voice is not None and parent.voice.available:
                parent.voice.start_listening_for_query()
            parent.show_search_input(self)
        elif action.startswith("cat_"):
            category = action[len("cat_"):]
            target = parent.screens["news_select"]
            target.category = category
            target.query = ""
            target.items = []
            target.page = 0
            target.buttons = None
            parent.goto("news_select")

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        self._parent = parent
        if self.awaiting_query and voice_query_timeout:
            self.awaiting_query = False
            parent.hide_search_input()
        elif self.awaiting_query and voice_query_result:
            self.awaiting_query = False
            parent.hide_search_input()
            self._apply_query(voice_query_result)
        elif voice_command == "search":
            query = getattr(parent, "voice_search_query", "") or ""
            if query:
                self._apply_query(query)
            else:
                self._handle_action(parent, "search")

        if self.awaiting_query:
            if mouse_click is not None:
                self.awaiting_query = False
                if parent.voice is not None:
                    parent.voice.cancel_listening_for_query()
                parent.hide_search_input()
                mouse_click = None
            else:
                # 막대가 나타내야 하는 건 "한 발화당 녹음 길이"(PHRASE_TIME_
                # LIMIT)가 아니라 "언제 대기가 취소되는지"다 - 둘을 섞어 쓰던
                # 예전 코드는 5초 만에 막대가 비어서, 실제로는 계속 듣고 있는데도
                # 검색이 끝난 줄 알고 포기하게 만들었다.
                elapsed = parent.voice.query_wait_elapsed() if parent.voice is not None else None
                if elapsed is None:
                    elapsed = now - self.awaiting_query_started_at if self.awaiting_query_started_at else 0.0
                recognizing = getattr(parent, "voice_listening", False)
                draw_awaiting_query_banner(painter, w, h, elapsed=elapsed, time_limit=QUERY_WAIT_TIMEOUT,
                                            recognizing=recognizing)
                return

        if self.buttons is None:
            left = [("검색", "search")] + [
                (CATEGORY_LABELS[c], f"cat_{c}", CATEGORY_SUBTITLES[c]) for c in CATEGORY_LEFT_ORDER
            ]
            right = [("닫기", "close")] + [
                (CATEGORY_LABELS[c], f"cat_{c}", CATEGORY_SUBTITLES[c]) for c in CATEGORY_RIGHT_ORDER
            ]
            # 예전엔 이 카드들이 아이콘+라벨만 있는 "텍스트만" 버튼이라
            # title_font_size=18을 직접 라벨 크기로 썼는데(다른 화면보다 2pt
            # 크게), 지금은 부제(CATEGORY_SUBTITLES)가 생기면서 제목+부제
            # 카드 공식(`(title_font_size or 26) - 2`)이 적용돼 오히려 16pt로
            # 더 작아져 버렸다("제목이 너무 작다" 피드백) - 기본값(26 -> 24pt)
            # 으로 되돌려 다른 제목+부제 카드들과 맞춘다.
            self.buttons = build_fullscreen_grid(w, h, left, right, show_divider=True)
            apply_common_icons(self.buttons)
            # 카테고리 카드는 제목만 칸 가운데에 둔다(설명은 그대로 왼쪽).
            # 오른쪽 열 카드인데 제목이 칸 왼쪽 끝에 있으면 그걸 읽는 시선이
            # 좌/우 열 경계에 붙어서 왼쪽 칸으로 오분류되기 쉽다는 실사용
            # 피드백 때문이다(DwellButton.center_title 참고). 검색/닫기는
            # 아이콘+짧은 라벨짜리 여백 버튼이라 그대로 둔다.
            for btn in self.buttons:
                if btn.action.startswith("cat_"):
                    btn.center_title = True

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )


class NewsSelectScreen:
    """카테고리 헤드라인 목록과 검색 결과 목록을 함께 다룬다. self.category가
    있으면(카테고리 모드) 정렬 없이 카드 4개(PAGE_SIZE_CATEGORY)를, 없으면
    (검색 모드) 기존처럼 카드 3개 + 정렬 토글(PAGE_SIZE)을 보여준다. 검색어를
    입력하는 순간 카테고리 모드는 끝나고 검색 모드로 완전히 전환된다."""

    def __init__(self):
        self.category = None
        self.query = ""
        self.sort = "date"
        self.items = []
        self.page = 0
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False
        self.awaiting_query_started_at = None
        # 기사를 열었다 "닫기"로 돌아왔을 때만 True - 그 경우엔 목록을 다시
        # 안 불러오고 방금 보던 그대로 유지한다(NewsScreen._handle_action,
        # NewsCategoryScreen._apply_query가 이 화면으로 넘어오기 직전에 True로
        # 설정). 그 외(홈에서 새로 들어오거나 카테고리를 고른 경우)는 매번
        # 새로 불러온다 - 예전엔 self.items가 있으면 무조건 재사용해서, 뉴스
        # 화면을 완전히 나갔다 다시 들어와도 몇 시간 전 목록이 그대로
        # 보이는 문제가 있었다.
        self._skip_refetch_once = False

    def on_enter(self, parent):
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False
        if self._skip_refetch_once:
            self._skip_refetch_once = False
            return
        if self.category is not None:
            self.items = fetch_category_headlines(self.category)
        else:
            self.items = search_news(self.query, sort=self.sort)["articles"]

    def _page_size(self):
        return PAGE_SIZE_CATEGORY if self.category is not None else PAGE_SIZE

    def _page_count(self):
        page_size = self._page_size()
        return max(1, (len(self.items) + page_size - 1) // page_size)

    def _apply_query(self, query):
        # 검색어가 확정되면 카테고리 모드는 끝난다 - 이 화면에선 카테고리
        # 헤드라인과 자유 검색 결과를 동시에 보여주지 않는다.
        self.category = None
        self.query = query
        self.items = search_news(self.query, sort=self.sort)["articles"]
        self.page = 0
        self.buttons = None

    def _apply_sort(self, sort):
        self.sort = sort
        self.items = search_news(self.query, sort=self.sort)["articles"]
        self.page = 0
        self.buttons = None

    def _handle_action(self, parent, action):
        if action == "close":
            # 카테고리 선택 화면이 뉴스의 새 진입 허브라 여기서는 홈이 아니라
            # 거기로 돌아간다 - 다른 카테고리를 바로 고를 수 있게.
            parent.goto("news_category")
        elif action == "search":
            self.awaiting_query = True
            self.awaiting_query_started_at = time.time()
            if parent.voice is not None and parent.voice.available:
                parent.voice.start_listening_for_query()
            parent.show_search_input(self)
        elif action == "toggle_sort":
            self._apply_sort("sim" if self.sort == "date" else "date")
        elif action == "prev_page":
            self.page = max(0, self.page - 1)
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS
        elif action == "next_page":
            self.page = min(self._page_count() - 1, self.page + 1)
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS
        elif action.startswith("card_"):
            idx = self.page * self._page_size() + int(action.split("_")[1])
            if idx < len(self.items):
                parent.selected_article = self.items[idx]
                parent.goto("news")

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        # 버튼 재생성 체크보다 반드시 먼저 처리해야 이번 프레임에 바뀐 query/items
        # 기준으로 버튼이 만들어진다 (아니면 self.buttons=None인 채로 그리려다 죽음).
        if self.awaiting_query and voice_query_timeout:
            self.awaiting_query = False
            parent.hide_search_input()
        elif self.awaiting_query and voice_query_result:
            self.awaiting_query = False
            parent.hide_search_input()
            self._apply_query(voice_query_result)
        elif voice_command == "search":
            query = getattr(parent, "voice_search_query", "") or ""
            if query:
                self._apply_query(query)
            else:
                self._handle_action(parent, "search")

        if self.awaiting_query:
            if mouse_click is not None:
                self.awaiting_query = False
                if parent.voice is not None:
                    parent.voice.cancel_listening_for_query()
                parent.hide_search_input()
                mouse_click = None  # 취소 용도로 이미 소비 - 버튼 재트리거 방지
            else:
                # 막대가 나타내야 하는 건 "한 발화당 녹음 길이"(PHRASE_TIME_
                # LIMIT)가 아니라 "언제 대기가 취소되는지"다 - 둘을 섞어 쓰던
                # 예전 코드는 5초 만에 막대가 비어서, 실제로는 계속 듣고 있는데도
                # 검색이 끝난 줄 알고 포기하게 만들었다.
                elapsed = parent.voice.query_wait_elapsed() if parent.voice is not None else None
                if elapsed is None:
                    elapsed = now - self.awaiting_query_started_at if self.awaiting_query_started_at else 0.0
                recognizing = getattr(parent, "voice_listening", False)
                draw_awaiting_query_banner(painter, w, h, elapsed=elapsed, time_limit=QUERY_WAIT_TIMEOUT,
                                            recognizing=recognizing)
                return

        page_size = self._page_size()
        state_key = (self.category, self.page, self.query, self.sort, len(self.items))
        if self.buttons is None or self._built_for != state_key:
            start = self.page * page_size
            page_items = self.items[start:start + page_size]
            cards = [
                (_truncate(it["title"], CARD_TITLE_MAX), _truncate(it.get("summary"), CARD_SUMMARY_MAX))
                for it in page_items
            ]
            cards += [("(없음)", "")] * (page_size - len(cards))
            search_label = f"검색: {self.query}" if self.query else "검색"
            left = [
                (search_label, "search"),
                (cards[0][0], "card_0", cards[0][1]),
                (cards[2][0], "card_2", cards[2][1]),
                ("이전", "prev_page"),
            ]
            if self.category is not None:
                # 카테고리(헤드라인) 모드 - 정렬 버튼 자리까지 카드로 써서 4개씩.
                right = [
                    ("닫기", "close"),
                    (cards[1][0], "card_1", cards[1][1]),
                    (cards[3][0], "card_3", cards[3][1]),
                    ("이후", "next_page"),
                ]
            else:
                # 검색 모드 - 정렬 토글을 원래 위치(우측 3번째 행)에 그대로 둔다.
                right = [
                    ("닫기", "close"),
                    (cards[1][0], "card_1", cards[1][1]),
                    (SORT_LABELS[self.sort], "toggle_sort"),
                    ("이후", "next_page"),
                ]
            self.buttons = build_fullscreen_grid(w, h, left, right)
            apply_common_icons(self.buttons)
            self._built_for = state_key

        painter.setPen(INK_MUTED)
        painter.setFont(QFont(FONT_FAMILY, 14))
        if self.category is not None:
            status_line = (
                f"헤드라인 뉴스: {CATEGORY_LABELS.get(self.category, '')}  |  "
                f"{self.page + 1}/{self._page_count()} 페이지"
            )
        else:
            status_line = f"검색어: {self.query or '(전체)'}  |  {self.page + 1}/{self._page_count()} 페이지"
        painter.drawText(SPACE_2, h - SPACE_2, elide_text(painter, status_line, w - SPACE_2 * 2))

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )


class NewsScreen:
    """기사 본문을 원문과 같은 순서로(텍스트 문단 사이에 사진이 그 자리에)
    세로 스크롤로 보여준다. 네트워크(본문/사진 다운로드, Gemini 요약)는
    백그라운드 스레드에서 진행하고, 결과가 준비되는 대로 화면에 반영한다."""

    def __init__(self):
        self.article = None
        self.render_items = []
        self.total_height = 0
        self.scroll_px = 0
        self.buttons = None
        self.content_rect = None
        self.content_blocks = None
        self.full_text = None
        self.ai_summary = None
        self._blocks_applied = False
        self._summary_applied = False

    def on_enter(self, parent):
        self.buttons = None
        self.content_rect = None
        self.scroll_px = 0
        self.content_blocks = None
        self.full_text = None
        self.ai_summary = None
        self._blocks_applied = False
        self._summary_applied = False
        self.render_items = []
        self.total_height = 0
        self.article = parent.selected_article
        if self.article is not None:
            threading.Thread(target=self._fetch_content, daemon=True).start()

    def _fetch_content(self):
        blocks = fetch_article_blocks(self.article.get("url"))
        if not blocks:
            blocks = [{"type": "text", "text": self.article["summary"]}]
        for block in blocks:
            if block["type"] == "image":
                block["data"] = fetch_image(block["url"])
        self.full_text = "\n".join(b["text"] for b in blocks if b["type"] == "text") or self.article["summary"]
        self.content_blocks = blocks  # 이 대입 이후 draw()가 텍스트+사진을 먼저 보여준다
        self.ai_summary = summarize_article(self.article, body_text=self.full_text)

    def _build_render_items(self, max_width_px):
        items = []
        if self.article is None:
            return [{"kind": "text", "text": "기사를 찾을 수 없습니다.", "height": LINE_HEIGHT}]

        def add_text(s, bold=False, section=None):
            for line in _wrap_text_px(s, max_width_px):
                items.append({"kind": "text", "text": line, "height": LINE_HEIGHT,
                              "bold": bold, "section": section})

        def add_blank():
            items.append({"kind": "text", "text": "", "height": LINE_HEIGHT})

        add_text(f"[{self.article['source']}]")
        add_blank()
        add_text(self.article["title"], bold=True)
        add_blank()
        # 요약 줄은 section="summary"로 표시해두고, 그릴 때 이 줄들 뒤에 밝은
        # 회색 박스를 깔아 AI 요약과 실제 기사 본문을 한눈에 구분한다.
        add_text("[요약]" if self.ai_summary else "[요약 생성 중...]", section="summary")
        if self.ai_summary:
            add_text(self.ai_summary, section="summary")
        add_blank()
        add_text("[본문]")

        blocks = self.content_blocks
        if not blocks:
            add_text(self.full_text or self.article["summary"])
        else:
            for block in blocks:
                if block["type"] == "text":
                    add_text(block["text"])
                    add_blank()
                elif block["type"] == "image":
                    pix = block.get("pixmap")
                    if pix is None and not block.get("_converted"):
                        block["_converted"] = True
                        data = block.get("data")
                        if data:
                            loaded = QPixmap()
                            if loaded.loadFromData(data):
                                pix = loaded
                        block["pixmap"] = pix
                    if pix is not None and not pix.isNull():
                        if pix.width() > max_width_px:
                            pix = pix.scaledToWidth(max_width_px, Qt.SmoothTransformation)
                        items.append({"kind": "image", "pixmap": pix, "height": pix.height() + SPACE_2})
                        add_blank()
        return items

    def _paper_rect(self):
        """본문을 배경(PAPER_BG)과 분리된 종이 카드 위에 그리기 위한 사각형 -
        평평한 배경 위에 작은 글자만 있던 예전 방식보다 대비가 뚜렷해 가시성이 낫다."""
        cx0, cy0, cx1, cy1 = self.content_rect
        return (cx0 + PAPER_PAD, cy0 + PAPER_PAD, cx1 - PAPER_PAD, cy1 - PAPER_PAD)

    def _text_area(self):
        px0, py0, px1, py1 = self._paper_rect()
        text_x = px0 + TEXT_PAD_X
        text_top = py0 + TEXT_PAD_Y
        text_w = (px1 - px0) - 2 * TEXT_PAD_X
        visible_h = (py1 - py0) - 2 * TEXT_PAD_Y
        return text_x, text_top, text_w, visible_h

    def _rebuild(self):
        _, _, text_w, _ = self._text_area()
        self.render_items = self._build_render_items(text_w)
        self.total_height = sum(it["height"] for it in self.render_items)

    def _visible_height(self):
        _, _, _, visible_h = self._text_area()
        return max(1, visible_h)

    def _handle_action(self, parent, action):
        if action == "close":
            # 기사 읽다가 목록으로 돌아가는 길이니 news_select가 다시 새로
            # 불러오지 않고 방금 보던 목록 그대로 유지하게 한다.
            parent.screens["news_select"]._skip_refetch_once = True
            parent.goto("news_select")
        elif action == "scroll_down":
            max_scroll = max(0, self.total_height - self._visible_height())
            self.scroll_px = min(max_scroll, self.scroll_px + SCROLL_PX_STEP)
            self._stop_tracking_for_reading(parent)
        elif action == "scroll_up":
            self.scroll_px = max(0, self.scroll_px - SCROLL_PX_STEP)
            self._stop_tracking_for_reading(parent)

    def _stop_tracking_for_reading(self, parent):
        """스크롤(올리기/내리기) 직후 아이트래커를 바로 끈다 - 다른 화면
        전환(prev_page/next_page 등)처럼 몇 초 뒤 자동으로 다시 켜지는
        "퍼즈"가 아니라, 완전히 꺼진 채로 둔다. 기사를 스크롤해서 읽으려는
        시점인데 트래커가 계속 켜져 있으면 본문을 눈으로 따라 읽는 동작
        자체가 다른 버튼 dwell을 유발해 독서를 방해하기 때문 - 다시 켜려면
        Space/음성/블링크로 사용자가 직접 켜야 한다. content_tracking_
        resume_at을 None으로 지워서, 화면 진입 시 걸어둔 자동 재개 타이머가
        남아있다가 뒤늦게 되살리는 일이 없게 한다."""
        parent.tracking_on = False
        parent.content_tracking_resume_at = None

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        if self.buttons is None:
            # 논문(Sahay & Biswas, 2017)의 실측 - 좌상단이 가장 빠르고 정확하고
            # 하단으로 갈수록 정확도가 떨어진다 - 을 반영해, 긴 기사를 읽는 동안
            # 가장 자주 쓰는 스크롤 버튼을 맨 위(가장 정확한 자리)로, 세션당
            # 한 번 정도만 쓰는 "닫기"를 그 반대(가장 부정확한 자리)로 옮겼다.
            # (왼쪽=올리기, 오른쪽=내리기 배치는 유지)
            self.buttons, self.content_rect = build_margin_grid(
                w, h,
                # 스크롤 버튼 둘 다 화면 하단으로 - 위쪽엔 닫기만 남기고
                # 나머지 안 쓰는 칸은 None으로 아예 그리지 않는다.
                # (왼쪽=올리기, 오른쪽=내리기로 위치를 바꿔달라는 피드백 반영 -
                # "닫기"가 정확도 낮은 자리에 있으면 급할 때 못 빠져나가는
                # 문제가 더 크다는 판단)
                left_specs=[("닫기", "close"), None, None, ("올리기", "scroll_up")],
                right_specs=[None, None, None, ("내리기", "scroll_down")],
            )
            apply_common_icons(self.buttons)
            set_fast_dwell(self.buttons)
            self._rebuild()

        if self.content_blocks is not None and not self._blocks_applied:
            self._rebuild()
            self._blocks_applied = True
        if self.ai_summary is not None and not self._summary_applied:
            self._rebuild()
            self._summary_applied = True

        px0, py0, px1, py1 = self._paper_rect()
        text_x, text_top, text_w, visible_h = self._text_area()
        max_scroll = max(0, self.total_height - visible_h)
        self.scroll_px = min(self.scroll_px, max_scroll)

        pw, ph = px1 - px0, py1 - py0
        painter.setPen(Qt.NoPen)
        painter.setBrush(PAPER_CARD)
        painter.drawRoundedRect(px0, py0, pw, ph, CARD_RADIUS, CARD_RADIUS)

        # 종이 카드 밖으로 그림/글자가 새지 않도록 클립 - 스크롤 중 이미지/텍스트가
        # 버튼 여백으로 넘어가는 걸 막는다.
        painter.save()
        painter.setClipRect(px0, py0, px1 - px0, py1 - py0)

        # 요약 박스 - 요약 줄들이 차지하는 세로 구간을 먼저 구해서 글자보다
        # 먼저(뒤에) 밝은 회색 둥근 사각형을 깐다. 좌우는 본문 여백(TEXT_PAD_X)
        # 안쪽으로 SPACE_2만큼 넓혀 글자가 박스 가장자리에 붙지 않게 하고,
        # 글자 시작 x는 본문과 같게 둬서 요약/본문 왼쪽 정렬이 어긋나지 않는다.
        # 위아래 SPACE_1 여유는 요약 앞뒤 빈 줄(LINE_HEIGHT) 안에 들어가서
        # 제목이나 [본문] 줄을 덮지 않는다.
        y = text_top - self.scroll_px
        summary_top = summary_bottom = None
        for item in self.render_items:
            if item.get("section") == "summary":
                if summary_top is None:
                    summary_top = y
                summary_bottom = y + item["height"]
            y += item["height"]
        if summary_top is not None:
            box_pad_x = SPACE_2
            box_pad_y = SPACE_1
            painter.setPen(Qt.NoPen)
            painter.setBrush(SUMMARY_BG)
            painter.drawRoundedRect(
                int(text_x - box_pad_x), int(summary_top - box_pad_y),
                int(text_w + 2 * box_pad_x), int(summary_bottom - summary_top + 2 * box_pad_y),
                CARD_RADIUS, CARD_RADIUS,
            )

        y = text_top - self.scroll_px
        for item in self.render_items:
            item_h = item["height"]
            if y + item_h >= py0 and y <= py1:
                if item["kind"] == "text":
                    painter.setPen(INK_COLOR)
                    painter.setFont(BOLD_TITLE_FONT if item.get("bold") else FONT)
                    painter.drawText(
                        QRect(text_x, int(y), text_w, LINE_HEIGHT),
                        Qt.AlignLeft | Qt.AlignVCenter, item["text"],
                    )
                elif item["kind"] == "image" and item.get("pixmap") is not None:
                    painter.drawPixmap(text_x, int(y), item["pixmap"])
            y += item_h

        painter.restore()

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )
