"""문서 선택 + 읽기 화면. documents/ 폴더의 PDF 목록에서 골라 PyMuPDF로 렌더링한다."""

import time

from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtCore import Qt

from ui.grid import (
    build_fullscreen_grid, build_margin_grid, draw_and_dispatch, apply_common_icons, set_fast_dwell,
    draw_awaiting_query_banner, FONT_FAMILY,
)
from ui.theme import SPACE_2, SPACE_3, SPACE_4, elide_text, INK_COLOR, INK_MUTED
from assets.docs import list_pdfs, open_pdf, render_page
from core.voice_recognition import QUERY_WAIT_TIMEOUT
from config import PAGE_TURN_TRACKING_RESUME_SECONDS

PAGE_SIZE = 4


class DocumentsSelectScreen:
    def __init__(self):
        self.query = ""
        self.items = []
        self.page = 0
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False  # "검색" 버튼 눌러서 음성 검색어 대기 중
        self.awaiting_query_started_at = None

    def on_enter(self, parent):
        self.query = ""
        self.items = list_pdfs(self.query)
        self.page = 0
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False

    def _page_count(self):
        return max(1, (len(self.items) + PAGE_SIZE - 1) // PAGE_SIZE)

    def _apply_query(self, query):
        self.query = query
        self.items = list_pdfs(self.query)
        self.page = 0
        self.buttons = None

    def _handle_action(self, parent, action):
        if action == "close":
            parent.goto("home")
        elif action == "search":
            # 음성(마이크 있으면)과 키보드(QLineEdit)를 동시에 받는다 - 둘 중
            # 먼저 들어오는 쪽으로 검색한다.
            self.awaiting_query = True
            self.awaiting_query_started_at = time.time()
            if parent.voice is not None and parent.voice.available:
                parent.voice.start_listening_for_query()
            parent.show_search_input(self)
        elif action == "prev_page":
            self.page = max(0, self.page - 1)
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS
        elif action == "next_page":
            self.page = min(self._page_count() - 1, self.page + 1)
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS
        elif action.startswith("card_"):
            idx = self.page * PAGE_SIZE + int(action.split("_")[1])
            if idx < len(self.items):
                parent.selected_document = self.items[idx]
                parent.goto("documents")

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        # 음성 검색어 대기 중에 결과가 들어오면 바로 반영. "검색" 명령에 검색어가
        # 같이 왔으면("검색 문서이름") 버튼 안 누르고도 바로 검색. 둘 다 버튼
        # 재생성 체크보다 먼저 처리해야 이번 프레임 기준으로 버튼이 만들어진다.
        # voice_query_timeout: 대기 중 인식 실패가 계속돼 시간 초과된 경우 - 그냥
        # 취소만 하고(검색은 안 하고) 평소 화면으로 돌아간다.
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

        # 음성 검색어를 기다리는 동안은 예전 키보드 입력창만큼 눈에 띄는 중앙
        # 배너만 보여주고, 버튼 dwell/클릭 처리는 잠시 멈춘다 (다른 버튼이
        # 실수로 같이 트리거되지 않게). 마우스 클릭이 오면(마음이 바뀐 경우
        # 등) 취소하고 평소 화면으로 되돌아간다 - close 버튼도 못 누르게
        # 막아버리면 안 되니 탈출구를 남겨둔다.
        if self.awaiting_query:
            if mouse_click is not None:
                self.awaiting_query = False
                if parent.voice is not None:
                    parent.voice.cancel_listening_for_query()
                parent.hide_search_input()
                # 취소 용도로 이미 쓴 클릭이니 지운다 - 안 지우면 좌표가 하필
                # "검색" 버튼 자리와 겹칠 때 아래 draw_and_dispatch에서 그
                # 버튼을 다시 눌린 것처럼 처리해서 곧바로 재진입해버린다.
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

        state_key = (self.page, self.query, len(self.items))
        if self.buttons is None or self._built_for != state_key:
            start = self.page * PAGE_SIZE
            page_items = self.items[start:start + PAGE_SIZE]
            labels = [it[:22] for it in page_items]
            labels += ["(없음)"] * (PAGE_SIZE - len(labels))
            search_label = f"검색: {self.query}" if self.query else "검색"
            left = [(search_label, "search"), (labels[0], "card_0"), (labels[2], "card_2"), ("이전", "prev_page")]
            right = [("닫기", "close"), (labels[1], "card_1"), (labels[3], "card_3"), ("이후", "next_page")]
            self.buttons = build_fullscreen_grid(w, h, left, right)
            apply_common_icons(self.buttons)
            self._built_for = state_key

        painter.setPen(INK_MUTED)
        painter.setFont(QFont(FONT_FAMILY, 14))
        status_line = f"검색어: {self.query or '(전체)'}  |  {self.page + 1}/{self._page_count()} 페이지"
        painter.drawText(SPACE_2, h - SPACE_2, elide_text(painter, status_line, w - SPACE_2 * 2))

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )


class DocumentsScreen:
    def __init__(self):
        self.doc = None
        self.page_index = 0
        # "page"(기본) = 페이지 전체가 한 화면에 다 보이게(스크롤 없음).
        # "width"("확대") = 세로가 긴 문서를 가로 폭에 꽉 맞춰 키우고, 위/
        # 아래로 넘치는 부분은 scroll_y로 내려보게 한다 - 예전엔 확대/축소가
        # 렌더링 해상도(선명도)만 바꾸고 항상 KeepAspectRatio로 화면 전체
        # 안에 다시 욱여넣어서, 실제로는 아무리 눌러도 화면에 보이는 크기가
        # 안 바뀌는 것처럼 보이는 문제가 있었다.
        self.fit_mode = "page"
        self.scroll_y = 0
        self._rendered_for = None  # (page_index, fit_mode, avail_w, avail_h) - 이 조합이 같으면 재렌더링 생략
        self.buttons = None
        self.content_rect = None
        self.page_image = None
        self.status = "PDF 없음"

    def on_enter(self, parent):
        self.buttons = None
        self.doc = None
        self.page_image = None
        self.fit_mode = "page"
        self.scroll_y = 0
        self._rendered_for = None
        self.page_index = 0
        if parent.selected_document:
            self._load_pdf(parent.selected_document)

    def _load_pdf(self, filename):
        try:
            self.doc = open_pdf(filename)
            self.page_index = 0
            self.fit_mode = "page"
            self.scroll_y = 0
            self._rendered_for = None
            self.status = filename
        except Exception as exc:
            self.doc = None
            self.status = f"PDF 열기 실패: {exc}"

    def _ensure_rendered(self, avail_w, avail_h):
        """content_rect 크기가 정해진 뒤(draw() 안)에만 실제 배율을 계산할 수
        있어 렌더링을 여기로 미룬다. state_key(페이지/모드/화면 크기)가 그대로면
        다시 렌더링하지 않는다 - 매 프레임 PyMuPDF를 다시 돌리면 낭비다."""
        if self.doc is None:
            return
        state_key = (self.page_index, self.fit_mode, avail_w, avail_h)
        if self._rendered_for == state_key:
            return
        page = self.doc[self.page_index]
        page_w, page_h = page.rect.width, page.rect.height
        if not page_w or not page_h:
            zoom = 1.0
        elif self.fit_mode == "width":
            # 가로 폭을 화면에 꽉 채운다 - 세로가 넘치면(portrait 문서의
            # 흔한 경우) scroll_y로 내려보게 될 것이다.
            zoom = avail_w / page_w
        else:
            # "page" 모드 - 예전과 동일하게 페이지 전체가 화면 안에 다 들어오게.
            zoom = min(avail_w / page_w, avail_h / page_h)
        zoom = max(0.2, min(zoom, 6.0))
        self.page_image = render_page(self.doc, self.page_index, zoom)
        self._rendered_for = state_key
        self.scroll_y = 0  # 새로 렌더링(페이지 전환/모드 전환/화면 크기 변경) 때는 맨 위로

    def _scroll_step(self):
        if self.content_rect is None:
            return 400
        cx0, cy0, cx1, cy1 = self.content_rect
        # 화면 높이의 85% - 한 번 누를 때 한 화면 분량쯤 내려가되, 살짝
        # 겹치게 남겨서(15%) 방금 읽던 마지막 줄을 놓치지 않게 한다.
        return max(80, int((cy1 - cy0) * 0.85))

    def _handle_action(self, parent, action):
        if action == "close":
            parent.goto("documents_select")
        elif action == "prev" and self.doc is not None:
            self.page_index = max(0, self.page_index - 1)
        elif action == "next" and self.doc is not None:
            self.page_index = min(len(self.doc) - 1, self.page_index + 1)
        elif action == "zoom_in":
            self.fit_mode = "width"
        elif action == "zoom_out":
            self.fit_mode = "page"
        elif action == "scroll_up" and self.fit_mode == "width":
            self.scroll_y = max(0, self.scroll_y - self._scroll_step())
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS
        elif action == "scroll_down" and self.fit_mode == "width":
            self.scroll_y = self.scroll_y + self._scroll_step()
            parent.tracking_on = False
            parent.content_tracking_resume_at = time.time() + PAGE_TURN_TRACKING_RESUME_SECONDS

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        if self.buttons is None:
            # 논문(Sahay & Biswas, 2017)의 실측 - 좌상단이 가장 빠르고
            # 정확하고, 하단으로 갈수록 정확도가 떨어진다 - 을 반영해 가장
            # 자주 쓰는 "이전/다음 페이지"를 맨 위(zone 0/1)로, 세션당 한 번
            # 정도만 쓰는 "닫기"를 상대적으로 덜 정확한 아래 자리로 옮겼다.
            self.buttons, self.content_rect = build_margin_grid(
                w, h,
                left_specs=[("이전 페이지", "prev"), ("확대", "zoom_in"), ("닫기", "close"), ("위로", "scroll_up")],
                right_specs=[("다음 페이지", "next"), ("축소", "zoom_out"), ("", "noop"), ("아래로", "scroll_down")],
            )
            apply_common_icons(self.buttons)
            set_fast_dwell(self.buttons)

        cx0, cy0, cx1, cy1 = self.content_rect
        avail_w = (cx1 - cx0) - SPACE_2 * 2
        avail_h = cy1 - cy0
        self._ensure_rendered(cx1 - cx0, avail_h)
        if self.page_image is not None:
            pix = QPixmap.fromImage(self.page_image)
            if self.fit_mode == "width":
                # 가로는 이미 avail_w에 맞춰 렌더링됐으니 그대로, 세로만
                # scroll_y부터 한 화면 높이만큼 잘라서 보여준다(문서를
                # 세로로 스크롤하며 읽는 방식).
                max_scroll = max(0, pix.height() - avail_h)
                self.scroll_y = max(0, min(self.scroll_y, max_scroll))
                slice_h = min(avail_h, pix.height() - self.scroll_y)
                visible = pix.copy(0, self.scroll_y, pix.width(), slice_h)
                ox = cx0 + ((cx1 - cx0) - visible.width()) // 2
                oy = cy0
                painter.drawPixmap(ox, oy, visible)
            else:
                ox = cx0 + ((cx1 - cx0) - pix.width()) // 2
                oy = cy0 + (avail_h - pix.height()) // 2
                painter.drawPixmap(ox, oy, pix)
        else:
            painter.setPen(INK_COLOR)
            painter.setFont(QFont(FONT_FAMILY, 16))
            # self.status에 예외 메시지("PDF 열기 실패: ...")가 그대로 들어갈 수
            # 있어 길이가 예측 불가능하다 - 폭 제한 없이 그리면 화면 밖으로
            # 넘어가 버튼과 겹치던 문제가 있었다.
            painter.drawText(cx0 + SPACE_3, h // 2, elide_text(painter, self.status, avail_w - SPACE_3))

        if self.doc is not None:
            # videos.py 재생 화면의 상단 제목(같은 위치·같은 역할 - "지금 보고
            # 있는 콘텐츠"를 알려주는 상단 라벨)과 크기/굵기를 맞춘다 - 예전엔
            # 12pt 레귤러라 그 옆 화면들보다 유독 작고 흐릿하게 보였다.
            title_font = QFont(FONT_FAMILY, 16)
            title_font.setBold(True)
            painter.setPen(INK_COLOR)
            painter.setFont(title_font)
            status_line = f"{self.status}  ({self.page_index + 1}/{len(self.doc)})"
            painter.drawText(cx0 + SPACE_2, SPACE_4, elide_text(painter, status_line, avail_w))

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )
