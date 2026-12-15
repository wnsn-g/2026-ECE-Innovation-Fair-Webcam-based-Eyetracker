"""영상 선택 + 재생 화면. 유튜브 검색 결과에서 고르고, yt-dlp로 뽑은 음성+영상이
함께 들어있는 스트림 URL을 QMediaPlayer/QVideoWidget으로 재생한다(소리까지 같이
나온다 - 예전 cv2.VideoCapture 방식은 화면만 그리고 오디오는 아예 못 냈다).
스트림 추출이 실패하면(비공개·연령제한 영상, 네트워크 문제, 목업 카드) 화면에
바로 보이는 오류 메시지로 대체한다 - 예전엔 QFileDialog로 로컬 파일 선택을
띄웠지만, 이게 전체화면 창 위에서 블로킹 호출이라 다이얼로그가 안 보이면
사용자에게는 에러 메시지도 없이 그냥 멈춘 것처럼 보이는 문제가 있었다."""

import threading
import time

from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtMultimediaWidgets import QVideoWidget

from ui.grid import (
    build_fullscreen_grid, build_margin_grid, draw_and_dispatch, apply_common_icons, set_fast_dwell,
    draw_awaiting_query_banner, FONT_FAMILY,
)
from ui.theme import SPACE_2, SPACE_3, SPACE_4, elide_text, INK_COLOR, INK_MUTED
from api.youtube import search_video, resolve_stream_info, fetch_thumbnail
from api.stream_proxy import local_stream_url
from core.voice_recognition import QUERY_WAIT_TIMEOUT, command_candidates
from config import PAGE_TURN_TRACKING_RESUME_SECONDS

PAGE_SIZE = 4

# 재생 영역 크기의 상한(창모드) - 원본 화질(최대 720p) 이상으로 키워봐야 흐려
# 보이기만 해서, 가로 영상은 1280x720(HD)을 상한으로 둔다.
HD_LANDSCAPE = (1280, 720)


class VideosSelectScreen:
    def __init__(self):
        self.query = ""
        self.items = []
        self.page = 0
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False
        self.awaiting_query_started_at = None
        self.loading = False
        self._thumb_bytes = {}    # video_id -> 다운로드된 원본 바이트(백그라운드 스레드가 채움)
        self._thumb_pixmaps = {}  # video_id -> QPixmap (draw()가 UI 스레드에서 변환해 채움)
        self._thumb_pending = set()

    def on_enter(self, parent):
        self.query = ""
        self.page = 0
        self.buttons = None
        self._built_for = None
        self.awaiting_query = False
        self._fetch_items_async(self.query)

    def _ensure_thumbnails(self, page_items):
        """지금 페이지에 보이는 카드들의 썸네일만 내려받는다(전체를 미리
        다 받으면 불필요한 대역폭/지연) - 페이지를 넘기면 그 페이지 것도
        새로 요청된다."""
        for it in page_items:
            vid = it.get("id")
            url = it.get("thumbnail")
            if not vid or not url:
                continue
            if vid in self._thumb_pixmaps or vid in self._thumb_bytes or vid in self._thumb_pending:
                continue
            self._thumb_pending.add(vid)
            threading.Thread(target=self._download_thumbnail, args=(vid, url), daemon=True).start()

    def _download_thumbnail(self, vid, url):
        data = fetch_thumbnail(url)
        self._thumb_pending.discard(vid)
        if data:
            self._thumb_bytes[vid] = data

    def _get_thumbnail_pixmap(self, vid):
        """QPixmap 생성은 UI 스레드에서만 안전하므로, 다운로드된 bytes를 여기
        (draw() 안에서만 호출됨)에서 딱 한 번 QPixmap으로 변환해 캐싱한다."""
        if vid in self._thumb_pixmaps:
            return self._thumb_pixmaps[vid]
        data = self._thumb_bytes.pop(vid, None)
        if data:
            pix = QPixmap()
            if pix.loadFromData(data):
                self._thumb_pixmaps[vid] = pix
                return pix
        return None

    def _page_count(self):
        return max(1, (len(self.items) + PAGE_SIZE - 1) // PAGE_SIZE)

    def _fetch_items_async(self, query):
        """유튜브 검색을 메인(UI) 스레드에서 동기 호출하면 응답이 느릴 때
        그 시간만큼 클릭/dwell 처리 전체가 멈춘다 - 백그라운드 스레드로 옮기고
        그동안은 '불러오는 중' 상태만 보여준다."""
        self.loading = True

        def worker():
            items = search_video(query)["videos"]
            self.items = items
            self.page = 0
            self.buttons = None
            self.loading = False

        threading.Thread(target=worker, daemon=True).start()

    def _apply_query(self, query):
        self.query = query
        self._fetch_items_async(query)

    def _handle_action(self, parent, action):
        if action == "close":
            parent.goto("home")
        elif action == "search":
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
                parent.selected_video = self.items[idx]
                parent.goto("videos")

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

        if self.loading:
            painter.setPen(INK_MUTED)
            painter.setFont(QFont(FONT_FAMILY, 18))
            painter.drawText(0, 0, w, h, Qt.AlignCenter, "영상 목록 불러오는 중...")
            return

        start = self.page * PAGE_SIZE
        page_items = self.items[start:start + PAGE_SIZE]
        self._ensure_thumbnails(page_items)

        # 썸네일은 백그라운드에서 비동기로 도착하므로, 이미 준비된 개수를
        # state_key에 포함시켜야 새로 도착했을 때 버튼이 다시 그려진다
        # (page/query/items 개수만 보면 그 사이엔 아무것도 안 바뀐 것처럼 보임).
        thumb_ready = tuple(it.get("id") in self._thumb_pixmaps or it.get("id") in self._thumb_bytes
                             for it in page_items)
        state_key = (self.page, self.query, len(self.items), thumb_ready)
        if self.buttons is None or self._built_for != state_key:
            # 썸네일 밑에 제목 + 채널명이 오고, 영상 길이는 썸네일 위 뱃지로
            # 따로 얹는다(유튜브 그리드 카드와 같은 배치).
            cards = [
                (
                    it["title"][:80],
                    it.get("channel") or "",
                    self._get_thumbnail_pixmap(it.get("id")),
                    it.get("duration") or "",
                )
                for it in page_items
            ]
            cards += [("(없음)", "", None, "")] * (PAGE_SIZE - len(cards))
            search_label = f"검색: {self.query}" if self.query else "검색"
            left = [
                (search_label, "search"),
                (cards[0][0], "card_0", cards[0][1], cards[0][2], cards[0][3]),
                (cards[2][0], "card_2", cards[2][1], cards[2][2], cards[2][3]),
                ("이전", "prev_page"),
            ]
            right = [
                ("닫기", "close"),
                (cards[1][0], "card_1", cards[1][1], cards[1][2], cards[1][3]),
                (cards[3][0], "card_3", cards[3][1], cards[3][2], cards[3][3]),
                ("이후", "next_page"),
            ]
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


class VideosScreen:
    def __init__(self):
        self.player = None
        self.video_widget = None
        self.playing = False
        self.buttons = None
        self._built_for = None
        self.fullscreen = False
        self.content_rect = None
        self.title = ""
        self.status = ""
        self.volume = 70
        self._resolving = False
        self._resolved_url = None
        self._need_local_fallback = False
        self._stream_w = None  # 재생 중 스트림의 원본 가로/세로 - _video_display_rect()가
        self._stream_h = None  # 이 비율대로 위젯 크기를 계산해 검정 여백/크롭 없이 꽉 맞춘다.

    def _ensure_player(self, parent):
        """QMediaPlayer/QVideoWidget은 QApplication의 실제 위젯 트리에 붙어야
        하므로 최초 draw() 시점에(부모 위젯을 알 수 있을 때) 한 번만 만든다."""
        if self.player is not None:
            return
        self.video_widget = QVideoWidget(parent)
        self.video_widget.hide()
        # KeepAspectRatioByExpanding(꽉 채우고 넘치는 부분 크롭)으로 검정 띠를
        # 없애려던 적이 있었는데, 위젯 자체를 재생 영역보다 넓게 잡고 크롭에
        # 의존하는 방식이라 화면 배율/멀티미디어 백엔드에 따라 크롭이 기대만큼
        # 안 먹히는 경우가 있었다. 대신 _video_display_rect()에서 원본 비율에
        # 정확히 맞는 크기를 미리 계산해 위젯 자체를 그 크기로 잡아버리면,
        # 위젯 안에서는 크롭도 여백도 생길 이유가 없다(창모드 - 기본
        # KeepAspectRatio로 충분). 전체화면은 반대로 화면을 꽉 채우는 게
        # 우선이라 draw()에서 그때그때 Expanding으로 바꿔 쓴다.
        self.video_widget.setAspectRatioMode(Qt.KeepAspectRatio)
        self.player = QMediaPlayer(parent)
        self.player.setVideoOutput(self.video_widget)
        self.player.setVolume(self.volume)
        self.player.error.connect(self._on_player_error)

    def _on_player_error(self, _error):
        if self.player.error() != QMediaPlayer.NoError:
            # 화면에는 status로만 보이고 콘솔/로그엔 아무 흔적이 안 남아서,
            # "영상이 안 나온다"는 재현 리포트를 로그만으로는 진단할 수 없었다
            # - print를 남겨서 다음부턴 로그로 바로 원인(errorString)을 본다.
            print("유튜브 재생 오류:", self.player.errorString())
            self.status = f"재생 오류: {self.player.errorString()}"
            self.video_widget.hide()
            self.playing = False

    def on_enter(self, parent):
        self._ensure_player(parent)
        self.buttons = None
        self._built_for = None
        self.fullscreen = False  # 새 영상을 열 때마다 항상 창모드로 시작
        self.player.stop()
        self.video_widget.hide()
        self.playing = False
        video = parent.selected_video
        self.title = video["title"] if video else ""
        self._resolved_url = None
        self._need_local_fallback = False
        self._stream_w = None
        self._stream_h = None

        video_id = str(video.get("id", "")) if video else ""
        if video_id and not video_id.startswith("mock"):
            self.status = "유튜브 영상 불러오는 중..."
            self._resolving = True
            threading.Thread(target=self._resolve, args=(video_id,), daemon=True).start()
        else:
            self._resolving = False
            self._need_local_fallback = True

    def on_leave(self, parent):
        """다른 화면/모드로 전환될 때 호출된다(main.py가 화면을 벗어날 때마다
        호출) - 재생 중인 영상을 멈추고 네이티브 비디오 위젯을 숨긴다.
        QVideoWidget은 QPainter로 그리는 화면 위에 얹힌 진짜 자식 위젯이라, 안
        숨기면 다른 화면으로 넘어가도 그 위에 계속 떠있는 채로 남는다."""
        if self.player is not None:
            self.player.stop()
        if self.video_widget is not None:
            self.video_widget.hide()
        self.playing = False

    def _resolve(self, video_id):
        try:
            info = resolve_stream_info(video_id)
            if info:
                # width/height를 URL보다 먼저 채워서, draw()가 URL을 보고 재생을
                # 시작하는 바로 그 프레임부터 이미 정확한 비율로 위젯 크기를 잡는다.
                self._stream_w = info.get("width")
                self._stream_h = info.get("height")
                # googlevideo.com 원본 URL을 QMediaPlayer에 직접 넘기면 거의 항상
                # 재생 실패한다(Windows Media Foundation 백엔드가 이 URL의
                # 네트워크 요청을 자체적으로 처리해서 Qt 쪽 커스텀 헤더가 안
                # 먹히고, CDN은 헤더와 무관하게 Range 헤더 없는/너무 큰 범위
                # 요청을 403으로 거부함 - api/stream_proxy.py 모듈 docstring
                # 참고). 로컬 프록시를 거친 주소를 대신 넘긴다.
                self._resolved_url = local_stream_url(
                    video_id, info["url"], info.get("http_headers") or {},
                )
            else:
                self._need_local_fallback = True
        except Exception as exc:
            # 이 백그라운드 스레드에서 예외가 나면 원래 아무도 안 잡아서
            # 조용히 죽어버리고, _resolving이 영원히 True로 남아 "불러오는
            # 중..." 화면에서 멈춘 채 에러도 안 뜨는 상태가 됐다("영상이
            # 계속 안 뜨는데 오류메세지도 안 뜬다"는 피드백의 원인 후보).
            print("유튜브 스트림 재생 준비 실패:", exc)
            self._need_local_fallback = True
        finally:
            self._resolving = False

    def _handle_action(self, parent, action):
        if action == "close":
            self.on_leave(parent)
            parent.goto("videos_select")
        elif action == "toggle_fullscreen":
            self.fullscreen = not self.fullscreen
            self.buttons = None  # 레이아웃이 통째로 바뀌므로 다음 draw()에서 새로 만든다
            if self.fullscreen:
                # 전체화면으로 들어간다 = "이제 조작 말고 영상만 보겠다"는 뜻이라
                # 그 순간 아이트래커를 끈다. 아래 draw()의 (fullscreen and not
                # tracking_on) 분기가 버튼을 아예 안 그려서 화면 전체가 진짜
                # 영상만 남는다 - 예전엔 전체화면에 들어가도 추적이 켜진 채라,
                # 영상을 보려고 화면을 훑는 시선이 가장자리 버튼에 dwell로
                # 걸려서 의도치 않게 눌리곤 했다.
                #
                # set_tracking(False)는 자동 재개 타이머(content_tracking_
                # resume_at)까지 같이 지운다 - 그래서 몇 초 뒤에 저절로 다시
                # 켜지지 않고, 사용자가 눈을 오래 감거나(블링크 토글) Space/
                # 음성 "온"으로 직접 켤 때까지 계속 꺼져 있다.
                parent.set_tracking(False)
        elif action == "toggle":
            if self.player.state() == QMediaPlayer.PlayingState:
                self.player.pause()
                self.playing = False
            elif self.player.media().isNull():
                pass  # 아직 재생할 미디어가 없음(로딩/실패 중) - 무시
            else:
                self.player.play()
                self.playing = True
        elif action == "vol_up":
            self.volume = min(100, self.volume + 10)
            self.player.setVolume(self.volume)
        elif action == "vol_down":
            self.volume = max(0, self.volume - 10)
            self.player.setVolume(self.volume)
        elif action == "seek_back":
            if not self.player.media().isNull():
                self.player.setPosition(max(0, self.player.position() - 10000))
        elif action == "seek_fwd":
            if not self.player.media().isNull():
                self.player.setPosition(self.player.position() + 10000)
        elif action == "next_video":
            self._play_next_recommended(parent)

    def _play_next_recommended(self, parent):
        """방금 목록에서 검색했던 영상들 중 지금 재생 중인 것 다음 순서를
        이어서 튼다 - "다음 추천 동영상" 버튼. 목록 끝이면 처음으로 돌아간다."""
        select_screen = parent.screens.get("videos_select")
        items = select_screen.items if select_screen else []
        if not items:
            return
        current_id = (parent.selected_video or {}).get("id")
        idx = next((i for i, it in enumerate(items) if it.get("id") == current_id), -1)
        next_item = items[(idx + 1) % len(items)] if idx != -1 else items[0]
        parent.selected_video = next_item
        parent.goto("videos")

    def _video_display_rect(self):
        """창모드: 재생 영역(content_rect) 안에서 스트림 원본 비율을 정확히
        유지하는 가장 큰 박스를 가운데 정렬로 계산한다 - 위젯을 이 크기로
        잡으면 위젯 내부에 여백/크롭이 생길 이유가 없다(16:9는 16:9 그대로).
        원본 화질보다 커지지 않도록 HD 상한(1280x720)도 같이 적용한다.

        전체화면: 화질/여백보다 화면을 빈틈없이 채우는 게 우선이라, 원본
        비율과 무관하게 화면 전체 크기를 그대로 쓴다(넘치는 부분은
        video_widget의 KeepAspectRatioByExpanding이 잘라낸다 - 대부분의
        영상 플레이어 전체화면 관례와 같다)."""
        cx0, cy0, cx1, cy1 = self.content_rect
        if self.fullscreen:
            return cx0, cy0, cx1 - cx0, cy1 - cy0
        avail_w, avail_h = cx1 - cx0, cy1 - cy0
        vid_w, vid_h = self._stream_w, self._stream_h
        if not vid_w or not vid_h:
            vid_w, vid_h = 16, 9  # 아직 해상도를 모르는 동안(로딩 중)의 기본값
        cap_w, cap_h = HD_LANDSCAPE
        box_w, box_h = min(avail_w, cap_w), min(avail_h, cap_h)
        scale = min(box_w / vid_w, box_h / vid_h)
        disp_w, disp_h = max(1, int(vid_w * scale)), max(1, int(vid_h * scale))
        disp_x = cx0 + (avail_w - disp_w) // 2
        disp_y = cy0 + (avail_h - disp_h) // 2
        return disp_x, disp_y, disp_w, disp_h

    def _apply_video_geometry(self):
        self.video_widget.setAspectRatioMode(
            Qt.KeepAspectRatioByExpanding if self.fullscreen else Qt.KeepAspectRatio
        )
        self.video_widget.setGeometry(*self._video_display_rect())

    def _start_playing(self):
        self._apply_video_geometry()
        self.video_widget.show()
        self.player.play()
        self.playing = True

    def draw(self, painter, w, h, zone_index, now, parent, mouse_click=None, voice_command=None,
             voice_query_result=None, voice_query_timeout=False):
        self._ensure_player(parent)

        # 전체화면 + 추적 꺼짐은 버튼을 하나도 안 그리는 상태다(아래 참고).
        # 그러면 draw_and_dispatch가 순회할 버튼이 없어서 음성 명령도 같이
        # 죽어버린다 - 눈을 오래 감는 게 잘 안 되는 사용자는 전체화면에서
        # 빠져나올 방법이 아예 없어진다(손을 못 쓰는 사용자가 전제인 앱이라
        # 이건 그냥 갇히는 것과 같다). 버튼이 화면에 없을 뿐 기능은 살아있어야
        # 하므로, 이 상태에서만 음성 명령을 직접 해석해서 실행한다.
        if self.fullscreen and not parent.tracking_on and voice_command is not None:
            for action in ("close", "toggle_fullscreen", "toggle", "next_video",
                            "vol_up", "vol_down", "seek_back", "seek_fwd"):
                if action in command_candidates(voice_command):
                    self._handle_action(parent, action)
                    # 이 프레임은 여기서 끝낸다 - 방금 화면을 닫았거나(close)
                    # 레이아웃을 통째로 바꿨을(toggle_fullscreen) 수 있어서,
                    # 아래 그리기 코드를 이미 무효가 된 상태로 이어서 도는 걸
                    # 피한다. 다음 프레임(약 33ms 뒤)에 새 상태로 정상적으로
                    # 다시 그려진다.
                    return

        # 창모드/전체화면은 레이아웃이 통째로 다르고, 전체화면은 거기에 더해
        # 아이트래커 on/off에 따라서도 버튼 유무가 갈린다 - 이 조합이 바뀔
        # 때만 다시 만든다(매 프레임 새로 만들면 dwell 진행 상태가 리셋된다).
        state_key = (self.fullscreen, self.fullscreen and parent.tracking_on)
        if self.buttons is None or self._built_for != state_key:
            if self.fullscreen and not parent.tracking_on:
                # 아이트래커가 꺼진 동안은 전체화면에 버튼을 아예 안 그리고
                # 영상이 화면 전체(0,0,w,h)를 진짜로 꽉 채운다(순수 영상 감상) -
                # 시선 조작을 안 쓰는 동안은 화면에 아무 조작 UI도 남기지 않으려는
                # 의도. 아이트래커를 다시 켜면(Space/음성/눈 감고 있기) 다음
                # 프레임에 버튼이 다시 뜬다.
                #
                # 2026-09-11부터는 이게 "어쩌다 이렇게 되는" 상태가 아니라
                # 전체화면의 기본값이다 - _handle_action의 toggle_fullscreen이
                # 들어가는 순간 추적을 끄므로, 전체화면은 항상 이 분기로 시작해서
                # 사용자가 직접 켤 때까지 유지된다.
                self.buttons = []
                self.content_rect = (0, 0, w, h)
            elif self.fullscreen:
                # 전체화면 + 아이트래커 켜짐 - 진짜 영상 위에 버튼을 얹으려고
                # 해봤는데(QVideoWidget의 자식 위젯으로) 이 멀티미디어 백엔드
                # (Windows Media Foundation)에서 자식 위젯이 네이티브 비디오
                # 렌더 표면 위로 합성되지 않아 버튼이 안 보이는 문제가 있었다
                # - 대신 창모드처럼 가장자리에 진짜 여백을 아주 얇게
                # (margin_frac=0.12) 남겨서 그 안에 버튼을 그린다. 화면 대부분은
                # 여전히 영상이고, 그 옆 얇은 띠에 임의의 영상 프레임 위에서도
                # 잘 보이도록 반전 스타일(검정 바탕+흰 테두리/글자)로 버튼을 둔다.
                self.buttons, self.content_rect = build_margin_grid(
                    w, h, margin_frac=0.12, invert=True,
                    left_specs=[("닫기", "close"), ("음량-", "vol_down"),
                                ("10초 전으로", "seek_back"), ("재생/멈춤", "toggle")],
                    right_specs=[("창모드", "toggle_fullscreen"), ("음량+", "vol_up"),
                                 ("10초 앞으로", "seek_fwd"), ("다음 추천 동영상", "next_video")],
                )
                apply_common_icons(self.buttons)
                set_fast_dwell(self.buttons)
            else:
                # 논문(Sahay & Biswas, 2017)의 실측 - 좌상단이 가장 빠르고
                # 정확하고 하단으로 갈수록 정확도가 떨어진다 - 을 반영해 재생
                # 중 가장 자주 쓰는 "재생/멈춤"을 맨 위(가장 정확한 자리)로,
                # 세션당 한 번 정도만 쓰는 "닫기"를 그 반대(가장 부정확한
                # 자리)로 서로 맞바꿨다.
                self.buttons, self.content_rect = build_margin_grid(
                    w, h,
                    left_specs=[("닫기", "close"), ("음량-", "vol_down"),
                                ("10초 전으로", "seek_back"), ("재생/멈춤", "toggle")],
                    right_specs=[("전체화면", "toggle_fullscreen"), ("음량+", "vol_up"),
                                 ("10초 앞으로", "seek_fwd"), ("다음 추천 동영상", "next_video")],
                )
                apply_common_icons(self.buttons)
                set_fast_dwell(self.buttons)
            self._built_for = state_key

        cx0, cy0, cx1, cy1 = self.content_rect

        if self._resolved_url is not None:
            url = self._resolved_url
            self._resolved_url = None
            # url은 이미 _resolve()에서 로컬 프록시 주소로 바뀐 상태 -
            # QMediaPlayer는 그냥 평범한 로컬 HTTP 서버를 재생하는 것처럼
            # 다룬다(api/stream_proxy.py 참고).
            self.player.setMedia(QMediaContent(QUrl(url)))
            self.status = "재생 중 (YouTube)"
            self._start_playing()
        elif self._need_local_fallback:
            self._need_local_fallback = False
            # 예전엔 여기서 곧바로 QFileDialog.getOpenFileName()을 열었는데,
            # 이 호출이 paintEvent 안에서 그대로 동기적으로(블로킹) 실행돼서
            # 전체화면(showFullScreen) 창 위로 네이티브 다이얼로그가 제대로
            # 안 뜨거나 포커스를 못 받는 경우, 사용자 입장에선 에러 메시지도
            # 없이 "불러오는 중..." 화면에서 그냥 멈춰버린 것처럼 보인다
            # ("영상이 계속 안 뜨는데 오류메세지도 안 뜬다" 피드백과 정확히
            # 일치). 자동으로 숨겨질 수 있는 블로킹 다이얼로그를 여는 대신,
            # 다른 재생 오류(_on_player_error)와 똑같이 화면에 바로 보이는
            # 상태 텍스트만 남긴다.
            self.status = "유튜브 영상을 불러올 수 없습니다 (스트림 추출 실패) - 다른 영상을 선택해 주세요"

        avail_w = (cx1 - cx0) - SPACE_2 * 2

        if self.video_widget.isVisible():
            # 창 크기가 바뀌었을 수 있으니 매 프레임 위치/크기를 맞춘다.
            self._apply_video_geometry()
        else:
            painter.setPen(INK_COLOR)
            painter.setFont(QFont(FONT_FAMILY, 16))
            # (x,y) 한 점 기준 drawText는 폭 제한이 없어서, 재생 오류 메시지
            # (player.errorString())처럼 길이를 예측할 수 없는 텍스트가 화면
            # 오른쪽 끝을 넘어가 버튼 영역과 겹칠 수 있었다 - 콘텐츠 영역 폭에
            # 맞춰 말줄임 처리한다.
            painter.drawText(cx0 + SPACE_3, h // 2, elide_text(painter, self.status, avail_w - SPACE_3))

        if not self.fullscreen:
            painter.setPen(INK_COLOR)
            title_font = QFont(FONT_FAMILY, 16)
            title_font.setBold(True)
            painter.setFont(title_font)
            # 영상 제목은 길이가 정해져 있지 않다(유튜브 제목 그대로) - 폭 제한
            # 없이 그리면 긴 제목이 화면 밖/버튼 위로 넘어가 안 보이던 문제가
            # 있었다. 전체화면에서는 몰입을 방해하지 않도록 아예 안 그린다.
            painter.drawText(cx0 + SPACE_2, SPACE_4, elide_text(painter, self.title, avail_w))

        draw_and_dispatch(
            self.buttons, painter, zone_index, now,
            lambda action: self._handle_action(parent, action),
            mouse_click=mouse_click, voice_command=voice_command,
            on_dwell_fire=parent._on_dwell_selected,
            tracking_on=parent.tracking_on,
        )
