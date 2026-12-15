"""유튜브 검색 + 스트림 URL 추출.

네이버 뉴스 검색과 달리 유튜브 공식 검색(Data API v3)은 API 키 발급이 필요해서,
그 대신 yt-dlp의 "ytsearchN:검색어" 가상 URL로 키 없이 검색한다(유튜브 검색
결과 페이지를 yt-dlp가 대신 긁어옴).

재생용 스트림은 반드시 음성+영상이 한 파일에 같이 들어있는 "progressive" 포맷만
고른다 - 유튜브 고화질(720p 이상)은 보통 영상 전용/음성 전용 스트림이 분리된
DASH라 재생하려면 ffmpeg로 실시간 합성이 필요한데, 여기 플레이어(QMediaPlayer)는
파일 하나만 재생하므로 합쳐진 스트림만 쓴다 - 화질보다 소리가 같이 나오는 게 더
중요하다는 요청에 맞춘 선택. height<=720 조건으로 있는 progressive 포맷 중
최대 720p까지는 우선하지만, 그 영상에 애초에 720p progressive(주로 오래된
업로드의 itag 22)가 없으면 그보다 낮은 화질(대개 360p, itag 18)로 자동
대체된다 - 모든 영상에서 720p를 보장하려면 DASH 스트림을 ffmpeg로 합성해야
하는데, 그건 이 플레이어 구조를 바꿔야 하는 별도 작업이라 아직 안 했다."""

import random

import requests
import yt_dlp

SEARCH_COUNT = 12

# 검색어 없이 들어왔을 때(기본 목록) 쓸 후보 주제들 - 예전엔 "인기 영상" 고정
# 문자열 하나만 썼는데, 그 단어에 대한 유튜브 검색 랭킹 자체가 며칠씩 잘 안
# 바뀌어서 "맨날 똑같은 영상만 뜬다"는 문제가 있었다(유튜브의 옛 트렌딩
# 피드(/feed/trending)는 yt-dlp로 더 이상 못 긁어옴 - 이미 없어진 페이지).
# 매번 이 목록에서 무작위로 하나 골라 검색하면 실제 콘텐츠가 매번 달라진다.
_DEFAULT_QUERY_POOL = [
    "인기 영상", "오늘의 이슈", "브이로그", "음악 추천", "여행 영상",
    "요리 레시피", "동물 영상", "과학 상식", "역사 이야기", "다큐멘터리",
]

_YDL_SEARCH_OPTS = {
    "quiet": True,
    "no_warnings": True,
    "extract_flat": "in_playlist",
    "skip_download": True,
}

# 음성+영상이 함께 들어있는 스트림만: acodec/vcodec 둘 다 "none"이 아닌 것.
# height<=720짜리 중 "best"(가장 고화질)를 우선 시도하고, 그런 progressive
# 포맷이 아예 없는 영상이면 720p 제한 없이 있는 progressive 중 best로 대체한다.
_STREAM_FORMAT = (
    "best[height<=720][acodec!=none][vcodec!=none][protocol^=http]"
    "/best[acodec!=none][vcodec!=none][protocol^=http]"
    "/best[acodec!=none][vcodec!=none]"
)

_MOCK_VIDEOS = [
    {"id": "mock1", "title": "[목업] 핸즈프리 내비게이터 소개 영상", "duration": 0, "channel": "목업 채널"},
    {"id": "mock2", "title": "[목업] 시선 추적 캘리브레이션 하는 법", "duration": 0, "channel": "목업 채널"},
    {"id": "mock3", "title": "[목업] dwell 클릭 사용 팁", "duration": 0, "channel": "목업 채널"},
    {"id": "mock4", "title": "[목업] 음성 명령 목록 안내", "duration": 0, "channel": "목업 채널"},
]


def _format_duration(seconds):
    if not seconds:
        return ""
    seconds = int(seconds)
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _thumbnail_url(video_id):
    # 유튜브는 모든 영상에 대해 이 고정 경로로 항상 320x180 썸네일을 제공한다 -
    # 검색 결과(flat extraction)에 딸려오는 thumbnails 리스트를 파싱할 필요 없이
    # video_id만으로 바로 URL을 만들 수 있어 더 간단하고 안정적이다.
    return f"https://i.ytimg.com/vi/{video_id}/mqdefault.jpg"


def search_video(query=""):
    """반환: {"keyword", "videos": [{"id","title","duration","channel","thumbnail"}, ...], "source"}
    검색 실패 시(네트워크 오류 등) 목업 데이터로 대체한다."""
    q = query or random.choice(_DEFAULT_QUERY_POOL)
    try:
        with yt_dlp.YoutubeDL(_YDL_SEARCH_OPTS) as ydl:
            info = ydl.extract_info(f"ytsearch{SEARCH_COUNT}:{q}", download=False)
        entries = info.get("entries") or []
        videos = []
        for e in entries:
            if not e or not e.get("id"):
                continue
            # ytsearch 결과엔 영상 사이사이에 채널 결과도 섞여 나온다(ie_key가
            # "Youtube"가 아니라 "YoutubeTab", duration도 없음) - 재생 불가능한
            # 채널 카드가 목록에 끼는 걸 막는다.
            if e.get("ie_key") not in (None, "Youtube") or not e.get("duration"):
                continue
            videos.append({
                "id": e["id"],
                "title": e.get("title") or "(제목 없음)",
                "duration": _format_duration(e.get("duration")),
                "channel": e.get("channel") or e.get("uploader") or "",
                "thumbnail": _thumbnail_url(e["id"]),
            })
        if videos:
            return {"keyword": query, "videos": videos, "source": "youtube"}
    except Exception as exc:
        print("유튜브 검색 실패 - 목업 데이터로 대체:", exc)

    videos = _MOCK_VIDEOS
    if query:
        videos = [v for v in videos if query.lower() in v["title"].lower()]
    return {"keyword": query, "videos": videos, "source": "mock"}


def fetch_thumbnail(url):
    """썸네일 원본 바이트를 내려받는다. 실패하면 None. (백그라운드 스레드에서
    호출 - QPixmap 생성은 UI 스레드에서만 안전해서 여기선 bytes만 반환한다.)"""
    if not url:
        return None
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        return resp.content
    except Exception as exc:
        print("유튜브 썸네일 다운로드 실패:", url, exc)
        return None


def resolve_stream_info(video_id):
    """음성+영상이 함께 들어있는 재생용 스트림 하나를 골라
    {"url", "width", "height", "http_headers"}로 반환한다. width/height는
    화면에서 검정 여백 없이 정확한 원본 비율로 재생 영역 크기를 계산하는 데
    쓴다(없으면 None - 호출부가 16:9로 대체). 실패하면 None.

    http_headers(User-Agent 등)를 같이 반환하는 이유: googlevideo.com CDN이
    요청 헤더로 봇/비정상 클라이언트를 걸러내서, yt-dlp가 쓴 것과 다른(또는
    아예 없는) User-Agent로 재생 URL에 접근하면 재생이 실패한다(자꾸 로딩
    실패한다는 피드백의 원인) - QMediaPlayer가 이 URL을 그냥 QUrl로만 열면
    Qt 기본 헤더로 요청이 나가 이 검증에 걸린다. 호출부(videos.py)가
    QNetworkRequest에 이 헤더를 그대로 실어서 요청해야 한다."""
    if not video_id or video_id.startswith("mock"):
        return None
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "format": _STREAM_FORMAT,
        # 기본("web") 클라이언트로 추출하면 최근(2026-08) YouTube가 progressive
        # (음성+영상 합쳐진) 포맷을 아예 안 내려줘서 _STREAM_FORMAT에 맞는
        # 포맷이 하나도 없어 "Requested format is not available"로 실패한다
        # ("유튜브 영상이 안 불러와진다"는 피드백의 원인, yt-dlp 2026.08.19로
        # 올려도 동일 - web 클라이언트 자체의 정책 변화). android 클라이언트로
        # 추출하면 여전히 progressive itag 18(360p mp4)을 내려줘서 이걸 쓴다.
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        stream_url = info.get("url")
        if not stream_url:
            return None
        return {
            "url": stream_url,
            "width": info.get("width"),
            "height": info.get("height"),
            "http_headers": info.get("http_headers") or {},
        }
    except Exception as exc:
        print("유튜브 스트림 추출 실패:", exc)
        return None
