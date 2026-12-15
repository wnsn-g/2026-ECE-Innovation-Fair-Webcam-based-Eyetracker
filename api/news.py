"""네이버 뉴스 검색 + Google Gemini API 요약 (원래 eyetracker 프로젝트의 Claude
요약을 Gemini로 교체).

환경변수(NAVER_CLIENT_ID/NAVER_CLIENT_SECRET)가 없거나 호출이 실패하면 화면
개발/데모가 끊기지 않도록 목업 데이터로 대체한다. 요약도 GEMINI_API_KEY가
없거나 호출이 실패하면 원문(body_text 또는 description 스니펫)을 그대로
반환한다 - 키가 없어도 화면 자체는 항상 동작한다.
"""

import html
import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, NavigableString, UnicodeDammit

from config import NAVER_CLIENT_ID, NAVER_CLIENT_SECRET, GEMINI_API_KEY

NAVER_NEWS_URL = "https://openapi.naver.com/v1/search/news.json"
# gemini-2.5-flash가 신규 사용자에게 404로 막히기 시작해서(2026-09-16 실측 -
# "This model ... is no longer available to new users") 요약이 항상
# 예외로 빠져 원문 그대로 표시되고 있었다 - Gemini가 응답에서 직접 안내한
# 대체 모델로 교체.
GEMINI_MODEL = "gemini-3.6-flash"
_REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0"}

_gemini_client = None
if GEMINI_API_KEY:
    from google import genai

    _gemini_client = genai.Client(api_key=GEMINI_API_KEY)

_MOCK_ARTICLES = [
    {
        "id": 1,
        "title": "[목업] 웹캠 기반 시선 추적 기술, HCI 분야 새 대안으로 주목",
        "summary": "손을 쓰지 않고도 시선만으로 콘텐츠를 조작하는 기술이 발전하며 접근성 향상 사례로 소개되고 있다.",
        "source": "목업 뉴스",
        "published_at": "",
        "url": "https://example.com/mock-article-1",
    },
    {
        "id": 2,
        "title": "[목업] 상지 장애인을 위한 핸즈프리 인터페이스 연구 확산",
        "summary": "키보드·마우스 없이 컴퓨터를 조작할 수 있는 대체 인터페이스 연구가 활발해지고 있다.",
        "source": "목업 뉴스",
        "published_at": "",
        "url": "https://example.com/mock-article-2",
    },
    {
        "id": 3,
        "title": "[목업] dwell 방식 시선 조작, 음성 명령보다 자연스럽다는 평가",
        "summary": "일정 시간 응시로 선택을 확정하는 dwell 방식이 반복적인 음성 명령보다 사용자 피로도가 낮다는 연구 결과가 나왔다.",
        "source": "목업 뉴스",
        "published_at": "",
        "url": "https://example.com/mock-article-3",
    },
    {
        "id": 4,
        "title": "[목업] 시선 추적 캘리브레이션 정확도, 개인화가 핵심",
        "summary": "동일한 알고리즘이라도 사용자별 캘리브레이션 데이터에 따라 정확도 차이가 크다는 분석이 제기됐다.",
        "source": "목업 뉴스",
        "published_at": "",
        "url": "https://example.com/mock-article-4",
    },
]


def _strip_html(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or ""))


_MIN_SUMMARY_LEN = 20


def _is_junk_article(title, summary):
    """요약이 없거나 너무 짧거나 제목을 그대로 반복하기만 하는 기사는 클릭해도
    읽을 내용이 없는 "쓰레기 기사"라 목록에서 아예 걸러낸다."""
    s = (summary or "").strip()
    t = (title or "").strip()
    if len(s) < _MIN_SUMMARY_LEN:
        return True
    normalize = lambda x: re.sub(r"[.\s…]+", "", x).lower()
    if normalize(s) == normalize(t):
        return True
    return False


def _fetch_naver(keyword, sort="date"):
    if not (NAVER_CLIENT_ID and NAVER_CLIENT_SECRET):
        return None
    try:
        resp = requests.get(
            NAVER_NEWS_URL,
            # 쓰레기 기사를 걸러내고도 화면에 채울 만큼 남도록 넉넉히 요청한다.
            params={"query": keyword or "속보", "display": 30, "sort": sort},
            headers={
                "X-Naver-Client-Id": NAVER_CLIENT_ID,
                "X-Naver-Client-Secret": NAVER_CLIENT_SECRET,
            },
            timeout=3,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        articles = []
        for item in items:
            title = _strip_html(item.get("title"))
            summary = _strip_html(item.get("description"))
            if _is_junk_article(title, summary):
                continue
            original_link = item.get("originallink", "")
            source = original_link.split("//")[-1].split("/")[0] if original_link else "네이버뉴스"
            articles.append({
                "id": len(articles),
                "title": title,
                "summary": summary,
                "source": source,
                "published_at": item.get("pubDate", ""),
                "url": item.get("link", ""),
                "source_url": original_link,
            })
        return articles
    except Exception as exc:
        print("네이버 뉴스 API 호출 실패 - 목업 데이터로 대체:", exc)
        return None


def _is_naver_mirror(url):
    """네이버 뉴스 검색 API의 link 필드는 네이버 파트너십이 있는 언론사면
    n.news.naver.com 미러 URL을, 없으면 언론사 원본 사이트 URL을 그대로 준다.
    #dic_area/#articleBodyContents는 네이버 미러 전용 마크업이라 원본 언론사
    사이트에는 없다 - 예전엔 그럴 때 범용 <article> 선택자로 대체했는데, 그
    사이트에 있는 완전히 무관한 <article>(제보 게시판 위젯 등)을 기사 본문으로
    잘못 가져오는 사고가 있었다. 그래서 네이버 미러가 아니면 아예 스크래핑을
    시도하지 않고 검색 API의 요약 스니펫만 쓰는 쪽이 낫다."""
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return False
    return host == "naver.com" or host.endswith(".naver.com")


def _walk_blocks(container):
    """container(BeautifulSoup Tag)의 자손을 원문 순서 그대로 순회하며 텍스트/
    이미지 블록 리스트를 만든다. 네이버 미러 본문(#dic_area)과 readability로
    뽑아낸 일반 기사 본문 양쪽에 공통으로 쓴다."""
    for tag in container.find_all(["script", "style"]):
        tag.decompose()

    blocks = []
    buf = []

    def flush():
        text = " ".join("".join(buf).split())
        if text:
            blocks.append({"type": "text", "text": text})
        buf.clear()

    for node in container.descendants:
        if isinstance(node, NavigableString):
            buf.append(str(node))
        elif getattr(node, "name", None) == "img":
            flush()
            src = node.get("data-src") or node.get("src") or ""
            if src.startswith("//"):
                src = "https:" + src
            if src.startswith("http"):
                blocks.append({"type": "image", "url": src})
        elif getattr(node, "name", None) == "br":
            flush()
    flush()
    return blocks


def fetch_article_blocks(url):
    """기사 본문을 원문 순서 그대로 텍스트/사진 블록 리스트로 추출한다. 화면에서
    이 순서 그대로 그리면 원문과 같은 배치가 된다.

    네이버 뉴스 미러(n.news.naver.com 등)면 네이버 전용 마크업(#dic_area)을
    바로 쓰고, 그 외 원본 언론사 사이트는 사이트마다 마크업이 제각각이라
    readability(브라우저 "리더 모드"와 같은 원리 - 본문처럼 텍스트 밀도가 높은
    영역을 점수로 골라냄)로 본문 영역만 추출한다. 예전엔 후자를 그냥 <article>
    태그로 대체했는데, 그 사이트의 완전히 무관한 위젯(제보 게시판 등)을 본문으로
    잘못 가져오는 사고가 있어 이 방식으로 바꿨다.

    반환: [{"type": "text", "text": str}, {"type": "image", "url": str}, ...]
    실패하면 빈 리스트 - 호출부가 검색 API의 요약 스니펫으로 대체한다."""
    if not url:
        return []
    try:
        resp = requests.get(url, headers=_REQUEST_HEADERS, timeout=6)
        resp.raise_for_status()
    except Exception as exc:
        print("기사 본문 요청 실패 - 요약 스니펫으로 대체:", exc)
        return []

    # 언론사 사이트 중엔 응답 헤더에 charset을 안 주거나 잘못 주는 곳이 있어
    # (특히 네이버 미러가 아닌 곳) requests의 기본 추정은 물론
    # apparent_encoding(순수 chardet 통계 추정)도 가끔 틀려서 글자가
    # 깨졌다(2026-09-16 실측 - 요약/본문에 이상한 문자 섞임). HTML의 <meta
    # charset>/<meta http-equiv> 선언을 직접 읽는 UnicodeDammit(bs4가 문자열을
    # 넘겼을 때 내부적으로 쓰는 것과 같은 로직)으로 바꿨다 - 순수 바이트 통계
    # 추정보다 HTML 자체가 선언한 인코딩을 우선하는 쪽이 더 정확하다.
    html_text = UnicodeDammit(resp.content, is_html=True).unicode_markup

    try:
        if _is_naver_mirror(url):
            soup = BeautifulSoup(html_text, "html.parser")
            container = soup.select_one("#dic_area") or soup.select_one("#articleBodyContents")
            if container is None:
                return []
            return _walk_blocks(container)

        from readability import Document

        cleaned_html = Document(html_text).summary()
        soup = BeautifulSoup(cleaned_html, "html.parser")
        return _walk_blocks(soup)
    except Exception as exc:
        print("기사 본문 파싱 실패 - 요약 스니펫으로 대체:", exc)
        return []


def fetch_image(url):
    """기사 이미지 원본 바이트를 내려받는다. 실패하면 None. (백그라운드 스레드에서
    호출 - QPixmap 생성은 UI 스레드에서만 안전해서 여기선 bytes만 반환한다.)"""
    try:
        resp = requests.get(url, headers=_REQUEST_HEADERS, timeout=5)
        resp.raise_for_status()
        return resp.content
    except Exception as exc:
        print("기사 이미지 다운로드 실패:", url, exc)
        return None


def search_news(keyword="", sort="date"):
    """sort: "date"(최신순) 또는 "sim"(관련도순) - 네이버 뉴스 검색 API 파라미터 그대로."""
    articles = _fetch_naver(keyword, sort=sort)
    if articles is not None:
        return {"keyword": keyword, "articles": articles, "source": "naver"}

    articles = _MOCK_ARTICLES
    if keyword:
        articles = [a for a in articles if keyword.lower() in a["title"].lower()]
    return {"keyword": keyword, "articles": articles, "source": "mock"}


# 네이버 뉴스 웹사이트의 섹션 구성(정치/경제/사회/생활문화/세계/IT과학)과 동일한
# 카테고리 6개. 네이버 오픈API는 검색 API만 제공하고 섹션별 헤드라인 API는 따로
# 없어서, 이미 검증된 search_news()를 카테고리 대표 키워드로 호출해 헤드라인을
# 근사한다 - 실제 섹션 페이지와 100% 같은 기사 목록은 아니지만 카테고리 구성
# 자체는 네이버와 동일하게 맞춘다.
NEWS_CATEGORY_QUERIES = {
    "politics": "정치",
    "economy": "경제",
    "society": "사회",
    "culture": "생활문화",
    "it_science": "IT 과학",
    "world": "세계",
}


def fetch_category_headlines(category):
    """category(NEWS_CATEGORY_QUERIES의 키)의 대표 키워드로 최신순 검색한
    결과를 그 카테고리의 "헤드라인 뉴스"로 반환한다."""
    query = NEWS_CATEGORY_QUERIES.get(category, "")
    return search_news(query, sort="date")["articles"]


def summarize_article(article, body_text=None):
    """Gemini API로 기사를 한국어 2~3문장으로 요약. body_text가 있으면 그걸(본문 전체) 쓰고
    없으면 description 스니펫으로 대체. 키 없음/호출 실패 시 원문 그대로 반환."""
    text = body_text or article["summary"]
    if _gemini_client is None:
        return text
    try:
        resp = _gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=(
                "다음 뉴스 기사 제목과 내용을 한국어 2~3문장으로 간결하게 요약해줘. "
                "요약문만 출력하고 다른 말은 하지 마.\n\n"
                f"제목: {article['title']}\n내용: {text[:4000]}"
            ),
        )
        return resp.text.strip()
    except Exception as exc:
        print("Gemini 요약 실패 - 원문 반환:", exc)
        return text
