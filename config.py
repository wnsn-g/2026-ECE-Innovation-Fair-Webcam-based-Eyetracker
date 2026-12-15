import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

SCREEN_W = 1920
SCREEN_H = 1080

DOCS_DIR = os.path.join(BASE_DIR, "documents")

# 문서/뉴스/영상 목록(검색 결과 포함)에서 "이전"/"이후"로 페이지를 넘기면,
# 새 페이지의 카드들을 눈으로 훑어보는 동안 아이트래커가 바로 다음 카드를
# 선택해버리지 않도록 잠깐 꺼뒀다가 자동으로 다시 켠다.
PAGE_TURN_TRACKING_RESUME_SECONDS = 3.0

NAVER_CLIENT_ID = os.environ.get("NAVER_CLIENT_ID")
NAVER_CLIENT_SECRET = os.environ.get("NAVER_CLIENT_SECRET")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
