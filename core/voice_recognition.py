"""음성 명령 모듈. "아이트래커 온/오프", "검색", "클릭", "위쪽/아래쪽/왼쪽/
오른쪽"(Prediction 모드 화살표 보정과 동일)을 백그라운드 스레드에서 인식해
큐에 (명령, 인식된 전체 문장) 튜플로 쌓는다. 메인 루프는 매 프레임
non-blocking으로 poll()해서 최신 항목 하나를 꺼내 쓴다.

마이크 입력 감지/구간 분리는 speech_recognition(listen_in_background)이
담당하고, "이 오디오가 무슨 말이었나"는 로컬 Sherpa-onnx(Zipformer
transducer, ONNX Runtime)로 판단한다 - Gemini API는 무료 티어 일일 한도
(20건/일) 초과로 조용히 죽었고, faster-whisper(작은 모델은 메모리 한도
초과, 더 줄이면 recognize_google보다 인식률 나쁨)와 Vosk(82MB, 한국어
모델이 이거 하나뿐인데 실측 WER 28%라 "아이트래커"/"좌상단" 같은 복합어가
계속 깨짐, 2026-09-05)도 시도했다가 둘 다 되돌렸다.

Sherpa-onnx 모델은 k2-fsa 공식 한국어 모델(KsponSpeech 969시간, CER
~10%)에서 kangkyu/icefall-asr-ko-streaming-zipformer-174m(KsponSpeech+
AIHub 합쳐 6,500시간, 공개 CER 7.16%)로 교체했다(2026-09-05). 스트리밍
전용으로만 배포돼(비스트리밍 export 없음) OfflineRecognizer가 아니라
OnlineRecognizer로 발화 전체를 한 번에 흘려보내고 끝을 알리는 방식을
쓴다(`_recognize_with_sherpa` 참고). int8 양자화해도 파라미터가 k2-fsa
모델의 2배(155.7M)라 인코더 하나가 157MB(전체 ~160MB)로 더 크다.
torch/tensorflow 같은 무거운 의존성은 여전히 안 끌어온다. 완전히
로컬에서 돌아 네트워크/요청 한도가 없고, 최초 실행 시 모델만 자동
다운로드한다(`face_landmarker.task`와 동일한 방식). 로드 자체가
실패하면 speech_recognition의 recognize_google(비공식 무료 구글 웹
음성인식 엔드포인트)로 자동 대체해, 마이크만 있으면 음성 인식 자체는
항상 동작하게 한다.

마이크를 여는 것만은 speech_recognition의 sr.Microphone을 그대로 못 쓴다 -
PyAudio를 요구하는데 PyAudio는 파이썬 3.14용 휠이 없고, 이 프로젝트는
mediapipe/sherpa-onnx 때문에 3.14로 돌려야 한다. open_microphone()이
PyAudio가 있으면 기존 sr.Microphone을, 없으면 sounddevice 기반
_SoundDeviceMicrophone을 돌려준다(2026-09-11 - 그전까지 3.14에서는 음성
인식이 통째로 비활성화돼 있었다. "음성이 안 먹는다"의 진짜 원인이었다).

장치 선택은 기본값/스펙을 믿지 않고, 후보를 하나씩 "실제로 열어 보고
0.4초 녹음해" 고른다(_try_open_device). 장치가 스스로 보고한
default_samplerate로 열면 PortAudio가 Invalid sample rate를 내는 마이크가
실재하고(실측), 1채널을 거부하고 2채널만 받는 마이크 배열도 있어
샘플레이트와 채널 수 모두 폴백을 돌린다. 가상 케이블(VB-Audio CABLE
Output 등)은 아주 잘 열리지만 마이크가 아니라서 이름으로 걸러 맨 뒤로
미룬다. 어떤 장치도 열리지 않으면 OSError를 던진다 - 예전엔 열어보지도
않고 골라 줘서, 메인 스레드는 "음성 인식 활성화됨"을 찍고 정작
listen_in_background 스레드만 __enter__에서 죽는(앱은 멀쩡한데 음성만
안 먹는) 최악의 실패를 했다. 자세한 건 _HOSTAPI_PREFERENCE /
_pick_input_device 주석 참고.

마이크가 왜 안 되는지 앱을 띄우지 않고 가르려면
`python -m core.voice_recognition`(mic_diagnostics) - 입력 장치별로
열림 여부/샘플레이트/채널/최대 진폭을 찍고, 하나도 안 열리면 코드가 아닌
Windows 쪽(마이크 음소거 키, 개인 정보 설정, 오디오 드라이버) 문제라는
안내까지 출력한다.

인식된 문장 안에 명령 키워드가 포함되어 있는지 부분 문자열로 검사한다(마이크
품질/발음 편차 감안, 정확히 일치 안 해도 됨). "검색" 명령은 전체 문장도 함께
넘겨서(extract_search_query), "검색 아이트래킹"처럼 검색어를 같이 말하면
검색창 없이 바로 그 검색어로 검색할 수 있게 한다.

검색어를 기다리는 동안(start_listening_for_query 이후)에는 명령 인식과 다르게
동작한다(2026-09-11, "검색에서 음성이 아예 안 먹는다" 제보 후):
 - 인식 엔진 순서를 뒤집어 구글을 먼저 쓴다. 명령은 어휘가 닫혀 있어 로컬
   Sherpa-onnx로 충분하지만, 검색어는 어휘가 열려 있고 이 모델은 출력에
   띄어쓰기가 없어("손흥민 골" -> "손흥민골") 그대로 검색에 넘기면 결과가
   망가진다. 구글이 실패하면 Sherpa-onnx로 되돌아가 오프라인에서도 동작한다.
 - 대기 시간을 침묵 기준 QUERY_WAIT_TIMEOUT + 절대 상한 QUERY_WAIT_MAX로
   나누고, 인식 처리 중에는 시간을 재지 않는다(예전 9초 고정은 사용자가
   말을 끝내기도 전에 풀려버렸다).
 - 소음만 들어와 나온 문장부호 한 글자(".") 같은 결과(_is_meaningful)나,
   채움말을 걷어내면 아무것도 안 남는 발화("검색"만 다시 말한 경우)는
   검색어로 확정하지 않고 계속 기다린다.

발화마다의 인식 결과는 콘솔 대신 logs/voice_log.txt에 남긴다(VOICE_LOG_PATH) -
전시 데모 화면을 더럽히지 않으면서 "안 먹힌다"를 사후에 확인할 수 있게.
"""

import gc
import os
import queue
import re
import threading
import time
from datetime import datetime

import numpy as np
import speech_recognition as sr

from config import BASE_DIR

PHRASE_TIME_LIMIT = 5  # 초 - 한 발화당 최대 녹음 길이 (listen_in_background에 그대로 전달)

# 검색어 대기 중 인식 실패가 반복되면 _awaiting_query가 타임아웃 없이 True로
# 남아, 그 뒤 사용자가 말한 다른 명령(예: "아이트래커 온")까지 전부 "검색어"로
# 조용히 삼켜버리는 버그가 있었다. 이 시간(초)이 지나면 자동으로 대기를 풀고
# 평소 명령 인식으로 되돌아간다.
#
# 예전엔 이 값이 PHRASE_TIME_LIMIT+4(=9초) 고정이었는데, "검색" 버튼을 누르고
# 배너를 읽고 말을 정해 끝내는 시간보다 짧아 말하는 도중에 풀려버렸다 - 애써
# 말한 검색어가 일반 명령으로 처리되고(대개 아무 명령에도 안 걸려서) 조용히
# 사라졌다("검색에서는 음성이 아예 안 먹는다"로 나타나던 원인). 그래서
#   - 마지막 음성 활동 이후 QUERY_WAIT_TIMEOUT초 동안 조용하면 취소
#   - 대기 시작부터 QUERY_WAIT_MAX초가 지나면 무조건 취소
# 로 나눴고, 인식 처리 중(self.recognizing)에는 시간을 재지 않는다.
#
# 그때 늘렸던 20초는 반대로 너무 길다는 피드백을 받았다. 20초가 필요했던
# 이유는 말해도 화면에 반응이 없어 인식 중인지 알 수 없었기 때문인데, 지금은
# 인식된 말이 그때그때 검색창에 찍히고(query_interim_text) 말이 끝나면 즉시
# 검색되므로 길게 잡아둘 이유가 없어 줄였다.
QUERY_WAIT_TIMEOUT = 7
QUERY_WAIT_MAX = 60

# recognize_google은 speech_recognition 기본값이 operation_timeout=None이라
# HTTP 응답이 안 오면 영원히 블로킹된다. 검색어 대기 중엔 구글을 먼저 쓰는데
# (prefer_google - 아래 _recognize_alternatives 참고) 이 동안 self.recognizing
# =True라 대기 타이머까지 멈춰 있어, 네트워크가 느리면 "인식 처리 중..."에서
# 끝없이 서 있게 된다(타임아웃도 안 걸림). 이 초를 넘기면 RequestError로
# 떨어져 로컬 Sherpa-onnx가 곧바로 이어받는다.
GOOGLE_OPERATION_TIMEOUT = 4

# "트래커"는 STT가 흔히 "트레커"/"트랙커"로 잘못 알아듣는다. 아예 그 단어를
# 피한 "추적 켜/꺼"도 넣어서 발음이 꼬여도 켜고 끌 수 있게 폭을 넓혔다.
COMMAND_KEYWORDS = {
    "on": [
        "아이트래커 온", "트래커 온", "트래킹 온",
        "트레커 온", "트랙커 온", "추적 켜", "시선 추적 켜",
    ],
    "off": [
        "아이트래커 오프", "트래커 오프", "트래킹 오프",
        "트레커 오프", "트랙커 오프", "추적 꺼", "시선 추적 꺼",
    ],
    "search": ["검색"],
    "click": ["클릭"],
    # Prediction 모드에서 화살표 키와 똑같이 강제 보정을 트리거하는 방향
    # 명령 - 손을 아예 못 쓰는 사용자도 화살표 보정 기능을 쓸 수 있게
    # 한다. 한 글자짜리 "위"는 위치/위험/범위 같은 무관한 단어에도 흔히
    # 들어있어 오탐(엉뚱한 보정 트리거) 위험이 커서 빼고, 두 글자 이상의
    # 자연스러운 방향 표현만 쓴다.
    "up": ["위쪽", "위로"],
    "down": ["아래쪽", "아래로"],
    "left": ["왼쪽", "좌측"],
    "right": ["오른쪽", "우측"],
    # 방향(위/아래/좌/우) 대신 8구역 이름을 직접 말하면 그 구역으로 바로
    # 이동한다 - 방향 명령은 한 칸씩만 이동해 목표가 멀면 여러 번 말해야
    # 하는데, 이름을 부르면 한 번에 간다. 명령 id는 main.py의 zone
    # 인덱스(0~7, ZONE_NAMES와 동일 순서)에 맞춘 "zone_N". 방향 명령과
    # 마찬가지로 Prediction 모드에서만 동작한다.
    "zone_0": ["좌상단"],
    "zone_1": ["우상단"],
    "zone_2": ["좌중상"],
    "zone_3": ["우중상"],
    "zone_4": ["좌중하"],
    "zone_5": ["우중하"],
    "zone_6": ["좌하단"],
    "zone_7": ["우하단"],
    # 홈 메뉴 이름을 그대로 말하면 그 카드를 바로 선택한 것처럼 처리한다
    # (main.py가 win.goto(command)로 이동) - 명령 id를 ui/home.py 카드의
    # action 문자열과 맞춰 별도 매핑 없이 goto()에 그대로 넘긴다. 어느
    # 화면에서든 다른 섹션으로 점프하는 용도로도 쓰인다.
    # 홈 카드 제목이 영문으로 바뀐 뒤(커밋 afcb6e8) 키워드는 한글만 남아
    # "다큐먼트"/"유튜브"라고 말해도 안 먹었다 - 화면에 보이는 말이 1순위.
    # 영문 라벨은 한국어 STT가 한글로 받아쓰므로(Document -> "다큐먼트"/
    # "도큐먼트") 그 표기들을 같이 넣는다.
    "documents_select": ["다큐먼트", "도큐먼트", "document", "문서 리딩", "문서리딩",
                          "문서 읽기", "문서보기", "문서 보기", "문서"],
    "videos_select": ["유튜브", "유투브", "youtube", "영상 시청", "영상시청",
                       "동영상 시청", "비디오 시청"],
    "news_category": ["뉴스 읽기", "뉴스읽기", "뉴스 보기", "뉴스보기", "뉴스", "news"],
    "calibration": ["캘리브레이션", "칼리브레이션", "켈리브레이션", "calibration",
                     "시선 보정", "보정하기"],
    # 홈 좌하단/우하단 카드 - 여태 음성 경로가 아예 없었다. 좌하단은 원래
    # About us(소개 PDF)였는데 Prediction 화면 진입 카드로 바뀌었다. 영문
    # 라벨 "Prediction"을 한국어 STT가 받아쓰는 표기들("프리딕션"/"프레딕션"
    # 등)을 같이 넣는다 - 화면에 보이는 대로 말하는 게 1순위.
    "prediction": ["프리딕션", "프레딕션", "프리딕", "prediction",
                    "시선 예측", "예측 확인", "예측"],
    "quit": ["프로그램 종료", "앱 종료", "종료", "끝내기"],
    # ── 화면 버튼을 이름으로 직접 누르는 명령 ─────────────────────
    # 명령 id를 ui/grid.py DwellButton의 action 문자열과 맞춰뒀다 -
    # draw_and_dispatch가 voice_command와 btn.action을 그대로 비교해
    # 실행하므로 별도 매핑이 필요 없고, 그 화면에 없는 버튼 이름은 매칭 안
    # 돼 무시된다(위 홈 메뉴 명령과 같은 규칙).
    # "악기"는 오타가 아니라 실측 오인식 - voice_log.txt에서 "닫기"라고
    # 말했는데 Sherpa-onnx가 "악기"로 받아쓴 사례가 여러 세션에 걸쳐
    # 반복 확인됐다(2026-09-16, None으로 빠져 무반응). "악기"를 말할 화면이
    # 이 앱엔 없어 오탐 위험 없이 별칭으로 추가한다.
    "close": ["닫기", "닫아", "악기", "뒤로 가기", "뒤로가기", "나가기"],
    # 목록 페이지 넘기기와 기사 넘기기를 둘 다 "이전/다음"으로 두면 한
    # 단어가 두 id에 걸려서 구분이 안 된다 - "페이지"와 "기사"를 붙여
    # 서로 다른 발화로 갈라놨다.
    "prev_page": ["이전 페이지", "이전페이지", "앞 페이지", "앞페이지"],
    "next_page": ["다음 페이지", "다음페이지", "뒤 페이지", "뒤페이지"],
    "prev": ["이전 기사", "이전기사", "이전 글", "이전글"],
    "next": ["다음 기사", "다음기사", "다음 글", "다음글"],
    # 같은 뜻이라도 어미가 제각각이라("높이기/높여/올려") 활용형까지 같이
    # 넣어둔다 - 부분일치 방식이라 어미가 하나만 달라도 안 잡힌다.
    "vol_up": ["음량 높이기", "음량 올리기", "음량 높여", "음량 올려",
                "소리 높여", "소리 올려", "소리 키워", "소리 크게", "볼륨 업"],
    "vol_down": ["음량 줄이기", "음량 낮추기", "음량 줄여", "음량 낮춰",
                  "소리 줄여", "소리 낮춰", "소리 작게", "볼륨 다운"],
    # 화면 라벨이 "10초 전으로" / "10초 앞으로"다. 전자는 "10초 전"이 부분
    # 일치로 걸려서 우연히 됐지만, 후자는 키워드가 전부 "뒤"라서("십초 뒤")
    # 화면에 보이는 대로 "10초 앞으로"라고 말하면 하나도 안 걸렸다.
    "seek_back": ["십초 전", "10초 전", "십초전", "되감기", "뒤로 감기", "뒤로감기"],
    "seek_fwd": ["십초 앞", "10초 앞", "십초앞", "십초 뒤", "10초 뒤", "십초뒤",
                  "빨리 감기", "빨리감기", "앞으로 감기", "앞으로감기"],
    "toggle": ["재생", "멈춤", "일시정지", "정지"],
    "toggle_fullscreen": ["전체화면", "전체 화면", "창모드", "창 모드"],
    # 라벨이 "다음 추천 동영상"인데 키워드엔 "추천"이 없어서, 공백을 지운
    # "다음추천동영상"이 "다음영상"/"다음동영상" 어느 쪽도 포함하지 않아
    # 화면에 보이는 대로 말하면 안 걸렸다.
    "next_video": ["다음 추천 동영상", "다음추천동영상", "다음 추천", "추천 동영상",
                    "추천 영상", "다음 영상", "다음영상", "다음 동영상"],
    "toggle_sort": ["정렬", "정렬 바꾸기"],
    "summary": ["요약", "요약 보기", "요약보기"],
    # 문서 뷰어(PDF) 버튼들 - 라벨은 "확대"/"축소"/"위로"/"아래로"인데
    # 여태 키워드가 하나도 없었다. "크게"/"줄이기"처럼 음량 명령과 겹칠
    # 소지가 있는 말은, 음량 쪽이 COMMAND_KEYWORDS에서 먼저 나와 부분일치로
    # 이기도록 순서를 지키고(위 vol_up/vol_down), 여기엔 겹치지 않는 표현만 둔다.
    "zoom_in": ["확대", "확대하기", "크게 보기", "키우기"],
    "zoom_out": ["축소", "축소하기", "작게 보기", "줄이기"],
    "scroll_up": ["올리기", "위로 올리기", "스크롤 위"],
    "scroll_down": ["내리기", "아래로 내리기", "스크롤 아래"],
    # ── 뉴스 카테고리 6개 ────────────────────────────────────────
    # 명령 id를 ui/news.py의 cat_<키>(CATEGORY_LABELS의 키)와 똑같이 맞춰서
    # draw_and_dispatch가 그대로 비교하게 한다. 여태 키워드도 BUTTON_COMMANDS
    # 등록도 없어서 카테고리는 음성으로 아예 못 골랐다.
    "cat_politics": ["정치"],
    "cat_economy": ["경제"],
    "cat_society": ["사회"],
    "cat_culture": ["생활문화", "생활 문화", "문화"],
    "cat_it_science": ["아이티 과학", "아이티과학", "it과학", "it 과학", "아이티", "과학"],
    "cat_world": ["세계"],
    # ── 목록 카드를 번호로 고르기 ────────────────────────────────
    # 문서/영상/뉴스 목록은 한 페이지에 4개씩 뜨고, 화면 배치가
    #   1번(좌) 2번(우)
    #   3번(좌) 4번(우)
    # 라서 읽는 순서 그대로 card_0~card_3에 대응한다.
    # "이번"(=2번)은 "이번 주"처럼 일상어에 너무 흔해 오탐이 커서 뺐고,
    # 숫자+번과 서수 표현만 쓴다.
    "card_0": ["1번", "일번", "첫 번째", "첫번째"],
    "card_1": ["2번", "두 번째", "두번째"],
    "card_2": ["3번", "삼번", "세 번째", "세번째"],
    "card_3": ["4번", "사번", "네 번째", "네번째"],
}

# 위 "화면 버튼" 계열 명령들 - main.py가 이 집합에 든 명령만 화면
# (draw_and_dispatch)으로 그대로 흘려보낸다. on/off처럼 main.py가 직접
# 처리하는 명령이나 NAV_COMMANDS(화면 이동)와 섞이지 않게 따로 둔다.
BUTTON_COMMANDS = frozenset({
    "close", "prev_page", "next_page", "prev", "next",
    "vol_up", "vol_down", "seek_back", "seek_fwd",
    "toggle", "toggle_fullscreen", "next_video", "toggle_sort", "summary",
    "card_0", "card_1", "card_2", "card_3",
    # 홈 하단 두 카드 - main.py의 goto()가 self.screens 밖에서 특수 처리하는
    # action이라(prediction -> _start_prediction, quit -> 종료) 화면 이동용
    # NAV_COMMANDS가 아니라 여기다. 홈 화면에 그 카드가 떠 있을 때만 먹는다.
    "prediction", "quit",
    # 문서 뷰어 확대/축소/스크롤. up/down은 Prediction 모드 강제 보정
    # 명령이기도 한데, 그쪽은 webcam 루프의 다른 분기에서 따로 처리하므로
    # 여기 넣어도 섞이지 않는다 - 콘텐츠 화면에서는 아래 COMMAND_ALIASES가
    # scroll_up/scroll_down으로 이어준다.
    "zoom_in", "zoom_out", "scroll_up", "scroll_down", "up", "down",
    # 뉴스 카테고리 6개
    "cat_politics", "cat_economy", "cat_society",
    "cat_culture", "cat_it_science", "cat_world",
})

# 같은 말이 화면에 따라 다른 action을 가리키는 경우 - 후보를 나열해두고
# "그 화면에 실제로 있는 버튼"이 이기게 한다(ui/grid.py draw_and_dispatch).
# 이게 없으면 _match_command가 후보 하나만 돌려줘 조용히 죽는 조합이 생긴다 -
# 실제로 문서 뷰어의 "이전/다음 페이지" 버튼(action은 prev/next)이 그랬다.
# COMMAND_KEYWORDS에서 먼저 나오는 prev_page가 매칭되는데 그 화면엔
# prev_page 버튼이 없어 아무 일도 안 일어났다(목록 화면의 버튼이 prev_page다).
COMMAND_ALIASES = {
    "prev_page": ("prev_page", "prev"),
    "next_page": ("next_page", "next"),
    "prev": ("prev", "prev_page"),
    "next": ("next", "next_page"),
    # "위로"/"아래로"는 Prediction 모드에선 강제 보정(up/down), 문서 뷰어에선
    # 스크롤이다.
    "up": ("up", "scroll_up"),
    "down": ("down", "scroll_down"),
}


def command_candidates(command):
    """이 명령이 누를 수 있는 버튼 action 후보들을 선호 순서대로."""
    if command is None:
        return ()
    return COMMAND_ALIASES.get(command, (command,))

# COMMAND_KEYWORDS의 명령 id 중 main.py가 어느 화면에 있든(홈이 아니어도)
# win.goto(command)로 바로 처리하는 것들 - 위 홈 메뉴 이름 4개.
NAV_COMMANDS = frozenset({"documents_select", "videos_select", "news_category", "calibration"})

# 한국어 전용 스트리밍 Zipformer transducer(kangkyu/icefall-asr-ko-streaming-
# zipformer-174m, Apache 2.0) - KsponSpeech(964h)+AIHub(~5,500h) 총 6,500시간
# 학습, 공개 CER 7.16%(k2-fsa 공식 모델은 969h만, CER ~10%). 파라미터
# 155.7M, int8이어도 인코더 하나가 157MB(전체 ~160MB). 스트리밍 전용
# 배포라(비스트리밍 export 없음) OfflineRecognizer가 아니라
# OnlineRecognizer를 쓰며, chunk-64(가장 넓은 lookahead, 스트리밍 변형 중
# 정확도 제일 좋음)로 고정한다.
SHERPA_MODEL_NAME = "icefall-asr-ko-streaming-zipformer-174m"
SHERPA_MODEL_HF_BASE = f"https://huggingface.co/kangkyu/{SHERPA_MODEL_NAME}/resolve/main"
SHERPA_MODEL_DIR = os.path.join(BASE_DIR, "models", SHERPA_MODEL_NAME)
SHERPA_SAMPLE_RATE = 16000
SHERPA_CHUNK = 64
_SHERPA_FILES = {
    "encoder": f"encoder-epoch-99-avg-1-chunk-{SHERPA_CHUNK}-left-128.int8.onnx",
    "decoder": f"decoder-epoch-99-avg-1-chunk-{SHERPA_CHUNK}-left-128.int8.onnx",
    "joiner": f"joiner-epoch-99-avg-1-chunk-{SHERPA_CHUNK}-left-128.int8.onnx",
    "tokens": "tokens.txt",
}
# 스트리밍 인코더는 마지막 발화 구간을 흘려보낼 여유가 필요해서, 실제
# 오디오 뒤에 이만큼의 무음을 덧붙인 다음 input_finished()를 불러야
# 끝부분이 잘리지 않는다. 공식 예제(online-decode-files.py)의 0.66초는
# 이 모델(chunk-64)에서는 부족해 문장 끝 1~2글자가 실제로 잘렸다(실측,
# "주민등록증을 보여 주시겠어요?"가 "...주시겠"에서 끊김) - 1.5초로
# 늘리니 완전히 해결됐고 3.0초와 결과가 같아 그 이상은 불필요.
SHERPA_TAIL_PADDING_SECONDS = 1.5


# Sherpa-onnx는 주변 소음/숨소리만 들어온 구간에도 빈 문자열이 아니라 ".",
# "," 같은 문장부호 한 글자를 내놓을 때가 있다(실측). 예전 코드는 "비어있지
# 않으면 인식 성공"으로 봐서, 검색어를 기다리는 동안 에어컨 소리 한 번이면
# 검색어가 "."으로 확정돼 버리고 정작 사용자가 말한 검색어는 받을 기회조차
# 없었다. 한글/영문/숫자가 하나도 없는 결과는 발화가 아닌 것으로 본다.
_MEANINGFUL_RE = re.compile(r"[0-9A-Za-z가-힣ㄱ-ㆎ]")


def _is_meaningful(text):
    return bool(text) and _MEANINGFUL_RE.search(text) is not None


def _ensure_sherpa_model():
    if not os.path.exists(SHERPA_MODEL_DIR):
        import urllib.request

        os.makedirs(SHERPA_MODEL_DIR, exist_ok=True)
        print(f"[음성인식] Sherpa-onnx 한국어 모델 다운로드 중(~160MB)... {SHERPA_MODEL_HF_BASE}")
        for name in _SHERPA_FILES.values():
            urllib.request.urlretrieve(f"{SHERPA_MODEL_HF_BASE}/{name}",
                                        os.path.join(SHERPA_MODEL_DIR, name))
    return {key: os.path.join(SHERPA_MODEL_DIR, name) for key, name in _SHERPA_FILES.items()}


# int8이라도 인코더 하나가 157MB고, ONNX Runtime은 초기화하면서 그보다 큰
# 임시 버퍼까지 잡는다 - 이 로드는 메모리가 부족하면 실패한다. 실측
# (2026-09-11)으로 onnxruntime이 "Exception during initialization: bad
# allocation"을 냈는데, 같은 파일을 빈 파이썬에서 로드하면 3.7초 만에
# 성공했다 - 모델이 깨진 게 아니라 그 순간 시스템 커밋 여유(페이지 파일
# 여유가 1GB 미만)가 없었을 뿐이다.
#
# 예전엔 import 시점에 한 번만 시도하고 실패하면 그 세션 내내
# recognize_google로 살았다 - 순간적인 메모리 압박 한 번에 로컬 인식이
# 통째로 죽고, 네트워크까지 없으면 음성 명령이 아무것도 안 먹었다. 지금은
# 실패해도 몇 번 더(첫 발화 때마다) 다시 시도한다.
_sherpa_recognizer = None
_sherpa_load_attempts = 0
_sherpa_load_lock = threading.Lock()
SHERPA_MAX_LOAD_ATTEMPTS = 3


def _load_sherpa():
    """Sherpa-onnx 인식기를 돌려준다(아직 로드 안 됐으면 로드 시도).
    실패하면 None - 호출부는 recognize_google로 대체한다. 재시도 횟수를
    SHERPA_MAX_LOAD_ATTEMPTS로 묶어, 진짜로 못 쓰는 환경(모델 다운로드
    실패 등)에서 발화마다 157MB 로드를 반복하지는 않게 한다."""
    global _sherpa_recognizer, _sherpa_load_attempts

    if _sherpa_recognizer is not None:
        return _sherpa_recognizer
    with _sherpa_load_lock:
        if _sherpa_recognizer is not None:
            return _sherpa_recognizer
        if _sherpa_load_attempts >= SHERPA_MAX_LOAD_ATTEMPTS:
            return None
        _sherpa_load_attempts += 1
        try:
            import sherpa_onnx

            print(f"[음성인식] Sherpa-onnx({SHERPA_MODEL_NAME}) 모델 로드 중...")
            paths = _ensure_sherpa_model()
            gc.collect()  # 로드 직전에 쓸 수 있는 메모리를 최대한 확보
            _sherpa_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=paths["encoder"],
                decoder=paths["decoder"],
                joiner=paths["joiner"],
                tokens=paths["tokens"],
                num_threads=2,
                sample_rate=SHERPA_SAMPLE_RATE,
                feature_dim=80,
                decoding_method="greedy_search",
            )
            print("[음성인식] Sherpa-onnx 모델 로드 완료")
        except Exception as exc:
            hint = ""
            if "bad allocation" in str(exc) or isinstance(exc, MemoryError):
                hint = (" (메모리 부족 - 다른 프로그램을 닫으면 다음 발화 때"
                        " 다시 시도합니다)")
            left = SHERPA_MAX_LOAD_ATTEMPTS - _sherpa_load_attempts
            print(f"[음성인식] Sherpa-onnx 로드 실패{hint} - 이번엔 "
                  f"recognize_google로 대체(재시도 {left}회 남음): {exc}")
        return _sherpa_recognizer


_load_sherpa()

_FILLER_WORDS = ["검색", "해줘요", "해줘", "해봐", "좀", "줘"]

# "아이트래커"는 고유명사라 STT가 자주 엉뚱하게 알아듣는다(실측: "아이 체크 온",
# "I tricking on" 등 - 심지어 한국어 모드인데 영어로 튀기도 한다). 위 COMMAND_
# KEYWORDS로 못 잡은 경우에도, 이런 힌트 단어가 하나라도 들리고 문장이 "온/오프"
# (또는 영어 on/off, 켜/꺼)로 끝나면 온/오프 명령으로 관대하게 처리한다.
_TRACKER_HINT_WORDS = ["아이", "트랙", "트레", "트래", "체크", "추적", "시선", "track", "trick"]


# 명령 사이에 흔히 끼어드는 군말 - 공백을 지우고 부분일치로 찾다 보니
# "소리 줄여"는 잡아도 "소리 좀 줄여"는 사이의 "좀" 때문에 못 잡았다.
# 매칭 직전에 이것들만 걷어내서 자연스러운 말투도 그대로 통하게 한다.
# (검색어 추출용 _FILLER_WORDS와 달리 "검색"은 넣지 않는다 - 그건 그
# 자체가 명령어라 지우면 "검색" 명령이 사라진다.)
_MATCH_FILLER_WORDS = ["해주세요", "해줘요", "주세요", "해줘", "해봐", "좀", "줘"]


def _match_command(text):
    norm = text.replace(" ", "")
    for filler in _MATCH_FILLER_WORDS:
        norm = norm.replace(filler, "")
    for command, keywords in COMMAND_KEYWORDS.items():
        for kw in keywords:
            if kw.replace(" ", "") in norm:
                return command

    lower = norm.lower()
    if any(hint in lower for hint in _TRACKER_HINT_WORDS):
        if lower.endswith("오프") or lower.endswith("off") or "꺼" in lower:
            return "off"
        if lower.endswith("온") or lower.endswith("on") or "켜" in lower:
            return "on"
    return None


def _strip_fillers(token):
    """토큰 앞/뒤에 붙은 채움말(검색/해줘/좀 등)을 반복해서 떼어낸다.
    '검색해줘'처럼 채움말끼리 붙어 있는 경우까지 처리하기 위해 한 단어가
    더 이상 안 줄어들 때까지 반복한다."""
    prev = None
    while token and token != prev:
        prev = token
        for filler in _FILLER_WORDS:
            if token == filler:
                token = ""
                break
            if token.startswith(filler):
                token = token[len(filler):]
                break
            if token.endswith(filler):
                token = token[:-len(filler)]
                break
    return token


def extract_search_query(text):
    """'검색' 명령 문장에서 채움말을 뺀 나머지를 검색어로 추출한다.
    예: '검색해줘 아이트래킹' -> '아이트래킹', '아이트래킹 검색 좀 해줘' -> '아이트래킹'.
    키워드만 말했으면 빈 문자열 (호출부가 빈 문자열이면 검색창을 직접 띄우도록 처리)."""
    if not text:
        return ""
    kept = (_strip_fillers(tok) for tok in text.split())
    return " ".join(tok for tok in kept if tok).strip()


# 윈도우는 같은 마이크를 호스트 API(MME / DirectSound / WASAPI / WDM-KS)마다
# 따로 노출한다. 실측(2026-09-11): 기본 MME 경로는 스트림이 정상 열리고
# 바이트도 정상 길이인데 샘플이 전부 0인 "디지털 무음"이었다 - 에러가 없어
# 마이크는 멀쩡해 보이면서 인식만 안 되는, 제일 찾기 어려운 고장이다(같은
# 마이크의 WASAPI 경로는 RMS 1527로 정상 입력됐다). 그래서 기본 장치를
# 믿지 않고 최신 API인 WASAPI부터 후보를 만들어 0이 아닌 샘플이 들어오는지
# 확인한다. WDM-KS는 PortAudio 블로킹 read 미지원("Blocking API not
# supported")이라 아예 후보에서 뺀다.
_HOSTAPI_PREFERENCE = ("WASAPI", "DirectSound", "MME")
_DEVICE_PROBE_SECONDS = 0.4

# 장치가 스스로 말하는 default_samplerate로 열리지 않는 경우가 실제로 있다
# (실측: WASAPI 마이크가 48000을 기본으로 보고하면서 그 값으로 열면
# PaErrorCode -9997 "Invalid sample rate"). 그래서 기본값부터 흔한 값들까지
# 순서대로 시도한다. 채널도 마찬가지 - 1채널을 거부하고 2채널만 받는 장치가
# 있어서(스테레오 마이크 배열) 실패하면 장치가 가진 채널 수로 다시 연다.
_FALLBACK_SAMPLE_RATES = (48000, 44100, 32000, 16000)

# "CABLE Output", "Stereo Mix" 같은 가상/루프백 장치는 열리기는 아주 잘
# 열리는데 마이크가 아니다(스피커로 나가는 소리나 무음만 들어온다). 실측으로
# 이런 장치도 max=1 정도의 미세한 값이 들어와 "소리가 들린다" 판정을 통과해
# 버려서, 진짜 마이크를 놔두고 가상 케이블이 선택될 수 있었다. 이름으로
# 걸러 뒤로 미룬다(전부 실패하면 그때는 이것들도 써 본다).
_VIRTUAL_DEVICE_HINTS = ("cable", "vb-audio", "virtual", "stereo mix",
                         "wave out", "loopback", "voicemeeter", "사운드 매퍼",
                         "sound mapper", "믹스")


def _is_virtual_device(name):
    lowered = (name or "").lower()
    return any(hint in lowered for hint in _VIRTUAL_DEVICE_HINTS)


def _input_device_candidates(sd):
    """열어볼 입력 장치 인덱스를 선호 순서대로.

    예전엔 각 호스트 API의 "기본 입력 장치" 세 개와 sounddevice 기본값만
    후보로 삼았는데, 그 기본 장치들이 전부 안 열리는 PC가 실제로 있었다.
    지금은 그 기본 장치들을 앞에 두고 나머지 입력 장치도 전부 뒤에 붙인다
    (호스트 API 선호 순서 유지). 가상 케이블/루프백은 이름으로 걸러 맨 뒤로.
    """
    hostapis = sd.query_hostapis()
    devices = sd.query_devices()
    preferred, rest, virtual = [], [], []

    def add(idx, bucket):
        if idx in preferred or idx in rest or idx in virtual:
            return
        bucket.append(idx)

    for key in _HOSTAPI_PREFERENCE:
        for api_index, api in enumerate(hostapis):
            if key.lower() not in api["name"].lower():
                continue
            idx = api.get("default_input_device", -1)
            if idx is not None and idx >= 0:
                info = devices[idx]
                add(idx, virtual if _is_virtual_device(info["name"]) else preferred)
            for idx, info in enumerate(devices):
                if info["hostapi"] != api_index or info["max_input_channels"] <= 0:
                    continue
                add(idx, virtual if _is_virtual_device(info["name"]) else rest)

    default_in = sd.default.device[0]
    if isinstance(default_in, int) and default_in >= 0:
        add(default_in, rest)
    return preferred + rest + virtual


def _open_probe_stream(sd, index, samplerate, channels):
    return sd.RawInputStream(samplerate=samplerate, blocksize=1024, device=index,
                             channels=channels, dtype="int16")


def _try_open_device(sd, index, info):
    """장치를 실제로 열어보고 (samplerate, channels, 들린 최대 진폭)을 돌려준다.
    어떤 조합으로도 안 열리면 None.

    "열 수 있는지"를 query_devices가 말하는 값만으로 판단하지 않는 게 핵심 -
    예전 코드는 query_devices만 성공하면 "일단 열리는 장치"로 기억해뒀다가
    다른 후보가 전부 떨어지면 그대로 돌려줬다. 그래서 한 번도 열린 적 없는
    장치가 선택돼 listen_in_background가 __enter__에서 PortAudio 예외로
    죽고(스레드만 죽어 앱은 "음성 인식 활성화됨"을 찍어놓고 아무것도 안
    듣는 상태가 됐다) - 2026-09-11 실측 증상이 정확히 이거였다."""
    rates = []
    for rate in (int(info.get("default_samplerate") or 0),) + _FALLBACK_SAMPLE_RATES:
        if rate > 0 and rate not in rates:
            rates.append(rate)
    channel_options = [1]
    max_channels = int(info.get("max_input_channels") or 1)
    if max_channels >= 2 and 2 not in channel_options:
        channel_options.append(2)

    frames = int(_DEVICE_PROBE_SECONDS * 16000)
    for rate in rates:
        for channels in channel_options:
            try:
                with _open_probe_stream(sd, index, rate, channels) as stream:
                    chunks = []
                    read = 0
                    need = max(frames, int(rate * _DEVICE_PROBE_SECONDS))
                    while read < need:
                        data, _overflowed = stream.read(1024)
                        chunks.append(bytes(data))
                        read += 1024
            except Exception:
                continue
            samples = np.frombuffer(b"".join(chunks), dtype=np.int16)
            peak = int(np.abs(samples).max()) if samples.size else 0
            return rate, channels, peak
    return None


def _pick_input_device(sd):
    """실제로 열리고, 실제로 소리가 들어오는 입력 장치를 고른다.

    1순위: 열리고 + 0이 아닌 샘플이 들어오는 장치(조용한 방이라도 진짜
           마이크는 노이즈 플로어가 있어 정확히 0만 나오지는 않는다).
    2순위: 열리기는 하는데 완전한 무음만 주는 장치(마이크가 음소거됐을
           수도 있으니 아예 못 쓰는 것보다는 낫다).
    둘 다 없으면 OSError - 호출부가 음성 인식을 깔끔히 비활성화한다."""
    silent_fallback = None
    for index in _input_device_candidates(sd):
        try:
            info = sd.query_devices(index)
        except Exception:
            continue
        opened = _try_open_device(sd, index, info)
        if opened is None:
            continue
        rate, channels, peak = opened
        if peak > 0:
            return index, info, rate, channels
        if silent_fallback is None:
            silent_fallback = (index, info, rate, channels)
    if silent_fallback is not None:
        print("[음성인식] 경고: 열린 마이크에서 무음만 들어옵니다 - "
              "Windows 소리 설정에서 마이크 음소거/입력 볼륨을 확인하세요.")
        return silent_fallback
    raise OSError(
        "사용할 수 있는 입력 장치를 찾지 못했습니다 - 마이크가 Windows에서 "
        "차단됐을 수 있습니다(설정 > 개인 정보 및 보안 > 마이크, 노트북 "
        "마이크 음소거 키, 다른 앱이 마이크를 점유 중인지 확인)")


class _SoundDeviceMicrophone(sr.AudioSource):
    """PyAudio 없이 마이크를 여는 speech_recognition AudioSource 구현.

    sr.Microphone은 PyAudio를 요구하는데, PyAudio는 0.2.14가 마지막이고
    파이썬 3.14용 휠이 없다(소스 빌드엔 Visual Studio C++ 컴파일러 필요).
    이 프로젝트는 mediapipe/sherpa-onnx 때문에 3.14로 실행해야 해서,
    sr.Microphone()이 항상 "Could not find PyAudio"로 죽어 VoiceListener가
    통째로 비활성화됐었다 - 음성 명령이 아예 안 먹던 진짜 원인.

    sounddevice는 PortAudio DLL을 휠에 같이 담아 컴파일러 없이 깔리고
    파이썬 버전도 안 탄다. listen()/adjust_for_ambient_noise()가 쓰는 건
    SAMPLE_RATE/SAMPLE_WIDTH/CHUNK와 stream.read(size)뿐이라 그 네 가지만
    PyAudio와 맞추면 나머지 코드는 손댈 게 없다."""

    def __init__(self, device_index=None, sample_rate=None, chunk_size=1024):
        import sounddevice as sd

        self._sd = sd
        if device_index is None:
            device_index, info, default_rate, channels = _pick_input_device(sd)
        else:
            info = sd.query_devices(device_index)
            opened = _try_open_device(sd, device_index, info)
            if opened is None:
                raise OSError(f"입력 장치 {device_index}번을 열 수 없습니다")
            default_rate, channels, _peak = opened
        if sample_rate is None:
            sample_rate = default_rate
        self.device_index = device_index
        self.device_name = info.get("name")
        self.SAMPLE_WIDTH = 2  # int16 - PyAudio paInt16과 동일
        self.SAMPLE_RATE = sample_rate
        self.CHANNELS = channels
        self.CHUNK = chunk_size
        self.stream = None

    def __enter__(self):
        assert self.stream is None, "이미 열려 있는 오디오 소스입니다"
        # 한 번 열렸던 설정이 다음 번에도 열린다는 보장이 없다(실측: 같은
        # 장치가 __enter__마다 -9996/-9997/-9999를 번갈아 냈다). 여기서
        # 실패하면 speech_recognition의 listen_in_background 스레드가 그대로
        # 죽어 버리므로 - 앱은 멀쩡히 도는데 음성만 조용히 안 먹는 상태 -
        # 저장해 둔 설정으로 몇 번 다시 시도하고, 그래도 안 되면 장치를
        # 처음부터 다시 고른다.
        last_exc = None
        for attempt in range(3):
            try:
                raw = self._sd.RawInputStream(
                    samplerate=self.SAMPLE_RATE, blocksize=self.CHUNK,
                    device=self.device_index, channels=self.CHANNELS, dtype="int16",
                )
                raw.start()
                self.stream = _SoundDeviceStream(raw, self.CHUNK, self.SAMPLE_WIDTH,
                                                 self.CHANNELS)
                return self
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.2)
                    continue
                try:
                    index, info, rate, channels = _pick_input_device(self._sd)
                except Exception:
                    break
                self.device_index, self.device_name = index, info.get("name")
                self.SAMPLE_RATE, self.CHANNELS = rate, channels
        raise last_exc

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.stream is not None:
                self.stream.close()
        finally:
            self.stream = None


class _SoundDeviceStream:
    """sr.Microphone.MicrophoneStream과 같은 역할 - read(size)가 size 프레임
    분량의 16bit PCM 바이트를 돌려준다. PyAudio의 exception_on_overflow=False와
    똑같이, 입력이 밀려서 생긴 오버플로는 예외로 올리지 않고 무시한다(백그라운드
    인식 스레드가 오래 도는 동안 반드시 발생한다)."""

    def __init__(self, raw_stream, chunk, sample_width, channels=1):
        self._raw = raw_stream
        self._chunk = chunk
        self._sample_width = sample_width
        self._channels = channels

    def read(self, size):
        data, _overflowed = self._raw.read(size)
        raw = bytes(data)
        if self._channels > 1:
            # speech_recognition은 모노 PCM을 가정한다(SAMPLE_WIDTH만 알고
            # 채널 수는 모른다). 1채널을 거부하는 장치 때문에 2채널로 열었을
            # 때는 여기서 평균 내 모노로 접는다 - 마이크 배열에서는 채널
            # 하나만 골라 쓰는 것보다 잡음이 덜하다.
            frames = np.frombuffer(raw, dtype=np.int16)
            usable = frames.size - (frames.size % self._channels)
            frames = frames[:usable].reshape(-1, self._channels)
            raw = frames.mean(axis=1).astype(np.int16).tobytes()
        return raw

    def close(self):
        try:
            self._raw.stop()
        finally:
            self._raw.close()


def open_microphone():
    """마이크 소스를 연다 - PyAudio가 있으면 기존대로 sr.Microphone을 쓰고,
    없으면(파이썬 3.14 등) sounddevice 구현으로 대체한다. 둘 다 실패하면
    마지막 예외를 그대로 올려서 호출부가 음성 인식을 비활성화하게 한다."""
    try:
        return sr.Microphone()
    except Exception as pyaudio_exc:
        try:
            mic = _SoundDeviceMicrophone()
        except Exception:
            raise pyaudio_exc
        print(f"[음성인식] PyAudio 없음 - sounddevice로 마이크 사용: "
              f"[{mic.device_index}] {mic.device_name} "
              f"({mic.SAMPLE_RATE}Hz, {mic.CHANNELS}ch)")
        return mic


# 발화마다 찍던 콘솔 print는 전시 데모 화면을 더럽혀서 제거했는데(커밋
# 48323ea), 그 뒤로 "음성이 안 먹는다"를 확인할 방법이 하나도 없어졌다.
# 콘솔 대신 파일에 남긴다 - 데모 중엔 안 보이고, 문제가 생기면 이 파일만
# 열어보면 "무슨 말로 들렸는지 / 어떤 명령에 걸렸는지 / 검색어 대기 중이었는지"
# 가 전부 보인다(core.diagnostics와 같은 logs/ 아래).
VOICE_LOG_PATH = os.path.join(BASE_DIR, "logs", "voice_log.txt")


class VoiceListener:
    """마이크 입력을 background listener로 계속 받아 큐에 명령을 쌓는다.
    마이크가 없거나 초기화에 실패해도 앱 전체가 죽지 않도록 조용히 비활성화된다."""

    def __init__(self):
        self.available = False
        self.recognizing = False  # recognize_google 호출 중(=음성을 인식하는 중)이면 True
        # 명령 매칭 여부와 무관하게 "방금 무슨 말을 들었는지"를 그대로 노출한다
        # (main.py 화면 구석 캡션용) - 매칭 성공만 넘기는 _queue와는 별개 경로.
        # UI 스레드가 매 프레임 non-blocking으로 읽기만 하므로 락 없이 단순
        # 속성으로 둬도 안전하다(GIL 하에서 참조 대입은 원자적).
        self.last_heard_text = None
        self.last_heard_at = None
        # 검색어 대기 중 "지금까지 들린 말" - 검색창(QLineEdit)에 그대로 찍어준다
        # (main.py의 _sync_search_input_with_voice). 발화 단위라 글자 단위
        # 실시간은 아니지만 한 마디 인식될 때마다 화면에 뜨므로 "말했는데 아무
        # 반응이 없다"는 상태가 사라진다 - QUERY_WAIT_TIMEOUT을 20초에서
        # 7초로 줄일 수 있었던 것도 이 피드백 덕분이다.
        self.query_interim_text = None
        self._awaiting_query = False  # True면 다음 인식 결과를 명령이 아니라 검색어로 취급
        self._awaiting_query_since = None      # 대기 시작 시각(QUERY_WAIT_MAX 기준)
        self._awaiting_query_active_at = None  # 마지막 음성 활동 시각(QUERY_WAIT_TIMEOUT 기준)
        self._queue = queue.Queue()
        self._stop_listening = None
        try:
            self.recognizer = sr.Recognizer()
            self.recognizer.operation_timeout = GOOGLE_OPERATION_TIMEOUT
            self.microphone = open_microphone()
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            self._stop_listening = self.recognizer.listen_in_background(
                self.microphone, self._on_audio, phrase_time_limit=PHRASE_TIME_LIMIT
            )
            self.available = True
            print("음성 인식 활성화됨 (마이크 감지됨)")
        except Exception as exc:
            print(f"음성 인식 비활성화 - 마이크를 사용할 수 없습니다: {exc}")

    def _log(self, text, command, awaiting, alternatives=None):
        """인식 결과 한 줄을 logs/voice_log.txt에 덧붙인다. 로깅 실패가 음성
        인식 자체를 죽이면 안 되므로 예외는 전부 삼킨다."""
        try:
            os.makedirs(os.path.dirname(VOICE_LOG_PATH), exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            tag = "검색어대기" if awaiting else "명령"
            line = f'{stamp} [{tag}] "{text}" -> {command}'
            if alternatives is not None and len(alternatives) > 1:
                line += f"  (후보: {alternatives})"
            with open(VOICE_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _recognize_with_sherpa(self, audio):
        """오디오를 로컬 Sherpa-onnx(스트리밍 Zipformer transducer)로 받아쓴다.
        get_raw_data(convert_rate=16000, convert_width=2)로 16kHz 16bit PCM으로
        맞춘 뒤 모델이 요구하는 [-1, 1] float32로 정규화한다.

        스트리밍 전용 배포라 OnlineRecognizer를 쓰며, 실시간으로 조금씩
        먹이는 대신 발화 전체를 넣고 끝을 알리는 방식이다 -
        SHERPA_TAIL_PADDING_SECONDS만큼 무음을 덧붙여(스트리밍 인코더가
        마지막 구간을 흘려보낼 여유, 공식 예제와 동일) input_finished()를
        부르고 is_ready가 꺼질 때까지 decode_stream을 반복한다.

        출력에 띄어쓰기가 없지만(BPE 토크나이저) _match_command가 공백을
        지우고 비교하므로 명령 매칭엔 문제없다.

        모델 로드 실패나 추론 중 예외는 여기서 삼키지 않고 그대로 던진다 -
        호출부(_recognize_alternatives)가 그때만 recognize_google로 대체한다."""
        raw = audio.get_raw_data(convert_rate=SHERPA_SAMPLE_RATE, convert_width=2)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        stream = _sherpa_recognizer.create_stream()
        stream.accept_waveform(SHERPA_SAMPLE_RATE, samples)
        tail_padding = np.zeros(int(SHERPA_TAIL_PADDING_SECONDS * SHERPA_SAMPLE_RATE), dtype=np.float32)
        stream.accept_waveform(SHERPA_SAMPLE_RATE, tail_padding)
        stream.input_finished()
        while _sherpa_recognizer.is_ready(stream):
            _sherpa_recognizer.decode_stream(stream)
        text = _sherpa_recognizer.get_result(stream).strip()
        if not _is_meaningful(text):
            raise sr.UnknownValueError()
        return [text]

    def _recognize_with_google(self, recognizer, audio):
        """recognize_google을 show_all=True로 불러 1순위 결과가 아니라 Google이
        내놓는 여러 인식 후보를 전부 받는다 - "아이트래커"처럼 STT가 자주 잘못
        알아듣는 고유명사가 1순위엔 엉뚱하게 나와도 2~3순위 후보엔 맞게 나오는
        경우가 있어 1순위만 볼 때보다 명령 인식 성공률이 높다. show_all=True의
        응답 형식이 라이브러리 버전에 따라 dict({'alternative': [...]})이거나
        드물게 다를 수 있어 방어적으로 파싱하고, 후보를 하나도 못 뽑으면
        UnknownValueError로 처리한다(호출부의 "알아듣지 못함" 처리와 동일)."""
        result = recognizer.recognize_google(audio, language="ko-KR", show_all=True)
        texts = []
        if isinstance(result, dict):
            for alt in result.get("alternative", []):
                if isinstance(alt, dict) and alt.get("transcript"):
                    texts.append(alt["transcript"])
        elif isinstance(result, str):
            texts = [result]
        texts = [t for t in (t.strip() for t in texts) if _is_meaningful(t)]
        if not texts:
            raise sr.UnknownValueError()
        return texts

    def _recognize_alternatives(self, recognizer, audio, prefer_google=False):
        """prefer_google=True면 구글을 먼저 시도한다 - 검색어를 기다리는
        중일 때만 그렇게 부른다.

        명령어(COMMAND_KEYWORDS)는 어휘가 수십 개로 닫혀 있어 Sherpa-onnx
        로컬 모델로 충분하지만, 검색어는 어휘가 완전히 열려 있다(사람 이름,
        고유명사, 영어 단어...). 이 모델은 학습 코퍼스 밖 단어에 약하고
        BPE 토크나이저라 출력에 띄어쓰기가 아예 없어 "손흥민 골"이
        "손흥민골"처럼 한 덩어리로 나온다 - 명령 매칭은 공백을 지우고
        비교해서 문제없지만, 그대로 네이버/유튜브 검색에 넘기면 결과가
        엉뚱해진다. 열린 어휘 + 띄어쓰기는 구글이 나아서 검색어일 때만
        순서를 뒤집고, 실패하면 기존대로 Sherpa-onnx로 되돌아간다 -
        네트워크 없이도 음성 검색이 아예 죽지는 않게."""
        if prefer_google:
            try:
                return self._recognize_with_google(recognizer, audio)
            except Exception:
                if _load_sherpa() is None:
                    raise
                return self._recognize_with_sherpa(audio)
        if _load_sherpa() is None:
            return self._recognize_with_google(recognizer, audio)
        try:
            return self._recognize_with_sherpa(audio)
        except sr.UnknownValueError:
            raise  # Sherpa-onnx가 오디오를 듣고 내린 "발화 없음" 판단 - 그대로 존중
        except Exception:
            # Sherpa-onnx 추론 자체가 실패한 경우(드묾 - 오디오 디코딩 오류 등) -
            # 이 발화만 recognize_google로 대체한다.
            return self._recognize_with_google(recognizer, audio)

    def _on_audio(self, recognizer, audio):
        awaiting = self._awaiting_query
        self.recognizing = True
        try:
            alternatives = self._recognize_alternatives(recognizer, audio, prefer_google=awaiting)
        except sr.UnknownValueError:
            # 소리는 들렸는데 못 알아들은 경우 - 검색어를 기다리는 중이었다면
            # 이번 시도만 버리고 대기 시간을 연장한다(한 번 웅얼거렸다고 검색이
            # 통째로 취소되면 사용자는 "음성 검색이 안 먹는다"고 느낀다).
            self._log("(알아듣지 못함)", None, awaiting)
            self._touch_awaiting_query()
            return
        except sr.RequestError as exc:
            self._log(f"(인식 요청 실패: {exc})", None, awaiting)
            self._touch_awaiting_query()
            return
        finally:
            self.recognizing = False

        text = alternatives[0]  # 검색어로 쓸 때/최종 로그엔 1순위 후보만 사용
        self.last_heard_text = text
        self.last_heard_at = time.time()

        if self._awaiting_query:
            # "검색" 버튼이 막 눌린 직후 - 이번엔 명령 키워드 검사 없이 인식된
            # 문장을 검색어 그 자체로 취급한다 (진짜 키보드 없는 검색).
            # 다만 채움말은 걷어낸다: 배너를 보고도 아무 일이 없는 것 같아
            # "검색"을 한 번 더 말하는 경우가 흔한데, 그대로 넘기면 검색어가
            # 말 그대로 "검색"이 돼서 엉뚱한 결과가 뜬다. 걷어내고 나서 남는
            # 말이 없으면 검색을 실행하지 말고 계속 기다린다.
            query = extract_search_query(text)
            # 확정이든 아니든, 들린 말은 일단 검색창에 그대로 띄운다 - 채움말만
            # 남아 계속 기다리게 되는 경우(예: "검색"만 한 번 더 말함)에도
            # "내 말이 들리기는 했다"가 화면에 보여야 한다.
            self.query_interim_text = query or text
            if not query:
                self._log(text, "(검색어 없음 - 계속 대기)", True)
                self._touch_awaiting_query()
                return
            self._awaiting_query = False
            self._awaiting_query_since = None
            self._awaiting_query_active_at = None
            self._log(query, "query_result", True)
            self._queue.put(("query_result", query))
            return

        # 명령 매칭은 1순위뿐 아니라 모든 후보를 순서대로 시도한다 - 후보들
        # 사이에서 처음으로 매칭되는 걸 채택.
        command = None
        for alt in alternatives:
            command = _match_command(alt)
            if command is not None:
                break

        # awaiting을 그대로 남긴다 - "검색어 대기" 상태로 들어온 발화인데
        # 그 사이 대기가 풀려서 일반 명령으로 처리된 경우가 로그에 드러난다.
        self._log(text, command, awaiting, alternatives)
        if command is not None:
            self._queue.put((command, text))

    def start_listening_for_query(self):
        """'검색' 버튼이 눌린 직후 호출 - 다음 인식 결과를 검색어로 소비한다."""
        self._awaiting_query = True
        self._awaiting_query_since = time.time()
        self._awaiting_query_active_at = self._awaiting_query_since
        self.query_interim_text = None

    def _touch_awaiting_query(self):
        """발화가 들어왔지만 인식에 실패했을 때 - 대기 중이면 침묵 타이머만
        되감는다(QUERY_WAIT_MAX 절대 상한은 그대로라 무한 대기는 안 된다)."""
        if self._awaiting_query:
            self._awaiting_query_active_at = time.time()

    def query_wait_elapsed(self):
        """검색어 대기 배너의 남은 시간 막대용 - 침묵 타이머가 얼마나
        흘렀는지(초). 대기 중이 아니면 None. 인식 처리 중에는 타이머 자체가
        멈추므로(poll 참고) 0을 돌려줘서 막대도 같이 멈춘 것처럼 보인다 -
        예전엔 이 막대가 실제 취소 시점과 무관한 PHRASE_TIME_LIMIT(5초)
        기준이라, 아직 얼마든지 말해도 되는 상황인데도 막대가 다 닳아
        "이미 늦었다"고 오해하게 만들었다."""
        if not self._awaiting_query or self._awaiting_query_since is None:
            return None
        if self.recognizing:
            return 0.0
        base = self._awaiting_query_active_at or self._awaiting_query_since
        return min(time.time() - base, QUERY_WAIT_TIMEOUT)

    def cancel_listening_for_query(self):
        """검색 화면을 벗어나는 등, 대기 중이던 검색어 요청을 취소한다."""
        self._awaiting_query = False
        self._awaiting_query_since = None
        self._awaiting_query_active_at = None
        self.query_interim_text = None

    def poll(self):
        """대기 중인 가장 최근 (명령, 인식된 문장) 하나를 반환하고 큐를 비운다.
        없으면 (None, None). 명령은 "on"/"off"/"search"/"click"/"up"/"down"/
        "left"/"right"/"query_result"/"query_timeout" 중 하나. 검색어 대기가
        조용한 채로 QUERY_WAIT_TIMEOUT(또는 시작부터 QUERY_WAIT_MAX)을 넘기면
        자동으로 취소하고 "query_timeout"을 반환해, 그 뒤의 발화가 엉뚱하게
        검색어로 삼켜지지 않고 정상적으로 명령 인식으로 돌아가게 한다."""
        latest = None
        while True:
            try:
                latest = self._queue.get_nowait()
            except queue.Empty:
                break

        if latest is None and self._awaiting_query and self._awaiting_query_since is not None:
            now = time.time()
            # 인식 처리 중이면 사용자는 이미 말을 마친 상태다 - 여기서 시간을
            # 재면 결과가 나오기 직전에 대기가 풀려서 그 검색어를 통째로
            # 버리게 된다(결과는 그 뒤에 일반 명령으로 처리돼 조용히 사라짐).
            silent_for = now - (self._awaiting_query_active_at or self._awaiting_query_since)
            waited_for = now - self._awaiting_query_since
            if not self.recognizing and (silent_for > QUERY_WAIT_TIMEOUT or waited_for > QUERY_WAIT_MAX):
                self._awaiting_query = False
                self._awaiting_query_since = None
                self._awaiting_query_active_at = None
                self._log("(검색어 대기 시간 초과)", "query_timeout", True)
                return ("query_timeout", None)

        return latest if latest is not None else (None, None)

    def pause(self):
        """백그라운드 리스너를 멈추고 큐를 비운다.

        poll()은 menu/콘텐츠 내비게이터와 Prediction 화면에서만 불린다 -
        캘리브레이션/온보딩/재학습 구간에도 listen_in_background는 계속
        듣고 있어 오인식된 말이 큐에 쌓였다가, 그 구간이 끝나고 처음
        poll()이 불리는 순간(대개 Home 진입 직후) 한꺼번에 튀어나와 엉뚱한
        화면 전환을 일으키는 문제가 있었다(2026-09-15). 이 구간엔 마이크
        자체를 멈춰 쌓일 큐가 없게 한다."""
        if self._stop_listening is None:
            return
        self._stop_listening(wait_for_stop=False)
        self._stop_listening = None
        self._queue = queue.Queue()

    def resume(self):
        """pause()로 멈춰둔 리스너를 다시 켠다. 마이크 자체가 없던 세션
        (self.available=False)에서는 아무것도 하지 않는다."""
        if not self.available or self._stop_listening is not None:
            return
        self._stop_listening = self.recognizer.listen_in_background(
            self.microphone, self._on_audio, phrase_time_limit=PHRASE_TIME_LIMIT
        )

    def close(self):
        if self._stop_listening is not None:
            self._stop_listening(wait_for_stop=False)


def mic_diagnostics():
    """`python core/voice_recognition.py`로 바로 실행하는 마이크 점검.

    "음성이 안 먹는다"가 (1) 마이크를 못 여는 문제인지 (2) 열리는데 무음만
    들어오는 문제인지 (3) 인식 모델 문제인지를 앱을 띄우지 않고 가른다.
    입력 장치를 전부 순회하며 실제로 열어 보고, 열렸으면 0.4초 녹음해
    최대 진폭까지 찍는다."""
    import sounddevice as sd

    print(f"PortAudio: {sd.get_portaudio_version()[1]}")
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    opened_any = False
    heard_any = False
    for index, info in enumerate(devices):
        if info["max_input_channels"] <= 0:
            continue
        api = hostapis[info["hostapi"]]["name"]
        label = f"[{index:>2}] {info['name']} ({api})"
        try:
            opened = _try_open_device(sd, index, info)
        except Exception as exc:
            print(f"{label}: 오류 {exc}")
            continue
        if opened is None:
            print(f"{label}: 열 수 없음")
            continue
        rate, channels, peak = opened
        opened_any = True
        heard_any = heard_any or peak > 0
        state = "소리 들림" if peak > 0 else "무음"
        virtual = " (가상 장치)" if _is_virtual_device(info["name"]) else ""
        print(f"{label}: OK {rate}Hz {channels}ch 최대진폭={peak} {state}{virtual}")

    print()
    if not opened_any:
        print("어떤 입력 장치도 열리지 않았습니다 - 코드가 아니라 Windows 쪽 "
              "문제입니다.\n"
              " 1) 노트북 마이크 음소거 키(F4 등)나 하드웨어 스위치\n"
              " 2) 설정 > 개인 정보 및 보안 > 마이크 - '마이크 액세스'와 "
              "'앱이 마이크에 액세스하도록 허용', 그리고 실행 중인 앱별 허용\n"
              " 3) 서비스 재시작: net stop Audiosrv && net start Audiosrv\n"
              " 4) 장치 관리자에서 오류 상태인 오디오 드라이버(예: VB-Audio "
              "Virtual Cable) 제거/재설치")
    elif not heard_any:
        print("장치는 열렸지만 전부 무음입니다 - 소리 설정에서 마이크 음소거와 "
              "입력 볼륨을 확인하세요.")
    else:
        mic = _SoundDeviceMicrophone()
        print(f"앱이 고를 장치: [{mic.device_index}] {mic.device_name} "
              f"({mic.SAMPLE_RATE}Hz, {mic.CHANNELS}ch)")
    print(f"Sherpa-onnx 로컬 인식 모델: "
          f"{'사용 가능' if _load_sherpa() is not None else '사용 불가(구글 인식으로 대체)'}")


if __name__ == "__main__":
    mic_diagnostics()
