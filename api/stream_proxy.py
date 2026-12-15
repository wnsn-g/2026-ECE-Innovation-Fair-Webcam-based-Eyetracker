"""유튜브 스트림 재생용 로컬 프록시.

QMediaPlayer(Windows Media Foundation 백엔드)에 googlevideo.com 스트림
URL을 직접 넘기면 거의 항상 재생 실패한다 - 원인을 실제로 확인해보니
두 가지였다:
  1. WMF는 네트워크 소스를 자기(OS) 쪽에서 직접 열어서, PyQt5의
     QNetworkRequest에 설정한 User-Agent 등 커스텀 헤더가 실제 요청에
     실리지 않는다(테스트로 확인 - 헤더 있으나 없으나 결과 동일).
  2. googlevideo.com CDN은 `Range` 헤더가 없는 요청은 무조건 403으로
     거부한다(HEAD/GET 둘 다 - User-Agent와 무관, `requests`로 직접
     재현 확인). WMF가 스트림을 열 때 첫 probe 요청에 Range를 안 보내면
     그 자리에서 바로 실패한다.

해결: 로컬(127.0.0.1)에 작은 HTTP 서버를 하나 띄우고, WMF에는 이
로컬 주소만 넘긴다. 실제 googlevideo.com 요청(정확한 User-Agent +
Range 헤더 포함, Range가 없으면 기본값을 넣어서라도)은 이 프록시가
대신 하고 응답을 그대로 흘려보낸다 - WMF 입장에서는 그냥 평범한 로컬
HTTP 서버를 재생하는 것과 다를 게 없어져서 위 두 문제를 모두 피해간다.
"""

import http.server
import re
import socketserver
import threading

import requests

# 한 번에 상류(googlevideo.com)에 요청하는 청크 크기 - 이 CDN은 열린 범위
# (`bytes=0-`처럼 끝을 안 정한 요청)도 403으로 거부하고, 닫힌 범위라도 너무
# 크면(실측: 1MB는 통과, 2MB는 403) 역시 거부한다 - 통짜 다운로드를 막으려는
# 조치로 보인다. 1MB 밑으로 여유 있게 잡아서 상류에 보낸다. 그래서 플레이어가
# Range 없이 요청하거나 열린/과도하게 큰 범위로 요청해도, 항상 이 크기만큼
# 닫힌 범위로 바꿔서 상류에 보낸다.
_CHUNK_SIZE = 512 * 1024
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class _ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass  # 요청마다(재생 중 계속) 콘솔에 로그가 쏟아지는 걸 막는다

    def _fetch(self, url, headers, start):
        """상류(googlevideo.com)에서 start부터 _CHUNK_SIZE만큼 닫힌 범위로
        받아온다 - 이 CDN은 Range 없는 요청도, 열린 범위("bytes=0-")도,
        너무 큰 범위(2MB)도 전부 403으로 거부해서 항상 이렇게 잘라 보낸다."""
        req_headers = dict(headers)
        req_headers["Range"] = f"bytes={start}-{start + _CHUNK_SIZE - 1}"
        return requests.get(url, headers=req_headers, stream=True, timeout=15)

    def _proxy(self, send_body):
        target = self.server.targets.get(self.path)
        if not target:
            self.send_error(404)
            return
        url, headers = target

        m = _RANGE_RE.match(self.headers.get("Range") or "")
        start = int(m.group(1)) if m and m.group(1) else 0
        end_req = int(m.group(2)) if m and m.group(2) else None

        try:
            first = self._fetch(url, headers, start)
        except requests.RequestException:
            self.send_error(502)
            return

        # 상류가 잘라준 첫 청크의 Content-Range에서 전체 파일 크기를 얻는다.
        cr = first.headers.get("Content-Range", "")
        total_m = re.search(r"/(\d+)\s*$", cr)
        if not total_m:
            first.close()
            self.send_error(502)
            return
        total = int(total_m.group(1))
        end = end_req if end_req is not None else total - 1
        end = min(end, total - 1)
        length = end - start + 1

        # 예전엔 상류에서 잘라온 512KB짜리 응답을 그대로 플레이어에게
        # 돌려줬다. 그런데 WMF는 첫 요청을 "bytes=0-"(파일 끝까지)로 보내
        # 놓고 512KB만 받으면, 나머지를 같은 응답으로 계속 기다리기만 하고
        # 다음 범위를 새로 요청하지도, 에러를 내지도 않는다 - mediaStatus가
        # LoadingMedia(2)에 영원히 멈춰서 화면만 계속 비어 보이는 원인이었다
        # (실제 앱에서 로그로 확인). 상류의 청크 제한은 이 프록시가 안에서
        # 여러 번 나눠 받는 걸로 흡수하고, 플레이어에게는 요청한 범위 전체가
        # 한 응답으로 끊김 없이 오는 평범한 HTTP 응답으로 보이게 한다.
        try:
            self.send_response(206)
            self.send_header("Content-Type", first.headers.get("Content-Type", "video/mp4"))
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Connection", "close")
            self.end_headers()
            if not send_body:
                return

            sent = 0
            upstream = first
            pos = start
            while sent < length:
                try:
                    for chunk in upstream.iter_content(65536):
                        if not chunk:
                            continue
                        if sent + len(chunk) > length:
                            chunk = chunk[:length - sent]
                        self.wfile.write(chunk)
                        sent += len(chunk)
                        pos += len(chunk)
                        if sent >= length:
                            break
                finally:
                    upstream.close()
                if sent >= length:
                    break
                try:
                    upstream = self._fetch(url, headers, pos)
                except requests.RequestException:
                    break
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass  # 플레이어가 탐색(seek)하거나 화면을 닫아서 연결을 끊은 경우 - 정상

    def do_GET(self):
        self._proxy(send_body=True)

    def do_HEAD(self):
        self._proxy(send_body=False)


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class StreamProxy:
    def __init__(self):
        self._server = None
        self._thread = None

    def _ensure_started(self):
        if self._server is not None:
            return
        self._server = _ThreadingServer(("127.0.0.1", 0), _ProxyHandler)
        self._server.targets = {}
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def register(self, video_id, url, headers):
        """이 영상의 실제 스트림 URL/헤더를 등록하고, WMF에 넘길 로컬
        재생 주소를 돌려준다. video_id별 경로라 여러 영상을 등록해도
        서로 안 섞인다(재생 중인 것만 실제로 요청됨)."""
        self._ensure_started()
        path = f"/{video_id}.mp4"
        self._server.targets[path] = (url, headers)
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}{path}"


_proxy = StreamProxy()


def local_stream_url(video_id, url, headers):
    return _proxy.register(video_id, url, headers)
