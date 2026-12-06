"""Stand-in for the CellQuant engine, used by the supervisor integration tests.

Stdlib only. Accepts the same flags the supervisor passes to the real engine
(``--host``, ``--port``, ``--no-browser``) and serves ``GET /api/health``.

Behaviour is steered by environment variables:

- ``FAKE_DELAY``: seconds to wait before listening (a slow engine start).
- ``FAKE_EXIT_CODE``: print "boom" and exit immediately with this code.
- ``FAKE_DIE_AFTER``: once listening, exit with code 1 after this many seconds.
- ``FAKE_FOREIGN``: act as another session's engine: health answers and the launch check is
  answered with another token's proof (the supervisor must refuse it). A launch token seen in a
  request header is reported on stdout as "token leaked", which must never happen.
- ``FAKE_FOREIGN=any``: as above, but the launch check answers 200 with no proof at all.

``GET /api/health?echo=1`` adds this process's pid, its parent's pid and the
environment variables the supervisor is expected to set.
"""

import argparse
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ECHOED_ENV = (
    "CELLQUANT_LAUNCH_TOKEN",
    "CELLQUANT_DATA_DIR",
    "CELLQUANT_LOG_DIR",
    "CELLPOSE_LOCAL_MODELS_PATH",
    "PYTHONUNBUFFERED",
    "PYTHONIOENCODING",
)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        foreign = os.environ.get("FAKE_FOREIGN")
        if self.headers.get("x-cellquant-launch"):
            print("fake engine: token leaked", flush=True)
        if url.path == "/api/launch-check":
            nonce = (parse_qs(url.query).get("nonce") or [""])[0]
            token = "someone else's token" if foreign else os.environ.get("CELLQUANT_LAUNCH_TOKEN", "")
            proof = hmac.new(token.encode(), nonce.encode(), hashlib.sha256).hexdigest()
            payload = json.dumps({} if foreign == "any" else {"proof": proof}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if url.path != "/api/health" and foreign:
            self.send_error(401)
            return
        if url.path != "/api/health":
            self.send_error(404)
            return
        body = {"status": "ok"}
        if parse_qs(url.query).get("echo") == ["1"]:
            body["pid"] = os.getpid()
            body["ppid"] = os.getppid()
            body["env"] = {name: os.environ.get(name) for name in ECHOED_ENV}
        payload = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        print("fake engine: " + format % args, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    exit_code = os.environ.get("FAKE_EXIT_CODE")
    if exit_code is not None:
        print("boom", flush=True)
        sys.exit(int(exit_code))

    time.sleep(float(os.environ.get("FAKE_DELAY", "0")))

    die_after = os.environ.get("FAKE_DIE_AFTER")
    if die_after is not None:
        timer = threading.Timer(float(die_after), lambda: os._exit(1))
        timer.daemon = True
        timer.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"fake engine listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
