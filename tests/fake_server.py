"""Minimal fake OpenAI-compatible server (stdlib only) for CPU end-to-end tests.

It streams `max_tokens` one-token chunks with a small delay, like vLLM does, and
exposes /health, /v1/models, /version and /metrics. No model, no GPU.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    token_delay_s = 0.002

    def log_message(self, *a):  # keep test output clean
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b"")
        elif self.path == "/v1/models":
            self._send(200, json.dumps({"data": [{"id": MODEL}]}).encode())
        elif self.path == "/version":
            self._send(200, b'{"version": "fake-0.0"}')
        elif self.path == "/metrics":
            self._send(200, b'vllm:gpu_cache_usage_perc{model_name="m"} 0.125\n', "text/plain")
        else:
            self._send(404, b"{}")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = int(req["max_tokens"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj):
            data = obj if isinstance(obj, str) else json.dumps(obj)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        emit({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        for i in range(n):
            time.sleep(self.token_delay_s)
            emit({"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]})
        emit({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": n, "total_tokens": n + 3}})
        emit("[DONE]")
        self.close_connection = True


class FakeServer:
    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
