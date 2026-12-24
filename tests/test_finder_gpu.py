import os
import threading
import time

import pytest

from cctv.finder.gpu import gpu_lock
from cctv.finder.judge_server import ExternalServer, LlamaServer, server_from_env


def test_gpu_lock_is_one_at_a_time(tmp_path):
    lock = tmp_path / "gpu.lock"
    order = []

    def other():
        with gpu_lock(lock):
            order.append("other")

    with gpu_lock(lock):
        t = threading.Thread(target=other)
        t.start()
        time.sleep(0.3)
        order.append("first")
    t.join(5)
    assert order == ["first", "other"]


def test_server_from_env(monkeypatch):
    monkeypatch.setenv("CCTV_JUDGE_URL", "http://127.0.0.1:9/")
    s = server_from_env()
    assert isinstance(s, ExternalServer) and s.url == "http://127.0.0.1:9"
    with s.session():
        pass
    monkeypatch.delenv("CCTV_JUDGE_URL")
    monkeypatch.setenv("CCTV_JUDGE_GGUF", "/nope.gguf")
    s = server_from_env()
    assert isinstance(s, LlamaServer) and str(s.gguf) == "/nope.gguf"
    assert "--reasoning" in s.command(1234) and "8192" in s.command(1234)


def fake_binary(tmp_path, body: str):
    """llama-server 대신: 받은 --port로 /health에 답하는 작은 서버."""
    b = tmp_path / "fake-llama"
    b.write_text("#!" + os.sys.executable + "\n" + body)
    b.chmod(0o755)
    for n in ("m.gguf", "mm.gguf"):
        (tmp_path / n).write_text("x")
    return LlamaServer(b, tmp_path / "m.gguf", tmp_path / "mm.gguf", log=tmp_path / "log", lock=tmp_path / "gpu.lock",
                       start_timeout_s=20)


HEALTH = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def test_session_starts_and_stops_the_server(tmp_path):
    srv = fake_binary(tmp_path, HEALTH)
    with srv.session():
        assert srv.proc is not None and srv.proc.poll() is None and srv.url.startswith("http://127.0.0.1:")
        proc = srv.proc
    assert srv.proc is None and proc.poll() is not None


def test_server_that_dies_is_an_error(tmp_path):
    srv = fake_binary(tmp_path, "import sys; sys.exit(3)\n")
    with pytest.raises(RuntimeError, match="꺼졌다"), srv.session():
        pass


def test_missing_files_are_an_error(tmp_path):
    srv = LlamaServer(tmp_path / "no-bin", tmp_path / "a", tmp_path / "b", lock=tmp_path / "l")
    with pytest.raises(FileNotFoundError), srv.session():
        pass
