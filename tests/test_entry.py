import sys
import threading

import cctv_search


class FakeProc:
    def __init__(self, code):
        self.code = code

    def wait(self, timeout=None):
        return self.code


def test_keep_worker_restarts_until_stopped(monkeypatch):
    started, stop = [], threading.Event()

    def popen(cmd):
        started.append(cmd)
        if len(started) == 3:
            stop.set()  # 세 번째로 띄운 뒤 웹이 꺼졌다고 친다
        return FakeProc(1)

    monkeypatch.setattr(cctv_search.subprocess, "Popen", popen)
    holder = {}
    cctv_search.keep_worker(stop, holder, delay_s=0)
    assert len(started) == 3
    assert started[0] == [sys.executable, cctv_search.__file__, "worker"]
    assert isinstance(holder["proc"], FakeProc)
