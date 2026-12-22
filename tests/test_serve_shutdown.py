"""serve와 작업자를 끌 때 띄운 프로세스가 남지 않는지(남으면 다음에 같은 검색이 둘로 돈다)."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.worker import main as worker

ROOT = Path(__file__).parents[1]
PY = sys.executable

FAKE_WORKER = """
import os, sys, time
open(os.environ["PIDFILE"], "w").write(str(os.getpid()))
time.sleep(600)
"""

RUN_SERVE = """
import sys
sys.path.insert(0, sys.argv[2])
import uvicorn
import cctv_search as cs

async def app(scope, receive, send):  # 수명 신호만 받는 시험용 앱
    while True:
        m = await receive()
        if m["type"] == "lifespan.startup":
            await send({"type": "lifespan.startup.complete"})
        else:
            await send({"type": "lifespan.shutdown.complete"})
            return

cs.__file__ = sys.argv[1]  # keep_worker가 이 파일을 "작업자"로 띄운다
cs.run_web = lambda host, port, reload=False: uvicorn.run(app, host=host, port=port, log_level="warning")
cs.serve("127.0.0.1", int(sys.argv[3]))
"""

RUN_WORKER = """
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from app.worker import main as w

child = []
def fake_check(con, procs):  # 검색 하나가 도는 것처럼 자식 프로세스를 하나 둔다
    if not child:
        child.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]))
        procs[1] = ({"id": 1}, child[0])
        open(os.environ["PIDFILE"], "w").write(str(child[0].pid))
w.check_searches = fake_check
w.sync = lambda con: None
w.main()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_pid(path: Path, timeout: float = 15) -> int:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists() and path.read_text():
            return int(path.read_text())
        time.sleep(0.1)
    raise AssertionError("자식 프로세스가 뜨지 않았다")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # 좀비(부모가 거두기 전)는 죽은 것으로 본다
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def gone(pid: int, timeout: float = 25) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not alive(pid):
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_serve_stops_worker_on_signal(tmp_path, sig):
    (tmp_path / "fake_worker.py").write_text(FAKE_WORKER)
    (tmp_path / "run_serve.py").write_text(RUN_SERVE)
    pidfile = tmp_path / "worker.pid"
    p = subprocess.Popen([PY, str(tmp_path / "run_serve.py"), str(tmp_path / "fake_worker.py"), str(ROOT),
                          str(free_port())], env={**os.environ, "PIDFILE": str(pidfile)})
    try:
        wpid = wait_pid(pidfile)
        time.sleep(1)  # uvicorn이 신호 처리기를 걸 때까지
        p.send_signal(sig)
        p.wait(30)
        assert gone(wpid), "serve가 끝났는데 작업자가 남았다"
    finally:
        if p.poll() is None:
            p.kill()
        if pidfile.exists() and alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


def test_worker_stops_children_on_sigterm(tmp_path):
    (tmp_path / "run_worker.py").write_text(RUN_WORKER)
    pidfile = tmp_path / "child.pid"
    env = {**os.environ, "PIDFILE": str(pidfile), "CCTV_DB": str(tmp_path / "app.sqlite")}
    p = subprocess.Popen([PY, str(tmp_path / "run_worker.py"), str(ROOT)], cwd=tmp_path, env=env)
    try:
        cpid = wait_pid(pidfile)
        p.send_signal(signal.SIGTERM)
        assert p.wait(30) == 128 + signal.SIGTERM
        assert gone(cpid), "작업자가 끝났는데 검색 프로세스가 남았다"
    finally:
        if p.poll() is None:
            p.kill()
        if pidfile.exists() and alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


def test_stop_children_kills_what_ignores_sigterm():
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ok', flush=True); time.sleep(600)"
    stubborn = subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE)
    stubborn.stdout.readline()  # SIGTERM을 무시하도록 건 뒤
    try:
        done = subprocess.Popen([PY, "-c", "pass"])
        done.wait()
        worker.stop_children([stubborn, done, None], wait_s=0.5)
        assert stubborn.poll() is not None
    finally:
        if stubborn.poll() is None:
            stubborn.kill()
