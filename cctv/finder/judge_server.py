"""판단 서버(llama.cpp llama-server + Qwen3.6)를 판단 묶음 동안만 띄운다.

- session()은 GPU 잠금(gpu.py)을 잡고 서버를 띄운 뒤, 묶음이 끝나면 서버를 끄고 잠금을 푼다.
  띄우는 데 약 6초 걸렸다(2026-12-24, 모델 파일이 디스크 캐시에 있을 때).
- 서버는 이 프로세스가 죽으면 같이 죽는다(sh 감시자가 부모 pid를 1초마다 본다). 빈 포트를 골라 띄운다.
  끌 때는 프로세스 그룹째(감시자와 서버) 끈다.
- CCTV_JUDGE_URL을 주면 이미 떠 있는 서버를 쓰고, 띄우거나 끄지 않는다(잠금도 잡지 않는다).

환경 변수(없으면 이 서버의 지금 위치):
- CCTV_LLAMA_SERVER: llama-server 실행 파일
- CCTV_JUDGE_GGUF, CCTV_JUDGE_MMPROJ: 모델과 비전 투영(mmproj) 파일
"""

import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

from cctv.finder.gpu import gpu_lock

HOME = Path.home()
DEFAULT_SERVER = HOME / "opt/llama.cpp/build/bin/llama-server"
DEFAULT_GGUF = HOME / "models/qwen3.6-35b-a3b-gguf/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
DEFAULT_MMPROJ = (HOME / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-GGUF/snapshots/"
                  "a483e9e6cbd595906af30beda3187c2663a1118c/mmproj-F16.gguf")
CTX = 8192  # 장면 하나(프레임 12장)는 약 2,000토큰. -c 32768이어도 VRAM은 거의 같았다
START_TIMEOUT_S = 180


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# 부모(이 프로세스)가 사라지면 서버를 끈다. PR_SET_PDEATHSIG는 띄운 스레드가 끝나도 울려서 쓰지 않는다.
WATCHDOG = ('P=$1; shift; "$@" & S=$!; trap \'kill $S 2>/dev/null\' TERM INT; '
            'while kill -0 "$P" 2>/dev/null && kill -0 $S 2>/dev/null; do sleep 1; done; kill $S 2>/dev/null; wait $S')


class ExternalServer:
    """이미 떠 있는 서버(CCTV_JUDGE_URL)."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def session(self):
        return nullcontext()


class LlamaServer:
    def __init__(self, binary: Path | None = None, gguf: Path | None = None, mmproj: Path | None = None,
                 ctx: int = CTX, log: Path | None = None, lock: Path | None = None,
                 start_timeout_s: float = START_TIMEOUT_S):
        env = os.environ.get
        self.binary = Path(binary or env("CCTV_LLAMA_SERVER") or DEFAULT_SERVER)
        self.gguf = Path(gguf or env("CCTV_JUDGE_GGUF") or DEFAULT_GGUF)
        self.mmproj = Path(mmproj or env("CCTV_JUDGE_MMPROJ") or DEFAULT_MMPROJ)
        self.ctx, self.log, self.lock, self.start_timeout_s = ctx, log, lock, start_timeout_s
        self.proc: subprocess.Popen | None = None
        self.url = ""

    def command(self, port: int) -> list[str]:
        return [str(self.binary), "-m", str(self.gguf), "--mmproj", str(self.mmproj), "-ngl", "99",
                "-c", str(self.ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(port), "--reasoning", "off"]

    def start(self) -> None:
        for p in (self.binary, self.gguf, self.mmproj):
            if not p.exists():
                raise FileNotFoundError(f"판단 서버 파일이 없다: {p}")
        port = _free_port()
        log = open(self.log, "ab") if self.log else subprocess.DEVNULL  # noqa: SIM115 - 서버가 쓰는 동안 열어 둔다
        try:
            self.proc = subprocess.Popen(["sh", "-c", WATCHDOG, "watchdog", str(os.getpid()), *self.command(port)],
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        finally:
            if self.log:
                log.close()
        self.url = f"http://127.0.0.1:{port}"
        t0 = time.time()
        while time.time() - t0 < self.start_timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"판단 서버가 뜨다 꺼졌다(코드 {self.proc.returncode}). 로그: {self.log}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"판단 서버가 {self.start_timeout_s:.0f}초 안에 뜨지 않았다. 로그: {self.log}")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self.proc.wait(10)
        self.proc = None

    def _signal(self, sig: int) -> None:
        try:
            os.killpg(self.proc.pid, sig)  # 감시자와 서버를 함께
        except ProcessLookupError:
            pass

    @contextmanager
    def session(self) -> Iterator[None]:
        with gpu_lock(self.lock):
            self.start()
            try:
                yield
            finally:
                self.stop()


def server_from_env(log: Path | None = None) -> ExternalServer | LlamaServer:
    url = os.environ.get("CCTV_JUDGE_URL")
    return ExternalServer(url) if url else LlamaServer(log=log)
