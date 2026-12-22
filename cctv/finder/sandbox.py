"""계획 LLM이 쓴 분석 코드를 우리 서버에서 격리해 돌린다(run_code).

격리(bubblewrap + systemd 사용자 scope):
- 네트워크 없음(--unshare-all). 환경 변수는 비우고 필요한 것만 넣는다(API 키 없음).
- 읽기: 시스템(/usr), 파이썬과 가상환경, cctv 코드(/app/cctv), 모델 가중치(/app/weights, SigLIP 2),
  그리고 이 검색의 영상과 그 전처리 캐시(/data)만. 저장소 폴더(.env 포함)와 다른 영상은 보이지 않는다.
- 쓰기: /work, /tmp(메모리 위의 tmpfs)만. 바깥으로 나오는 것은 표준 출력(끝부분)과 /work/result.json뿐이다.
  result.json은 바깥 파일 하나를 묶어 둔 것이라 open(..., "w")로 덮어 쓴다(이름 바꾸기는 안 된다).
- 제한: 시간(넘으면 프로세스 묶음째 죽인다), 메모리(MemoryMax, tmpfs에 쓴 것도 들어간다), 프로세스 수
  (TasksMax), 파일 하나 크기(RLIMIT_FSIZE), 출력 길이.
- GPU는 허락할 때만 /dev/nvidia*를 연다. GPU 메모리는 막을 수단이 없다.
- 코드에서 LLM으로 사진을 보낼 수 없다(네트워크와 키가 없다). 사진은 look·judge로만 간다.
같은 코드·같은 영상이면 저장한 결과를 다시 쓴다(이어 하기로 도구 마디가 다시 돌 때 GPU를 또 쓰지 않게).
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 저장소 폴더
HF_MODELS = ("models--google--siglip2-so400m-patch14-384",)
MAX_TIMEOUT_S = 3600
ASK_OVER_S = 1800  # GPU 작업이 이보다 길 수 있으면 사람에게 먼저 묻는다
MEM_GB = 16
TASKS = 512
FSIZE = 1 << 30  # 파일 하나 1GB
STDOUT_KEEP = 8000
STDERR_KEEP = 4000
RESULT_MAX = 256_000
GPU_DEVICES = ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")


@dataclass
class CodeRun:
    exit: int | None
    seconds: float
    timed_out: bool
    stdout: str
    stderr: str
    result: dict | list | None
    result_error: str = ""
    reused: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def available() -> str:
    """돌릴 수 있으면 "", 아니면 이유."""
    for exe in ("bwrap", "systemd-run", "prlimit"):
        if shutil.which(exe) is None:
            return f"{exe}가 없다"
    return ""


def _tail(b: bytes, n: int) -> str:
    s = b.decode("utf-8", "replace")
    return s if len(s) <= n else f"…(앞 {len(s) - n}자 생략)\n" + s[-n:]


class Sandbox:
    def __init__(self, out_dir: Path, python: Path | None = None, venv: Path | None = None,
                 hf_home: Path | None = None, mem_gb: int = MEM_GB):
        self.out_dir = out_dir
        self.venv = venv or ROOT / ".venv"
        self.python = python or Path(sys.executable)
        self.hf_home = hf_home or Path.home() / ".cache" / "huggingface"
        self.mem_gb = mem_gb

    def _python_dirs(self) -> list[Path]:
        """가상환경 python이 가리키는 실제 파이썬 설치 폴더(링크 단계마다)."""
        out, p = [], self.venv / "bin" / "python"
        for _ in range(8):
            if not p.is_symlink():
                break
            p = (p.parent / os.readlink(p))
            out.append(p.parent.parent)  # .../cpython-x/bin/python3 → .../cpython-x
        out.append(self.python.resolve().parent.parent)
        return sorted({d for d in out if d.exists() and not str(d).startswith(str(self.venv))})

    def command(self, work: Path, result: Path, data: dict[str, Path], gpu: bool, unit: str, timeout_s: int) -> list[str]:
        """data: 안쪽 경로(/data/...) → 바깥 파일·폴더(읽기만)."""
        cmd = ["prlimit", f"--fsize={FSIZE}", "--core=0", "--",
               "systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={self.mem_gb}G",
               "-p", "MemorySwapMax=0", "-p", f"TasksMax={TASKS}", "-p", f"RuntimeMaxSec={timeout_s + 30}", "--",
               "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
               "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
               "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
               "--ro-bind-try", "/etc/fonts", "/etc/fonts",
               "--proc", "/proc", "--dev", "/dev", "--ro-bind", "/sys", "/sys", "--tmpfs", "/tmp"]
        for d in self._python_dirs():
            cmd += ["--ro-bind", str(d), str(d)]
        cmd += ["--ro-bind", str(self.venv), "/venv", "--ro-bind", str(ROOT / "cctv"), "/app/cctv"]
        if (ROOT / "weights").exists():
            cmd += ["--ro-bind", str(ROOT / "weights"), "/app/weights"]
        for m in HF_MODELS:
            if (self.hf_home / "hub" / m).exists():
                cmd += ["--ro-bind", str(self.hf_home / "hub" / m), f"/models/hf/hub/{m}"]
        for inner, outer in sorted(data.items()):
            cmd += ["--ro-bind", str(outer), inner]
        if gpu:
            for dev in GPU_DEVICES:
                if Path(dev).exists():
                    cmd += ["--dev-bind", dev, dev]
        cmd += ["--tmpfs", "/work", "--bind", str(result), "/work/result.json",
                "--ro-bind", str(work / "main.py"), "/work/main.py", "--remount-ro", "/", "--chdir", "/work"]
        env = {"HOME": "/work", "PATH": "/venv/bin:/usr/bin", "PYTHONPATH": "/app", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONUNBUFFERED": "1", "HF_HOME": "/models/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "YOLO_OFFLINE": "1", "MPLBACKEND": "Agg", "LANG": "C.UTF-8"}
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        for k, v in env.items():
            cmd += ["--setenv", k, v]
        return cmd + ["/venv/bin/python", "/work/main.py"]

    @staticmethod
    def key(code: str, data: dict[str, Path], gpu: bool) -> str:
        """코드·GPU·데이터(경로, 크기, 고친 시각)가 같으면 같은 열쇠. 자세 파일처럼 자라는 데이터도 알아챈다."""
        def stamp(p: Path) -> list:
            try:
                st = p.stat()
                return [str(p), st.st_size, st.st_mtime_ns]
            except OSError:
                return [str(p)]
        files = sorted((k, stamp(v)) for k, v in data.items())
        return hashlib.sha1(json.dumps([code, files, gpu]).encode()).hexdigest()

    def run(self, code: str, data: dict[str, Path], timeout_s: int = 300, gpu: bool = False) -> CodeRun:
        if why := available():
            raise RuntimeError(f"격리 실행을 할 수 없다: {why}")
        timeout_s = max(1, min(int(timeout_s), MAX_TIMEOUT_S))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        saved = self.out_dir / f"{self.key(code, data, gpu)}.json"
        if saved.exists():
            return CodeRun(**(json.loads(saved.read_text()) | {"reused": True}))
        with tempfile.TemporaryDirectory(prefix="run-", dir=self.out_dir) as tmp:
            work = Path(tmp)
            (work / "main.py").write_text(code)
            result = work / "result.json"
            result.write_text("")
            unit = f"cctv-code-{uuid.uuid4().hex[:12]}"
            cmd = self.command(work, result, data, gpu, unit, timeout_s)

            t0 = time.time()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                 env=_outer_env())
            timed_out = False
            try:
                out, err = p.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(p, unit)
                out, err = p.communicate()
            secs = round(time.time() - t0, 2)
            res, res_err = None, ""
            raw = result.read_bytes()[: RESULT_MAX + 1]
            if len(raw) > RESULT_MAX:
                res_err = f"result.json이 {RESULT_MAX}바이트를 넘어 읽지 않았다"
            elif raw.strip():
                try:
                    res = json.loads(raw)
                except ValueError as e:
                    res_err = f"result.json을 JSON으로 읽지 못했다: {e}"
        run = CodeRun(None if timed_out else p.returncode, secs, timed_out, _tail(out, STDOUT_KEEP),
                      _tail(err, STDERR_KEEP), res, res_err)
        if not timed_out:
            saved.write_text(json.dumps(run.to_dict(), ensure_ascii=False))
        return run


def _outer_env() -> dict:
    """systemd-run이 사용자 systemd에 닿을 만큼만. 나머지 환경 변수(키 등)는 넘기지 않는다."""
    uid = os.getuid()
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(Path.home()), "LANG": "C.UTF-8",
           "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}")}
    env["DBUS_SESSION_BUS_ADDRESS"] = os.environ.get("DBUS_SESSION_BUS_ADDRESS", f"unix:path={env['XDG_RUNTIME_DIR']}/bus")
    return env


def _kill(p: subprocess.Popen, unit: str) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", f"{unit}.scope"], capture_output=True, check=False)
