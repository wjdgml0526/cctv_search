"""GPU 잠금: GPU를 크게 쓰는 일을 한 번에 하나씩 하게 하는 파일 잠금(flock).

판단 서버(Qwen3.6, llama-server)는 VRAM을 약 18.4GB 쓴다(A5000 24GB). 2026-12-24 측정에서 같이 돌리면
YOLO 추적(1280)은 19.0GB, 자세 훑기(배치 16)는 21.7GB로 들어갔지만 SigLIP 임베딩(전처리 clip, 배치 64)은
메모리가 모자라 죽었다. 그래서 판단 묶음, scan_pose, GPU run_code, 전처리의 GPU 단계가 이 잠금을 잡고,
판단 서버는 잠금을 잡은 동안만 띄운다(judge_server.py).

- 프로세스가 죽으면 운영체제가 잠금을 푼다.
- 같은 프로세스 안에서 겹쳐 잡으면 멈춘다(flock은 파일을 연 것마다 따로 잠근다). 잠금 안에서 다시 잡지 않는다.
"""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_LOCK = "data/gpu.lock"


def lock_path() -> Path:
    return Path(os.environ.get("CCTV_GPU_LOCK", DEFAULT_LOCK))


@contextmanager
def gpu_lock(path: Path | None = None) -> Iterator[None]:
    """GPU를 쓸 차례가 올 때까지 기다렸다가 잡는다."""
    p = Path(path or lock_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
