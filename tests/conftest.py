import pytest


@pytest.fixture(autouse=True)
def _gpu_lock_in_tmp(tmp_path, monkeypatch):
    """테스트가 저장소의 data/gpu.lock을 잡지 않게(돌고 있는 작업자와 겹치지 않게) 잠금 파일을 임시 폴더로."""
    monkeypatch.setenv("CCTV_GPU_LOCK", str(tmp_path / "gpu.lock"))
