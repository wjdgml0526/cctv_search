"""작업이 남아 있는 동안 서버 재부팅을 막는다(systemd inhibitor lock).

서버의 재부팅 타이머(reboot-if-needed, 매일 04:30)는 `systemctl reboot --check-inhibitors=yes`로 재부팅하므로
잠금이 걸려 있으면 그날은 재부팅하지 않는다. 잠금은 systemd-inhibit 프로세스가 살아 있는 동안만 걸린다.
"""

import os
import shutil
import signal
import subprocess


class ShutdownLock:
    def __init__(self, who: str = "cctv_search", why: str = "검색·전처리 작업이 남아 있음"):
        self.who, self.why = who, why
        self.proc: subprocess.Popen | None = None
        self.available = shutil.which("systemd-inhibit") is not None  # 맥 등에서는 아무것도 안 한다

    def hold(self, busy: bool) -> None:
        """busy면 잠금을 걸고, 아니면 푼다. 작업자 루프에서 매번 부른다."""
        if self.proc is not None and (rc := self.proc.poll()) is not None:
            print(f"재부팅 방지 잠금을 걸지 못했다(종료 코드 {rc}). 잠금 없이 계속한다", flush=True)
            self.proc, self.available = None, False
        if busy and self.proc is None and self.available:
            # tail --pid: 작업자가 어떻게 죽든(kill -9 포함) tail이 끝나 잠금도 풀린다
            self.proc = subprocess.Popen(
                ["systemd-inhibit", "--what=shutdown", "--mode=block", f"--who={self.who}", f"--why={self.why}",
                 "tail", f"--pid={os.getpid()}", "-f", "/dev/null"],
                start_new_session=True,
            )
        elif not busy and self.proc is not None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait()
            self.proc = None
