"""cctv_search 웹과 작업자를 띄운다.

실행(프로젝트 폴더에서):
    uv run --env-file .env python cctv_search.py serve    # 웹 + 작업자 http://127.0.0.1:8100

하나만 다시 띄울 때(개발용, 2단계에서 웹과 작업자를 따로 둘 때):
    uv run python cctv_search.py web                      # 웹 서버만
    uv run --env-file .env python cctv_search.py worker   # 작업자만(OpenAI 키 필요)

맥에서 보기: ssh -L 8100:127.0.0.1:8100 <서버> 후 브라우저에서 http://127.0.0.1:8100
"""

import argparse
import subprocess
import sys
import threading

RESTART_DELAY_S = 5.0


def run_web(host: str, port: int, reload: bool = False) -> None:
    import uvicorn

    uvicorn.run("app.web.main:app", host=host, port=port, reload=reload)


def keep_worker(stop: threading.Event, holder: dict, delay_s: float = RESTART_DELAY_S) -> None:
    """작업자를 자식 프로세스로 띄우고, 죽으면 delay_s 뒤 다시 띄운다. stop이 켜지면 그만둔다."""
    while not stop.is_set():
        holder["proc"] = proc = subprocess.Popen([sys.executable, __file__, "worker"])
        code = proc.wait()
        if stop.wait(delay_s):
            break
        print(f"작업자가 종료 코드 {code}로 끝나 다시 띄운다", flush=True)


def serve(host: str, port: int) -> None:
    """웹과 작업자를 함께 띄운다. 웹을 끄면 작업자도 끈다(하던 검색은 다음에 띄울 때 이어 간다)."""
    stop, holder = threading.Event(), {}
    threading.Thread(target=keep_worker, args=(stop, holder), daemon=True).start()
    try:
        run_web(host, port)
    finally:
        stop.set()
        if (proc := holder.get("proc")) and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("serve", "웹 + 작업자"), ("web", "웹 서버만")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--host", default="127.0.0.1", help="기본은 서버 안에서만 받는다(맥에서는 SSH 터널로)")
        p.add_argument("--port", type=int, default=8100)
    sub.choices["web"].add_argument("--reload", action="store_true", help="코드를 고치면 다시 띄운다(개발용)")
    sub.add_parser("worker", help="작업자만")
    args = ap.parse_args()

    if args.cmd == "serve":
        serve(args.host, args.port)
    elif args.cmd == "web":
        run_web(args.host, args.port, args.reload)
    else:
        from app.worker.main import main as worker

        worker()


if __name__ == "__main__":
    main()
