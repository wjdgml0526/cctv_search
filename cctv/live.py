"""후보를 일반 API로 30장씩 판단한다. 한 묶음 안에서는 순서대로 8장씩 동시에 보낸다.

답을 받을 때마다 저장하므로, 꺼져도 답을 받은 사진은 다시 보내지 않는다.
보냈지만 답을 저장하지 못한 사진(최대 workers장)은 이어 할 때 다시 보낸다.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as wait_any

from openai import BadRequestError, UnprocessableEntityError

from cctv.batch import BatchRun, request_body

# 그 사진만의 실패. 그 밖의 오류(키, 잔액, 연결, 요청 한도 등)는 다음 사진도 실패할 것이라 멈춘다
PHOTO_ERRORS = (BadRequestError, UnprocessableEntityError)


class LiveRun(BatchRun):
    # 물을 때 보여 주는 어림값(입력 $1·출력 $5 / 100만 토큰). 960×800 격자는 장당 약 0.0018달러였고(2026-12-02 실측),
    # 원본 크기 사진은 MEVA 사람 사진 전부로 계산하면 장당 약 0.0012달러다(2026-12-04)
    usd_per_grid = 0.0012
    usage_key = "live"
    dense = True

    def __init__(self, client, state, path, ask, chunk=30, workers=8, **kw):
        super().__init__(client, state, path, ask, chunk=chunk, **kw)
        self.workers = workers
        self.api = client.with_options(max_retries=5, timeout=120)

    def submit(self, idx: list[int], resend: bool = False, key: str | None = None) -> None:
        """보낼 목록만 저장한다. 실제로 보내는 것은 wait."""
        c = {"idx": idx, "status": "sent"}
        if resend:
            c["resend"] = True
            for i in idx:
                self.state["answers"].pop(str(i), None)
        if key:
            c["key"] = key
        self.state["chunks"].append(c)
        self.save()

    def wait(self, c: dict) -> None:
        todo = [i for i in c["idx"] if str(i) not in self.state["answers"]]
        if self.prepare and todo:
            self.prepare([self.state["items"][i][1] for i in todo])
        stop = None
        with ThreadPoolExecutor(self.workers) as ex:
            running = {}
            while todo or running:
                while todo and len(running) < self.workers:
                    i = todo.pop(0)
                    running[ex.submit(self._call, i)] = i
                done, _ = wait_any(running, return_when=FIRST_COMPLETED)
                for f in done:
                    i = running.pop(f)
                    try:
                        self.store(str(i), f.result())
                    except PHOTO_ERRORS as e:
                        self.store(str(i), {}, e)
                    except Exception as e:  # noqa: BLE001 - 어떤 오류든 나머지 답을 저장한 뒤 다시 던진다
                        stop, todo = stop or e, []  # 새로 보내지 않고, 이미 보낸 것의 답만 받는다
                self.save()
        if stop:
            raise stop
        c["status"] = "completed"
        self.save()
        self.log(f"판단함: {len(c['idx'])}장")

    def _call(self, i: int) -> dict:
        return self.api.chat.completions.create(**request_body(self.state, i)).model_dump()
