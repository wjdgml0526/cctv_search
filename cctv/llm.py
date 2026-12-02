"""vLLM(OpenAI 호환) 서버 호출.

모델 이름은 서버의 GET /v1/models에서 받는다(cctv_search 위키 "모델 서버").
- json: json_schema로 형식을 강제하고, 그래도 JSON이 아니면 한 번 더 묻는다.
- yes_prob: yes/no로 먼저 답하게 하고, 첫 토큰의 확률로 점수를 낸다. yes면 이유 한 문장을 이어 받는다.
- text: 자유 문장.
"""

import base64
import json
import math
import threading
from pathlib import Path

from openai import BadRequestError, OpenAI

BASE_URL = "http://127.0.0.1:8001/v1"
OPENAI = "openai"  # base_url 자리에 이 값을 주면 OpenAI 공식 API(키는 환경변수 OPENAI_API_KEY)


def yes_share(top: list[tuple[str, float]], chosen: str) -> tuple[float, float]:
    """첫 토큰 상위 후보 [(토큰, logprob)]에서 P(yes) / (P(yes) + P(no))와 yes·no 확률 합.

    "Yes", " yes"처럼 대소문자·앞 공백만 다른 토큰은 합친다. 상위 후보에 yes·no가
    하나도 없으면(모델이 다른 말을 하려 한 경우) 강제로 고른 답으로 0 또는 1을 준다.
    """
    p = {"yes": 0.0, "no": 0.0}
    for tok, lp in top:
        k = tok.strip().lower()
        if k in p:
            p[k] += math.exp(lp)
    mass = p["yes"] + p["no"]
    if mass == 0:
        return (1.0 if chosen.strip().lower() == "yes" else 0.0), 0.0
    return p["yes"] / mass, mass


def image_part(path: str | Path) -> dict:
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


class LLM:
    def __init__(self, base_url: str = BASE_URL, model: str | None = None, timeout: float = 120):
        if base_url == OPENAI:
            if not model:
                raise ValueError("OpenAI API는 모델 이름을 직접 정해야 한다")
            self.client = OpenAI(timeout=timeout)  # 키: OPENAI_API_KEY (uv run --env-file .env)
        else:
            self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model or self.client.models.list().data[0].id
        self.sampling = {"temperature": 0}  # 받지 않는 모델이면 첫 호출에서 뺀다
        # 누적 사용량. 비용을 따로 계산할 수 있게 토큰만 센다(가격은 바뀌므로 코드에 두지 않는다)
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        self._lock = threading.Lock()

    def _count(self, r) -> None:
        u = getattr(r, "usage", None)
        details = getattr(u, "completion_tokens_details", None)
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
            self.usage["reasoning_tokens"] += getattr(details, "reasoning_tokens", 0) or 0

    def usage_since(self, before: dict) -> dict:
        with self._lock:
            return {k: v - before.get(k, 0) for k, v in self.usage.items()}

    def json(self, messages: list[dict], schema: dict, max_tokens: int = 300) -> dict:
        for attempt in range(2):
            r = self._create(
                max_tokens=max_tokens,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": schema, "strict": True},
                },
            )
            self._count(r)
            try:
                return json.loads(r.choices[0].message.content)
            except json.JSONDecodeError:
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def _create(self, max_tokens: int, **kw):
        """OpenAI 추론 모델은 max_tokens 대신 max_completion_tokens를 받고 temperature를 거부할 수 있다."""
        key = "max_tokens" if self.client.base_url.host == "127.0.0.1" else "max_completion_tokens"
        try:
            return self.client.chat.completions.create(model=self.model, **{key: max_tokens}, **self.sampling, **kw)
        except BadRequestError as e:
            # 여러 스레드가 동시에 거부당할 수 있어, 이미 비웠더라도 다시 보낸다
            if "temperature" not in str(e):
                raise
            self.sampling = {}
            return self.client.chat.completions.create(model=self.model, **{key: max_tokens}, **kw)

    def yes_prob(self, messages: list[dict], max_tokens: int = 150) -> tuple[float, float, str]:
        """(P(yes), yes·no 확률 합, 이유). 답은 `no` 또는 `yes. <한 문장>`으로 강제한다.

        점수는 첫 토큰(yes/no)의 확률이고, 이유는 yes일 때만 그 뒤에 이어 쓴다.
        점수와 이유를 따로 부르면 애매한 트랙에서 서로 어긋났다(2026-11-26 강아지 4·5위).
        이유를 답보다 먼저 쓰게 하면 확률이 0/1로 몰리므로 답이 먼저다(2026-11-25).
        서버 기본값(logprobs_mode=raw_logprobs)이라 logprobs는 강제하기 전 모델의 확률이다.
        이유에는 줄바꿈을 막아 공백 폭주가 길게 이어질 자리를 줄인다.
        """
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=max_tokens,
            messages=messages,
            logprobs=True,
            top_logprobs=10,
            extra_body={"structured_outputs": {"regex": r"no|yes\. [^\n]{1,300}"}},
        )
        self._count(r)
        c = r.choices[0]
        content = c.message.content or ""
        answer, _, reason = content.partition(".")
        top = [(t.token, t.logprob) for t in c.logprobs.content[0].top_logprobs]
        p, mass = yes_share(top, answer)
        return p, mass, reason.strip()

    def text(self, messages: list[dict], max_tokens: int = 100) -> str:
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=max_tokens, messages=messages
        )
        self._count(r)
        return (r.choices[0].message.content or "").strip()
