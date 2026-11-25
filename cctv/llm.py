"""vLLM(OpenAI 호환) 서버 호출.

모델 이름은 서버의 GET /v1/models에서 받는다(cctv_search 위키 "모델 서버").
- json: json_schema로 형식을 강제하고, 그래도 JSON이 아니면 한 번 더 묻는다.
- yes_prob: yes/no 한 토큰으로 답하게 하고, 그 토큰의 확률로 점수를 낸다.
- text: 자유 문장.
"""

import base64
import json
import math
from pathlib import Path

from openai import OpenAI

BASE_URL = "http://127.0.0.1:8000/v1"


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
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model or self.client.models.list().data[0].id

    def json(self, messages: list[dict], schema: dict, max_tokens: int = 300) -> dict:
        for attempt in range(2):
            r = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=max_tokens,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": schema, "strict": True},
                },
            )
            try:
                return json.loads(r.choices[0].message.content)
            except json.JSONDecodeError:
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def yes_prob(self, messages: list[dict]) -> tuple[float, float]:
        """(P(yes), yes·no 확률 합). 답은 yes/no로 강제하고 한 토큰만 받는다.

        서버 기본값(logprobs_mode=raw_logprobs)이라 logprobs는 강제하기 전 모델의 확률이다.
        문법이 이 한 토큰에만 걸리므로 공백 폭주가 날 자리가 없다.
        """
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=1,
            messages=messages,
            logprobs=True,
            top_logprobs=10,
            extra_body={"structured_outputs": {"choice": ["yes", "no"]}},
        )
        c = r.choices[0]
        top = [(t.token, t.logprob) for t in c.logprobs.content[0].top_logprobs]
        return yes_share(top, c.message.content or "")

    def text(self, messages: list[dict], max_tokens: int = 100) -> str:
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=max_tokens, messages=messages
        )
        return (r.choices[0].message.content or "").strip()
