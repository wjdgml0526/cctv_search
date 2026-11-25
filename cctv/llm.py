"""vLLM(OpenAI 호환) 서버 호출.

모델 이름은 서버의 GET /v1/models에서 받는다(cctv_search 위키 "모델 서버").
응답은 json_schema로 형식을 강제하고, 그래도 JSON이 아니면 한 번 더 묻는다.
"""

import base64
import json
from pathlib import Path

from openai import OpenAI

BASE_URL = "http://127.0.0.1:8000/v1"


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
