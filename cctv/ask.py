"""사람에게 묻고 답을 기다린다.

터미널에서 돌면 그 자리에서 번호를 받는다. 백그라운드면 질문을 outputs/ask/<id>.json에 쓰고
<id>.answer.json이 생길 때까지 기다린다(답하기: python -m scripts.answer). 기다리는 동안 돈은 들지 않는다.
질문 폴더는 CCTV_ASK_DIR로 바꾼다. 웹 작업자는 검색마다 outputs/ask/<검색 번호>/를 줘서 어느 검색의 질문인지 안다.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

ASK_DIR = Path(os.environ.get("CCTV_ASK_DIR", "outputs/ask"))


def parse_numbers(text: str, n: int, multi: bool) -> list[int] | None:
    """"1,3" 같은 입력 → 0부터 세는 번호들. 잘못된 입력이면 None."""
    try:
        nums = list(dict.fromkeys(int(x) - 1 for x in text.replace(",", " ").split()))
    except ValueError:
        return None
    if not nums or any(not 0 <= i < n for i in nums) or (not multi and len(nums) > 1):
        return None
    return nums


def show(q: dict) -> str:
    lines = [q["text"], *(f"  {i}. {o}" for i, o in enumerate(q["options"], 1))]
    how = "번호(여러 개는 쉼표로)" if q["multi"] else "번호"
    if q["default"] is not None:
        how += f", 그냥 Enter는 {','.join(str(i + 1) for i in q['default'])}"
    return "\n".join([*lines, f"[{how}]"])


def read_answer(q: dict, read=input) -> list[int]:
    """올바른 번호를 받을 때까지 되묻는다."""
    print(show(q), flush=True)
    while True:
        text = read("> ").strip()
        if not text and q["default"] is not None:
            return q["default"]
        nums = parse_numbers(text, len(q["options"]), q["multi"])
        if nums is not None:
            return nums
        print("번호를 다시 입력해 주세요.", flush=True)


def ask(
    text: str, options: list[str], multi: bool = False, default: list[int] | None = None,
    poll_s: float = 5.0, data: dict | None = None,
) -> list[int]:
    """고른 번호들(0부터). data: 웹 화면에 보여 줄 것(질문 종류, 사진 번호). 질문 파일에만 담는다."""
    q = {"text": text, "options": options, "multi": multi, "default": default}
    if sys.stdin is not None and sys.stdin.isatty():
        return read_answer(q)
    ASK_DIR.mkdir(parents=True, exist_ok=True)
    path = ASK_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json"
    path.write_text(json.dumps(q | ({"data": data} if data else {}), ensure_ascii=False, indent=1))
    print(f"답을 기다린다: uv run python -m scripts.answer ({path})\n{show(q)}", flush=True)
    answer = path.with_suffix(".answer.json")
    while not answer.exists():
        time.sleep(poll_s)
    return json.loads(answer.read_text())


def pending(ask_dir: Path | None = None) -> list[Path]:
    """답을 기다리는 질문. 검색마다 나눈 하위 폴더까지 본다."""
    return [
        p for p in sorted((ask_dir or ASK_DIR).rglob("*.json"))
        if not p.name.endswith(".answer.json") and not p.with_suffix(".answer.json").exists()
    ]


def put_answer(path: Path, nums: list[int]) -> None:
    """기다리는 쪽이 쓰다 만 파일을 읽지 않게 다 쓴 뒤 이름을 바꾼다."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(nums))
    tmp.rename(path.with_suffix(".answer.json"))
