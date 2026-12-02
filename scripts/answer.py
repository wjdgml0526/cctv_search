"""백그라운드 검색이 기다리는 질문에 답한다.

실행(프로젝트 폴더에서): uv run python -m scripts.answer
"""

from cctv.ask import pending, put_answer, read_answer


def main() -> None:
    import json

    qs = pending()
    if not qs:
        print("기다리는 질문이 없다")
    for p in qs:
        put_answer(p, read_answer(json.loads(p.read_text())))


if __name__ == "__main__":
    main()
