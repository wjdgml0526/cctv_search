"""정렬 검색에서 사진을 보는 순서: 줄 네 개를 번갈아 5장씩 본다(2026-12-16 결정).

- T: 트랙 사진 CLIP 점수 순. 늘 첫 줄이다(MEVA에서 한 줄로 가장 강했다)
- W: 화면 전체 CLIP 점수 순
- M: 차분 사진 CLIP 점수 순
- R: 기존 조건 점수 순(cctv/rank.py scores: 클래스·옆 물체·움직임·빛·정지·구역)
W·M·R의 순서는 terra가 프롬프트를 보고 정한다. 어느 줄이든 동점은 T 점수, 그다음 시각 순으로 가른다.
줄 하나를 끝까지 보면 terra가 순서를 틀렸을 때 크게 손해를 봐서(MEVA: 차에서 내리기 첫 정답 7번째 →
37번째), 줄마다 같은 장수씩 번갈아 본다. 이렇게 만든 한 줄을 30장(판단 한 번)씩 잘라 묶음으로 쓴다.

사진 하나 = 트랙의 시간창 하나. 종류마다 CLIP 점수를 검색하는 영상들 안 백분위(0~1)로 바꾼 뒤
- W: 시간창 안 표본 중 최고(같은 시각의 트랙은 모두 같은 값)
- T: 그 트랙, 시간창 안 트랙 사진 중 최고
- M: 시간창 안, 트랙 박스와 겹치는 차분 사진 중 최고
"""

from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np

from cctv.clip_index import MOTION, TRACK, WHOLE, ClipIndex, load_index
from cctv.search import video_of

LINES = ("T", "W", "M", "R")
TAKE = 5  # 한 바퀴에 줄마다 볼 장수
BLOCK = 30  # 묶음 하나 = terra 판단 한 번
NEAR_MS = 300.0  # 차분 사진이 트랙 박스와 같은 때로 볼 시간 차

Photo = tuple[str, int]


def percentile(x: np.ndarray) -> np.ndarray:
    """점수 → 0~1 백분위(순위). 종류마다 사진 수와 점수 크기가 달라 그대로 비교할 수 없다."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def _overlaps(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def photo_scores(
    finder, indexes: dict[str, ClipIndex], vec: np.ndarray
) -> dict[Photo, tuple[float, float, float]]:
    """사진 → (W, T, M) 백분위. 색인이 없는 영상의 사진은 0."""
    pct: dict[str, dict[int, float]] = {v: {} for v in indexes}
    for kind in (WHOLE, TRACK, MOTION):
        vals, where = [], []
        for v, idx in indexes.items():
            ii = [i for i, r in enumerate(idx.rows) if r[1] == kind]
            if ii:
                vals.append(idx.emb[ii] @ vec)
                where += [(v, i) for i in ii]
        if vals:
            for (v, i), p in zip(where, percentile(np.concatenate(vals))):
                pct[v][i] = float(p)
    times = {
        v: [r[0] for r in idx.rows] for v, idx in indexes.items()
    }  # 표본 순으로 만들어 시각 순이다
    out = {}
    for p in finder.photos:
        t = finder.tracks[p[0]]
        v = video_of(t.id)
        if v not in indexes:
            out[p] = (0.0, 0.0, 0.0)
            continue
        s, e = finder.span(p) or (t.start_ms, t.end_ms)
        boxes = [b for b in t.boxes if s - NEAR_MS <= b[0] <= e + NEAR_MS]
        best = {WHOLE: 0.0, TRACK: 0.0, MOTION: 0.0}
        rows = indexes[v].rows
        for i in range(bisect_left(times[v], s), bisect_right(times[v], e)):
            r = rows[i]
            if r[1] == TRACK and r[2] != t.id:
                continue
            if r[1] == MOTION and not any(
                abs(b[0] - r[0]) <= NEAR_MS and _overlaps(b[1:], r[3:7]) for b in boxes
            ):
                continue
            best[r[1]] = max(best[r[1]], pct[v].get(i, 0.0))
        out[p] = (best[WHOLE], best[TRACK], best[MOTION])
    return out


def lines(
    finder, clip: dict[Photo, tuple[float, float, float]], rank: dict[Photo, float]
) -> dict[str, list[Photo]]:
    """줄마다 사진 순서. rank: 기존 조건 점수(cctv/rank.py scores)."""
    ts = finder.tracks

    def tie(p):
        return (-clip[p][1], video_of(p[0]), ts[p[0]].start_ms, p)

    ps = list(finder.photos)
    return {
        "T": sorted(ps, key=tie),
        "W": sorted(ps, key=lambda p: (-clip[p][0], *tie(p))),
        "M": sorted(ps, key=lambda p: (-clip[p][2], *tie(p))),
        "R": sorted(ps, key=lambda p: (-rank[p], *tie(p))),
    }


def interleave(by_line: dict[str, list], order: list[str], take: int = TAKE) -> list:
    """order 순서로 줄마다 take장씩 번갈아 꺼낸다. 이미 꺼낸 사진은 건너뛰고, 다 쓴 줄은 넘어간다."""
    out, seen, pos = [], set(), dict.fromkeys(order, 0)
    while True:
        moved = False
        for k in order:
            got, line = 0, by_line[k]
            while got < take and pos[k] < len(line):
                p = line[pos[k]]
                pos[k] += 1
                if p not in seen:
                    seen.add(p)
                    out.append(p)
                    got += 1
                    moved = True
        if not moved:
            return out


def blocks(order_list: list, size: int = BLOCK) -> list[tuple[str, list]]:
    """[(설명, 사진들)]. 설명은 보는 순서 안의 자리(예: "1~30번째")."""
    return [
        (f"{i + 1}~{min(i + size, len(order_list))}번째", order_list[i : i + size])
        for i in range(0, len(order_list), size)
    ]


class ClipRanker:
    """검색하는 영상들의 색인을 읽고 검색 문구를 임베딩해 묶음을 만든다. 색인이 하나도 없으면 None을 돌려준다."""

    def __init__(self, clip_dir: Path = Path("cache/clip"), encoder=None):
        self.clip_dir, self._encoder = clip_dir, encoder

    def indexes(self, videos) -> dict[str, ClipIndex]:
        return {
            v: load_index(self.clip_dir / v)
            for v in sorted(videos)
            if (self.clip_dir / v / "index.json").exists()
        }

    def encode(self, phrase: str) -> np.ndarray:
        if self._encoder is None:
            from cctv.clip_index import (
                SiglipEncoder,
            )  # 모델은 처음 부를 때 GPU에 올린다

            self._encoder = SiglipEncoder()
        return self._encoder.texts([phrase])[0]

    def blocks(
        self, finder, plan: dict, rank: dict, size: int = BLOCK
    ) -> list[tuple[str, list]] | None:
        indexes = self.indexes({video_of(t) for t in finder.tracks})
        if not indexes:
            return None
        clip = photo_scores(finder, indexes, self.encode(plan["phrase"]))
        return blocks(interleave(lines(finder, clip, rank), plan["order"]), size)
