"""영상을 SigLIP 2로 임베딩해 두고, 검색 문구와 비슷한 장면을 찾는 색인(clip 단계).

2fps 표본마다 세 가지 사진을 임베딩한다(3×3 조각은 쓰지 않는다).
- whole: 화면 전체. 장면·빛·행동, 그리고 검출기가 놓친 것의 안전망
- track: YOLO 트랙 박스를 잘라 낸 사진(Verkada 방식). 손에 든 물건·옷차림.
  움직인 트랙은 표본마다, 서 있는 트랙(주차된 차 등)은 트랙마다 static_every_ms에 한 장
- motion: 배경 차분 덩어리를 잘라 낸 사진(Axis 방식). YOLO 80개 클래스 밖에서 움직인 것.
  빛 변화 덩어리(light_boxes)는 넣지 않는다(시험에서 헛잡음이 위로 올라왔다)

종류마다 점수를 따로 낸다. 종류끼리 어떻게 합칠지는 아직 정하지 않았다
(최고 점수로 합치면 사진이 많은 쪽이 이겨 화면 전체의 장점이 사라진다).

저장: cache/clip/<영상>/embeddings.npy(행 수 × 차원, float16) + index.json(모델, 파라미터, 행 목록).
행 하나 = [ms, 종류, 트랙 id 또는 "", x1, y1, x2, y2](원본 좌표).
"""

import json
from bisect import bisect_left
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cctv.track import Track, crop

MODEL = "google/siglip2-so400m-patch14-384"
WHOLE, TRACK, MOTION = "whole", "track", "motion"
KINDS = (WHOLE, TRACK, MOTION)


@dataclass
class ClipParams:
    model: str = MODEL
    sample_ms: float = 500.0  # 2fps, sweep과 같은 표본 시각
    static_every_ms: float = 10000.0  # 서 있는 트랙은 이 간격에 한 장
    near_ms: float = 150.0  # 표본 시각에서 이만큼 안의 박스를 쓴다(트랙 박스는 약 200ms, 차분은 200ms 간격)
    crop_scale: float = 1.5  # track의 사진 자르기와 같게
    batch: int = 64


Row = list  # [ms, 종류, 트랙 id, x1, y1, x2, y2]


@dataclass
class _TrackBoxes:
    id: str
    moved: bool
    times: np.ndarray
    boxes: np.ndarray  # N×4 xyxy


@dataclass
class CropPlan:
    """표본 시각마다 자를 박스를 고른다. 영상을 읽지 않아도 돌아서 시험하기 쉽다."""

    tracks: list[_TrackBoxes]
    motion_times: list[float]
    motion_boxes: list[list]  # 시각마다 [[x, y, w, h], ...](motion_size 좌표)
    motion_size: tuple[int, int]  # 차분을 돌린 크기 (w, h)
    p: ClipParams
    _last_static: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(
        cls, key: str, tracks: list[Track], motion: dict, p: ClipParams
    ) -> CropPlan:
        tb = []
        for t in tracks:
            # 추적하지 않고 후보에서 잘라 쓴 것(id가 <영상>-m...)은 차분 사진이 맡는다
            if t.id.startswith(f"{key}-m") or not t.boxes:
                continue
            arr = np.asarray(t.boxes, np.float64)
            tb.append(_TrackBoxes(t.id, bool(t.moved), arr[:, 0], arr[:, 1:5]))
        tb.sort(key=lambda x: x.times[0])
        mt = [float(ms) for ms, _ in motion.get("boxes", [])]
        mb = [bs for _, bs in motion.get("boxes", [])]
        size = tuple(motion.get("params", {}).get("size", (640, 360)))
        return cls(tb, mt, mb, size, p)

    def boxes_at(self, ms: float, frame_wh: tuple[int, int]) -> list[Row]:
        """표본 시각 ms에 자를 박스들(화면 전체는 빼고). 서 있는 트랙은 간격을 지키도록 상태를 바꾼다."""
        p, rows = self.p, []
        for t in self.tracks:
            if t.times[0] - p.near_ms > ms:
                break  # 시작 순으로 정렬돼 있다
            if t.times[-1] + p.near_ms < ms:
                continue
            i = _nearest(t.times, ms)
            if abs(t.times[i] - ms) > p.near_ms:
                continue
            if not t.moved:
                slot = int(ms // p.static_every_ms)
                if self._last_static.get(t.id) == slot:
                    continue
                self._last_static[t.id] = slot
            rows.append([ms, TRACK, t.id, *(int(v) for v in t.boxes[i])])
        if self.motion_times:
            i = _nearest(self.motion_times, ms)
            if abs(self.motion_times[i] - ms) <= p.near_ms:
                sx, sy = (
                    frame_wh[0] / self.motion_size[0],
                    frame_wh[1] / self.motion_size[1],
                )
                for x, y, w, h in self.motion_boxes[i]:
                    rows.append(
                        [
                            ms,
                            MOTION,
                            "",
                            int(x * sx),
                            int(y * sy),
                            int((x + w) * sx),
                            int((y + h) * sy),
                        ]
                    )
        return rows


def _nearest(times, ms: float) -> int:
    i = bisect_left(times, ms)
    if i == 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    return i if times[i] - ms < ms - times[i - 1] else i - 1


class SiglipEncoder:
    """사진·글을 같은 공간의 단위 벡터로 바꾼다. 처음 부를 때 모델을 GPU에 올린다."""

    def __init__(self, name: str = MODEL):
        self.name = name
        self._model = self._proc = None

    def _load(self):
        if self._model is None:
            import torch  # 무거워서 쓸 때만 불러온다
            from transformers import AutoModel, AutoProcessor

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if dev == "cuda" else torch.float32
            self._model = (
                AutoModel.from_pretrained(self.name, dtype=dtype).to(dev).eval()
            )
            self._proc = AutoProcessor.from_pretrained(self.name)
        return self._model, self._proc

    @staticmethod
    def _unit(f) -> np.ndarray:
        import torch

        if not isinstance(f, torch.Tensor):  # transformers 버전에 따라 출력 객체로 온다
            f = f.pooler_output
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    def images(self, imgs: list[np.ndarray]) -> np.ndarray:
        """imgs: RGB 사진들 → (len, D) float32 단위 벡터."""
        import torch

        model, proc = self._load()
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt")["pixel_values"].to(
                model.device, model.dtype
            )
            return self._unit(model.get_image_features(pixel_values=x))

    def texts(self, texts: list[str]) -> np.ndarray:
        import torch

        model, proc = self._load()
        with torch.no_grad():
            # SigLIP은 max_length 64로 채워 학습했다(모델 카드)
            t = proc(
                text=texts, padding="max_length", max_length=64, return_tensors="pt"
            )
            return self._unit(
                model.get_text_features(**{k: v.to(model.device) for k, v in t.items()})
            )


def sample_frames(video: Path, sample_ms: float):
    """(ms, BGR 프레임)을 sample_ms 간격으로. sweep과 같은 방식(헤더 fps가 틀린 영상이 있어 POS_MSEC로 맞춘다)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {video}")
    next_ms = 0.0
    try:
        while cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms < next_ms - 1.0:
                continue
            while next_ms <= ms + 1.0:
                next_ms += sample_ms
            ok, frame = cap.retrieve()
            if ok:
                yield round(ms, 1), frame
    finally:
        cap.release()


def build_index(
    frames, plan: CropPlan, encode, p: ClipParams
) -> tuple[list[Row], np.ndarray]:
    """frames: (ms, BGR 프레임)들, encode: RGB 사진들 → (n, D). (행 목록, n×D float16)."""
    rows: list[Row] = []
    embs: list[np.ndarray] = []
    buf: list[np.ndarray] = []

    def flush():
        if buf:
            embs.append(np.asarray(encode(buf), np.float32).astype(np.float16))
            buf.clear()

    for ms, frame in frames:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rows.append([ms, WHOLE, "", 0, 0, w, h])
        buf.append(rgb)
        for r in plan.boxes_at(ms, (w, h)):
            c = crop(rgb, r[3:7], p.crop_scale)
            if c.shape[0] < 8 or c.shape[1] < 8:  # 화면 끝에 걸려 거의 남지 않은 박스
                continue
            rows.append(r)
            buf.append(c)
        if len(buf) >= p.batch:
            flush()
    flush()
    emb = np.concatenate(embs) if embs else np.zeros((0, 0), np.float16)
    return rows, emb


def save_index(
    out_dir: Path, rows: list[Row], emb: np.ndarray, p: ClipParams, source: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    meta = {"source": source, "params": asdict(p), "rows": rows}
    (out_dir / "index.json").write_text(json.dumps(meta, ensure_ascii=False))


def index_ok(out_dir: Path, p: ClipParams | None = None) -> bool:
    """색인이 있고 같은 모델로 만들었다. 모델을 바꾸면 다시 만든다."""
    p = p or ClipParams()
    f = out_dir / "index.json"
    if not (f.exists() and (out_dir / "embeddings.npy").exists()):
        return False
    return json.loads(f.read_text())["params"].get("model") == p.model


@dataclass
class ClipIndex:
    rows: list[Row]
    emb: np.ndarray  # n×D float32
    params: dict

    def scores(self, vec: np.ndarray) -> np.ndarray:
        return self.emb @ np.asarray(vec, np.float32)

    def top(
        self, vec: np.ndarray, kind: str, k: int = 20, nms_ms: float = 10000.0
    ) -> list[tuple[float, Row]]:
        """종류 하나에서 점수 순 위쪽 k개. 이미 고른 것과 nms_ms 안이면 같은 장면으로 보고 건너뛴다."""
        s = self.scores(vec)
        idx = [i for i in np.argsort(-s) if self.rows[i][1] == kind]
        picked: list[int] = []
        for i in idx:
            if any(abs(self.rows[i][0] - self.rows[j][0]) < nms_ms for j in picked):
                continue
            picked.append(i)
            if len(picked) >= k:
                break
        return [(float(s[i]), self.rows[i]) for i in picked]


def load_index(out_dir: Path) -> ClipIndex:
    meta = json.loads((out_dir / "index.json").read_text())
    emb = np.load(out_dir / "embeddings.npy").astype(np.float32)
    return ClipIndex(meta["rows"], emb, meta["params"])
