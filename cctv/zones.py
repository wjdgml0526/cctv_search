"""카메라 화면을 이름 붙은 구역으로 나눈다(구역 나누기 설계 "방법 1: 격자 칸 고르기").

1. 그 카메라의 클립들에서 고르게 뽑은 프레임의 픽셀별 중앙값으로 배경 프레임을 만든다.
   지나가는 사람·차가 지워진다. 흑백이면 CLAHE로 밝기를 보정한다.
2. 배경 프레임에 칸(행 A~, 열 1~, 예: C4)을 그린다.
3. 격자 없는 프레임과 격자 프레임을 함께 멀티모달 모델에 주고 [{name, desc, cells}]를 받는다.
   구역끼리 겹쳐도 된다(경계에 걸친 칸은 양쪽에 넣게 한다).
4. 사람이 보는 확인 이미지(구역을 칠하고 범례를 붙인 것)를 저장한다.
카메라마다 한 번 만들어 cache/zones/<카메라>.json에 둔다.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cctv.llm import image_part

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


@dataclass
class ZoneParams:
    cols: int = 8
    rows: int = 6
    n_frames: int = 15  # 중앙값을 낼 프레임 수(카메라의 모든 클립에서 고르게)
    edge: float = 0.05  # 클립 앞뒤 5%는 뽑지 않는다(MEVA 끝 프레임 POS_MSEC=0)
    gray_diff: float = 3.0  # 채널 간 평균 차이가 이보다 작으면 흑백
    min_zones: int = 3
    max_zones: int = 8
    max_tokens: int = 2000


def cell_names(p: ZoneParams) -> list[str]:
    return [f"{chr(65 + r)}{c + 1}" for r in range(p.rows) for c in range(p.cols)]


def cell_rect(name: str, size: tuple[int, int], p: ZoneParams) -> tuple[int, int, int, int]:
    """칸 이름 → (x1, y1, x2, y2). size는 (너비, 높이)."""
    r, c = ord(name[0]) - 65, int(name[1:]) - 1
    if not (0 <= r < p.rows and 0 <= c < p.cols):
        raise ValueError(f"없는 칸: {name}")
    w, h = size
    return (c * w // p.cols, r * h // p.rows, (c + 1) * w // p.cols, (r + 1) * h // p.rows)


def cells_to_mask(cells: list[str], size: tuple[int, int], p: ZoneParams) -> np.ndarray:
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    for name in cells:
        x1, y1, x2, y2 = cell_rect(name, size, p)
        mask[y1:y2, x1:x2] = 255
    return mask


# ---------- 배경 프레임 ----------


def _duration_ms(cap: cv2.VideoCapture) -> float:
    # 녹화기는 헤더 fps(30)와 프레임 수(2배)가 함께 틀려서 나눈 값(길이)은 맞는다
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    return n / fps * 1000 if fps else 0.0


def sample_frames(videos: list[Path], p: ZoneParams) -> list[tuple[str, float, np.ndarray]]:
    """클립들에 고르게 n_frames장을 나눠 뽑는다. [(클립 이름, ms, 프레임)]."""
    out = []
    per = [p.n_frames // len(videos) + (i < p.n_frames % len(videos)) for i in range(len(videos))]
    for video, k in zip(videos, per):
        if k == 0:
            continue
        cap = cv2.VideoCapture(str(video))
        dur = _duration_ms(cap)
        for i in range(k):
            ms = dur * (p.edge + (1 - 2 * p.edge) * (i + 0.5) / k)
            cap.set(cv2.CAP_PROP_POS_MSEC, ms)
            ok, frame = cap.read()
            if ok:
                out.append((video.name, round(cap.get(cv2.CAP_PROP_POS_MSEC), 1), frame))
        cap.release()
    return out


def is_gray(frame: np.ndarray, p: ZoneParams) -> bool:
    f = frame.astype(np.int16)
    diff = (np.abs(f[..., 0] - f[..., 1]) + np.abs(f[..., 1] - f[..., 2])).mean() / 2
    return float(diff) < p.gray_diff


def background_frame(frames: list[np.ndarray], p: ZoneParams) -> tuple[np.ndarray, bool]:
    """픽셀별 중앙값. 흑백이면 CLAHE로 밝기를 보정한다. (프레임, 흑백 여부)."""
    sizes = {f.shape for f in frames}
    if len(sizes) != 1:
        raise ValueError(f"클립마다 해상도가 다르다: {sizes}")
    bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
    gray = is_gray(bg, p)
    if gray:
        g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY))
        bg = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return bg, gray


# ---------- 격자 ----------


def draw_grid(frame: np.ndarray, p: ZoneParams) -> np.ndarray:
    """얇은 반투명 선과 칸 이름. vLLM이 약 100만 픽셀로 줄여도 읽히게 글씨를 크게 쓴다."""
    h, w = frame.shape[:2]
    lines = frame.copy()
    for c in range(1, p.cols):
        x = c * w // p.cols
        cv2.line(lines, (x, 0), (x, h), (255, 255, 255), max(1, w // 960))
    for r in range(1, p.rows):
        y = r * h // p.rows
        cv2.line(lines, (0, y), (w, y), (255, 255, 255), max(1, w // 960))
    out = cv2.addWeighted(lines, 0.6, frame, 0.4, 0)
    scale = w / 1920 * 1.1
    for name in cell_names(p):
        x1, y1, _, _ = cell_rect(name, (w, h), p)
        org = (x1 + int(8 * w / 1920), y1 + int(36 * w / 1920))
        cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(6 * w / 1920) or 1, cv2.LINE_AA)
        cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), int(2 * w / 1920) or 1, cv2.LINE_AA)
    return out


# ---------- 모델에게 묻기 ----------

ZONE_PROMPT = (
    "고정 CCTV 화면이다. 첫 번째 이미지는 원래 화면이고, 두 번째 이미지는 같은 화면에 칸을 그린 것이다. "
    "칸 이름은 행 {rows}, 열 {cols}이다(예: C4는 C행 4열). "
    "화면을 사람이 이해하는 장소 단위 구역으로 나눠라.\n"
    '- 구역은 물체가 아니라 장소다(주차된 차가 아니라 "주차 칸").\n'
    "- {min_z}~{max_z}개. 이름은 짧은 한국어, 설명에는 무엇이 있고 무엇이 일어날 만한 곳인지 한 문장.\n"
    "- 각 구역에 속한 칸을 모두 적어라. 경계에 걸친 칸은 양쪽 구역에 모두 넣어라.\n"
    "JSON으로 답하라: zones 목록, 각 항목은 name, desc, cells."
)


def zone_schema(p: ZoneParams) -> dict:
    return {
        "type": "object",
        "properties": {
            "zones": {
                "type": "array",
                "minItems": p.min_zones,
                "maxItems": p.max_zones,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "desc": {"type": "string"},
                        "cells": {"type": "array", "items": {"type": "string", "enum": cell_names(p)}},
                    },
                    "required": ["name", "desc", "cells"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["zones"],
        "additionalProperties": False,
    }


def zone_prompt(p: ZoneParams) -> str:
    return ZONE_PROMPT.format(
        rows=f"A~{chr(64 + p.rows)}", cols=f"1~{p.cols}", min_z=p.min_zones, max_z=p.max_zones
    )


def validate_zones(zones: list[dict], p: ZoneParams) -> list[dict]:
    """없는 칸·중복 칸을 빼고, 칸이 없는 구역은 버리고, 같은 이름은 번호를 붙인다."""
    valid = set(cell_names(p))
    order = {n: i for i, n in enumerate(cell_names(p))}
    out, seen = [], {}
    for z in zones:
        cells = sorted({c for c in z.get("cells", []) if c in valid}, key=order.get)
        name = str(z.get("name", "")).strip()
        if not cells or not name:
            continue
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} {seen[name]}"
        out.append({"name": name, "desc": str(z.get("desc", "")).strip(), "cells": cells})
    return out


def ask_zones(llm, frame_path: Path, grid_path: Path, p: ZoneParams) -> list[dict]:
    messages = [
        {
            "role": "user",
            "content": [image_part(frame_path), image_part(grid_path), {"type": "text", "text": zone_prompt(p)}],
        }
    ]
    return validate_zones(llm.json(messages, zone_schema(p), max_tokens=p.max_tokens)["zones"], p)


# ---------- 확인 이미지 ----------

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
          (145, 30, 180), (70, 240, 240), (240, 50, 230)]  # RGB


def draw_overlay(frame: np.ndarray, zones: list[dict], p: ZoneParams) -> np.ndarray:
    """구역마다 색을 칠하고(겹친 칸은 색을 섞고 빗금), 칸마다 구역 번호를, 오른쪽에 범례를 붙인다."""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
    owners: dict[str, list[int]] = {}
    for i, z in enumerate(zones):
        for c in z["cells"]:
            owners.setdefault(c, []).append(i)
    tint = rgb.copy()
    for c, ids in owners.items():
        x1, y1, x2, y2 = cell_rect(c, (w, h), p)
        col = np.mean([COLORS[i % len(COLORS)] for i in ids], axis=0)
        tint[y1:y2, x1:x2] = col
    img = (rgb * 0.55 + tint * 0.45).astype(np.uint8)
    step = max(8, w // 60)
    for c, ids in owners.items():
        if len(ids) > 1:  # 겹친 칸 빗금
            x1, y1, x2, y2 = cell_rect(c, (w, h), p)
            for k in range(-(y2 - y1), x2 - x1, step):
                cv2.line(img[y1:y2, x1:x2], (k, y2 - y1), (k + (y2 - y1), 0), (255, 255, 255), 1)

    legend_w = w // 3
    canvas = Image.new("RGB", (w + legend_w, h), (30, 30, 30))
    canvas.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(canvas)
    f_cell = ImageFont.truetype(FONT, max(12, w // 70))
    f_name = ImageFont.truetype(FONT, max(14, w // 55))
    f_desc = ImageFont.truetype(FONT, max(11, w // 85))
    for c in cell_names(p):  # 격자선과 칸마다 구역 번호
        x1, y1, x2, y2 = cell_rect(c, (w, h), p)
        d.rectangle((x1, y1, x2, y2), outline=(255, 255, 255))
        ids = owners.get(c, [])
        label = c + (" " + ",".join(str(i + 1) for i in ids) if ids else " -")
        d.text((x1 + 4, y1 + 2), label, font=f_cell, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    y = 10
    for i, z in enumerate(zones):
        col = COLORS[i % len(COLORS)]
        d.rectangle((w + 10, y + 4, w + 34, y + 28), fill=col)
        d.text((w + 42, y), f"{i + 1}. {z['name']} ({len(z['cells'])}칸)", font=f_name, fill=(255, 255, 255))
        y += f_name.size + 8
        for line in _wrap(d, z["desc"], f_desc, legend_w - 50):
            d.text((w + 42, y), line, font=f_desc, fill=(200, 200, 200))
            y += f_desc.size + 4
        y += 10
    free = [c for c in cell_names(p) if c not in owners]
    if free:
        for line in _wrap(d, "구역 없는 칸: " + " ".join(free), f_desc, legend_w - 20):
            d.text((w + 10, y), line, font=f_desc, fill=(255, 120, 120))
            y += f_desc.size + 4
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def _wrap(d: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=font) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    return lines + ([cur] if cur else [])


# ---------- 전체 ----------


def build_zones(llm, camera: str, videos: list[Path], out_dir: Path, p: ZoneParams) -> dict:
    usage0 = dict(getattr(llm, "usage", {}))
    samples = sample_frames(videos, p)
    if not samples:
        raise RuntimeError(f"프레임을 읽지 못했다: {camera}")
    bg, gray = background_frame([f for _, _, f in samples], p)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path, grid_path = out_dir / f"{camera}_frame.jpg", out_dir / f"{camera}_grid.jpg"
    cv2.imwrite(str(frame_path), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(grid_path), draw_grid(bg, p), [cv2.IMWRITE_JPEG_QUALITY, 92])
    zones = ask_zones(llm, frame_path, grid_path, p)
    cv2.imwrite(str(out_dir / f"{camera}_overlay.jpg"), draw_overlay(bg, zones, p), [cv2.IMWRITE_JPEG_QUALITY, 90])
    h, w = bg.shape[:2]
    result = {
        "camera": camera,
        "frame_size": [w, h],
        "grid": [p.cols, p.rows],
        "gray": gray,
        "model": llm.model,
        "prompt": zone_prompt(p),
        "frames": [f"{name}@{ms}" for name, ms, _ in samples],
        "zones": zones,
        "usage": llm.usage_since(usage0) if hasattr(llm, "usage_since") else None,
    }
    (out_dir / f"{camera}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def load_zones(path: Path) -> dict:
    return json.loads(path.read_text())


# ---------- 검색에서 쓰기 ----------


def box_cells(box: tuple[float, float, float, float], size: tuple[int, int], p: ZoneParams) -> set[str]:
    """박스(x1, y1, x2, y2)와 조금이라도 겹치는 칸들. 큰 물체는 여유가 크고 먼 물체는 작다(방법 2-2)."""
    w, h = size
    x1, y1, x2, y2 = box
    c1 = max(0, min(p.cols - 1, int(x1 * p.cols // w)))
    c2 = max(0, min(p.cols - 1, int((x2 - 1e-6) * p.cols // w)))
    r1 = max(0, min(p.rows - 1, int(y1 * p.rows // h)))
    r2 = max(0, min(p.rows - 1, int((y2 - 1e-6) * p.rows // h)))
    return {f"{chr(65 + r)}{c + 1}" for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}


def track_cells(boxes, zone_file: dict) -> set[str]:
    """트랙 박스 기록 [(ms, x1, y1, x2, y2)] 중 하나라도 겹친 칸들."""
    cols, rows = zone_file["grid"]
    p = ZoneParams(cols=cols, rows=rows)
    size = tuple(zone_file["frame_size"])
    cells: set[str] = set()
    for _, *b in boxes:
        cells |= box_cells(b, size, p)
    return cells


def track_zones(boxes, zone_file: dict) -> set[str]:
    """트랙 박스 기록 중 하나라도 겹친 칸이 속한 구역 이름들."""
    cells = track_cells(boxes, zone_file)
    return {z["name"] for z in zone_file["zones"] if cells & set(z["cells"])}


def zone_pairs(zone_file: dict) -> list[dict]:
    """칸이 겹치는 두 구역의 쌍들 [{"name", "zones", "cells"}]. 겹친 칸이 없는 쌍은 뺀다.
    세 구역 이상 겹친 부분은 따로 두지 않는다(2026-12-04 사용자)."""
    zs, out = zone_file["zones"], []
    for i, a in enumerate(zs):
        for b in zs[i + 1:]:
            cells = sorted(set(a["cells"]) & set(b["cells"]))
            if cells:
                out.append({"name": f"{a['name']} ∩ {b['name']}", "zones": [a["name"], b["name"]], "cells": cells})
    return out


CHOOSE_SYSTEM = (
    "You help search a fixed CCTV camera's footage. The camera view is divided into named "
    "zones (name: description). Given the user's request, sort the zones into two groups. "
    "main: zones where the event in the request itself happens. Choose as few as the request "
    "allows. path: zones people or vehicles would use to get there and leave, where the thing "
    "might still be visible because the event itself may not be captured. "
    "A zone is in at most one group. Leave out zones that are in neither. "
    "If the request does not depend on a place (it could be seen anywhere on screen), "
    "set all to true. place_matters: true if the request depends on a place. "
    "confident: false if you are not sure which zones the place in the request means, or if "
    "no zone fits it. reason: one sentence in Korean. "
    "Reply in JSON with keys main, path, all, place_matters, confident, reason."
)


def choose_zones(llm, prompt: str, zone_file: dict) -> dict:
    """사건이 난 구역(zones)과 오가는 길(path)을 고른다. {"zones", "path", "all", "reason", "unsure"}.

    zones를 먼저 보고 path는 그다음에 본다. 길까지 한 번에 고르게 하면 거의 모든 구역을 골라
    줄지 않았다(2026-12-02 MEVA). unsure: 장소가 중요한데 확신이 없거나 "전부"를 골라서
    사람에게 물어야 하는 경우.
    """
    names = [z["name"] for z in zone_file["zones"]]
    listing = "\n".join(f"- {z['name']}: {z['desc']}" for z in zone_file["zones"])
    arr = {"type": "array", "items": {"type": "string", "enum": names}}
    schema = {
        "type": "object",
        "properties": {
            "main": arr,
            "path": arr,
            "all": {"type": "boolean"},
            "place_matters": {"type": "boolean"},
            "confident": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["main", "path", "all", "place_matters", "confident", "reason"],
        "additionalProperties": False,
    }
    msgs = [
        {"role": "system", "content": CHOOSE_SYSTEM},
        {"role": "user", "content": f"구역:\n{listing}\n\n요청: {prompt}"},
    ]
    a = llm.json(msgs, schema, max_tokens=1000)
    chosen = [n for n in dict.fromkeys(a.get("main", [])) if n in names]
    every = bool(a.get("all")) or not chosen
    path = [] if every else [n for n in dict.fromkeys(a.get("path", [])) if n in names and n not in chosen]
    unsure = bool(a.get("place_matters")) and (every or not a.get("confident", True))
    return {
        "zones": names if every else chosen,
        "path": path,
        "all": every,
        "reason": str(a.get("reason", "")).strip(),
        "unsure": unsure,
    }


def confirm_zones(choice: dict, camera: str, prompt: str, zone_file: dict, zones_dir: Path, ask) -> dict:
    """헷갈린 선택(unsure)만 사람에게 묻는다. 사람이 고르면 by="human"."""
    if not choice["unsure"]:
        return {**choice, "by": "model"}
    q = zone_question(choice, camera, prompt, zone_file, zones_dir)
    return zones_by_human(choice, zone_file, ask(q["text"], q["options"], multi=q["multi"], default=q["default"]))


def zone_question(choice: dict, camera: str, prompt: str, zone_file: dict, zones_dir: Path) -> dict:
    """사람에게 물을 글과 선택지."""
    names = [z["name"] for z in zone_file["zones"]]
    default = [names.index(n) for n in choice["zones"]]
    text = (
        f"[{camera}] 어느 구역을 볼까요? 요청: {prompt}\n"
        f"모델이 고른 구역: {', '.join(choice['zones'])} ({choice['reason']})\n"
        f"확인 이미지: {zones_dir / f'{camera}_overlay.jpg'}"
    )
    return {"text": text, "options": names, "multi": True, "default": default}


def zones_by_human(choice: dict, zone_file: dict, answer: list[int]) -> dict:
    names = [z["name"] for z in zone_file["zones"]]
    picked = [names[i] for i in answer]
    path = [n for n in choice.get("path", []) if n not in picked]
    return {**choice, "zones": picked, "path": path, "all": len(picked) == len(names), "by": "human"}


def zone_tier(boxes, zone_file: dict, choice: dict) -> int:
    """0: 사람이 고른 구역들이 모두 겹친 칸에 닿음, 1: 고른 구역에 닿음, 2: 오가는 길, 3: 구역 밖."""
    cols, rows = zone_file["grid"]
    p = ZoneParams(cols=cols, rows=rows)
    hit: set[str] = set()
    for _, *b in boxes:
        hit |= box_cells(b, tuple(zone_file["frame_size"]), p)
    if choice["all"]:
        return 1
    cells = [set(z["cells"]) for z in zone_file["zones"] if z["name"] in choice["zones"]]
    if choice.get("by") == "human" and len(cells) > 1 and hit & set.intersection(*cells):
        return 0
    if any(hit & c for c in cells):
        return 1
    path = [set(z["cells"]) for z in zone_file["zones"] if z["name"] in choice.get("path", [])]
    return 2 if any(hit & c for c in path) else 3


def load_zone_maps(zones_dir: Path, video_keys: set[str]) -> tuple[dict[str, str], dict[str, dict]]:
    """영상 → 카메라, 카메라 → 구역 파일. 카메라는 cache/motion/<영상>.json의 원본 경로로 정한다
    (현장 영상은 영상 이름 000000만으로 카메라 CH02를 알 수 없다). 구역 파일이 없는 카메라는 뺀다."""
    from cctv.video import camera_key

    camera_of: dict[str, str] = {}
    files: dict[str, dict] = {}
    for key in video_keys:
        motion = Path("cache/motion") / f"{key}.json"
        if not motion.exists():
            continue
        cam = camera_key(Path(json.loads(motion.read_text())["source"]))
        zf = zones_dir / f"{cam}.json"
        if zf.exists():
            camera_of[key] = cam
            files.setdefault(cam, load_zones(zf))
    return camera_of, files
