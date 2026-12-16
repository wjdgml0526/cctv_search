"""YOLOE(글로 물체 이름 지정)를 sweep 옆에 덧붙일 수 있는지 시험한다(본 코드는 고치지 않는다).

sweep과 같은 표본(2fps, imgsz 1280)에 YOLO26l과 YOLOE를 함께 돌려
1. 프레임당 시간(준비 시간이 얼마나 늘어나는지)
2. YOLOE 검출이 YOLO 검출과 같은 자리에 겹치는 경우(합칠 방법을 정하려고)
3. MEVA 영상이면 정답 물체(bag, other)를 YOLOE·YOLO가 잡은 비율
을 본다. YOLOE 검출을 잘라 낸 사진은 눈으로 확인하려고 저장한다.

실행(프로젝트 폴더에서):
    uv run python -m scripts.yoloe_check /hdd/data/meva/videos/*.avi
    uv run python -m scripts.yoloe_check <영상> --minutes 5 --vocab mattress "cardboard box"

결과: outputs/yoloe_check/<영상>.json, outputs/yoloe_check/<영상>/<클래스>/*.jpg
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from cctv.sweep import iou_matrix
from cctv.track import crop
from cctv.video import video_key
from scripts.meva_eval import _GEOM, MEVA_FPS, _flow_lines

# COCO에 없는 물건 위주(COCO의 couch, chair, bed, tv, refrigerator, dining table은 YOLO26l이 잡는다)
VOCAB = [
    "mattress",
    "wardrobe",
    "chest of drawers",
    "cabinet",
    "bookshelf",
    "desk",
    "bed frame",
    "washing machine",
    "air conditioner",
    "cardboard box",
    "garbage bag",
    "cigarette",
]
# MEVA 정답에서 볼 물체 종류. person·vehicle·bicycle은 YOLO26l이 잡는다
GT_KINDS = {"bag", "other"}
# YOLO 검출 중 정답 물건과 비교하지 않을 클래스
YOLO_SKIP = {"person", "car", "truck", "bus", "motorcycle", "bicycle", "train"}
IOU_GT = 0.3
IOU_OVERLAP = 0.5
CROPS_PER_CLASS = 30


def load_gt(ann_dir: Path, clip: str) -> dict[int, list[tuple[int, str, tuple]]]:
    """프레임 번호 → [(물체 id, 종류, 박스)]. GT_KINDS만."""
    kinds = {}
    for d in _flow_lines(ann_dir / f"{clip}.types.yml"):
        if "types" in d:
            kinds[d["types"]["id1"]] = next(iter(d["types"]["cset3"]))
    gt: dict[int, list] = defaultdict(list)
    with open(ann_dir / f"{clip}.geom.yml") as f:
        for line in f:
            m = _GEOM.search(line)
            if m and kinds.get(int(m[5])) in GT_KINDS:
                gt[int(m[6])].append(
                    (int(m[5]), kinds[int(m[5])], tuple(int(m[i]) for i in range(1, 5)))
                )
    return gt


def boxes_of(r) -> tuple[np.ndarray, list[int], list[float]]:
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 4), np.float32), [], []
    return r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()


def check_video(video: Path, yolo, yoloe, args, ann_dir: Path | None) -> dict:
    key = video_key(video)
    clip = video.name.split(".r13")[0]
    gt = (
        load_gt(ann_dir, clip)
        if ann_dir and (ann_dir / f"{clip}.geom.yml").exists()
        else None
    )
    crop_dir = args.out / key

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"영상을 열 수 없다: {video}")
    t_yolo, t_yoloe = [], []
    dets = Counter()  # YOLOE 클래스 → 검출 수(conf >= args.conf)
    dets_all = Counter()  # YOLOE 클래스 → 검출 수(conf >= args.conf_low)
    overlap = Counter()  # (YOLOE 클래스, YOLO 클래스) → 같은 자리 수
    crops: dict[str, list] = defaultdict(list)  # 클래스 → [(conf, ms, 사진)]
    # 정답 물체: id → {"kind", "frames", "yoloe", "yolo"}(맞힌 표본 수)
    gt_obj: dict[int, dict] = {}
    n = 0
    next_ms = 0.0
    end_ms = args.minutes * 60000 if args.minutes else float("inf")
    while cap.grab():
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if ms > end_ms:
            break
        if ms < next_ms - 1.0:
            continue
        while next_ms <= ms + 1.0:
            next_ms += args.sample_ms
        ok, frame = cap.retrieve()
        if not ok:
            continue

        t0 = time.perf_counter()
        ry = yolo.predict(frame, imgsz=args.imgsz, conf=args.yolo_conf, verbose=False)[
            0
        ]
        yb, yc, _ = boxes_of(ry)
        t1 = time.perf_counter()
        re_ = yoloe.predict(frame, imgsz=args.imgsz, conf=args.conf_low, verbose=False)[
            0
        ]
        eb, ec, ef = boxes_of(re_)
        t2 = time.perf_counter()
        if n > 0:  # 첫 프레임은 준비 시간이 섞여 뺀다
            t_yolo.append(t1 - t0)
            t_yoloe.append(t2 - t1)
        n += 1

        enames = [yoloe.names[c] for c in ec]
        ynames = [yolo.names[c] for c in yc]
        keep = np.array([f >= args.conf for f in ef], bool)
        for name, f in zip(enames, ef):
            dets_all[name] += 1
            dets[name] += f >= args.conf
        if len(eb) and len(yb):
            m = iou_matrix(eb, yb) >= IOU_OVERLAP
            for i, j in zip(*np.nonzero(m)):
                if keep[i]:
                    overlap[(enames[i], ynames[j])] += 1
        for b, name, f in zip(eb, enames, ef):
            c = crops[name]
            if len(c) < CROPS_PER_CLASS or f > c[-1][0]:
                c.append(
                    (f, ms, cv2.imencode(".jpg", crop(frame, b, 1.5))[1].tobytes())
                )
                c.sort(key=lambda x: -x[0])
                del c[CROPS_PER_CLASS:]

        if gt is not None:
            fno = round(ms * MEVA_FPS / 1000)
            items = gt.get(fno, [])
            if items:
                gb = np.array([b for _, _, b in items], np.float32)
                hit_e = (
                    (iou_matrix(gb, eb[keep]) >= IOU_GT).any(axis=1)
                    if keep.any()
                    else np.zeros(len(gb), bool)
                )
                ymask = np.array([nm not in YOLO_SKIP for nm in ynames], bool)
                hit_y = (
                    (iou_matrix(gb, yb[ymask]) >= IOU_GT).any(axis=1)
                    if ymask.any()
                    else np.zeros(len(gb), bool)
                )
                for (oid, kind, _), he, hy in zip(items, hit_e, hit_y):
                    o = gt_obj.setdefault(
                        oid, {"kind": kind, "frames": 0, "yoloe": 0, "yolo": 0}
                    )
                    o["frames"] += 1
                    o["yoloe"] += bool(he)
                    o["yolo"] += bool(hy)
    cap.release()

    for name, c in crops.items():
        d = crop_dir / name.replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        for f, ms, jpg in c:
            (d / f"{f:.2f}_{ms / 1000:07.1f}s.jpg").write_bytes(jpg)

    res = {
        "video": str(video),
        "frames": n,
        "ms_per_frame": {
            "yolo": round(1000 * float(np.mean(t_yolo)), 1) if t_yolo else None,
            "yoloe": round(1000 * float(np.mean(t_yoloe)), 1) if t_yoloe else None,
        },
        "yoloe_dets": dict(dets),
        "yoloe_dets_low": dict(dets_all),
        "overlap_with_yolo": {f"{a} = {b}": k for (a, b), k in overlap.most_common()},
        "gt_objects": {str(k): v for k, v in gt_obj.items()}
        if gt is not None
        else None,
    }
    return res


def summarize(results: list[dict]) -> None:
    ty = [r["ms_per_frame"]["yolo"] for r in results if r["ms_per_frame"]["yolo"]]
    te = [r["ms_per_frame"]["yoloe"] for r in results if r["ms_per_frame"]["yoloe"]]
    print("\n== 프레임당 시간(ms, 영상 평균의 평균)")
    print(f"YOLO26l {np.mean(ty):.1f} / YOLOE {np.mean(te):.1f}")
    dets, low, ov = Counter(), Counter(), Counter()
    for r in results:
        dets.update(r["yoloe_dets"])
        low.update(r["yoloe_dets_low"])
        ov.update(r["overlap_with_yolo"])
    print("\n== YOLOE 검출 수(기준 conf 이상 / 낮은 conf 이상)")
    for name in sorted(low, key=lambda x: -low[x]):
        print(f"{name:20s} {dets[name]:6d} / {low[name]:6d}")
    print("\n== YOLO 검출과 같은 자리(IoU 0.5 이상, 상위 15)")
    for k, v in ov.most_common(15):
        print(f"{k:40s} {v}")
    gts = [o for r in results if r["gt_objects"] for o in r["gt_objects"].values()]
    if gts:
        print(
            "\n== MEVA 정답 물체(bag, other)를 한 번이라도 잡은 비율 / 표본 단위 비율"
        )
        for kind in sorted(GT_KINDS):
            os_ = [o for o in gts if o["kind"] == kind and o["frames"] > 0]
            if not os_:
                continue
            fr = sum(o["frames"] for o in os_)

            def rate(k, os_=os_, fr=fr):
                obj = sum(o[k] > 0 for o in os_) / len(os_)
                return f"{obj:.0%} 물체, {sum(o[k] for o in os_) / fr:.0%} 표본"

            both = sum((o["yoloe"] > 0) or (o["yolo"] > 0) for o in os_) / len(os_)
            only_e = sum((o["yoloe"] > 0) and (o["yolo"] == 0) for o in os_)
            print(f"{kind}: 물체 {len(os_)}개, 표본 {fr}개")
            print(
                f"  YOLOE {rate('yoloe')} | YOLO26l {rate('yolo')} | 둘 중 하나 {both:.0%} 물체 | YOLOE만 {only_e}개"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--vocab", nargs="+", default=VOCAB)
    ap.add_argument("--yolo", default="weights/yolo26l.pt")
    ap.add_argument("--yoloe", default="weights/yoloe-26l-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--yolo-conf", type=float, default=0.25)  # sweep과 같다
    ap.add_argument("--conf", type=float, default=0.25)  # YOLOE 기준
    ap.add_argument("--conf-low", type=float, default=0.1)  # 낮은 기준도 함께 센다
    ap.add_argument("--sample-ms", type=float, default=500.0)
    ap.add_argument(
        "--minutes", type=float, default=0, help="앞에서 이만큼만(0이면 전체)"
    )
    ap.add_argument("--meva", type=Path, default=Path("/hdd/data/meva"))
    ap.add_argument("--out", type=Path, default=Path("outputs/yoloe_check"))
    args = ap.parse_args()

    from ultralytics import YOLO, YOLOE

    yolo = YOLO(args.yolo)
    yoloe = YOLOE(args.yoloe)
    yoloe.set_classes(args.vocab)
    ann_dir = args.meva / "annotations"
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for v in args.videos:
        t = time.time()
        r = check_video(v, yolo, yoloe, args, ann_dir if ann_dir.exists() else None)
        r["vocab"] = args.vocab
        (args.out / f"{video_key(v)}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1)
        )
        results.append(r)
        print(
            f"{video_key(v)}: {r['frames']}장, {time.time() - t:.0f}초, {r['ms_per_frame']}",
            flush=True,
        )
    summarize(results)


if __name__ == "__main__":
    main()
