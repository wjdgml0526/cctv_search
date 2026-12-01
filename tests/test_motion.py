import cv2
import numpy as np

from cctv.motion import (
    MotionParams,
    detect_motion,
    load_motion,
    merge_segments,
    save_motion,
)


def test_merge_empty():
    assert merge_segments([], 2000, 500, 10000) == []


def test_merge_joins_close_and_splits_far():
    times = [1000, 1200, 2500, 9000]
    # 간격 2000 이하(1000→1200→2500)는 합치고, 6500 떨어진 9000은 따로
    assert merge_segments(times, 2000, 0, 20000) == [(1000, 2500), (9000, 9000)]


def test_merge_pad_clips_and_rejoins():
    # 여유를 붙이면 겹치는 두 구간은 다시 합친다. 0과 끝을 넘지 않는다
    assert merge_segments([100, 3000], 1000, 1500, 3500) == [(0.0, 3500)]


FPS, W, H = 15, 320, 180
PARAMS = MotionParams(size=(W, H), merge_gap_s=2, pad_s=1, warmup_s=5)


def write_video(path, edit, seconds=40):
    """무늬 있는 고정 배경에 edit(frame, t)로 변화를 준 합성 영상을 만든다."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    rng = np.random.default_rng(0)
    base = rng.integers(30, 80, (H, W, 3)).astype(np.float32)
    for i in range(FPS * seconds):
        frame = base + rng.normal(0, 1, base.shape)
        edit(frame, i / FPS)
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
    writer.release()


def test_detect_motion_on_synthetic_video(tmp_path):
    def edit(frame, t):
        if 20 <= t < 22:  # 20~22초에 밝은 사각형이 지나간다
            x = int((t - 20) / 2 * (W - 40))
            frame[60:120, x : x + 40] = 200

    path = tmp_path / "pass.avi"
    write_video(path, edit)
    result = detect_motion(path, PARAMS)

    assert len(result.segments) == 1
    start, end = result.segments[0]
    assert 18_500 <= start <= 20_500
    assert 21_500 <= end <= 23_500
    assert result.heatmap.shape == (H, W)


def test_light_change_is_ignored(tmp_path):
    # 센서등처럼 한 부분만 1.2초 밝기가 바뀐다. 무늬는 그대로라 움직임이 아니다.
    # 어두워지는 쪽은 MOG2 그림자 감지가 먼저 걸러 버려서, NCC를 시험하려고 밝아지게 한다
    def edit(frame, t):
        if 20 <= t < 21.2:
            frame[20:140, 40:200] *= 1.4

    path = tmp_path / "light.avi"
    write_video(path, edit)
    result = detect_motion(path, PARAMS)
    assert result.segments == []
    # 버리지 않고 빛 변화 박스로 남긴다(헤드라이트·깜빡이를 놓치지 않으려고)
    assert result.light_boxes and all(19_500 <= ms <= 21_500 for ms in result.light_boxes)
    assert result.frame_size == (W, H)


def test_save_and_load_motion(tmp_path):
    def edit(frame, t):
        if 20 <= t < 22:
            x = int((t - 20) / 2 * (W - 40))
            frame[60:120, x : x + 40] = 200

    path = tmp_path / "pass.avi"
    write_video(path, edit)
    result = detect_motion(path, PARAMS)
    save_motion(tmp_path / "m.json", result, PARAMS, str(path))
    d = load_motion(tmp_path / "m.json")
    assert d["segments"] == [list(s) for s in result.segments]
    assert len(d["boxes"]) == len(result.boxes) and d["frame_size"] == [W, H]


def test_single_sample_blip_is_ignored(tmp_path):
    # 한 프레임(1/15초)만 나타난 잡티는 연속 조건에 걸려 버린다
    def edit(frame, t):
        if abs(t - 20.0) < 1e-6:
            frame[60:100, 100:140] = 200

    path = tmp_path / "blip.avi"
    write_video(path, edit)
    assert detect_motion(path, PARAMS).segments == []
