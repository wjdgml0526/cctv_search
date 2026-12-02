from pathlib import Path

import numpy as np
import pytest

from cctv.video import camera_key
from cctv.zones import (
    ZoneParams,
    background_frame,
    cell_names,
    cell_rect,
    cells_to_mask,
    draw_grid,
    draw_overlay,
    validate_zones,
    zone_schema,
)

P = ZoneParams()


def test_cell_names_rows_then_cols():
    names = cell_names(P)
    assert len(names) == 48
    assert names[:2] == ["A1", "A2"] and names[7] == "A8" and names[8] == "B1" and names[-1] == "F8"


def test_cell_rect_and_edges():
    assert cell_rect("A1", (1920, 1080), P) == (0, 0, 240, 180)
    assert cell_rect("F8", (1920, 1080), P) == (1680, 900, 1920, 1080)
    assert cell_rect("C4", (1920, 1072), P)[3] - cell_rect("C4", (1920, 1072), P)[1] in (178, 179)
    with pytest.raises(ValueError):
        cell_rect("G1", (1920, 1080), P)
    with pytest.raises(ValueError):
        cell_rect("A9", (1920, 1080), P)


def test_cells_to_mask():
    m = cells_to_mask(["A1", "B2"], (80, 60), P)
    assert m.shape == (60, 80)
    assert m[0:10, 0:10].all() and m[10:20, 10:20].all()
    assert m.sum() == 2 * 10 * 10 * 255


def test_validate_zones_drops_bad_cells_and_empty_and_renames():
    zones = [
        {"name": "통로", "desc": "d", "cells": ["B2", "A1", "Z9", "A1"]},
        {"name": "빈", "desc": "", "cells": ["Q1"]},
        {"name": "통로", "desc": "", "cells": ["C3"]},
    ]
    out = validate_zones(zones, P)
    assert out[0] == {"name": "통로", "desc": "d", "cells": ["A1", "B2"]}
    assert [z["name"] for z in out] == ["통로", "통로 2"]


def test_schema_limits_cells_to_grid():
    s = zone_schema(P)["properties"]["zones"]
    assert s["minItems"] == 3 and s["maxItems"] == 8
    assert s["items"]["properties"]["cells"]["items"]["enum"] == cell_names(P)


def test_background_median_removes_passerby_and_flags_gray():
    frames = [np.full((60, 80, 3), 50, np.uint8) for _ in range(5)]
    frames[2][10:20, 10:20] = 255  # 한 장에만 지나간 물체
    bg, gray = background_frame(frames, P)
    assert gray
    color = [np.dstack([np.full((60, 80), v, np.uint8) for v in (10, 100, 200)])] * 3
    _, gray2 = background_frame(color, P)
    assert not gray2
    # 흑백은 CLAHE가 들어가지만, 지나간 물체 자리는 주변과 같아야 한다
    assert abs(int(bg[15, 15, 0]) - int(bg[40, 40, 0])) <= 2


def test_background_rejects_mixed_sizes():
    with pytest.raises(ValueError):
        background_frame([np.zeros((60, 80, 3), np.uint8), np.zeros((50, 80, 3), np.uint8)], P)


def test_draw_grid_and_overlay_shapes():
    f = np.full((216, 384, 3), 80, np.uint8)
    assert draw_grid(f, P).shape == f.shape
    zones = [{"name": "통로", "desc": "사람이 지나간다", "cells": ["A1", "A2"]},
             {"name": "주차 칸", "desc": "차가 선다", "cells": ["A2", "B3"]}]
    o = draw_overlay(f, zones, P)
    assert o.shape[0] == 216 and o.shape[1] > 384


def test_camera_key(tmp_path):
    folder = tmp_path / "030000"
    folder.mkdir()
    v = folder / "CH02.avi"
    v.touch()
    v.with_suffix(".smi").write_text("x")
    assert camera_key(v) == "CH02"
    assert camera_key(Path("/x/2018-03-07.17-30-06.17-35-06.school.G339.r13.avi")) == "G339"
    assert camera_key(Path("/x/2018-03-15.15-45-07.15-50-07.hospital.G436.r13.avi")) == "G436"


def test_box_cells_overlap_and_clamp():
    from cctv.zones import box_cells

    assert box_cells((0, 0, 240, 180), (1920, 1080), P) == {"A1"}  # 경계에 닿기만 하면 넣지 않는다
    assert box_cells((230, 170, 250, 190), (1920, 1080), P) == {"A1", "A2", "B1", "B2"}
    assert box_cells((1900, 1070, 2000, 1200), (1920, 1080), P) == {"F8"}  # 화면 밖은 끝 칸으로


ZF = {
    "grid": [8, 6],
    "frame_size": [1920, 1080],
    "zones": [
        {"name": "통로", "desc": "사람이 지나간다", "cells": ["A1", "A2"]},
        {"name": "주차 칸", "desc": "차가 선다", "cells": ["F8"]},
    ],
}


def test_track_zones_from_any_box():
    from cctv.zones import track_zones

    boxes = [(0.0, 10, 10, 50, 50), (200.0, 1800, 1000, 1900, 1070)]
    assert track_zones(boxes, ZF) == {"통로", "주차 칸"}
    assert track_zones([(0.0, 900, 500, 950, 550)], ZF) == set()


class ChooseLLM:
    def __init__(self, answer):
        self.answer = answer

    def json(self, messages, schema, max_tokens=300):
        assert schema["properties"]["main"]["items"]["enum"] == ["통로", "주차 칸"]
        return self.answer


def test_choose_zones_drops_unknown_and_falls_back_to_all():
    from cctv.zones import choose_zones

    r = choose_zones(ChooseLLM({"main": ["주차 칸", "없는 곳"], "path": ["통로", "주차 칸"], "all": False, "reason": " r "}), "q", ZF)
    assert r == {"zones": ["주차 칸"], "path": ["통로"], "all": False, "reason": "r", "unsure": False}
    # 아무것도 못 고르면 전부 본다
    r = choose_zones(ChooseLLM({"main": [], "path": ["통로"], "all": False, "reason": ""}), "q", ZF)
    assert r["all"] and r["zones"] == ["통로", "주차 칸"] and r["path"] == []


def test_choose_zones_unsure_only_when_place_matters():
    from cctv.zones import choose_zones

    def c(**k):
        return choose_zones(ChooseLLM({"main": ["통로"], "path": [], "all": False, "reason": "", **k}), "q", ZF)["unsure"]

    assert c(place_matters=True, confident=False)
    assert c(place_matters=True, confident=True, all=True)  # 장소가 중요한데 전부를 골랐다
    assert not c(place_matters=True, confident=True)
    assert not c(place_matters=False, confident=False, all=True)


def test_confirm_zones_asks_only_when_unsure():
    from cctv.zones import confirm_zones

    base = {"zones": ["통로"], "all": False, "reason": "", "unsure": False}
    r = confirm_zones(base, "CAM", "q", ZF, Path("z"), lambda *a, **k: pytest.fail("물으면 안 된다"))
    assert r["by"] == "model"
    r = confirm_zones({**base, "path": ["주차 칸"], "unsure": True}, "CAM", "q", ZF, Path("z"), lambda *a, **k: [1])
    assert r["zones"] == ["주차 칸"] and r["by"] == "human" and not r["all"] and r["path"] == []


def test_zone_tier_overlap_first_only_for_human():
    from cctv.zones import zone_tier

    zf = {**ZF, "zones": [{"name": "a", "desc": "", "cells": ["A1", "A2"]}, {"name": "b", "desc": "", "cells": ["A2", "A3"]}]}
    both, one, out = [(0, 250, 10, 300, 50)], [(0, 10, 10, 50, 50)], [(0, 1800, 1000, 1900, 1070)]
    h = {"zones": ["a", "b"], "all": False, "by": "human"}
    assert [zone_tier(x, zf, h) for x in (both, one, out)] == [0, 1, 3]
    assert zone_tier(both, zf, {**h, "by": "model"}) == 1
    assert zone_tier(out, zf, {**h, "all": True}) == 1
    p = {"zones": ["a"], "path": ["b"], "all": False, "by": "model"}
    b_only = [(0, 490, 10, 560, 50)]
    assert [zone_tier(x, zf, p) for x in (one, b_only, out)] == [1, 2, 3]
