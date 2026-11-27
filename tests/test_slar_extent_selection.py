import numpy as np
import pytest

from redsun_aht.plans.extent_selection import select_extent_tiles


@pytest.fixture
def scout(tmp_path):
    path = tmp_path / "scout.npz"
    coverage = np.ones((90, 120), dtype=bool)
    coverage[28, 66] = False
    protected = np.zeros_like(coverage)
    protected[25, 50] = True
    np.savez_compressed(
        path,
        version=1,
        stage_xy_to_scout_uv=[[1, 0, 0], [0, 1, 0]],
        tile_wh_px=[10, 10],
        placement_pad_px=1,
        coverage=coverage,
        protected=protected,
        focus_um=[4, -5],
        camera_roi="0,0,80,80",
        rotary_steps=[0, 1, 2],
    )
    return path


def test_only_covered_blank_non_sentinels_are_skipped(scout):
    offsets = tuple((i, 0, i * 20, 20) for i in range(5))
    result = select_extent_tiles(
        offsets,
        (0, 0, 4),
        "+Y",
        scout,
        -5,
        roi="0,0,80,80",
        rotary_steps=(0, 1, 2),
    )
    assert [row["reason"] for row in result["tiles"]] == [
        "strip_sentinel",
        "observed_blank",
        "sample_or_boundary",
        "unknown_coverage",
        "strip_sentinel",
    ]
    assert [row["index"] for row in result["tiles"] if row["selected"]] == [0, 2, 3, 4]


@pytest.mark.parametrize(
    ("zdt", "roi", "steps", "error"),
    [
        (-3, "0,0,80,80", (0, 1, 2), "focus differs"),
        (-5, "0,0,40,40", (0, 1, 2), "ROI or rotary targets differ"),
        (-5, "0,0,80,80", (0, 1, 3), "ROI or rotary targets differ"),
    ],
)
def test_scout_geometry_must_match(scout, zdt, roi, steps, error):
    with pytest.raises(ValueError, match=error):
        select_extent_tiles(
            ((0, 0, 0, 20),),
            (0, 0, 4),
            "+Y",
            scout,
            zdt,
            roi=roi,
            rotary_steps=steps,
        )
