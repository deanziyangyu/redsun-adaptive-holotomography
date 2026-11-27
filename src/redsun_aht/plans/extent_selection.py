"""Map a segmented scout into conservative XY extent tile decisions."""

from __future__ import annotations

import hashlib
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np


def select_extent_tiles(
    offsets,
    origin,
    direction,
    scout_path,
    zdt_um,
    *,
    roi,
    rotary_steps,
):
    """Return one decision per proposed tile, preserving strip sentinels.

    Scout coordinates map absolute LX4000 XY to the top left of a camera
    footprint on the reduced scout grid. An entire padded footprint must
    lie inside verified coverage and clear the dilated sample mask to skip.
    """
    path = Path(scout_path)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    with np.load(BytesIO(payload), allow_pickle=False) as scout:
        if int(scout["version"]) != 1:
            raise ValueError("Unsupported SLAR extent scout version")
        affine = np.asarray(scout["stage_xy_to_scout_uv"], dtype=float)
        width, height = np.asarray(scout["tile_wh_px"], dtype=float)
        pad = float(scout["placement_pad_px"])
        coverage = scout["coverage"]
        protected = scout["protected"]
        focus = np.asarray(scout["focus_um"], dtype=float)
        scout_roi = scout["camera_roi"].item()
        scout_rotary = scout["rotary_steps"]
    if (
        affine.shape != (2, 3)
        or not np.isfinite(affine).all()
        or abs(np.linalg.det(affine[:, :2])) < 1e-8
        or coverage.ndim != 2
        or protected.shape != coverage.shape
        or coverage.dtype != np.bool_
        or protected.dtype != np.bool_
        or not (coverage & protected).any()
        or not np.isfinite([width, height, pad]).all()
        or min(width, height) <= 0
        or pad < 0
        or focus.shape != (2,)
        or not np.isfinite(focus).all()
    ):
        raise ValueError("Invalid SLAR scout geometry, mask or focus")
    if (
        not np.isfinite(zdt_um)
        or abs(origin[2] - focus[0]) > 0.3
        or abs(zdt_um - focus[1]) > 1
    ):
        raise ValueError("Current LX4000 Z or ZDT focus differs from the SLAR scout")
    if roi != scout_roi or not np.array_equal(scout_rotary, rotary_steps):
        raise ValueError("Camera ROI or rotary targets differ from the SLAR scout")
    strip_axis = 1 if direction.endswith("Y") else 0
    strips = {}
    for index, tile in enumerate(offsets):
        strips.setdefault(tile[strip_axis], []).append(index)
    sentinels = {i for strip in strips.values() for i in (strip[0], strip[-1])}
    decisions = []
    for index, (col, row, dx, dy) in enumerate(offsets):
        u, v = affine @ [origin[0] + dx, origin[1] + dy, 1]
        left, top = np.floor([u - pad, v - pad]).astype(int)
        right, bottom = np.ceil([u + width + pad, v + height + pad]).astype(int)
        box = np.s_[top:bottom, left:right]
        in_scout = (
            0 <= top < bottom <= coverage.shape[0]
            and 0 <= left < right <= coverage.shape[1]
        )
        if index in sentinels:
            reason = "strip_sentinel"
        elif not in_scout or not coverage[box].all():
            reason = "unknown_coverage"
        elif protected[box].any():
            reason = "sample_or_boundary"
        else:
            reason = "observed_blank"
        decisions.append(
            {
                "index": index,
                "grid": [col, row],
                "selected": reason != "observed_blank",
                "reason": reason,
                "scout_box_xyxy": [int(left), int(top), int(right), int(bottom)],
            }
        )
    return {
        "scout_path": str(path.resolve()),
        "scout_sha256": digest,
        "counts": dict(Counter(row["reason"] for row in decisions)),
        "tiles": decisions,
    }
