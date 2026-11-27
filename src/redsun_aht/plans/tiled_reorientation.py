"""Lay out a serpentine specimen grid for reviewed reorientation."""

import numpy as np
from bluesky.utils import MsgGenerator

from redsun_aht.plans.reorientation_acquisition import (
    _integer,
    build_acquisition_preview,
    reorientation_capture_plan,
    save_acquisition_preview,
)
from redsun_aht.plans.virtual_reorientation import _array

RECIPE = "redsun.arh.tiled-reorientation.recipe.v1"


def build_tiled_preview(calibration: dict, recipe: dict) -> dict:
    """Resolve serpentine tile centers from the measured reference grid."""
    if recipe.get("schema") != RECIPE:
        raise ValueError("Unsupported tiled reorientation recipe")
    rows = _integer(recipe.get("rows", 3), 1, 9, "rows")
    columns = _integer(recipe.get("columns", 3), 1, 9, "columns")
    pitch = _array(recipe["pitch_xy_um"], (2,), "XY pitch")
    if np.any(pitch <= 0):
        raise ValueError("Tile pitch must be positive")
    zero = _array(recipe["grid_reference_xyz_um"], (3,), "grid reference XY and ZDT")
    slope = _array(recipe.get("focus_slope_um_per_um", [0, 0]), (2,), "focus slope")
    anchor_grid = recipe.get("anchor_grid", [0, 0])
    if len(anchor_grid) != 2:
        raise ValueError("anchor_grid requires row and column")
    anchor_grid = [
        _integer(n, 0, bound - 1, "anchor_grid")
        for n, bound in zip(anchor_grid, (rows, columns), strict=True)
    ]
    fields = []
    for row in range(rows):
        order = range(columns) if row % 2 == 0 else reversed(range(columns))
        for column in order:
            offset = (np.array([row, column]) - anchor_grid) * pitch
            fields.append(
                (
                    f"tile-{row}{column}",
                    [row, column],
                    zero + np.r_[offset, offset @ slope],
                )
            )
    return build_acquisition_preview(calibration, recipe, zero, anchor_grid, fields)


def tiled_reorientation_preview_plan(
    calibration_path: str, recipe_path: str, output_path: str
) -> MsgGenerator[str]:
    """Save specimen-fixed tile targets for the external ARH simulator."""
    return (
        yield from save_acquisition_preview(
            calibration_path,
            recipe_path,
            output_path,
            build_tiled_preview,
            "arh_preview_tiled_reorientation",
        )
    )


def tiled_reorientation_capture_plan(
    stage,
    camera,
    mcu,
    light,
    wheel,
    preview_path: str,
    simulator_review_path: str,
    output_dir: str,
    confirm_exclusive_camera: bool,
    *,
    workcell_photo=None,
) -> MsgGenerator[str]:
    """Acquire an externally reviewed tiled grid."""
    return (
        yield from reorientation_capture_plan(
            stage,
            camera,
            mcu,
            light,
            wheel,
            preview_path,
            simulator_review_path,
            output_dir,
            confirm_exclusive_camera,
            plan_name="arh_acquire_tiled_reorientation",
            workcell_photo=workcell_photo,
        )
    )
