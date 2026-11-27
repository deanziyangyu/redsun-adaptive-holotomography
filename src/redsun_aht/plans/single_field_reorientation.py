"""Preview and acquire one specimen field across virtual reorientation views."""

from bluesky.utils import MsgGenerator

from redsun_aht.plans.reorientation_acquisition import (
    build_acquisition_preview,
    reorientation_capture_plan,
    save_acquisition_preview,
)
from redsun_aht.plans.virtual_reorientation import _array

RECIPE = "redsun.arh.single-field-reorientation.recipe.v1"


def build_single_field_preview(calibration: dict, recipe: dict) -> dict:
    """Resolve a field from its measured controller position at reference counts."""
    if recipe.get("schema") != RECIPE:
        raise ValueError("Unsupported single-field reorientation recipe")
    zero = _array(recipe["field_reference_xyz_um"], (3,), "field reference XY and ZDT")
    index = [0, 0]
    preview = build_acquisition_preview(
        calibration, recipe, zero, index, [("field", index, zero)], single_field=True
    )
    preview["layout"] = "single_field"
    return preview


def single_field_reorientation_preview_plan(
    calibration_path: str, recipe_path: str, output_path: str
) -> MsgGenerator[str]:
    """Save reviewed-path inputs for one field without a grid recipe."""
    return (
        yield from save_acquisition_preview(
            calibration_path,
            recipe_path,
            output_path,
            build_single_field_preview,
            "arh_preview_single_field_reorientation",
        )
    )


def single_field_reorientation_capture_plan(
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
    """Acquire one field at each requested, reviewed pose."""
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
            plan_name="arh_acquire_single_field_reorientation",
            single_field=True,
            workcell_photo=workcell_photo,
        )
    )
