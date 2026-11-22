"""Preview rotary reorientation around a point in a calibrated reference pose."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp
from bluesky.utils import MsgGenerator  # noqa: TC002 - introspected by Redsun

if TYPE_CHECKING:
    from numpy.typing import NDArray

AXES = ("yaw", "pitch", "roll")  # Parent to child, with lines in the reference frame.
CALIBRATION_SCHEMA = "redsun.arh.virtual_reorientation.calibration.v1"


def _array(value: Any, shape: tuple[int, ...], name: str) -> NDArray[np.float64]:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return result


def _axis_rotation(
    direction: NDArray[np.float64],
    angle_deg: float,
) -> NDArray[np.float64]:
    x, y, z = direction
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.deg2rad(angle_deg)
    result = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
    return np.asarray(result, dtype=np.float64)


def preview_reorientation(
    calibration: dict[str, Any],
    point_xyz_um: Any,
    delta_counts: dict[str, int],
) -> dict[str, Any]:
    """Predict absolute controller targets, holding a point fixed in physical XYZ.

    Axis vectors point in the positive controller count direction. Axis lines
    and the point use one physical XYZ frame at the calibrated reference pose.
    The prismatic matrix maps additive controller XYZ changes to physical
    specimen XYZ changes in the same frame. Focus uses the sample-moving ZDT.
    """
    if calibration.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError("Unsupported virtual reorientation calibration schema")
    calibration_id = calibration["calibration_id"]
    if not isinstance(calibration_id, str) or not calibration_id.strip():
        raise ValueError("A calibration ID is required")
    counts = calibration["reference_counts"]
    if set(counts) != set(AXES) or any(type(v) is not int for v in counts.values()):
        raise ValueError("Reference must give integer counts for yaw, pitch, and roll")
    if set(delta_counts) - set(AXES) or any(
        type(value) is not int for value in delta_counts.values()
    ):
        raise ValueError("Rotary offsets must be integer counts on the ARH axes")
    origin = _array(calibration["reference_controller_xyz_um"], (3,), "controller XYZ")
    point = _array(point_xyz_um, (3,), "specimen point")
    motion = _array(
        calibration["physical_xyz_per_controller_xyz"],
        (3, 3),
        "prismatic map",
    )
    condition = np.linalg.cond(motion)
    if not np.isfinite(condition) or condition > 1e6:
        raise ValueError("Prismatic map is singular or ill-conditioned")

    active = []
    for axis in AXES:
        offset = delta_counts.get(axis, 0)
        if not offset:
            continue
        line = calibration["axis_lines"].get(axis)
        if line is None:
            raise ValueError(f"A calibrated {axis} line is required")
        limit = line["max_abs_delta_counts"]
        if type(limit) is not int or not 1 <= abs(offset) <= limit:
            raise ValueError(f"Requested {axis} is outside the calibrated count range")
        pivot = _array(line["point_xyz_um"], (3,), f"{axis} pivot")
        direction = _array(line["positive_direction_xyz"], (3,), f"{axis} direction")
        rate = float(line["deg_per_count"])
        if not np.isclose(np.linalg.norm(direction), 1) or not (0 < rate < np.inf):
            raise ValueError(
                f"{axis} requires a unit direction and finite positive scale"
            )
        active.append((axis, offset, pivot, direction, rate))

    steps = max((abs(offset) for _, offset, *_ in active), default=0)
    waypoints = []
    for fraction in np.linspace(0, 1, steps + 1):
        targets = dict(counts)
        rotation = np.eye(3)
        shift = np.zeros(3)
        for axis, offset, pivot, direction, rate in active:
            delta = round(offset * fraction)
            around = _axis_rotation(direction, delta * rate)
            shift += rotation @ (pivot - around @ pivot)
            rotation = rotation @ around
            targets[axis] += delta
        displacement = rotation @ point + shift - point
        compensation = np.linalg.solve(motion, -displacement)
        waypoints.append(
            {
                "rotary_counts": targets,
                "controller_xyz_um": (origin + compensation).tolist(),
                "controller_delta_xyz_um": compensation.tolist(),
                "uncompensated_point_delta_xyz_um": displacement.tolist(),
                "reference_to_rotated_xyz": {
                    "rotation": rotation.tolist(),
                    "translation_um": shift.tolist(),
                },
            }
        )
    return {
        "schema": "redsun.arh.virtual_reorientation.preview.v1",
        "calibration_id": calibration_id,
        "motion_eligible": False,
        "point_xyz_um": point.tolist(),
        "reference_counts": counts,
        "reference_controller_xyz_um": origin.tolist(),
        "waypoints": waypoints,
    }


def virtual_reorientation_plan(
    calibration_path: str,
    output_path: str,
    point_x_um: float,
    point_y_um: float,
    point_z_um: float,
    roll_delta_counts: int = 0,
    pitch_delta_counts: int = 0,
    yaw_delta_counts: int = 0,
) -> MsgGenerator[str]:
    """Write a waypoint preview and emit the provenance in a Bluesky run."""
    raw = Path(calibration_path).read_bytes()
    receipt = preview_reorientation(
        json.loads(raw),
        [point_x_um, point_y_um, point_z_um],
        {
            "yaw": yaw_delta_counts,
            "pitch": pitch_delta_counts,
            "roll": roll_delta_counts,
        },
    )
    checksum = hashlib.sha256(raw).hexdigest()
    receipt["calibration_sha256"] = checksum
    path = Path(output_path).resolve()

    def write_preview() -> MsgGenerator[None]:
        yield from bps.clear_checkpoint()
        with path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")

    yield from bpp.run_wrapper(
        write_preview(),
        md={  # type: ignore[no-untyped-call]
            "plan_name": "arh_virtual_reorientation",
            "preview_path": str(path),
            "calibration_id": receipt["calibration_id"],
            "calibration_sha256": checksum,
            "motion_eligible": False,
        },
    )
    return str(path)
