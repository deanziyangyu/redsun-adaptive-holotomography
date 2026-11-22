"""Regression coverage for signed, composed off-axis previews."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bluesky import RunEngine
from redsun.presenter.plan_spec import create_plan_spec

from redsun_aht.plans.virtual_reorientation import (
    CALIBRATION_SCHEMA,
    preview_reorientation,
)
from redsun_aht.presenter.arh import ArhPresenter


def calibration() -> dict[str, Any]:
    return {
        "schema": CALIBRATION_SCHEMA,
        "calibration_id": "synthetic-offset",
        "reference_counts": {"yaw": 0, "pitch": 1, "roll": 1},
        "reference_controller_xyz_um": [100, 200, 30],
        "physical_xyz_per_controller_xyz": [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        "axis_lines": {
            "pitch": {
                "point_xyz_um": [0, 0, -400],
                "positive_direction_xyz": [1, 0, 0],
                "deg_per_count": 90,
                "max_abs_delta_counts": 2,
            },
            "roll": {
                "point_xyz_um": [0, 0, -560],
                "positive_direction_xyz": [0, 1, 0],
                "deg_per_count": 90,
                "max_abs_delta_counts": 2,
            },
        },
    }


def test_mixed_reorientation_holds_off_axis_point_in_controller_frame() -> None:
    result = preview_reorientation(calibration(), [20, 30, 0], {"pitch": 1, "roll": -1})
    target = result["waypoints"][-1]
    assert target["rotary_counts"] == {"yaw": 0, "pitch": 2, "roll": 0}
    # The roll rotation gives (-560,30,-540), then pitch gives (-560,140,-370).
    displacement = target["uncompensated_point_delta_xyz_um"]
    assert displacement == pytest.approx([-580, 110, -370])
    assert target["controller_xyz_um"] == pytest.approx([-480, 310, 400])
    assert result["waypoints"][0]["controller_delta_xyz_um"] == [0, 0, 0]
    rotation = target["reference_to_rotated_xyz"]["rotation"]
    assert np.allclose(rotation, [[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


def test_preview_rejects_missing_line_and_extrapolation() -> None:
    with pytest.raises(ValueError, match="calibrated yaw"):
        preview_reorientation(calibration(), [0, 0, 0], {"yaw": 1})
    with pytest.raises(ValueError, match="outside the calibrated count range"):
        preview_reorientation(calibration(), [0, 0, 0], {"roll": 3})


def test_registered_plan_emits_preview_without_device_messages(tmp_path: Path) -> None:
    source = tmp_path / "calibration.json"
    source.write_text(json.dumps(calibration()), encoding="utf-8")
    target = tmp_path / "preview.json"
    entry = ArhPresenter("arh").plan_map()["arh_virtual_reorientation"]
    assert len(create_plan_spec(entry["plan"], {}).parameters) == 8
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    docs = []
    messages = []
    engine.subscribe(lambda name, doc: docs.append((name, doc)))
    engine.msg_hook = lambda msg: messages.append(msg.command)
    plan = entry["plan"](str(source), str(target), 20, 30, 0, roll_delta_counts=1)
    result = engine(plan)
    assert result.plan_result == str(target)
    receipt = json.loads(target.read_text(encoding="utf-8"))
    assert receipt["motion_eligible"] is False
    assert docs[0][1]["calibration_sha256"] == receipt["calibration_sha256"]
    assert set(messages) == {"open_run", "clear_checkpoint", "close_run"}
