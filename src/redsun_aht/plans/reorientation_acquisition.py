"""Build and execute reviewed virtual reorientation acquisitions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from secrets import randbelow
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp

from redsun_aht.device.unified_mcu import AngularStack
from redsun_aht.plans.dpct import _bounded_call
from redsun_aht.plans.virtual_reorientation import AXES, _array, preview_reorientation

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from bluesky.utils import MsgGenerator

# Keep the existing wire format for the simulator, viewer and SLAR replay.
PREVIEW = "redsun.arh.tiled-reorientation.preview.v1"
REVIEW = "redsun.arh.tiled-reorientation.review.v1"
CAPTURE = "redsun.arh.tiled-reorientation.capture.v1"
PATTERNS = (5, 1, 2, 3, 4)
FILTER_SLOT = 6
AXIS_ORDER = ("roll", "pitch", "yaw")


def _integer(value: Any, low: int, high: int, name: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def _targets(center: int, count: int, step: int) -> list[int]:
    return [center + (i - count // 2) * step for i in range(count)]


def _route(current, endpoint):
    position = np.asarray(current, float).copy()
    for axis in range(2):
        distance = endpoint[axis] - position[axis]
        segments = math.ceil(abs(distance) / 200)
        for value in np.linspace(position[axis], endpoint[axis], segments + 1)[1:]:
            position[axis] = value
            yield position.tolist()


def _rotary_commands(reference, end, takeup):
    outbound, inbound = [], []
    for axis in AXES:
        start, stop = reference[axis], end[axis]
        flank = takeup[axis]["flank"]
        if stop == start:
            continue
        if np.sign(stop - start) != flank:
            outbound.append([axis, stop - flank])
        outbound.append([axis, stop])
        restore = [[axis, start]]
        if np.sign(start - stop) != flank:
            restore.insert(0, [axis, start - flank])
        inbound[:0] = restore
    return outbound, inbound


def build_acquisition_preview(
    calibration: dict,
    recipe: dict,
    zero: np.ndarray,
    anchor_grid: list[int],
    fields: Sequence[tuple[str, list[int], np.ndarray]],
    *,
    single_field: bool = False,
) -> dict:
    """Resolve XYZ, rotary and ZDT envelopes for supplied reference fields."""
    point = _array(recipe["calibrated_point_xyz_um"], (3,), "calibrated specimen point")
    controller_reference = _array(
        calibration["reference_controller_xyz_um"], (3,), "calibration origin"
    )
    motion = _array(
        calibration["physical_xyz_per_controller_xyz"], (3, 3), "physical prismatic map"
    )
    anchor = _array(recipe["transfer_lx4000_xyz_um"], (3,), "transfer LX4000 XYZ")
    scale = float(recipe["zdt_um_per_tenth"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("A positive ZDT controller scale is required")
    origin = _integer(recipe["transfer_zdt_tenths"], -3595, 3595, "transfer ZDT")
    jacobian = None
    if not single_field or "stage_xy_to_image_uv_px_per_um" in recipe:
        mapping = _array(
            recipe["stage_xy_to_image_uv_px_per_um"], (2, 2), "stage-to-image Jacobian"
        )
        if np.linalg.cond(mapping) > 100:
            raise ValueError("The stage-to-image Jacobian is ill-conditioned")
        jacobian = mapping.tolist()
    roi = recipe["camera_roi_yx"]
    if len(roi) != 2:
        raise ValueError("camera_roi_yx requires height and width")
    roi = [_integer(n, 16, 16384, "camera ROI dimension") for n in roi]
    roi_origin = recipe.get("camera_roi_xy_origin", [0, 0])
    if len(roi_origin) != 2:
        raise ValueError("camera_roi_xy_origin requires X and Y")
    roi_origin = [_integer(n, 0, 16384, "camera ROI origin") for n in roi_origin]
    takeup = recipe["rotary_takeup"]
    if set(takeup) != set(AXIS_ORDER):
        raise ValueError("A take-up witness is required for roll, pitch and yaw")
    for entry in takeup.values():
        if set(entry) != {"steps", "reference", "flank"}:
            raise ValueError("Rotary take-up requires steps, reference and flank")
        _integer(entry["steps"], 0, 2047, "rotary take-up steps")
        if any(
            type(entry[key]) is not int or abs(entry[key]) != 1
            for key in ("reference", "flank")
        ):
            raise ValueError("Rotary flanks must be signed unit directions")
    backlash = _array(recipe["maximum_xy_backlash_um"], (2,), "XY backlash")
    if np.any(backlash < 0):
        raise ValueError("XY backlash must be nonnegative")
    allow_override = recipe.get("allow_reviewed_xy_override", False)
    if type(allow_override) is not bool:
        raise ValueError("allow_reviewed_xy_override must be boolean")
    exposure = float(recipe["exposure_ms"])
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("A positive camera exposure is required")
    excitation = _integer(recipe.get("excitation_pct", 100), 1, 100, "excitation")
    intensity = _integer(
        recipe.get("dpc_panel_intensity", 8), 1, 255, "DPC panel intensity"
    )
    views, seen = [], set()
    reference_counts = calibration["reference_counts"]
    for view in recipe["views"]:
        identifier = view["id"]
        if (
            not isinstance(identifier, str)
            or not identifier
            or any(
                c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in identifier
            )
            or identifier in seen
        ):
            raise ValueError("Use unique lowercase view IDs")
        seen.add(identifier)
        delta = view["delta_counts"]
        if not single_field and delta.get("yaw", 0):
            raise ValueError("The tiled pilot holds yaw fixed")
        if not single_field and not views and any(delta.values()):
            raise ValueError("The first view must be the calibrated zero pose")
        count = _integer(
            view.get("planes", 1 if single_field else 21),
            1 if single_field else 3,
            31,
            "planes",
        )
        if count % 2 != 1:
            raise ValueError("Use an odd number of science planes")
        step = _integer(
            view.get("z_step_tenths", 0) if count == 1 else view["z_step_tenths"],
            0 if count == 1 else 1,
            3600,
            "Z step",
        )
        scout_step = _integer(
            view.get("scout_step_tenths", 0 if count == 1 else 12),
            0,
            3600,
            "scout step",
        )
        predicted = _array(
            view.get("controller_correction_xyz_um", [0, 0, 0]),
            (3,),
            "optical center correction",
        )
        tiles = []
        current = anchor[:2]
        for field_id, grid_index, zero_xyz in fields:
            center_point = point - motion @ (zero_xyz - controller_reference)
            fk = preview_reorientation(calibration, center_point, delta)["waypoints"][
                -1
            ]
            stage_xyz = zero_xyz + fk["controller_delta_xyz_um"] + predicted
            center = round(stage_xyz[2] / scale)
            science = _targets(center, count, step)
            scout = _targets(center, 7, scout_step) if scout_step else []
            shift_range = 3 * scout_step
            lower, upper = (
                min(origin, science[0] - shift_range) - 5,
                max(origin, science[-1] + shift_range) + 5,
            )
            AngularStack(1, science[0], step, count, lower, upper)
            tiles.append(
                dict(
                    id=field_id,
                    grid=grid_index,
                    specimen_center_xyz_um=center_point.tolist(),
                    predicted_controller_xyz_um=stage_xyz.tolist(),
                    xy_route_um=list(_route(current, stage_xyz[:2])),
                    zdt_targets=science,
                    scout_targets=scout,
                    zdt_window=[lower, upper],
                )
            )
            current = stage_xyz[:2]
        outbound, inbound = _rotary_commands(
            reference_counts, fk["rotary_counts"], takeup
        )
        views.append(
            dict(
                id=identifier,
                rotation_reference_to_view=fk["reference_to_rotated_xyz"]["rotation"],
                rotary_targets=fk["rotary_counts"],
                enter_rotary=outbound,
                return_rotary=inbound,
                tiles=tiles,
                return_xy_route_um=list(_route(current, anchor[:2])),
            )
        )
    if not views:
        raise ValueError("At least one view is required")
    return dict(
        schema=PREVIEW,
        views=views,
        calibration_id=calibration["calibration_id"],
        transfer_lx4000_xyz_um=anchor.tolist(),
        transfer_zdt_tenths=origin,
        zdt_um_per_tenth=scale,
        grid_reference_xyz_um=zero.tolist(),
        anchor_grid=anchor_grid,
        reference_counts=reference_counts,
        stage_xy_to_image_uv_px_per_um=jacobian,
        camera_roi_yx=roi,
        camera_roi_xy_origin=roi_origin,
        exposure_ms=exposure,
        rotary_takeup=takeup,
        maximum_xy_backlash_um=backlash.tolist(),
        allow_reviewed_xy_override=allow_override,
        optics=dict(
            channel="470_cyan",
            excitation_pct=excitation,
            filter="518BP32",
            filter_slot=FILTER_SLOT,
            dpc_panel_intensity=intensity,
            channel_order=[
                "470_cyan",
                "dpc_group_1",
                "dpc_group_2",
                "dpc_group_3",
                "dpc_group_4",
            ],
        ),
    )


def _load_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _save(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.025)


def save_acquisition_preview(
    calibration_path: str,
    recipe_path: str,
    output_path: str,
    build_preview: Callable[[dict, dict], dict],
    plan_name: str,
) -> MsgGenerator[str]:
    """Write a hashed preview for the external ARH simulator."""
    calibration, calibration_hash = _load_json(calibration_path)
    recipe, recipe_hash = _load_json(recipe_path)
    preview = build_preview(calibration, recipe)
    preview.update(calibration_sha256=calibration_hash, recipe_sha256=recipe_hash)
    path = Path(output_path).resolve()

    def write_preview():
        yield from bps.clear_checkpoint()
        with path.open("x", encoding="utf-8") as stream:
            json.dump(preview, stream, indent=2, allow_nan=False)
            stream.write("\n")

    yield from bpp.run_wrapper(
        write_preview(),
        md={
            "plan_name": plan_name,
            "preview_path": str(path),
            "calibration_sha256": calibration_hash,
        },
    )
    return str(path)


def reviewed_preview(preview_path, simulator_review_path):
    """Load the motion preview and check it against its simulator review."""
    preview, digest = _load_json(preview_path)
    review, _ = _load_json(simulator_review_path)
    view_ids = {view["id"] for view in preview["views"]}
    covered = review.get("view_query_counts", {})
    if (
        preview.get("schema") != PREVIEW
        or review.get("schema") != REVIEW
        or review.get("preview_sha256") != digest
        or review.get("collision_free") is not True
        or set(covered) != view_ids
        or any(type(n) is not int or n <= 0 for n in covered.values())
    ):
        raise ValueError(
            "The simulator review must clear every view of this exact preview"
        )
    return preview, digest, review


def _focus_shift(frames, scout, center):
    import cv2

    scores = []
    for frame in frames[:, 0]:
        view = frame[
            frame.shape[0] // 8 : -frame.shape[0] // 8 : 2,
            frame.shape[1] // 8 : -frame.shape[1] // 8 : 2,
        ].astype(np.float32)
        band = cv2.GaussianBlur(view, (0, 0), 1.7) - cv2.GaussianBlur(view, (0, 0), 7)
        scores.append(float(np.percentile(band, 99.5)))
    best = int(np.argmax(scores))
    bracketed = (
        0 < best < len(scores) - 1
        and scores[best] > 6
        and scores[best] >= 1.07 * np.median(scores)
    )
    return (scout[best] - center if bracketed else 0), scores, bool(bracketed)


async def _shot_status(mcu, run_id, index, state):
    async with asyncio.timeout(12):
        while True:
            await mcu.zdt_status_request.set(run_id, timeout=5)
            data = json.loads(await mcu.zdt_status.get_value(cached=False))
            if data.get("run_id") != run_id or data.get("edges") != index:
                raise RuntimeError("Due reported an unexpected run or shot index")
            if data["state"] == state:
                return data
            if data["state"] != "active":
                raise RuntimeError(
                    f"Due reported {data['state']} while awaiting {state}"
                )
            await asyncio.sleep(0.04)


async def _snap(camera, light, open_shutter, previous, shape):
    try:
        if open_shutter:
            await light.shutter_open.set(True, timeout=5)
        await camera.snap_request.set(True, timeout=12)
    finally:
        if open_shutter:
            await light.shutter_open.set(False, timeout=5)
    count, value = await asyncio.gather(
        camera.frame_count.get_value(cached=False),
        camera.buffer.get_value(cached=False),
    )
    pixels = np.asarray(value)
    if (
        count != previous + 1
        or pixels.shape != tuple(shape)
        or pixels.dtype != np.uint16
    ):
        raise RuntimeError("Unexpected camera frame count, shape or dtype")
    return count, pixels


async def _shots(
    mcu, camera, light, targets, window, patterns, intensity, shape, *, dark=False
):
    run = 1 + randbelow(999_999_999)
    definition = dict(
        run_id=run,
        first=targets[0],
        step=targets[1] - targets[0] if len(targets) > 1 else 0,
        count=len(targets),
        lower=window[0],
        upper=window[1],
    )
    AngularStack(**definition)
    frames = np.empty((len(targets), len(patterns), *shape), dtype=np.uint16)
    last = await camera.frame_count.get_value(cached=False)
    evidence = []
    try:
        await mcu.zdt_start.set(
            json.dumps(
                dict(
                    definition,
                    backend="shots",
                    camera_ready=True,
                    software=True,
                    shot_patterns=list(patterns),
                    shot_panel_intensity=intensity,
                )
            ),
            timeout=10,
        )
        for plane, target in enumerate(targets):
            for col, group in enumerate(patterns):
                shot = plane * len(patterns) + col
                status = await _shot_status(mcu, run, shot, "waiting_capture")
                actual = status["actual_tenths"]
                if (status["plane"], status["pattern"], status["target_tenths"]) != (
                    plane,
                    group,
                    target,
                ) or not window[0] <= actual <= window[1]:
                    raise RuntimeError(
                        "Due shot metadata is outside the reviewed acquisition"
                    )
                if col == 0:
                    await asyncio.sleep(0.23)
                    evidence.append(
                        dict(
                            target_tenths=target,
                            actual_tenths=actual,
                            encoder=status["encoder"],
                            settled_ms=status["settled_ms"],
                            camera_counts=[],
                        )
                    )
                last, frames[plane, col] = await _snap(
                    camera, light, group == 5 and not dark, last, shape
                )
                evidence[-1]["camera_counts"].append(last)
                await mcu.zdt_captured.set(f"{run} {shot}", timeout=5)
        await _shot_status(mcu, run, len(targets) * len(patterns), "complete")
    except BaseException as error:
        try:
            await mcu.zdt_abort.set(run, timeout=5)
        except Exception as cleanup:
            error.add_note(f"Due SHOT abort could not be confirmed: {cleanup}")
        raise
    return frames, evidence


class _TileReading:
    name = "tiled_reorientation_tile"

    def update(self, view, tile, filename):
        self.values = dict(view_id=view, tile_id=tile, tile_path=filename)

    def read(self):
        return {
            key: dict(value=value, timestamp=time.time())
            for key, value in self.values.items()
        }

    def describe(self):
        return {
            key: dict(source="ARH:tiled-reorientation", dtype="string", shape=[])
            for key in self.values
        }


async def _xyz(stage):
    return np.array(
        await asyncio.gather(
            *(stage.axis[axis].position.get_value(cached=False) for axis in "xyz")
        )
    )


async def _witness(mcu, command="read"):
    await mcu.rotary_witness_request.set(command, timeout=12)
    return json.loads(await mcu.rotary_witness.get_value(cached=False))


def _validate_rotary(before, takeup, counts):
    if before["steps"] != counts or before["takeup"] != takeup:
        raise RuntimeError(
            "Rotary counts or take-up flank differ from the reviewed pose"
        )


async def _rotate(mcu, commands, reference, takeup):
    counts = dict(reference)
    flanks = {axis: dict(value) for axis, value in takeup.items()}
    states = []
    for axis, target in commands:
        state = await _witness(mcu, f"{axis}={target}")
        if target != counts[axis]:
            flanks[axis]["flank"] = 1 if target > counts[axis] else -1
        counts[axis] = target
        _validate_rotary(state, flanks, counts)
        states.append(state)
    return states


async def _follow_xy(stage, route, fixed_f):
    before = await _xyz(stage)
    if not np.isfinite(before).all() or abs(before[2] - fixed_f) > 0.25:
        raise RuntimeError("Fixed-F readback changed before the reviewed XY route")
    for point in route:
        target = np.asarray(point)
        changed = np.flatnonzero(abs(target - before[:2]) > 0.8)
        if len(changed) > 1 or np.linalg.norm(target - before[:2]) > 201.5:
            raise RuntimeError(
                "Motion would depart from the reviewed single-axis XY route"
            )
        if len(changed):
            axis = int(changed[0])
            # The ASI service verifies this axis write and applies the current
            # bounds policy, including an explicitly reviewed override.
            await stage.axis["xy"[axis]].position.set(float(target[axis]), timeout=25)
        after = await _xyz(stage)
        if (
            not np.isfinite(after).all()
            or np.max(abs(after[:2] - target)) > 0.8
            or abs(after[2] - fixed_f) > 0.25
        ):
            raise RuntimeError(
                "XY or fixed-F readback did not verify the reviewed waypoint"
            )
        before = after
    return before.tolist()


def _write_stack(path, images, axes):
    temp = path.with_suffix(".partial.tif")
    tifffile.imwrite(temp, images, photometric="minisblack", metadata={"axes": axes})
    temp.replace(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reorientation_capture_plan(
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
    plan_name: str,
    single_field: bool = False,
    workcell_photo=None,
    layout=None,
    dpc_field=None,
    capture_metadata=None,
) -> MsgGenerator[str]:
    """Acquire the exact reviewed fields through the app's single Due service."""
    if confirm_exclusive_camera is not True:
        raise ValueError(
            "Confirm the camera is reserved for the reviewed reorientation acquisition"
        )
    preview, digest, review = reviewed_preview(preview_path, simulator_review_path)
    expected_layout = "single_field" if single_field else layout
    if preview.get("layout") != expected_layout:
        raise ValueError(
            "Select the acquisition plan that matches the reviewed preview layout"
        )
    if single_field and any(len(view["tiles"]) != 1 for view in preview["views"]):
        raise ValueError("A single-field preview requires exactly one field per view")
    output = Path(output_dir).resolve()
    anchor = np.asarray(preview["transfer_lx4000_xyz_um"])
    origin = preview["transfer_zdt_tenths"]
    scale = preview["zdt_um_per_tenth"]
    counts = preview["reference_counts"]
    takeup = preview["rotary_takeup"]
    optics = preview["optics"]
    shape = preview["camera_roi_yx"]
    intensity = optics["dpc_panel_intensity"]
    state = dict(
        schema=CAPTURE,
        status="incomplete",
        preview_sha256=digest,
        tiles=[],
        views={},
        poses=[],
        restored={},
    )
    if expected_layout is not None:
        state["layout"] = expected_layout
    if capture_metadata is not None:
        state["processing"] = capture_metadata

    async def record_pose(view_id, phase, xyz, rotary, *, tile_id=None, photo=False):
        if xyz is None:
            xyz = (await _xyz(stage)).tolist()
        depth = await mcu.read_zdt_position()
        if not math.isfinite(depth) or abs(depth / scale - origin) > 1:
            raise RuntimeError("ZDT transfer readback changed before pose monitoring")
        row = dict(
            view=view_id,
            phase=phase,
            tile=tile_id,
            stage_xyz_um=xyz,
            rotary_counts=rotary["steps"],
            zdt_tenths=round(depth / scale),
            timestamp_unix_s=time.time(),
        )
        state["poses"].append(row)
        _save(output / "capture.json", state)
        if photo and workcell_photo is not None:
            path = output / f"{view_id}-{phase}-workcell.png"
            try:
                await asyncio.wait_for(workcell_photo(path), timeout=15)
            except Exception as error:
                row["workcell_error"] = str(error)
            else:
                row["workcell_png"] = path.name
            _save(output / "capture.json", state)

    async def verify_start():
        xyz = await _xyz(stage)
        if (
            not np.isfinite(xyz).all()
            or np.max(abs(xyz[:2] - anchor[:2])) > 0.8
            or abs(xyz[2] - anchor[2]) > 0.25
        ):
            raise RuntimeError(
                "The live LX4000 position differs from the simulator transfer pose"
            )
        lead = await mcu.zdt_controller_lead_um_per_rev.get_value(cached=False)
        if not np.isclose(lead / 3600, scale, atol=1e-8, rtol=0):
            raise RuntimeError(
                "The Due controller scale differs from the reviewed scale"
            )
        zdt = await mcu.read_zdt_position()
        if not math.isfinite(zdt) or abs(zdt / scale - origin) > 1:
            raise RuntimeError("ZDT differs from the reviewed transfer position")
        if not await mcu.zdt_software_enabled.get_value(cached=False):
            raise RuntimeError("Stage-bound software SHOT is disabled")
        if await camera.acquire.get_value(
            cached=False
        ) or await camera.capture.get_value(cached=False):
            raise RuntimeError("Camera is already acquiring")
        if (
            abs(await camera.exposure.get_value(cached=False) - preview["exposure_ms"])
            > 0.15
        ):
            raise RuntimeError("Camera exposure differs from the reviewed optics")
        roi = await camera.roi.get_value(cached=False)
        if [int(value) for value in roi.split(",")] != [
            *preview["camera_roi_xy_origin"],
            *shape[::-1],
        ]:
            raise RuntimeError("Camera ROI differs from the reviewed optics")
        profile = json.loads(await stage.motion.profile.get_value(cached=False))
        actual = np.array([1000 * profile[axis]["backlash_mm"] for axis in "xy"])
        if (
            not np.isfinite(actual).all()
            or np.any(actual < 0)
            or np.any(actual > preview["maximum_xy_backlash_um"])
        ):
            raise RuntimeError("XY backlash exceeds the reviewed envelope")
        if not preview["allow_reviewed_xy_override"]:
            limits = json.loads(await stage.motion.xy_limits.get_value(cached=False))
            for view in preview["views"]:
                routes = [
                    *(tile["xy_route_um"] for tile in view["tiles"]),
                    view["return_xy_route_um"],
                ]
                for route in routes:
                    for xy in route:
                        if any(
                            not limits[axis][0] <= value <= limits[axis][1]
                            for axis, value in zip("xy", xy, strict=True)
                        ):
                            raise RuntimeError(
                                "Preview exceeds the active XY travel envelope"
                            )
        witness = await _witness(mcu)
        _validate_rotary(witness, takeup, counts)
        for view in preview["views"]:
            for axis, target in view["enter_rotary"] + view["return_rotary"]:
                low, high = witness["rotary_limits"][axis]
                if not low <= target <= high:
                    raise RuntimeError(
                        "The reviewed rotary path exceeds the commissioned range"
                    )
        state["start_xyz_um"] = xyz.tolist()
        state["start_rotary"] = witness

    async def arm():
        await light.shutter_open.set(False, timeout=5)
        await light.channel.set("off" if dpc_field else optics["channel"], timeout=8)
        if not dpc_field:
            await light.intensity.set(optics["excitation_pct"], timeout=8)
        if await wheel.last_slot.get_value(cached=False) != optics["filter_slot"]:
            await wheel.slot.set(optics["filter_slot"], timeout=15)
        if (
            await wheel.busy.get_value(cached=False)
            or await wheel.last_slot.get_value(cached=False) != optics["filter_slot"]
            or await light.channel.get_value(cached=False)
            != ("off" if dpc_field else optics["channel"])
            or (
                not dpc_field
                and await light.intensity.get_value(cached=False)
                != optics["excitation_pct"]
            )
        ):
            raise RuntimeError("Filter or Spectra setting did not verify")
        await mcu.blank.set(True, timeout=5)
        await mcu.led_array_request.set(
            json.dumps({"action": "color", "value": "green"}), timeout=10
        )
        await mcu.enable_rotary.set(True, timeout=5)
        if preview["allow_reviewed_xy_override"]:
            await stage.motion.travel_bounds.set(False, timeout=5)

    async def move_to_transfer(window):
        await mcu.move_zdt(origin * scale, window=tuple(window))
        actual = await mcu.read_zdt_position()
        if not math.isfinite(actual) or abs(actual / scale - origin) > 1:
            raise RuntimeError("ZDT did not verify the reviewed XY transfer clearance")

    async def capture_field(view, tile):
        xyz = await _follow_xy(stage, tile["xy_route_um"], anchor[2])
        phase = "field_transfer" if single_field else "tile_transfer"
        await record_pose(
            view["id"],
            phase,
            xyz,
            state["views"][view["id"]]["held"],
            tile_id=tile["id"],
        )
        window = tile["zdt_window"]
        if dpc_field is not None:

            async def snap(target):
                settled_xyz = await _xyz(stage)
                if (
                    not np.isfinite(settled_xyz).all()
                    or abs(settled_xyz[2] - anchor[2]) > 0.25
                    or np.max(abs(settled_xyz[:2] - xyz[:2])) > 0.8
                ):
                    raise RuntimeError(
                        "XY or fixed F changed during the DPC corner stack"
                    )
                return await _shots(
                    mcu, camera, light, [target], window, (1, 2, 3, 4), intensity, shape
                )

            result = await dpc_field(view, tile, xyz, output, snap)
            await move_to_transfer(window)
            return dict(
                view=view["id"],
                tile=tile["id"],
                grid=tile["grid"],
                measured_lx4000_xyz_um=xyz,
                **result,
            )
        predicted = tile["zdt_targets"]
        scout = tile["scout_targets"]
        offset, scores, bracketed, measured = 0, [], False, []
        if scout:
            frames, measured = await _shots(
                mcu, camera, light, scout, window, (5,), intensity, shape
            )
            offset, scores, bracketed = _focus_shift(
                frames, scout, predicted[len(predicted) // 2]
            )
        targets = [target + offset for target in predicted]
        center = targets[len(targets) // 2]
        before, _ = await _shots(
            mcu, camera, light, [center], window, (5,), intensity, shape, dark=True
        )
        images, z = await _shots(
            mcu, camera, light, targets, window, PATTERNS, intensity, shape
        )
        after, _ = await _shots(
            mcu, camera, light, [center], window, (5,), intensity, shape, dark=True
        )
        # Restore Z before the next XY route, including the pose return route.
        await move_to_transfer(window)
        stem = f"{view['id']}-{tile['id']}"
        records = {}
        science, science_axes = (
            (images[0], "CYX") if len(targets) == 1 else (images, "ZCYX")
        )
        for kind, data, axes in (
            ("science", science, science_axes),
            ("dark", np.concatenate((before[:, 0], after[:, 0])), "IYX"),
        ):
            filename = f"{stem}-{kind}.tif"
            checksum = await asyncio.to_thread(
                _write_stack, output / filename, data, axes
            )
            records[kind] = dict(path=filename, sha256=checksum)
        return dict(
            view=view["id"],
            tile=tile["id"],
            grid=tile["grid"],
            measured_lx4000_xyz_um=xyz,
            zdt_planes=z,
            focus_scout=dict(
                bracketed=bracketed,
                shift_tenths=offset,
                scores=scores,
                measured=measured,
            ),
            **records,
        )

    async def clean(success):
        errors = []
        for label, signal, value in (
            ("shutter", light.shutter_open, False),
            ("spectra_channel", light.channel, "off"),
            ("panel", mcu.blank, True),
            ("rotary", mcu.stop_, True),
        ):
            try:
                await signal.set(value, timeout=6)
                state["restored"][label] = True
            except Exception as error:
                errors.append(f"{label}: {error}")
        if preview["allow_reviewed_xy_override"]:
            try:
                await stage.motion.travel_bounds.set(True, timeout=6)
                state["restored"]["xy_limits"] = True
            except Exception as error:
                errors.append(f"XY limit restoration: {error}")
        if not success:
            try:
                await stage.motion.stop_.set(True, timeout=6)
            except Exception as error:
                errors.append(f"XY halt: {error}")
        return errors

    def acquire():
        yield from bps.clear_checkpoint()
        yield from _bounded_call(
            verify_start, timeout_s=35, what="verify reviewed reorientation start"
        )
        output.mkdir(parents=False, exist_ok=False)
        raw_preview = Path(preview_path).read_bytes()
        if hashlib.sha256(raw_preview).hexdigest() != digest:
            raise RuntimeError("Preview changed after simulator admission")
        (output / "preview.json").write_bytes(raw_preview)
        _save(output / "simulator-review.json", review)
        _save(output / "capture.json", state)
        reading = _TileReading()
        success = False
        try:
            yield from _bounded_call(arm, timeout_s=55, what="arm optics and rotary")
            for view in preview["views"]:
                entered = yield from _bounded_call(
                    lambda view=view: _rotate(
                        mcu, view["enter_rotary"], counts, takeup
                    ),
                    timeout_s=80,
                    what=f"enter {view['id']} rotary pose",
                )
                view_state = dict(
                    entered=entered,
                    held=entered[-1] if entered else state["start_rotary"],
                )
                state["views"][view["id"]] = view_state
                yield from _bounded_call(
                    lambda view=view, view_state=view_state: record_pose(
                        view["id"], "view_enter", None, view_state["held"], photo=True
                    ),
                    timeout_s=30,
                    what="record settled view pose",
                )
                for tile in view["tiles"]:
                    row = yield from _bounded_call(
                        lambda tile=tile, view=view: capture_field(view, tile),
                        timeout_s=360,
                        what=f"capture {view['id']}/{tile['id']}",
                    )
                    state["tiles"].append(row)
                    _save(output / "capture.json", state)
                    yield from bps.create(name="field" if single_field else "tile")
                    reading.update(row["view"], row["tile"], row["science"]["path"])
                    yield from bps.read(reading)
                    yield from bps.save()
                returned = yield from _bounded_call(
                    lambda view=view: _follow_xy(
                        stage, view["return_xy_route_um"], anchor[2]
                    ),
                    timeout_s=120,
                    what=f"return {view['id']} to XY transfer",
                )
                if np.max(abs(np.asarray(returned)[:2] - anchor[:2])) > 0.8:
                    raise RuntimeError(
                        "XY did not verify the reviewed rotary transfer position"
                    )
                rotary_return = yield from _bounded_call(
                    lambda view=view: _rotate(
                        mcu, view["return_rotary"], view["rotary_targets"], takeup
                    ),
                    timeout_s=80,
                    what=f"restore {view['id']} rotary pose",
                )
                witness = yield from _bounded_call(
                    lambda: _witness(mcu), timeout_s=16, what="verify rotary return"
                )
                _validate_rotary(witness, takeup, counts)
                view_state.update(
                    return_moves=rotary_return,
                    return_rotary=witness,
                    return_xyz_um=returned,
                )
                yield from _bounded_call(
                    lambda returned=returned, view=view, witness=witness: record_pose(
                        view["id"], "view_return", returned, witness, photo=True
                    ),
                    timeout_s=30,
                    what="record settled return pose",
                )
                state["return_xyz_um"] = returned
                state["return_zdt_tenths"] = state["poses"][-1]["zdt_tenths"]
            success = True
        finally:
            errors = yield from _bounded_call(
                lambda: clean(success),
                timeout_s=45,
                what="restore reorientation hardware",
            )
            state["cleanup_errors"] = errors
            state["status"] = "complete" if success and not errors else "failed"
            _save(output / "capture.json", state)
            if errors:
                raise RuntimeError("Reorientation cleanup: " + "; ".join(errors))

    yield from bpp.run_wrapper(
        acquire(),
        md={
            "plan_name": plan_name,
            "preview_sha256": digest,
            "output_dir": str(output),
        },
    )
    return str(output / "capture.json")
