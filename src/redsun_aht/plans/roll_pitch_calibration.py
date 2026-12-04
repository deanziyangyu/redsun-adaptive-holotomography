"""Plan, capture, and replay fixed-F roll/pitch calibration stages."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import tifffile
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp
from bluesky.utils import MsgGenerator  # noqa: TC002

from redsun_aht.plans.dpc_stream import DPC_LAYER, _require_reference_match, _settings
from redsun_aht.plans.dpct import _bounded_call
from redsun_aht.plans.reorientation_acquisition import (
    PREVIEW,
    _integer,
    _load_json,
    _rotary_commands,
    _route,
    _save,
    _write_stack,
    reorientation_capture_plan,
    reviewed_preview,
)
from redsun_aht.plans.virtual_reorientation import _array
from redsun_aht.robotic.dpc_stream_worker import DpcStreamWorker

RECIPE = "redsun.arh.roll-pitch-calibration.recipe.v1"
EXTENT = "roll_pitch_extent"
PROBES = "roll_pitch_probes"
REFERENCE_KEYS = (
    "transfer_lx4000_xyz_um",
    "transfer_zdt_tenths",
    "zdt_um_per_tenth",
    "reference_counts",
    "camera_roi_yx",
    "camera_roi_xy_origin",
    "exposure_ms",
    "stage_xy_to_image_uv_px_per_um",
    "optics",
)
DEG_PER_COUNT = 360 / 2048


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _reference(preview):
    return {key: preview[key] for key in REFERENCE_KEYS}


def _field(name, grid, current, xy, zdt, transfer):
    window = [min(zdt[0], transfer) - 5, max(zdt[-1], transfer) + 5]
    if window[0] < -3600 or window[1] > 3600:
        raise ValueError(
            "The ZDT sweep and transfer exceed the controller's coarse angular window"
        )
    return dict(
        id=name,
        grid=grid,
        xy_route_um=list(_route(current, xy)),
        zdt_targets=zdt,
        zdt_window=window,
    )


def build_preview(recipe, extent_path=None):
    """Resolve the extent grid or corner probe paths before motion review."""
    if recipe.get("schema") != RECIPE:
        raise ValueError("Expected a roll/pitch calibration recipe")
    transfer = _array(recipe["transfer_lx4000_xyz_um"], (3,), "transfer LX4000 XYZ")
    origin = _integer(recipe["transfer_zdt_tenths"], -3595, 3595, "transfer ZDT")
    scale = float(recipe["zdt_um_per_tenth"])
    counts, takeup = recipe["reference_counts"], recipe["rotary_takeup"]
    if set(counts) != {"roll", "pitch", "yaw"} or set(counts) != set(takeup):
        raise ValueError(
            "Reference counts and take-up are required for all rotary axes"
        )
    for axis in counts:
        _integer(counts[axis], -2047, 2047, "reference counts")
        entry = takeup[axis]
        _integer(entry["steps"], 0, 2047, "take-up steps")
        if any(
            type(entry[key]) is not int or abs(entry[key]) != 1
            for key in ("reference", "flank")
        ):
            raise ValueError("Take-up flank and reference must be -1 or +1")
    jacobian = _array(
        recipe["stage_xy_to_image_uv_px_per_um"], (2, 2), "stage-to-image Jacobian"
    )
    backlash = _array(recipe["maximum_xy_backlash_um"], (2,), "XY backlash")
    exposure = float(recipe["exposure_ms"])
    if (
        not math.isfinite(scale)
        or scale <= 0
        or not math.isfinite(exposure)
        or exposure <= 0
        or np.linalg.cond(jacobian) > 100
        or np.any(backlash < 0)
    ):
        raise ValueError("Check the ZDT scale, exposure, image Jacobian and backlash")
    roi = recipe["camera_roi_yx"]
    roi_origin = recipe.get("camera_roi_xy_origin", [0, 0])
    if len(roi) != 2 or len(roi_origin) != 2:
        raise ValueError("Specify the camera ROI size and origin as two-element lists")
    _ = [_integer(value, 32, 8192, "ROI size") for value in roi]
    _ = [_integer(value, 0, 8192, "ROI origin") for value in roi_origin]
    intensity = _integer(
        recipe.get("dpc_panel_intensity", 8), 1, 255, "panel intensity"
    )
    override = recipe.get("allow_reviewed_xy_override", False)
    adaptive = recipe.get("adaptive_focus", False)
    if type(override) is not bool or type(adaptive) is not bool:
        raise ValueError("XY override and adaptive focus require boolean settings")
    texture = float(recipe.get("texture_floor_rad", 0.02))
    correlation = float(recipe.get("min_correlation", 0.55))
    if not math.isfinite(texture) or texture <= 0 or not 0 < correlation <= 1:
        raise ValueError(
            "Specify a positive phase texture floor and a correlation in (0, 1]"
        )
    corner_count = _integer(recipe.get("corner_count", 4), 3, 4, "corner count")
    preview = dict(
        schema=PREVIEW,
        layout=PROBES if extent_path else EXTENT,
        views=[],
        transfer_lx4000_xyz_um=transfer.tolist(),
        transfer_zdt_tenths=origin,
        zdt_um_per_tenth=scale,
        reference_counts=counts,
        rotary_takeup=takeup,
        maximum_xy_backlash_um=backlash.tolist(),
        allow_reviewed_xy_override=override,
        stage_xy_to_image_uv_px_per_um=jacobian.tolist(),
        camera_roi_yx=roi,
        camera_roi_xy_origin=roi_origin,
        exposure_ms=exposure,
        corner_count=corner_count,
        optics=dict(filter_slot=6, dpc_panel_intensity=intensity),
        texture_floor_rad=texture,
        min_correlation=correlation,
        adaptive_focus=adaptive,
    )

    if extent_path:
        extent_path = Path(extent_path).resolve(strict=True)
        extent, checksum = _load_json(extent_path)
        corners = extent["corners"]
        if (
            extent.get("schema") != "redsun.arh.roll-pitch-extent.v1"
            or extent["reference"] != _reference(preview)
            or not 3 <= len(corners) <= 4
            or len(corners) != corner_count
        ):
            raise ValueError("Extent reference does not match this calibration recipe")
        preview.update(extent_path=str(extent_path), extent_sha256=checksum)
        roll = _integer(recipe.get("roll_probe_counts", 6), -57, 57, "roll probe")
        pitch = _integer(recipe.get("pitch_probe_counts", 6), -57, 57, "pitch probe")
        if not roll or not pitch:
            raise ValueError("Both signed probe displacements must be nonzero")
        cases = [
            ("zero", 0, 0),
            ("roll", roll, 0),
            ("pitch", 0, pitch),
            ("combined", roll, pitch),
        ]
        planes = _integer(recipe.get("focus_planes", 10), 3, 31, "focus planes")
        if planes * math.prod(roi) * 4 > 512 * 1024**2:
            raise ValueError("The phase stack exceeds the 512 MiB per-corner buffer")
        step = round(float(recipe.get("focus_step_um", 10)) / scale)
        if not 1 <= step <= 3600:
            raise ValueError("Focus spacing must resolve positive ZDT steps")
        offsets = recipe.get("probe_offsets_xyz_um", {})
        if set(offsets) - {name for name, _, _ in cases}:
            raise ValueError("Unknown view in probe offsets")
    else:
        center = _array(
            recipe["survey_center_xyz_um"], (3,), "survey center XY and ZDT"
        )
        rows = _integer(recipe.get("survey_rows", 3), 2, 9, "survey rows")
        columns = _integer(recipe.get("survey_columns", 3), 2, 9, "survey columns")
        pitch_xy = _array(recipe["survey_pitch_xy_um"], (2,), "survey pitch")
        if np.any(pitch_xy <= 0):
            raise ValueError("Survey pitch must be positive")
        corners = []
        for row in range(rows):
            for column in range(columns) if row % 2 == 0 else reversed(range(columns)):
                xy = (
                    center[:2]
                    + (np.array([row, column]) - (np.array([rows, columns]) - 1) / 2)
                    * pitch_xy
                )
                corners.append(
                    dict(
                        tile=f"site-{row}{column}",
                        grid=[row, column],
                        xy_um=xy.tolist(),
                        zdt_um=center[2],
                    )
                )
        cases, planes, step, offsets = [("extent", 0, 0)], 1, 0, {}

    for name, roll, pitch in cases:
        current = transfer[:2]
        targets = {
            **counts,
            "roll": counts["roll"] + roll,
            "pitch": counts["pitch"] + pitch,
        }
        enter, restore = _rotary_commands(counts, targets, takeup)
        if any(abs(target) > 2047 for _, target in enter + restore):
            raise ValueError("The same-flank rotary path exceeds the Due count range")
        offset = _array(offsets.get(name, [0, 0, 0]), (3,), "probe XYZ offset")
        fields = []
        for corner in corners:
            xy = np.asarray(corner["xy_um"]) + offset[:2]
            mid = round((corner["zdt_um"] + offset[2]) / scale)
            zdt = [mid + (index - planes // 2) * step for index in range(planes)]
            field = _field(corner["tile"], corner["grid"], current, xy, zdt, origin)
            field["predicted_controller_xyz_um"] = [*xy, mid * scale]
            fields.append(field)
            current = xy
        preview["views"].append(
            dict(
                id=name,
                delta_counts=dict(roll=roll, pitch=pitch),
                rotary_targets=targets,
                enter_rotary=enter,
                return_rotary=restore,
                tiles=fields,
                return_xy_route_um=list(_route(current, transfer[:2])),
            )
        )
    return preview


def preview_roll_pitch_calibration(
    recipe_path: str, output_path: str, extent_path: str = ""
) -> MsgGenerator[str]:
    """Preview the survey or use an extent receipt to preview the corner probes."""
    recipe, checksum = _load_json(recipe_path)
    preview = build_preview(recipe, extent_path or None)
    preview["recipe_sha256"] = checksum
    path = Path(output_path).resolve()
    yield from bps.null()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(preview, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return str(path)


def _verified_capture(path, expected_layout):
    capture, checksum = _load_json(path)
    preview, preview_hash = _load_json(Path(path).with_name("preview.json"))
    if (
        capture.get("status") != "complete"
        or capture.get("layout") != expected_layout
        or capture["preview_sha256"] != preview_hash
    ):
        raise ValueError("Expected a complete matching roll/pitch capture")
    expected = {
        (view["id"], tile["id"]) for view in preview["views"] for tile in view["tiles"]
    }
    received = [(row["view"], row["tile"]) for row in capture["tiles"]]
    if len(received) != len(expected) or set(received) != expected:
        raise ValueError(
            "The roll/pitch capture is missing fields or contains duplicates"
        )
    return capture, preview, checksum


def _phase_file(directory, record):
    directory = directory.resolve()
    path = (directory / record["path"]).resolve(strict=True)
    if not path.is_relative_to(directory) or _file_hash(path) != record["sha256"]:
        raise ValueError("Roll/pitch phase file is outside its capture or has changed")
    return path


def finish_extent(capture_path):
    """Analyze the captured survey and write the sample extent receipt."""
    from redsun_aht.plans.roll_pitch_fit import select_corners

    path = Path(capture_path)
    capture, preview, checksum = _verified_capture(path, EXTENT)
    corners, touches_edge = select_corners(capture["tiles"], preview["corner_count"])
    for row in corners:
        _phase_file(path.parent, row["science"])
    result = dict(
        schema="redsun.arh.roll-pitch-extent.v1",
        capture_sha256=checksum,
        reference=_reference(preview),
        processing=capture["processing"],
        touches_survey_edge=touches_edge,
        corners=[
            dict(
                tile=row["tile"],
                grid=row["grid"],
                xy_um=row["measured_lx4000_xyz_um"][:2],
                zdt_um=row["zdt_planes"][0]["actual_tenths"]
                * preview["zdt_um_per_tenth"],
                landmark=row["landmark"],
                phase=row["science"],
            )
            for row in corners
        ],
    )
    output = path.with_name("extent.json")
    _save(output, result)
    return str(output)


def fit_roll_pitch_capture(capture_path: str | Path, output_path: str | Path) -> str:
    """Fit the roll and pitch response from a saved corner capture."""
    return write_roll_pitch_report(output_path, compute_roll_pitch_report(capture_path))


def compute_roll_pitch_report(capture_path: str | Path) -> dict[str, object]:
    """Verify a saved corner capture and compute its fit report."""
    from redsun_aht.plans.roll_pitch_fit import fit_response

    capture, preview, checksum = _verified_capture(capture_path, PROBES)
    for row in capture["tiles"]:
        _phase_file(Path(capture_path).parent, row["science"])
    report = fit_response(capture["tiles"], preview["views"])
    report.update(
        schema="redsun.arh.roll-pitch-fit.v1",
        capture_sha256=checksum,
        extent_sha256=preview["extent_sha256"],
        z_coordinate="nominal_controller_um",
        degrees_per_count=DEG_PER_COUNT,
    )
    return report


def write_roll_pitch_report(output_path: str | Path, report: dict[str, object]) -> str:
    """Write a new report, refusing to overwrite an existing result."""
    with Path(output_path).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return str(output_path)


def run_roll_pitch_calibration(
    stage,
    camera,
    mcu,
    light,
    wheel,
    preview_path,
    review_path,
    output_dir,
    background_path,
    dpc_config_path,
    confirm,
    publish,
    *,
    backend="cupy",
    gpu_id=0,
):
    """Run one reviewed stage and resolve its downstream artifact after return."""
    from redsun_aht.plans.roll_pitch_fit import (
        extent_feature,
        focus_peak,
        shot_texture_mask,
        tracker,
    )

    if confirm is not True:
        raise ValueError(
            "Confirm exclusive camera use for the reviewed roll/pitch acquisition"
        )
    preview, _, _ = reviewed_preview(preview_path, review_path)
    layout = preview.get("layout")
    if layout not in (EXTENT, PROBES):
        raise ValueError("Use a roll/pitch extent or corner probe preview")
    intensity = preview["optics"]["dpc_panel_intensity"]
    processing = dict(
        background_sha256=_file_hash(background_path),
        dpc_config_sha256=_file_hash(dpc_config_path),
        method="tikhonov",
        solver="redsun_aht.dpc",
        backend=backend,
    )
    templates = {}
    if layout == PROBES:
        extent_path = Path(preview["extent_path"])
        extent, checksum = _load_json(extent_path)
        if checksum != preview["extent_sha256"] or extent["processing"] != processing:
            raise ValueError(
                "The matched extent receipt, background "
                "or DPC configuration has changed"
            )
        templates = {
            row["tile"]: tracker(
                tifffile.imread(_phase_file(extent_path.parent, row["phase"])),
                row["landmark"],
            )
            for row in extent["corners"]
        }
    worker = None

    async def capture_field(view, tile, xyz, output, snap):
        phase, observations, settled = [], [], []
        for target in tile["zdt_targets"]:
            shots, readings = await snap(target)
            settled.extend(readings)
            image = await asyncio.to_thread(worker.solve, shots[0])
            phase.append(image)
            publish(f"{DPC_LAYER}-buffer", image)
            if layout == PROBES:
                z = readings[0]["actual_tenths"] * preview["zdt_um_per_tenth"]
                observations.append(dict(zdt_um=z, **templates[tile["id"]](image)))
                if preview["adaptive_focus"] and focus_peak(
                    observations,
                    drop_confirmations=2,
                    min_correlation=preview["min_correlation"],
                ):
                    break
        found = focus_peak(observations, min_correlation=preview["min_correlation"])
        if found is not None:
            center = (np.array(phase[0].shape[::-1]) - 1) / 2
            found["feature_xy_um"] = (
                np.array(xyz[:2])
                - np.linalg.solve(
                    preview["stage_xy_to_image_uv_px_per_um"],
                    np.asarray(found["uv"]) - center,
                )
            ).tolist()
        filename = f"{view['id']}-{tile['id']}-phase.tif"
        pixels, axes = (phase[0], "YX") if len(phase) == 1 else (np.stack(phase), "ZYX")
        digest = await asyncio.to_thread(_write_stack, output / filename, pixels, axes)
        support = shot_texture_mask(shots[0]) if layout == EXTENT else None
        return dict(
            science=dict(path=filename, sha256=digest),
            zdt_planes=settled,
            focus=found,
            focus_trace=observations,
            landmark=extent_feature(phase[0], preview["texture_floor_rad"], support)
            if support is not None
            else None,
        )

    def run():
        nonlocal worker
        worker = DpcStreamWorker(
            dpc_config_path, background_path, "median", "tikhonov", backend, gpu_id
        )
        prepared = yield from _bounded_call(
            lambda: asyncio.to_thread(worker.prepare), timeout_s=120, what="prepare DPC"
        )
        live = yield from _bounded_call(
            lambda: _settings(camera, wheel, "green", intensity),
            timeout_s=10,
            what="check DPC optics",
        )
        if (
            tuple(prepared["shape"]) != tuple(preview["camera_roi_yx"])
            or live["filter_slot"] != 6
        ):
            raise ValueError(
                "Match the DPC reference ROI and park the wheel at 518BP32"
            )
        _require_reference_match(prepared["reference_settings"], live)
        return (
            yield from reorientation_capture_plan(
                stage,
                camera,
                mcu,
                light,
                wheel,
                preview_path,
                review_path,
                output_dir,
                confirm,
                plan_name="arh_run_roll_pitch_calibration",
                layout=layout,
                dpc_field=capture_field,
                capture_metadata=processing,
            )
        )

    def cleanup():
        if worker is not None:
            yield from _bounded_call(
                lambda: asyncio.to_thread(worker.close),
                timeout_s=10,
                what="close DPC worker",
            )

    capture = yield from bpp.finalize_wrapper(run(), cleanup())
    if layout == EXTENT:
        return finish_extent(capture)
    return fit_roll_pitch_capture(capture, Path(capture).with_name("fit.json"))
