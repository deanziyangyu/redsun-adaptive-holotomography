"""Paired fluorescence and transmission acquisition on an encoded XY grid."""

from __future__ import annotations

import json
import math
from uuid import uuid4

import numpy as np
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp

from redsun_aht.contracts.frames import RunIdentity
from redsun_aht.plans.dpct import _bounded_call
from redsun_aht.plans.extent_selection import select_extent_tiles
from redsun_aht.storage.writer import FrameStamp, RunFrameStore, local_store_path

CHANNELS = ("fluorescence_470_518bp", "transmission_center_led")


def xy_tile_offsets(columns, rows, pitch_um):
    """Return indexed offsets in single-axis serpentine order."""
    if any(type(count) is not int or not 1 <= count <= 9 for count in (columns, rows)):
        raise ValueError("Columns and rows must each be integers from 1 to 9")
    if not math.isfinite(pitch_um) or not 25 <= pitch_um <= 350:
        raise ValueError("Tile pitch must be 25\u2013350 µm")
    if (max(columns, rows) - 1) * pitch_um / 2 > 850:
        raise ValueError("Grid radius exceeds 850 µm")
    return tuple(
        (
            col,
            row,
            (col - (columns - 1) / 2) * pitch_um,
            (row - (rows - 1) / 2) * pitch_um,
        )
        for row in range(rows)
        for col in (range(columns - 1, -1, -1) if row % 2 else range(columns))
    )


def extent_search_offsets(direction, start_um, reach_um, pitch_um, cross_track_tiles):
    """Lay out overlapping strips along one signed stage axis."""
    if direction not in ("+X", "-X", "+Y", "-Y"):
        raise ValueError("Choose a signed stage direction")
    if not 0 <= start_um < reach_um <= 980:
        raise ValueError("Search distances must satisfy 0 ≤ start < reach ≤ 980 µm")
    cross_grid = xy_tile_offsets(cross_track_tiles, 1, pitch_um)
    intervals = math.ceil((reach_um - start_um) / pitch_um)
    offsets = []
    for strip in range(intervals + 1):
        along = start_um + min(strip * pitch_um, reach_um - start_um)
        signed_along = along if direction.startswith("+") else -along
        line = cross_grid if strip % 2 == 0 else reversed(cross_grid)
        for cross, _, across, _ in line:
            if direction.endswith("Y"):
                offsets.append((cross, strip, across, signed_along))
            else:
                offsets.append((strip, cross, signed_along, across))
    return tuple(offsets)


def segment_fluorescence(pixels, margin_dn, min_area_px=1600):
    """Return a reduced connected-component mask and its geometry.

    Areas and bounds are in full-resolution pixel units. Zero-valued padding
    in a stitched image is excluded from foreground and background estimates.
    """
    import cv2 as cv

    height, width = pixels.shape
    reduced = cv.resize(
        pixels.astype(np.float32),
        (max(1, width // 4), max(1, height // 4)),
        interpolation=cv.INTER_AREA,
    )
    valid = reduced > 0
    background = float(np.percentile(reduced[valid], 20)) if valid.any() else 0.0
    foreground = (valid & (reduced > background + margin_dn)).astype(np.uint8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    foreground = cv.morphologyEx(foreground, cv.MORPH_OPEN, kernel)
    foreground = cv.morphologyEx(foreground, cv.MORPH_CLOSE, kernel)
    foreground[~valid] = 0

    _, labels, stats, _ = cv.connectedComponentsWithStats(foreground, connectivity=8)
    scale_x = width / reduced.shape[1]
    scale_y = height / reduced.shape[0]
    area_scale = scale_x * scale_y
    accepted = np.zeros(len(stats), dtype=bool)
    components = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        area_px = float(area * area_scale)
        if area_px < min_area_px:
            continue
        accepted[index] = True
        components.append(
            {
                "area_px": area_px,
                "bounds_xywh_px": [x * scale_x, y * scale_y, w * scale_x, h * scale_y],
            }
        )
    components.sort(key=lambda component: component["area_px"], reverse=True)
    mask = accepted[labels]
    area = int(np.count_nonzero(valid))
    metrics = {
        "background_p20_dn": background,
        "threshold_dn": background + margin_dn,
        "foreground_fraction": float(np.count_nonzero(mask) / area) if area else 0.0,
        "largest_component_fraction": components[0]["area_px"] / (area * area_scale)
        if components and area
        else 0.0,
        "components": components,
    }
    return mask, metrics


def fluorescence_extent_metric(pixels, margin_dn, min_area_px=1600):
    """Score an extent tile by its segmented connected morphology."""
    _, metrics = segment_fluorescence(pixels, margin_dn, min_area_px)
    return metrics


def summarize_extent_strips(observations, direction):
    """Summarize the per-tile fluorescence scores across each planned strip."""
    axis = int(direction.endswith("Y"))
    strips = {}
    for row in observations:
        if row["channel"] == CHANNELS[0]:
            strips.setdefault(row["grid"][axis], []).append(row)
    summary = []
    for strip, rows in sorted(strips.items()):
        scores = [
            row["fluorescence_metric"]["largest_component_fraction"]
            for row in rows
            if "fluorescence_metric" in row
        ]
        summary.append(
            {
                "strip": strip,
                "stage_position_um": float(
                    np.median([row["after_xyz_um"][axis] for row in rows])
                ),
                "fluorescence_tiles": len(scores),
                "fluorescence_tiles_expected": len(rows),
                "median_largest_component_fraction": float(np.median(scores))
                if scores
                else None,
                "max_largest_component_fraction": max(scores, default=None),
            }
        )
    return summary


def acquire_xy_multichannel(
    presenter,
    stage,
    camera,
    mcu,
    light,
    wheel,
    offsets,
    *,
    intensity_pct,
    filter_slots,
    settle_s,
    extent_search=None,
    reviewed_xy_limits=None,
    slar_scout_path="",
):
    """Acquire both channels at each settled focus-preserving XY position."""
    axes = [stage.axis[axis] for axis in "xyz"]

    async def read_positions():
        return tuple(
            [float(await axis.position.get_value(cached=False)) for axis in axes]
        )

    def position():
        xyz = yield from _bounded_call(
            read_positions, timeout_s=5, what="read encoded XYZ"
        )
        if not all(map(math.isfinite, xyz)):
            raise RuntimeError("LX4000 returned a non-finite encoder position")
        return xyz

    def select_slot(slot):
        if (yield from bps.rd(wheel.last_slot)) != slot:
            yield from presenter.wheel_slot(wheel, slot)
        if (yield from bps.rd(wheel.last_slot)) != slot or (
            yield from bps.rd(wheel.busy)
        ):
            raise RuntimeError(f"FW1000 slot {slot} was not acknowledged idle")

    if extent_search is not None:
        try:
            import cv2  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Sample extent segmentation requires the camera-webcam extra"
            ) from error

    yield from presenter._require_idle_camera(camera)
    origin = yield from position()
    if (yield from bps.rd(light.shutter_open)):
        raise RuntimeError("Close the Spectra shutter before launching the XY MDA")
    settings = json.loads((yield from bps.rd(stage.motion.profile)))
    limits = json.loads((yield from bps.rd(stage.motion.xy_limits)))
    checked_limits = limits if reviewed_xy_limits is None else reviewed_xy_limits
    for i, axis in enumerate("xy"):
        backlash = 1000 * float(settings[axis]["backlash_mm"])
        lo, hi = checked_limits[axis]
        targets = [origin[i], *(origin[i] + tile[2 + i] for tile in offsets)]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"Invalid {axis.upper()} travel interval")
        if (
            not math.isfinite(backlash)
            or backlash < 0
            or (min(targets) - backlash < lo or max(targets) + backlash > hi)
        ):
            raise ValueError(
                f"{axis.upper()} grid and backlash "
                "allowance exceed configured travel limits"
            )

    capture_id = uuid4().hex
    uri = camera.dpct_store_uri(f"xy-mda-{capture_id}")
    mode = (
        "arh_xy_multichannel" if extent_search is None else "arh_sample_extent_search"
    )
    title = "Paired XY mosaic" if extent_search is None else "Sample extent search"
    run = RunIdentity(capture_id, mode, title, 1)
    sidecar = local_store_path(uri) / "xy_multichannel.json"
    metadata = dict(
        mode=mode,
        store_uri=uri,
        capture_id=capture_id,
        origin_xyz_um=origin,
        exposure_ms=float((yield from bps.rd(camera.exposure))),
        roi=str((yield from bps.rd(camera.roi))),
        channels=[
            {
                "key": CHANNELS[0],
                "excitation": "470_cyan",
                "filter": "518BP32",
                "filter_slot": filter_slots[0],
                "excitation_pct": intensity_pct,
            },
            {
                "key": CHANNELS[1],
                "illumination": "center_led",
                "led_pattern": 5,
                "filter": "open",
                "filter_slot": filter_slots[1],
            },
        ],
        grid_offsets_um=offsets,
    )
    if extent_search is not None:
        metadata["extent_search"] = {
            **extent_search,
            "xy_limits_um": limits,
            "xy_backlash_mm": {a: settings[a]["backlash_mm"] for a in "xy"},
            "fluorescence_metric": {
                "name": "largest_segmented_fluorescence_component",
                "min_area_px": extent_search["fluorescence_min_area_px"],
                "margin_dn": extent_search["fluorescence_margin_dn"],
            },
        }
    if reviewed_xy_limits is not None:
        metadata["reviewed_xy_limits_um"] = reviewed_xy_limits
    indexed_offsets = list(enumerate(offsets))
    if slar_scout_path:
        if extent_search is None:
            raise ValueError("A SLAR scout is only supported for sample extent search")
        zdt = yield from _bounded_call(
            mcu.read_zdt_position,
            timeout_s=6,
            what="verify extent scout focus",
        )
        rotary = json.loads((yield from bps.rd(mcu.commanded_steps)))["steps"]
        selection = select_extent_tiles(
            offsets,
            origin,
            extent_search["direction"],
            slar_scout_path,
            zdt,
            roi=metadata["roi"],
            rotary_steps=tuple(rotary[axis] for axis in ("roll", "pitch", "yaw")),
        )
        metadata["tile_selection"] = selection
        indexed_offsets = [
            item
            for item, decision in zip(indexed_offsets, selection["tiles"], strict=True)
            if decision["selected"]
        ]
    observations = []
    receipt = {**metadata, "observations": observations}
    stores = {}
    commanded = list(origin)

    def save():
        temp = sidecar.with_suffix(".partial.json")
        temp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        temp.replace(sidecar)

    def move(x, y):
        for i, target in enumerate((x, y)):
            if commanded[i] == target:
                continue
            commanded[i] = target
            yield from bps.abs_set(axes[i], target, wait=True, timeout=30)
            actual = yield from position()
            if (
                max(abs(actual[k] - commanded[k]) for k in (0, 1)) > 0.8
                or abs(actual[2] - origin[2]) > 0.3
            ):
                raise RuntimeError(f"LX4000 landed at {actual}, expected {commanded}")
        yield from bps.sleep(settle_s)

    def acquire(index, col, row, channel, target):
        before = yield from position()
        if (
            max(abs(before[i] - target[i]) for i in (0, 1)) > 0.8
            or abs(before[2] - origin[2]) > 0.3
        ):
            raise RuntimeError(f"Bad encoder position before tile {index}: {before}")
        failure = None
        try:
            count, pixels = yield from presenter._snap(camera)
        except Exception as error:
            failure = str(error)
        after = yield from position()
        if max(abs(a - b) for a, b in zip(before, after, strict=True)) > 0.4:
            raise RuntimeError(
                f"LX4000 changed position during tile {index}, channel {channel}"
            )
        row_data = {
            "index": {"p": index, "c": CHANNELS.index(channel)},
            "grid": [col, row],
            "channel": channel,
            "target_xyz_um": target,
            "before_xyz_um": before,
            "after_xyz_um": after,
        }
        if failure is None:
            if channel not in stores:
                stores[channel] = RunFrameStore(
                    uri,
                    channel,
                    pixels,
                    planned_frames=len(indexed_offsets),
                    run=run,
                    detector_id=camera.name,
                )
            row_data["frame_index"] = stores[channel].append(
                pixels, stamp=FrameStamp(scan_index=index, producer_sequence=count)
            )
            row_data["frame_count"] = count
            if extent_search is not None and channel == CHANNELS[0]:
                row_data["fluorescence_metric"] = fluorescence_extent_metric(
                    pixels,
                    extent_search["fluorescence_margin_dn"],
                    extent_search["fluorescence_min_area_px"],
                )
            presenter._publish_preview(camera.buffer.name, pixels)
        else:
            row_data["image_error"] = failure
        observations.append(row_data)
        save()

    def dark():
        try:
            yield from presenter.shutter(light, False)
        finally:
            yield from presenter.blank(mcu)

    def capture():
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        save()
        try:
            yield from dark()
            yield from presenter.channel(light, "470_cyan")
            yield from presenter.spectra_intensity(light, intensity_pct)
            if (yield from bps.rd(light.intensity)) != intensity_pct:
                raise RuntimeError(
                    "Spectra intensity readback differs from the requested percentage"
                )
            receipt["rotary_before"] = str((yield from bps.rd(mcu.commanded_steps)))
            receipt["rotary_enabled_before"] = bool(
                (yield from bps.rd(mcu.rotary_enabled))
            )
            for index, (col, row, dx, dy) in indexed_offsets:
                target = (origin[0] + dx, origin[1] + dy, origin[2])
                yield from move(*target[:2])
                yield from select_slot(filter_slots[0])
                yield from presenter.shutter(light, True)
                try:
                    yield from acquire(index, col, row, CHANNELS[0], target)
                finally:
                    yield from presenter.shutter(light, False)
                yield from select_slot(filter_slots[1])
                yield from presenter.led_array(
                    mcu, json.dumps({"action": "pattern", "value": 5})
                )
                try:
                    yield from acquire(index, col, row, CHANNELS[1], target)
                finally:
                    yield from presenter.blank(mcu)
            yield from move(*origin[:2])
            returned = yield from position()
            receipt["returned_xyz_um"] = returned
            receipt["return_error_um"] = [
                a - b for a, b in zip(returned, origin, strict=True)
            ]
            if extent_search is not None:
                receipt["strip_fluorescence_summary"] = summarize_extent_strips(
                    observations, extent_search["direction"]
                )
            receipt["rotary_after"] = str((yield from bps.rd(mcu.commanded_steps)))
            receipt["rotary_enabled_after"] = bool(
                (yield from bps.rd(mcu.rotary_enabled))
            )
            save()
            if (
                receipt["rotary_after"] != receipt["rotary_before"]
                or receipt["rotary_enabled_after"] != receipt["rotary_enabled_before"]
            ):
                raise RuntimeError("Rotary readback changed during the XY mosaic")
            if any("image_error" in row for row in observations):
                raise RuntimeError(f"XY mosaic contains missing images. See {sidecar}")
        except GeneratorExit:
            raise
        except BaseException as error:
            try:
                yield from bps.abs_set(stage.motion.stop_, True, wait=True, timeout=10)
            except Exception as stop_error:
                error.add_note(f"LX4000 halt could not be confirmed: {stop_error}")
            raise
        finally:
            for store in stores.values():
                store.close()

    def cleanup():
        try:
            yield from dark()
        finally:
            yield from presenter.channel(light, "off")

    yield from bpp.run_wrapper(bpp.finalize_wrapper(capture(), cleanup()), md=metadata)
