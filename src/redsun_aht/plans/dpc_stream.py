"""Capture a four-shot reference or stream DPC or qOBM phase at fixed XYZ."""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import numpy as np
from bluesky import plan_stubs as bps
from bluesky import preprocessors as bpp

from redsun_aht.plans.dpct import _bounded_call
from redsun_aht.robotic.dpc_stream_worker import (
    MAX_BACKGROUND_BYTES,
    DpcStreamWorker,
    pattern_median,
    write_reference,
)

DPC_LAYER = "DPC phase (rad)"
QOBM_LAYER = "qOBM phase (rad)"
PATTERNS = (11, 12, 13, 14)
PWM_CHANNELS = (1, 2, 3, 4)
PHASE_LAYERS = {"dpc": DPC_LAYER, "qobm": QOBM_LAYER}


class PhaseModeSwitch:
    """Transfer GUI requests to the stream at four-shot boundaries."""

    def __init__(self):
        self._lock = Lock()
        self._requested = None

    @property
    def requested(self):
        """Return the latest mode requested by the operator."""
        with self._lock:
            return self._requested

    def enable(self, model):
        """Start accepting mode requests from the initial model."""
        with self._lock:
            self._requested = model

    def request(self, model):
        """Remember a supported mode while live switching is enabled."""
        with self._lock:
            if self._requested is not None and model in PHASE_LAYERS:
                self._requested = model

    def disable(self):
        """Clear the requested mode and stop accepting new requests."""
        with self._lock:
            self._requested = None


async def _settings(camera, wheel, panel_color, panel_intensity, model="dpc"):
    roi, exposure, slot, busy = await asyncio.gather(
        camera.roi.get_value(cached=False),
        camera.exposure.get_value(cached=False),
        wheel.last_slot.get_value(cached=False),
        wheel.busy.get_value(cached=False),
    )
    roi = [int(value) for value in roi.split(",")]
    if (
        len(roi) != 4
        or min(roi[:2]) < 0
        or min(roi[2:]) <= 0
        or not math.isfinite(exposure)
        or exposure <= 0
        or busy
        or slot < 0
    ):
        raise RuntimeError(
            "Verify the camera ROI, exposure and "
            "settled filter wheel before phase capture"
        )
    settings = dict(roi_xywh=roi, exposure_ms=float(exposure), filter_slot=int(slot))
    if model == "qobm":
        return dict(
            settings,
            illumination="qobm_pwm",
            pwm_intensity=panel_intensity,
            pattern_commands=list(PWM_CHANNELS),
        )
    return dict(
        settings,
        panel_color=panel_color,
        panel_intensity=panel_intensity,
        pattern_commands=list(PATTERNS),
    )


def _require_reference_match(expected, actual):
    if expected is not None and (
        any(actual[key] != expected.get(key) for key in actual if key != "exposure_ms")
        or not math.isclose(
            actual["exposure_ms"], expected.get("exposure_ms", math.nan), abs_tol=0.15
        )
    ):
        raise ValueError(
            "Background ROI, exposure, filter or "
            "illumination differs from the current settings"
        )


def _preflight(
    camera,
    mcu,
    wheel,
    panel_color,
    panel_intensity,
    confirm_exclusive_camera,
    require_idle,
    model,
):
    if confirm_exclusive_camera is not True:
        raise ValueError("Confirm exclusive camera use for four-pattern software snaps")
    if (
        panel_color not in ("red", "green", "blue")
        or type(panel_intensity) is not int
        or not 1 <= panel_intensity <= 255
    ):
        raise ValueError("Choose one LED color and an intensity from 1 to 255")
    if model == "qobm":
        if not (yield from bps.rd(mcu.led_pixels)):
            raise RuntimeError("The Due LED Array service is unavailable for qOBM PWM")
    elif model != "dpc":
        raise ValueError("Select the DPC or qOBM phase model")
    elif not (yield from bps.rd(mcu.software_dpct_enabled)):
        raise RuntimeError("Software DPCT is disabled in the Due service")
    yield from require_idle(camera)
    return (
        yield from _bounded_call(
            lambda: _settings(camera, wheel, panel_color, panel_intensity, model),
            timeout_s=10,
            what="read DPC capture settings",
        )
    )


def _blank(mcu):
    yield from bps.abs_set(mcu.blank, True, wait=True, timeout=10)


def _arm(mcu, light, settings):
    yield from bps.abs_set(light.shutter_open, False, wait=True, timeout=8)
    yield from _blank(mcu)
    controls = (
        (("intensity", "pwm_intensity"),)
        if "pwm_intensity" in settings
        else (
            ("color", "panel_color"),
            ("intensity", "panel_intensity"),
        )
    )
    for action, key in controls:
        yield from bps.abs_set(
            mcu.led_array_request,
            json.dumps(dict(action=action, value=settings[key])),
            wait=True,
            timeout=10,
        )


def _cycle(camera, mcu, settings, previous_count, snap):
    shape = tuple(settings["roi_xywh"][:1:-1])
    shots = np.empty((4, *shape), dtype=np.uint16)
    for index, pattern in enumerate(settings["pattern_commands"]):
        if settings.get("illumination") == "qobm_pwm":
            request = json.dumps(dict(action="pwm", value=pattern))
            yield from bps.abs_set(
                mcu.led_array_request, request, wait=True, timeout=10
            )
        else:
            yield from bps.abs_set(mcu.dpct_pattern, pattern, wait=True, timeout=10)
        yield from bps.sleep(0.02)
        count, pixels = yield from snap(camera)
        if previous_count is not None and count != previous_count + 1:
            raise RuntimeError(
                "Camera frame count is discontinuous during the four-shot cycle"
            )
        if pixels.dtype != np.uint16 or pixels.shape != shape:
            raise RuntimeError(
                "Expected a uint16 phase acquisition frame at the verified ROI"
            )
        shots[index] = pixels
        previous_count = count
    yield from _blank(mcu)
    return shots, previous_count


def dpc_background_plan(
    camera,
    mcu,
    light,
    wheel,
    output_path,
    cycles,
    panel_color,
    panel_intensity,
    confirm_exclusive_camera,
    *,
    require_idle,
    snap,
    model="dpc",
):
    """Snap a blank field and save one median image for each Due pattern."""
    if type(cycles) is not int or not 1 <= cycles <= 64:
        raise ValueError("Specify 1 to 64 complete DPC background cycles")
    path = Path(output_path).resolve()
    if (
        path.suffix.lower() not in (".tif", ".tiff")
        or path.exists()
        or not path.parent.is_dir()
    ):
        raise ValueError("Select a fresh background TIFF path in an existing folder")
    settings = yield from _preflight(
        camera,
        mcu,
        wheel,
        panel_color,
        panel_intensity,
        confirm_exclusive_camera,
        require_idle,
        model,
    )
    _, _, width, height = settings["roi_xywh"]
    if cycles * 4 * width * height * 2 > MAX_BACKGROUND_BYTES:
        raise ValueError("DPC background cycles exceed the 512 MiB capture buffer")

    def acquire():
        yield from bps.clear_checkpoint()
        yield from _arm(mcu, light, settings)
        shots = np.empty((cycles, 4, height, width), dtype=np.uint16)
        last = None
        for cycle in range(cycles):
            shots[cycle], last = yield from _cycle(camera, mcu, settings, last, snap)
        final = yield from _bounded_call(
            lambda: _settings(camera, wheel, panel_color, panel_intensity, model),
            timeout_s=10,
            what="verify background settings",
        )
        _require_reference_match(settings, final)

        def save():
            median = pattern_median(shots)
            if np.any(median <= 0):
                raise ValueError("DPC background median contains zero-valued pixels")
            write_reference(path, median, {**settings, "cycles": cycles})

        yield from _bounded_call(
            lambda: asyncio.to_thread(save),
            timeout_s=60,
            what="save DPC background median",
        )

    yield from bpp.run_wrapper(
        bpp.finalize_wrapper(acquire(), _blank(mcu)),
        md={
            "plan_name": "arh_snap_dpc_background",
            "background_path": str(path),
            "background_cycles": cycles,
            "capture_settings": settings,
        },
    )
    return str(path)


def dpc_stream_plan(
    camera,
    mcu,
    light,
    wheel,
    background_path,
    background_format,
    dpc_config_path,
    method,
    frames,
    panel_color,
    panel_intensity,
    confirm_exclusive_camera,
    *,
    require_idle,
    snap,
    publish,
    backend="cupy",
    gpu_id=0,
    model="dpc",
    alternate_background_path="",
    alternate_config_path="",
    alternate_panel_intensity=0,
    mode_switch=None,
    mode_changed=None,
):
    """Load or reduce a reference and publish each reconstructed phase image."""
    if type(frames) is not int or frames < 0:
        raise ValueError(
            "Frames must be zero for continuous streaming or a positive count"
        )
    if method not in ("tikhonov", "tv") or background_format not in (
        "median",
        "cycles",
    ):
        raise ValueError("Specify a DPC solver method and TIFF reference format")
    if model == "qobm" and method != "tikhonov":
        raise ValueError("qOBM supports Tikhonov reconstruction")
    inputs = {
        model: (background_path, background_format, dpc_config_path, panel_intensity)
    }
    if alternate_background_path:
        if Path(background_path).resolve() == Path(alternate_background_path).resolve():
            raise ValueError(
                "DPC and qOBM switching requires separate background TIFFs"
            )
        alternate_model = "qobm" if model == "dpc" else "dpc"
        inputs[alternate_model] = (
            alternate_background_path,
            "median",
            alternate_config_path or dpc_config_path,
            alternate_panel_intensity or panel_intensity,
        )
    settings_by_model = {}
    for mode, (_, _, _, intensity) in inputs.items():
        settings_by_model[mode] = yield from _preflight(
            camera,
            mcu,
            wheel,
            panel_color,
            intensity,
            confirm_exclusive_camera,
            require_idle,
            mode,
        )
    workers = {}
    switching = bool(alternate_background_path and mode_switch is not None)
    armed = False
    completed = 0

    def acquire():
        nonlocal armed, completed
        yield from bps.clear_checkpoint()
        for mode, (reference, format_, config, _) in inputs.items():
            solver_method = "tikhonov" if mode == "qobm" else method
            worker = workers[mode] = DpcStreamWorker(
                config,
                reference,
                format_,
                solver_method,
                backend,
                gpu_id,
                model=mode,
            )
            prepared = yield from _bounded_call(
                lambda worker=worker: asyncio.to_thread(worker.prepare),
                timeout_s=120,
                what=f"prepare the Redsun {mode} reference and solver",
            )
            settings = settings_by_model[mode]
            if tuple(prepared["shape"]) != tuple(settings["roi_xywh"][:1:-1]):
                raise ValueError(
                    f"{mode} background image dimensions do not match the camera ROI"
                )
            _require_reference_match(prepared["reference_settings"], settings)
        armed = True
        active = None
        if switching:
            mode_switch.enable(model)
        last = None
        while frames == 0 or completed < frames:
            mode = (mode_switch.requested or model) if switching else model
            settings = settings_by_model[mode]
            intensity = inputs[mode][3]
            current = yield from _bounded_call(
                lambda intensity=intensity, mode=mode: _settings(
                    camera, wheel, panel_color, intensity, mode
                ),
                timeout_s=10,
                what="verify live phase capture settings",
            )
            _require_reference_match(settings, current)
            if active != mode:
                yield from _arm(mcu, light, settings)
                active = mode
                if switching and mode_changed is not None:
                    mode_changed(active)
            shots, last = yield from _cycle(camera, mcu, settings, last, snap)
            phase = yield from _bounded_call(
                lambda mode=mode, shots=shots: asyncio.to_thread(
                    workers[mode].solve, shots
                ),
                timeout_s=30,
                what=f"reconstruct live {mode} phase",
            )
            publish(f"{PHASE_LAYERS[mode]}-buffer", phase)
            completed += 1

    def close_workers():
        with ExitStack() as cleanup:
            for worker in workers.values():
                cleanup.callback(worker.close)

    def cleanup():
        if switching:
            mode_switch.disable()
        try:
            if armed:
                yield from _blank(mcu)
        finally:
            try:
                if workers:
                    yield from _bounded_call(
                        lambda: asyncio.to_thread(close_workers),
                        timeout_s=15,
                        what="close the phase workers",
                    )
            finally:
                if switching and mode_changed is not None:
                    mode_changed(None)

    yield from bpp.run_wrapper(
        bpp.finalize_wrapper(acquire(), cleanup()),
        md={
            "plan_name": "arh_stream_dpc",
            "background_path": str(background_path),
            "background_format": background_format,
            "dpc_method": method,
            "dpc_config_path": str(dpc_config_path),
            "capture_settings": settings_by_model[model],
            "dpc_backend": backend,
            "phase_model": model,
            "phase_units": "radian",
            "phase_layer": PHASE_LAYERS[model],
            "alternate_background_path": alternate_background_path,
            "phase_capture_settings": settings_by_model,
        },
    )
    return completed
