"""Exercise the DPC GUI plans without a camera, stage or Qt application."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import yaml
from bluesky import RunEngine
from bluesky import plan_stubs as bps
from bluesky.utils import RunEngineInterrupted
from ophyd_async.core import soft_signal_rw
from redsun.aio import run_coro
from redsun.presenter.plan_spec import create_plan_spec

from redsun_aht.device.mmcore.camera import MMCamera
from redsun_aht.plans import dpc_stream
from redsun_aht.presenter.arh import ArhPresenter
from redsun_aht.robotic.device.asi._service import AsiFilterWheel
from redsun_aht.robotic.device.auxiliary import LumencorSpectra, UnifiedEmmsh
from redsun_aht.robotic.dpc_stream_worker import DpcStreamWorker, read_reference
from redsun_aht.scientific.reconstruction.quantitative import _normalize_dpc


def test_visible_plan_specs():
    devices = dict(
        camera=MMCamera("camera", path_provider=lambda: None),
        mcu=UnifiedEmmsh("mcu"),
        light=LumencorSpectra("light"),
        wheel=AsiFilterWheel("wheel"),
    )
    plans = ArhPresenter("arh").plan_map()
    for name in ("arh_snap_dpc_background", "arh_stream_dpc"):
        assert create_plan_spec(plans[name]["plan"], devices).parameters
        assert name not in ArhPresenter("arh", include_due_dpct=False).plan_map()


def test_raw_reference_reduces_four_patterns_independently(tmp_path):
    expected = np.arange(4, dtype=np.uint16)[:, None, None] * 100 + np.ones(
        (4, 16, 18), np.uint16
    )
    cycles = np.stack([expected, expected + 2, expected + 50])
    path = tmp_path / "cycles.tif"
    tifffile.imwrite(
        path,
        cycles.reshape(-1, 16, 18),
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    median, metadata, acquisition_order = read_reference(path, "cycles")
    np.testing.assert_array_equal(median, expected + 2)
    assert metadata is None and acquisition_order
    with pytest.raises(ValueError, match="exactly four"):
        read_reference(path, "median")


def test_device_normalization_matches_pyhololab_reflected_window():
    from scipy.ndimage import uniform_filter

    images = (
        np.random.default_rng(0).uniform(0.5, 1.5, size=(4, 16, 18)).astype(np.float32)
    )
    expected = np.stack([im / uniform_filter(im, size=8) for im in images])
    expected /= expected.mean(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(_normalize_dpc(np, images), expected - 1, atol=7e-7)


@pytest.mark.parametrize("method", ["tikhonov", "tv"])
def test_redsun_worker_uses_reference_and_preserves_phase_sign(tmp_path, method):
    order = [2, 0, 3, 1]
    config = tmp_path / "dpc.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "optical_setup": {
                    "wavelength_um": 0.53,
                    "pixel_size_um": 0.645,
                    "numerical_aperture": 0.3,
                },
                "solvers": {
                    "dpc": {
                        "src_azimuth_agl_deg": [0, 270, 180, 90],
                        "background_removal_params": {"shots_order": order},
                        "properties": {"solver_params": {"tv_iter": 2}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # A legacy median is stored in solver order, while camera frames are in acquisition
    # order.
    blank = np.broadcast_to(
        np.array([6000, 7000, 8000, 9000], dtype=np.uint16)[:, None, None], (4, 32, 40)
    ).copy()
    median = tmp_path / "reference.tif"
    tifffile.imwrite(
        median, blank[order], photometric="minisblack", metadata={"axes": "CYX"}
    )
    contrast = np.rint(250 * np.sin(2 * np.pi * np.arange(40) / 8)).astype(np.int32)
    first, opposite = blank.copy(), blank.copy()
    first[order[1]] = blank[order[1]] + contrast
    opposite[order[1]] = blank[order[1]] - contrast
    worker = DpcStreamWorker(config, median, "median", method, "cpu", 0)
    try:
        ready = worker.prepare()
        assert ready["solver"] == "redsun_aht.dpc" and ready["shots_order"] == order
        np.testing.assert_allclose(worker.solve(blank), 0, atol=1e-7)
        positive, negative = worker.solve(first), worker.solve(opposite)
        assert positive.dtype == np.float32 and np.std(positive) > 1e-3
        assert np.corrcoef(positive.ravel(), negative.ravel())[0, 1] < -0.995
    finally:
        worker.close()


@pytest.mark.parametrize(
    "model,patterns,layer",
    [
        ("dpc", [11, 12, 13, 14], dpc_stream.DPC_LAYER),
        ("qobm", [1, 2, 3, 4], dpc_stream.QOBM_LAYER),
    ],
)
def test_snap_then_stream_returns_new_phase_and_blanks_on_failure(
    tmp_path, monkeypatch, model, patterns, layer
):
    camera = SimpleNamespace(
        acquire=soft_signal_rw(bool, False),
        capture=soft_signal_rw(bool, False),
        roi=soft_signal_rw(str, "0,0,18,16"),
        exposure=soft_signal_rw(float, 100),
    )
    mcu = SimpleNamespace(
        software_dpct_enabled=soft_signal_rw(bool, model == "dpc"),
        led_pixels=soft_signal_rw(int, 61),
        blank=soft_signal_rw(bool, False),
        led_array_request=soft_signal_rw(str, ""),
        dpct_pattern=soft_signal_rw(int, 0),
    )
    light = SimpleNamespace(shutter_open=soft_signal_rw(bool, True))
    wheel = SimpleNamespace(
        last_slot=soft_signal_rw(int, 6), busy=soft_signal_rw(bool, False)
    )
    sequence = []

    def snap(_):
        if model == "qobm":
            request = json.loads((yield from bps.rd(mcu.led_array_request)))
            assert request["action"] == "pwm"
            pattern = request["value"]
        else:
            pattern = yield from bps.rd(mcu.dpct_pattern)
        sequence.append(pattern)
        count = len(sequence)
        return count, np.full(
            (16, 18), pattern * 10 + (count - 1) // 4, dtype=np.uint16
        )

    monkeypatch.setattr(ArhPresenter, "_snap", staticmethod(snap))
    plan_map = ArhPresenter("arh").plan_map()
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    path = tmp_path / "reference.tif"
    args = (camera, mcu, light, wheel)
    assert engine(
        plan_map["arh_snap_dpc_background"]["plan"](
            *args, str(path), cycles=3, confirm_exclusive_camera=True, model=model
        )
    ).plan_result == str(path)
    median, settings, shuffled = read_reference(path, "median")
    np.testing.assert_array_equal(
        median[:, 0, 0], [pattern * 10 + 1 for pattern in patterns]
    )
    assert shuffled and settings["cycles"] == 3

    instances = []

    class Worker:
        def __init__(self, *args, **kwargs):
            self.closed = False
            instances.append(self)

        def prepare(self):
            return dict(shape=[16, 18], reference_settings=settings)

        def solve(self, shots):
            return shots[0].astype(np.float32) - 120

        def close(self):
            self.closed = True

    monkeypatch.setattr(dpc_stream, "DpcStreamWorker", Worker)
    presenter = ArhPresenter("arh")
    published = []
    presenter.preview_frame = published.append
    plan = presenter.plan_map()["arh_stream_dpc"]["plan"]
    stream_args = (*args, str(path), "config.yml")
    assert (
        engine(
            plan(*stream_args, frames=2, confirm_exclusive_camera=True, model=model)
        ).plan_result
        == 2
    )
    assert sequence == patterns * 5 and instances[-1].closed
    assert len(published) == 2
    assert published[-1][f"{layer}-buffer"]["value"][0, 0] == patterns[0] * 10 + 4 - 120
    assert run_coro(mcu.blank.get_value()) and not run_coro(
        light.shutter_open.get_value()
    )

    async def set_exposure(value):
        await camera.exposure.set(value)

    run_coro(set_exposure(50))
    with pytest.raises(ValueError, match="differs from the current settings"):
        engine(plan(*stream_args, frames=2, confirm_exclusive_camera=True, model=model))
    assert len(sequence) == 20 and instances[-1].closed

    def solver_error(self, shots):
        raise RuntimeError("fixture solver failed")

    run_coro(set_exposure(100))
    solve = Worker.solve
    monkeypatch.setattr(Worker, "solve", solver_error)
    with pytest.raises(RuntimeError, match="fixture solver failed"):
        engine(plan(*stream_args, frames=2, confirm_exclusive_camera=True, model=model))
    assert (
        len(sequence) == 24 and instances[-1].closed and run_coro(mcu.blank.get_value())
    )

    monkeypatch.setattr(Worker, "solve", solve)
    stopped = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def on_phase(readings):
            assert not stopped, "The continuous stream ignored Stop"
            stopped.append(pool.submit(engine.stop))

        presenter.preview_frame = on_phase
        with pytest.raises(RunEngineInterrupted):
            engine(plan(*stream_args, confirm_exclusive_camera=True, model=model))
        stopped[0].result(timeout=5)
    assert instances[-1].closed and run_coro(mcu.blank.get_value())


def test_live_mode_requests_switch_only_between_complete_cycles(tmp_path, monkeypatch):
    camera = SimpleNamespace(
        acquire=soft_signal_rw(bool, False),
        capture=soft_signal_rw(bool, False),
        roi=soft_signal_rw(str, "0,0,18,16"),
        exposure=soft_signal_rw(float, 100),
    )
    mcu = SimpleNamespace(
        software_dpct_enabled=soft_signal_rw(bool, True),
        led_pixels=soft_signal_rw(int, 61),
        blank=soft_signal_rw(bool, False),
        led_array_request=soft_signal_rw(str, "{}"),
        dpct_pattern=soft_signal_rw(int, 0),
    )
    wheel = SimpleNamespace(
        last_slot=soft_signal_rw(int, 6), busy=soft_signal_rw(bool, False)
    )
    light = SimpleNamespace(shutter_open=soft_signal_rw(bool, True))
    presenter = ArhPresenter("arh")
    state, published, sequence, workers = [], [], [], {}
    presenter.phase_mode_changed = state.append
    presenter.preview_frame = published.append

    def snap(_):
        request = json.loads((yield from bps.rd(mcu.led_array_request)))
        pattern = (
            request["value"]
            if request.get("action") == "pwm"
            else (yield from bps.rd(mcu.dpct_pattern))
        )
        sequence.append(pattern)
        # Requests made during both kinds of capture must wait until the cycle ends.
        if len(sequence) == 2:
            presenter.phase_mode_switch.request("qobm")
        if len(sequence) == 6:
            presenter.phase_mode_switch.request("dpc")
        return len(sequence), np.full((16, 18), pattern, dtype=np.uint16)

    class Worker:
        def __init__(self, config, reference, kind, method, backend, gpu_id, *, model):
            self.model = model
            self.closed = False
            workers[model] = self
            assert (config, reference, method) == {
                "dpc": ("dpc.yml", str(tmp_path / "dpc.tif"), "tv"),
                "qobm": ("qobm.yml", str(tmp_path / "qobm.tif"), "tikhonov"),
            }[model]

        def prepare(self):
            optics = dict(roi_xywh=[0, 0, 18, 16], exposure_ms=100, filter_slot=6)
            reference = (
                dict(
                    panel_color="green",
                    panel_intensity=8,
                    pattern_commands=[11, 12, 13, 14],
                )
                if self.model == "dpc"
                else dict(
                    illumination="qobm_pwm",
                    pwm_intensity=24,
                    pattern_commands=[1, 2, 3, 4],
                )
            )
            return dict(shape=[16, 18], reference_settings=optics | reference)

        def solve(self, shots):
            expected = [11, 12, 13, 14] if self.model == "dpc" else [1, 2, 3, 4]
            np.testing.assert_array_equal(shots[:, 0, 0], expected)
            return shots[0].astype(np.float32)

        def close(self):
            self.closed = True

    monkeypatch.setattr(ArhPresenter, "_snap", staticmethod(snap))
    monkeypatch.setattr(dpc_stream, "DpcStreamWorker", Worker)
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    result = engine(
        presenter.stream_dpc(
            camera,
            mcu,
            light,
            wheel,
            str(tmp_path / "dpc.tif"),
            "dpc.yml",
            frames=3,
            method="tv",
            confirm_exclusive_camera=True,
            alternate_background_path=str(tmp_path / "qobm.tif"),
            alternate_config_path="qobm.yml",
            alternate_panel_intensity=24,
        )
    )
    assert result.plan_result == 3
    assert state == ["dpc", "qobm", "dpc", None]
    assert sequence == [11, 12, 13, 14, 1, 2, 3, 4, 11, 12, 13, 14]
    assert [next(iter(item)) for item in published] == [
        f"{dpc_stream.DPC_LAYER}-buffer",
        f"{dpc_stream.QOBM_LAYER}-buffer",
        f"{dpc_stream.DPC_LAYER}-buffer",
    ]
    assert presenter.phase_mode_switch.requested is None
    assert all(worker.closed for worker in workers.values()) and run_coro(
        mcu.blank.get_value()
    )
