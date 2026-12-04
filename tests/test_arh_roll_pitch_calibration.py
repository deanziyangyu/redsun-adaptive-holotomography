"""Drive the registered calibration chain with synthetic DPC and mock positioners."""

import hashlib
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
from typing import Annotated, ClassVar
from unittest.mock import Mock

import numpy as np
import pytest
from bluesky import RunEngine
from redsun import AsPresenter, Declare, Session
from redsun.compute import ProcessPool
from redsun.presenter.plan_spec import create_plan_spec
from test_arh_tiled_reorientation import Signal

from redsun_aht.configurations.wiring import DetectorPreview, DetectorPreviewSource
from redsun_aht.device.mmcore.camera import MMCamera
from redsun_aht.plans import reorientation_acquisition
from redsun_aht.plans import roll_pitch_calibration as calibration
from redsun_aht.plans.roll_pitch_fit import focus_peak, plane
from redsun_aht.plans.roll_pitch_workflow import (
    ACQUIRE_PLAN,
    FIT_PLAN,
    PREVIEW_PLAN,
    WORKFLOW_LAYER,
    workflow,
)
from redsun_aht.presenter.acquisition import ArhAcquisitionPresenter
from redsun_aht.presenter.arh import ArhPresenter
from redsun_aht.presenter.detector import DetectorPresenter
from redsun_aht.robotic.device.asi._service import AsiFilterWheel, AsiSerialStage
from redsun_aht.robotic.device.auxiliary import LumencorSpectra, UnifiedEmmsh
from redsun_aht.view.preview import PreviewLayerController


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


def test_three_point_plane_and_ambiguous_focus_window():
    result = plane([[0, 0], [1000, 0], [0, 1000]], [10, 12, 7])
    assert result["slope_um_per_mm"] == pytest.approx([2, -3])
    assert result["residual_dof"] == 0 and result["rms_um"] is None
    assert plane([[0, 0], [1000, 0], [2000, 0]], [10, 12, 7]) is None

    def trace(scores):
        return [
            dict(zdt_um=i, uv=[20, 20], correlation=0.9, energy=[score, score])
            for i, score in enumerate(scores)
        ]

    assert focus_peak(trace([2, 7, 10, 5]), drop_confirmations=2) is None
    assert focus_peak(trace([2, 7, 10, 5, 2]), drop_confirmations=2)[
        "zdt_um"
    ] == pytest.approx(1.875)
    assert focus_peak(trace([2, 10, 4, 9.8, 3, 1])) is None


def test_workflow_launch_reaches_the_image_layer(tmp_path):
    app = ArhPresenter("arh", include_due_plans=False)
    planner = ArhAcquisitionPresenter("acquisition", devices={})
    preview = DetectorPreview()
    app.preview_frame = preview.update_layers
    completed = Event()
    planner.sig_plan_done.connect(lambda _: completed.set())
    try:
        planner.setup(
            {"arh": app, "detector": DetectorPresenter("detector", detectors={})},
            {},
            Mock(),
        )
        planner.launch("arh_roll_pitch_workflow", {"workspace_path": str(tmp_path)})
        assert completed.wait(10)
        source = DetectorPreviewSource(preview, WORKFLOW_LAYER)
        viewer = Mock(layers={})
        controller = PreviewLayerController(viewer, name=WORKFLOW_LAYER)
        assert controller.refresh(source.snapshot())
        viewer.add_image.assert_called_once()
        assert viewer.add_image.call_args.kwargs["name"] == WORKFLOW_LAYER
        assert read(tmp_path / "workflow.json")["stages"][0]["status"] == "ready"
    finally:
        planner.shutdown()


def test_registered_roll_pitch_chain_runs_and_validates_dependency_hashes(
    tmp_path, monkeypatch
):
    counts = dict(roll=0, pitch=0, yaw=0)
    takeup = {axis: dict(steps=2, reference=-1, flank=-1) for axis in counts}
    config = dict(
        schema=calibration.RECIPE,
        transfer_lx4000_xyz_um=[0, 0, 432.84],
        transfer_zdt_tenths=0,
        zdt_um_per_tenth=1,
        reference_counts=counts,
        rotary_takeup=takeup,
        camera_roi_yx=[64, 64],
        exposure_ms=100,
        maximum_xy_backlash_um=[6, 6],
        stage_xy_to_image_uv_px_per_um=[[1, 0], [0, 1]],
        survey_center_xyz_um=[0, 0, 0],
        survey_pitch_xy_um=[80, 80],
        focus_planes=7,
        focus_step_um=4,
    )
    save(tmp_path / "recipe.json", config)
    background = tmp_path / "background.tif"
    dpc_config = tmp_path / "config.yml"
    background.write_bytes(b"fixture background")
    dpc_config.write_bytes(b"fixture DPC")
    app = ArhPresenter("arh")
    plans = app.plan_map()
    devices = dict(
        stage=AsiSerialStage("stage:"),
        camera=MMCamera("camera:", path_provider=lambda: None),
        mcu=UnifiedEmmsh("mcu:"),
        light=LumencorSpectra("light:"),
        wheel=AsiFilterWheel("wheel:"),
    )
    for name in (PREVIEW_PLAN, ACQUIRE_PLAN, FIT_PLAN, "arh_roll_pitch_workflow"):
        assert create_plan_spec(plans[name]["plan"], devices).parameters

    f_writes = []
    xyz = [Signal(0), Signal(0), Signal(432.84, callback=f_writes.append)]
    stage = NS(
        axis={axis: NS(position=value) for axis, value in zip("xyz", xyz, strict=True)},
        motion=NS(
            profile=Signal('{"x":{"backlash_mm":0.006},"y":{"backlash_mm":0.006}}'),
            xy_limits=Signal('{"x":[-200,200],"y":[-200,200]}'),
            stop_=Signal(),
        ),
    )
    camera = NS(
        roi=Signal("0,0,64,64"),
        acquire=Signal(False),
        capture=Signal(False),
        exposure=Signal(100),
    )
    light = NS(shutter_open=Signal(), channel=Signal())
    wheel = NS(last_slot=Signal(6), busy=Signal(False))
    rotary = dict(
        steps=dict(counts),
        takeup={axis: entry.copy() for axis, entry in takeup.items()},
        rotary_limits={axis: [-57, 57] for axis in counts},
    )
    zdt = 0

    async def read_depth():
        return zdt

    async def move_depth(target, *, window):
        nonlocal zdt
        assert window[0] <= target <= window[1]
        zdt = target

    mcu = NS(
        read_zdt_position=read_depth,
        move_zdt=move_depth,
        zdt_controller_lead_um_per_rev=Signal(3600),
        zdt_software_enabled=Signal(True),
        blank=Signal(),
        led_array_request=Signal(),
        enable_rotary=Signal(),
        stop_=Signal(),
        rotary_witness=Signal(json.dumps(rotary)),
    )

    def observe(request):
        if request != "read":
            axis, target = request.split("=")
            target = int(target)
            rotary["takeup"][axis]["flank"] = (
                1 if target > rotary["steps"][axis] else -1
            )
            rotary["steps"][axis] = target
        mcu.rotary_witness.value = json.dumps(rotary)

    mcu.rotary_witness_request = Signal(callback=observe)
    template = np.random.default_rng(12).normal(size=(64, 64)).astype(np.float32)
    amplitude = 1.0

    async def snap(mcu, camera, light, targets, window, groups, intensity, shape):
        nonlocal zdt, amplitude
        assert list(groups) == [1, 2, 3, 4]
        (zdt,) = targets
        x, y, _ = [signal.value for signal in xyz]
        peak = (
            1 + rotary["steps"]["roll"] * x / 240 + rotary["steps"]["pitch"] * y / 240
        )
        amplitude = (
            0.0 if (x, y) == (0, 0) else float(np.exp(-(((zdt - peak) / 10) ** 2)))
        )
        shots = np.full((1, 4, *shape), 1000, np.uint16)
        if amplitude:
            contrast = 240 * np.sin(np.arange(shape[-1]) / 3)
            shots[0, 0] = 1000 + contrast
            shots[0, 2] = 1000 - contrast
        return shots, [dict(actual_tenths=zdt, encoder=400, target_tenths=zdt)]

    class Worker:
        def __init__(self, *args):
            pass

        def prepare(self):
            return dict(shape=(64, 64), reference_settings=None)

        def solve(self, _shots):
            return template * amplitude

        def close(self):
            pass

    monkeypatch.setattr(reorientation_acquisition, "_shots", snap)
    monkeypatch.setattr(calibration, "DpcStreamWorker", Worker)
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    published = {}
    app.preview_frame = published.update
    preview_plan, run_plan = plans[PREVIEW_PLAN]["plan"], plans[ACQUIRE_PLAN]["plan"]

    def preview(phase, extent=""):
        path = tmp_path / f"{phase}-preview.json"
        engine(preview_plan(str(tmp_path / "recipe.json"), str(path), extent))
        return path

    def review(path, phase):
        review_path = tmp_path / f"{phase}-review.json"
        save(
            review_path,
            dict(
                schema=reorientation_acquisition.REVIEW,
                collision_free=True,
                preview_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                view_query_counts={view["id"]: 1 for view in read(path)["views"]},
            ),
        )
        return review_path

    def run(path, review_path, name):
        return engine(
            run_plan(
                stage,
                camera,
                mcu,
                light,
                wheel,
                str(path),
                str(review_path),
                str(tmp_path / name),
                str(background),
                str(dpc_config),
                True,
                backend="cpu",
            )
        ).plan_result

    assert [row["status"] for row in workflow(tmp_path, plans)] == [
        "complete",
        "ready",
    ] + ["waiting"] * 6
    survey = preview("extent")
    extent = run(survey, review(survey, "extent"), "extent")
    assert len(read(extent)["corners"]) == 4
    assert all(row["grid"] != [1, 1] for row in read(extent)["corners"])
    probes = preview("probe", extent)
    fit = read(run(probes, review(probes, "probe"), "probes"))
    assert fit["status"] == "fit"
    assert fit["response"]["roll"]["slope_um_per_mm"] == pytest.approx([25, 0], abs=0.1)
    assert fit["response"]["pitch"]["slope_um_per_mm"] == pytest.approx(
        [0, 25], abs=0.1
    )
    assert fit["holdout"]["rms_um"] < config["focus_step_um"] / 6
    assert fit["planes"]["zero"]["residual_dof"] == 1
    assert fit["motion_eligible"] is False
    assert not f_writes and xyz[0].value == xyz[1].value == zdt == 0
    assert rotary["steps"] == counts and rotary["takeup"] == takeup
    status = engine(plans["arh_roll_pitch_workflow"]["plan"](str(tmp_path))).plan_result
    assert all(row["status"] == "complete" for row in read(status)["stages"])
    assert published["Roll/pitch workflow-buffer"]["value"].shape == (620, 850, 3)
    assert published["DPC phase (rad)-buffer"]["value"].shape == (64, 64)

    refit = tmp_path / "refit.json"
    engine(plans[FIT_PLAN]["plan"](str(tmp_path / "probes/capture.json"), str(refit)))
    assert read(refit) == fit

    class HeadlessRefitSession(Session):
        config: ClassVar[dict[str, object]] = {
            "session": "roll-pitch-refit",
            "strict": True,
            "presenters": {"arh_ctrl": {"include_due_plans": False}},
        }
        arh_ctrl: Annotated[AsPresenter[ArhPresenter], Declare(workers=1)]

    session = HeadlessRefitSession(
        {"storage": {"base_dir": str(tmp_path / "refit-session")}}
    )
    capture = tmp_path / "probes/capture.json"
    managed_fit = tmp_path / "managed-fit.json"
    try:
        session.build()
        assert session.pool_settings[ProcessPool, "arh_ctrl"].processes == 1
        managed = session.presenters["arh_ctrl"]
        assert isinstance(managed, ArhPresenter)
        executor = managed._fit_executor
        assert executor is not None
        managed_plan = managed.plan_map()[FIT_PLAN]["plan"]
        result = engine(managed_plan(str(capture), str(managed_fit)))
        assert result.plan_result == str(managed_fit)
        assert managed_fit.read_bytes() == refit.read_bytes()
        assert executor.usage().completed == 1
        with pytest.raises(FileExistsError):
            engine(managed_plan(str(capture), str(managed_fit)))
        assert managed_fit.read_bytes() == refit.read_bytes()
        failed_fit = tmp_path / "failed-fit.json"
        with pytest.raises(FileNotFoundError):
            engine(managed_plan(str(tmp_path / "missing.json"), str(failed_fit)))
        assert not failed_fit.exists()
    finally:
        session.shutdown()
    assert not session.pool_settings
    with pytest.raises(RuntimeError, match="shutdown"):
        executor.submit(calibration.compute_roll_pitch_report, capture)
    with survey.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    assert [row["status"] for row in workflow(tmp_path, plans)][2:] == ["invalid"] + [
        "waiting"
    ] * 5
    with pytest.raises(ValueError, match="exact preview"):
        run(survey, tmp_path / "extent-review.json", "bad-review")
