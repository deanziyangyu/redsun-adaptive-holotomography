"""Exercise the app's tiled preview admission and five-shot frame contract."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from bluesky import RunEngine
from redsun.presenter.plan_spec import create_plan_spec
from test_arh_virtual_reorientation import calibration

from redsun_aht.device.mmcore.camera import MMCamera
from redsun_aht.plans.reorientation_acquisition import (
    PREVIEW,
    REVIEW,
    _shots,
    reviewed_preview,
)
from redsun_aht.plans.single_field_reorientation import RECIPE as SINGLE_FIELD_RECIPE
from redsun_aht.plans.tiled_reorientation import RECIPE
from redsun_aht.presenter.arh import ArhPresenter
from redsun_aht.robotic.device.asi._service import AsiFilterWheel, AsiSerialStage
from redsun_aht.robotic.device.auxiliary import LumencorSpectra, UnifiedEmmsh


def test_registered_preview_tracks_specimen_tiles_and_requires_exact_review(tmp_path):
    source = tmp_path / "calibration.json"
    source.write_text(json.dumps(calibration()), encoding="utf-8")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            dict(
                schema=RECIPE,
                rows=2,
                columns=2,
                pitch_xy_um=[30, 40],
                calibrated_point_xyz_um=[20, 30, 0],
                grid_reference_xyz_um=[100, 200, 30],
                transfer_lx4000_xyz_um=[100, 200, 5],
                transfer_zdt_tenths=0,
                zdt_um_per_tenth=1,
                stage_xy_to_image_uv_px_per_um=[[1, 0], [0, 1]],
                camera_roi_yx=[64, 96],
                exposure_ms=100,
                maximum_xy_backlash_um=[5, 5],
                rotary_takeup={
                    axis: dict(steps=1, reference=-1, flank=-1)
                    for axis in ("roll", "pitch", "yaw")
                },
                views=[
                    dict(id="zero", delta_counts={}, z_step_tenths=6),
                    dict(id="roll", delta_counts={"roll": 1}, z_step_tenths=12),
                ],
            )
        ),
        encoding="utf-8",
    )
    plans = ArhPresenter("arh", slar_python="unused.exe").plan_map()
    devices = dict(
        stage=AsiSerialStage("fixture-stage"),
        camera=MMCamera("fixture-camera", path_provider=lambda: None),
        mcu=UnifiedEmmsh("fixture-mcu"),
        light=LumencorSpectra("fixture-light"),
        wheel=AsiFilterWheel("fixture-wheel"),
    )
    for name in ("preview", "acquire", "reconstruct"):
        assert create_plan_spec(
            plans[f"arh_{name}_tiled_reorientation"]["plan"], devices
        ).parameters
    preview = tmp_path / "preview.json"
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    result = engine(
        plans["arh_preview_tiled_reorientation"]["plan"](
            str(source), str(recipe), str(preview)
        )
    )
    assert result.plan_result == str(preview)
    data = json.loads(preview.read_bytes())
    zero, roll = data["views"]
    assert [tile["grid"] for tile in zero["tiles"]] == [[0, 0], [0, 1], [1, 1], [1, 0]]
    assert roll["enter_rotary"] == [["roll", 3], ["roll", 2]]
    assert roll["return_rotary"] == [["roll", 1]]
    assert [t["specimen_center_xyz_um"] for t in roll["tiles"]] == [
        t["specimen_center_xyz_um"] for t in zero["tiles"]
    ]
    assert (
        roll["tiles"][0]["predicted_controller_xyz_um"]
        != zero["tiles"][0]["predicted_controller_xyz_um"]
    )
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            dict(
                schema=REVIEW,
                collision_free=True,
                view_query_counts={"zero": 100, "roll": 100},
                preview_sha256=hashlib.sha256(preview.read_bytes()).hexdigest(),
            )
        ),
        encoding="utf-8",
    )
    assert reviewed_preview(preview, review)[0] == data
    with preview.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="exact preview"):
        reviewed_preview(preview, review)


def test_single_field_preview_supports_a_target_only_recipe_with_calibrated_yaw(
    tmp_path,
):
    model = calibration()
    model["axis_lines"]["yaw"] = dict(
        point_xyz_um=[0, 0, 0],
        positive_direction_xyz=[0, 0, 1],
        deg_per_count=90,
        max_abs_delta_counts=2,
    )
    source = tmp_path / "calibration.json"
    recipe = tmp_path / "single.json"
    preview = tmp_path / "preview.json"
    source.write_text(json.dumps(model), encoding="utf-8")
    recipe.write_text(
        json.dumps(
            dict(
                schema=SINGLE_FIELD_RECIPE,
                calibrated_point_xyz_um=[20, 30, 0],
                field_reference_xyz_um=[100, 200, 30],
                transfer_lx4000_xyz_um=[100, 200, 5],
                transfer_zdt_tenths=0,
                zdt_um_per_tenth=1,
                camera_roi_yx=[64, 96],
                exposure_ms=100,
                maximum_xy_backlash_um=[5, 5],
                rotary_takeup={
                    axis: dict(steps=1, reference=-1, flank=-1)
                    for axis in ("roll", "pitch", "yaw")
                },
                views=[dict(id="yaw", delta_counts={"yaw": 1})],
            )
        ),
        encoding="utf-8",
    )
    plan = ArhPresenter("arh", include_due_plans=False).plan_map()[
        "arh_preview_single_field_reorientation"
    ]["plan"]
    assert len(create_plan_spec(plan, {}).parameters) == 3
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    assert engine(plan(str(source), str(recipe), str(preview))).plan_result == str(
        preview
    )
    data = json.loads(preview.read_bytes())
    assert data["layout"] == "single_field"
    assert data["stage_xy_to_image_uv_px_per_um"] is None
    (view,) = data["views"]
    (field,) = view["tiles"]
    assert field["predicted_controller_xyz_um"] == pytest.approx([50, 190, 30])
    assert field["zdt_targets"] == [30] and field["scout_targets"] == []
    assert view["enter_rotary"] == [["yaw", 2], ["yaw", 1]]
    assert view["return_rotary"] == [["yaw", 0]]


class Signal:
    def __init__(self, value=None, callback=None):
        self.value = value
        self.callback = callback

    async def get_value(self, *, cached=False):
        return self.value

    async def set(self, value, *, timeout):
        self.value = value
        if self.callback is not None:
            self.callback(value)


@pytest.mark.asyncio
async def test_tiled_shots_capture_interleaved_frames_at_one_measured_depth_per_plane():
    shape = (16, 16)
    targets = [-20, -10]
    patterns = [5, 1, 2, 3, 4]
    camera = SimpleNamespace(frame_count=Signal(0), buffer=Signal())
    light = SimpleNamespace(shutter_open=Signal(False))
    mcu = SimpleNamespace(zdt_status=Signal(), zdt_abort=Signal())
    requests, exposures = [], []
    index = 0

    def snap(_):
        exposures.append(light.shutter_open.value)
        camera.frame_count.value += 1
        camera.buffer.value = np.full(shape, camera.frame_count.value, dtype=np.uint16)

    def poll(run):
        plane, col = divmod(index, 5)
        status = dict(
            run_id=run,
            state="complete" if plane == 2 else "waiting_capture",
            edges=index,
        )
        if plane < 2:
            status.update(
                plane=plane,
                pattern=patterns[col],
                target_tenths=targets[plane],
                actual_tenths=targets[plane] + 1,
                encoder=350 + plane,
                settled_ms=13,
            )
        mcu.zdt_status.value = json.dumps(status)

    def acknowledge(value):
        nonlocal index
        assert value == f"{requests[0]['run_id']} {index}"
        index += 1

    camera.snap_request = Signal(callback=snap)
    mcu.zdt_start = Signal(
        callback=lambda request: requests.append(json.loads(request))
    )
    mcu.zdt_status_request = Signal(callback=poll)
    mcu.zdt_captured = Signal(callback=acknowledge)
    frames, evidence = await _shots(
        mcu, camera, light, targets, [-25, 0], patterns, 8, shape
    )
    assert requests[0]["shot_patterns"] == patterns
    np.testing.assert_array_equal(frames[:, :, 0, 0], np.arange(1, 11).reshape(2, 5))
    assert exposures == [True, False, False, False, False] * 2
    assert [plane["actual_tenths"] for plane in evidence] == [-19, -9]
    assert [plane["encoder"] for plane in evidence] == [350, 351]
    assert mcu.zdt_abort.value is None


@pytest.mark.parametrize("single_field", [False, True])
def test_capture_plan_commits_field_and_verifies_return(
    tmp_path, monkeypatch, single_field
):
    takeup = {
        axis: dict(steps=1, reference=-1, flank=-1) for axis in ("roll", "pitch", "yaw")
    }
    counts = dict(roll=1, pitch=1, yaw=0)
    anchor = [100, 200, 4]
    targets = [0] if single_field else [-1, 0, 1]
    tile = dict(
        id="field" if single_field else "tile-00",
        grid=[0, 0],
        zdt_targets=targets,
        xy_route_um=[[110, 200]],
        scout_targets=[],
        zdt_window=[-6, 6],
    )
    entered = [["roll", 3], ["roll", 2]] if single_field else []
    returned = [["roll", 1]] if single_field else []
    target_counts = {**counts, "roll": 2} if single_field else counts
    view = dict(
        id="roll" if single_field else "zero",
        enter_rotary=entered,
        return_rotary=returned,
        rotary_targets=target_counts,
        tiles=[tile],
        return_xy_route_um=[anchor[:2]],
    )
    optics = dict(
        channel="470_cyan", excitation_pct=100, filter_slot=6, dpc_panel_intensity=8
    )
    preview = dict(
        schema=PREVIEW,
        views=[view],
        transfer_lx4000_xyz_um=anchor,
        transfer_zdt_tenths=0,
        zdt_um_per_tenth=1,
        reference_counts=counts,
        rotary_takeup=takeup,
        optics=optics,
        camera_roi_yx=[16, 16],
        camera_roi_xy_origin=[0, 0],
        exposure_ms=100,
        maximum_xy_backlash_um=[5, 5],
        allow_reviewed_xy_override=False,
    )
    if single_field:
        preview["layout"] = "single_field"
    source = tmp_path / "preview.json"
    source.write_text(json.dumps(preview), encoding="utf-8")
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            dict(
                schema=REVIEW,
                collision_free=True,
                view_query_counts={view["id"]: 100},
                preview_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            )
        ),
        encoding="utf-8",
    )

    class Axis:
        def __init__(self, position):
            self.position = Signal(position)

    stage = SimpleNamespace(
        axis=dict(zip("xyz", map(Axis, anchor), strict=True)),
        motion=SimpleNamespace(
            profile=Signal(
                json.dumps({axis: dict(backlash_mm=0.005) for axis in "xy"})
            ),
            xy_limits=Signal(json.dumps(dict(x=[0, 200], y=[0, 300]))),
            stop_=Signal(False),
        ),
    )
    camera = SimpleNamespace(
        acquire=Signal(False),
        capture=Signal(False),
        roi=Signal("0,0,16,16"),
        exposure=Signal(100),
    )
    webcam = SimpleNamespace(
        name="workcell",
        acquire=Signal(False),
        capture=Signal(False),
        frame_count=Signal(0),
        buffer=Signal(np.full((24, 32), 100, dtype=np.uint8)),
    )
    webcam.snap_request = Signal(
        callback=lambda _: setattr(
            webcam.frame_count, "value", webcam.frame_count.value + 1
        )
    )
    light = SimpleNamespace(shutter_open=Signal(), channel=Signal(), intensity=Signal())
    wheel = SimpleNamespace(slot=Signal(), last_slot=Signal(6), busy=Signal(False))
    witness = dict(
        steps=dict(counts),
        takeup={axis: settings.copy() for axis, settings in takeup.items()},
        rotary_limits={axis: [-128, 128] for axis in counts},
    )
    moves = []

    async def read_zdt():
        return 0

    async def move_zdt(target, *, window):
        moves.append((target, window))

    mcu = SimpleNamespace(
        zdt_controller_lead_um_per_rev=Signal(3600),
        read_zdt_position=read_zdt,
        move_zdt=move_zdt,
        zdt_software_enabled=Signal(True),
        rotary_witness_request=Signal(),
        rotary_witness=Signal(json.dumps(witness)),
        blank=Signal(),
        led_array_request=Signal(),
        enable_rotary=Signal(),
        stop_=Signal(),
    )

    def observe_rotary(request):
        if request != "read":
            axis, target = request.split("=")
            target = int(target)
            witness["takeup"][axis]["flank"] = (
                1 if target > witness["steps"][axis] else -1
            )
            witness["steps"][axis] = target
        mcu.rotary_witness.value = json.dumps(witness)

    mcu.rotary_witness_request.callback = observe_rotary

    async def fake_shots(
        mcu, camera, light, targets, window, patterns, intensity, shape, *, dark=False
    ):
        return (
            np.full(
                (len(targets), len(patterns), *shape),
                0 if dark else 20,
                dtype=np.uint16,
            ),
            [dict(target_tenths=target, actual_tenths=target) for target in targets],
        )

    monkeypatch.setattr("redsun_aht.plans.reorientation_acquisition._shots", fake_shots)
    presenter = ArhPresenter("arh")
    published = []
    presenter.preview_frame = published.append
    mode = "single_field" if single_field else "tiled"
    plan = presenter.plan_map()[f"arh_acquire_{mode}_reorientation"]["plan"]
    output = tmp_path / "capture"
    engine = RunEngine({}, context_managers=[], call_returns_result=True)
    result = engine(
        plan(
            stage,
            camera,
            mcu,
            light,
            wheel,
            str(source),
            str(review),
            str(output),
            True,
            webcam=[webcam],
        )
    )
    path = output / "capture.json"
    receipt = json.loads(path.read_bytes())
    assert result.plan_result == str(path)
    assert receipt["status"] == "complete" and receipt["return_xyz_um"] == anchor
    assert receipt["views"][view["id"]]["return_rotary"]["steps"] == counts
    assert receipt["views"][view["id"]]["held"]["steps"] == target_counts
    assert receipt["tiles"][0]["measured_lx4000_xyz_um"] == [110, 200, 4]
    assert moves == [(0, (-6, 6))]
    transfer = "field_transfer" if single_field else "tile_transfer"
    assert [pose["phase"] for pose in receipt["poses"]] == [
        "view_enter",
        transfer,
        "view_return",
    ]
    assert (output / receipt["poses"][0]["workcell_png"]).is_file()
    assert (output / receipt["poses"][-1]["workcell_png"]).is_file()
    assert len(published) == 2 and "workcell-buffer" in published[0]
    assert light.channel.value == "off" and mcu.stop_.value is True
    with tifffile.TiffFile(output / receipt["tiles"][0]["science"]["path"]) as stream:
        assert stream.series[0].shape == (
            (5, 16, 16) if single_field else (3, 5, 16, 16)
        )
        assert stream.series[0].axes == ("CYX" if single_field else "ZCYX")
