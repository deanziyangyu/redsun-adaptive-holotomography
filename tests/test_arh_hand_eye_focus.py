import hashlib
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from bluesky import RunEngine
from ophyd_async.core import soft_signal_rw

from redsun_aht.plans.hand_eye import prismatic_focus_path
from redsun_aht.plans.hand_eye_ecc import EccMeasurement, RtasptGpuEcc
from redsun_aht.plans.hand_eye_registration import Pair, prepare_registration
from redsun_aht.plans.hand_eye_verify import verify_region
from redsun_aht.presenter.arh import ArhPresenter


def test_ecc_reports_content_and_placement_and_rejects_an_inconsistent_reverse():
    ecc = RtasptGpuEcc.__new__(RtasptGpuEcc)
    frames = [np.zeros((64, 64)), np.ones((64, 64))]
    forward = np.array([[1, 0, 3], [0, 1, -2]], dtype=float)
    reverse = np.array([[1, 0, -3], [0, 1, 2]], dtype=float)
    replies = iter([(forward, 0.99), (reverse, 0.98)])

    def fit(reference, moving, *, backend, pyramid_levels):
        assert backend == "cupy" and pyramid_levels == 3
        return next(replies)

    ecc._fit = fit
    result = ecc.measure(*frames)
    assert result.status == "accepted_image_registration"
    assert result.reference_to_moving_px == forward.tolist()
    assert result.moving_to_reference_px == reverse.tolist()

    replies = iter([(forward, 0.99), (forward, 0.98)])
    rejected = ecc.measure(*frames)
    assert rejected.status == "rejected"
    assert rejected.reference_to_moving_px is None
    assert rejected.round_trip_error_px > 0.5


def test_focus_path_uses_single_axis_moves_and_reserves_diagonals():
    path = prismatic_focus_path({"x": 12.0, "y": 12.0, "z": 1.0}, 15)
    assert len(path.captures) == 113
    assert len(path.waypoints) == 129
    assert path.waypoints[0] == path.waypoints[-1] == (0,) * 6
    assert all(
        sum(x != y for x, y in zip(a, b, strict=True)) == 1
        for a, b in pairwise(path.waypoints)
    )
    for site in {site for site, role, _ in path.frames if role != "anchor"}:
        frames = [
            path.waypoints[index]
            for index, (name, role, _) in zip(path.captures, path.frames, strict=True)
            if name == site and role != "anchor"
        ]
        assert [point[2] for point in frames] == list(range(-7, 8))
    assert {site for site, role, _ in path.frames if role == "validation"} == {
        "xy--",
        "xy++",
    }


def test_focus_preview_drives_capture_and_records_encoder_positions(
    tmp_path, monkeypatch
):
    class Axis:
        parent = None

        def __init__(self, name):
            self.name = name
            self.position = soft_signal_rw(float, 0, name=name)

        def set(self, value, **kwargs):
            return self.position.set(value, **kwargs)

    axes = {name: Axis(name) for name in "xyz"}
    stage = SimpleNamespace(
        axis=axes,
        motion=SimpleNamespace(
            xy_limits=soft_signal_rw(
                str, '{"x":[-100,100],"y":[-100,100]}', name="xy_limits"
            ),
            z_limits=soft_signal_rw(str, "[-100,100]", name="z_limits"),
            profile=soft_signal_rw(
                str,
                json.dumps({axis: {"backlash_mm": 0.01} for axis in "xyz"}),
                name="profile",
            ),
            stop_=soft_signal_rw(bool, False, name="stop"),
        ),
    )
    camera = SimpleNamespace(
        name="dcam",
        buffer=SimpleNamespace(name="dcam-buffer"),
        exposure=soft_signal_rw(float, 100.0, name="exposure"),
        roi=soft_signal_rw(str, "0,0,4,4", name="roi"),
        dpct_store_uri=lambda _: str(tmp_path / "frames.zarr"),
    )
    presenter = ArhPresenter("arh")
    captures = iter(range(1, 114))

    def idle(_camera):
        yield from ()

    def snap(_camera):
        yield from ()
        count = next(captures)
        return count, np.full((4, 4), count, dtype=np.uint16)

    monkeypatch.setattr(presenter, "_require_idle_camera", idle)
    monkeypatch.setattr(presenter, "_snap", snap)
    monkeypatch.setattr(presenter, "_publish_preview", lambda *_: None)
    engine = RunEngine({}, context_managers=[])
    starts = []
    engine.subscribe(lambda name, doc: starts.append(doc) if name == "start" else None)
    settings = dict(focus_planes=15, z_step_um=1, xy_step_um=12)
    engine(presenter.hand_eye_3d(stage, camera, preview_only=True, **settings))
    preview = Path(starts[-1]["hand_eye_path"])
    path = json.loads(preview.read_text())
    assert path["focus_planes"] == 15
    assert path["position_provenance"] == "lx4000_encoder"
    review = tmp_path / "review.json"
    review_data = {
        "instrument": "arh",
        "schema": "redsun.hand_eye.sampled_collision.v1",
        "path_sha256": hashlib.sha256(preview.read_bytes()).hexdigest(),
        "sample_count": 50,
        "first_collision_sample": None,
        "checked_paths": ["nominal"],
    }
    review.write_text(json.dumps(review_data))
    run = dict(
        preview_path=str(preview),
        simulator_review_path=str(review),
        confirm_exclusive_camera=True,
    )
    with pytest.raises(ValueError, match="both backlash paths"):
        engine(presenter.hand_eye_3d(stage, camera, **run, **settings))
    review_data["checked_paths"] += ["backlash_-1", "backlash_+1"]
    review.write_text(json.dumps(review_data))
    engine(presenter.hand_eye_3d(stage, camera, **run, **settings))
    record = json.loads((tmp_path / "frames.zarr/hand_eye_path.json").read_text())
    assert len(record["observations"]) == len(record["focus_frame_labels"]) == 113
    assert [point["waypoint_index"] for point in record["observations"]] == path[
        "capture_waypoint_indices"
    ]
    for point in record["observations"]:
        xyz = path["relative_waypoints"][point["waypoint_index"]][:3]
        assert [point[f"{axis}_before_um"] for axis in "xyz"] == xyz
        assert [point[f"{axis}_after_um"] for axis in "xyz"] == xyz
    assert [record["observations"][-1][f"{axis}_after_um"] for axis in "xyz"] == [
        0,
        0,
        0,
    ]
    inputs = prepare_registration(tmp_path / "frames.zarr")
    assert Counter(pair.kind for pair in inputs.pairs) == {
        "axial_neighbor": 98,
        "lateral_same_plane": 90,
        "lateral_neighbor": 60,
        "anchor_drift": 7,
        "anchor_closure": 1,
    }
    neighbors = [pair for pair in inputs.pairs if pair.kind == "lateral_neighbor"]
    assert {
        frozenset(
            (
                inputs.frames[pair.reference_index].site,
                inputs.frames[pair.moving_index].site,
            )
        )
        for pair in neighbors
    } == {
        frozenset(("xy--", "x-")),
        frozenset(("xy--", "y-")),
        frozenset(("xy++", "x+")),
        frozenset(("xy++", "y+")),
    }
    assert all(pair.role == "validation" for pair in neighbors)
    assert sum(pair.role == "validation" for pair in inputs.pairs) == 118
    axial = inputs.pairs[0]
    assert axial.delta_xyz_um == (0, 0, 1)
    ref, moving = inputs.load_pair(axial)
    assert np.all(ref == 2) and np.all(moving == 3)
    record["observations"][1]["z_after_um"] += 1
    (tmp_path / "frames.zarr/hand_eye_path.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="frame/encoder association"):
        prepare_registration(tmp_path / "frames.zarr")


def test_prismatic_verification_keeps_diagonals_and_anchor_out_of_fit():
    matrix = np.array([[0.1, -1.5, 0.4], [-1.4, 0.03, -0.15]])
    pairs = [
        Pair("lateral_same_plane", "fit", 0, 1, (8, 0, 0)),
        Pair("lateral_same_plane", "fit", 0, 2, (0, -8, 0)),
        Pair("axial_neighbor", "fit", 0, 3, (0, 0, 1)),
        Pair("lateral_same_plane", "validation", 0, 4, (8, 8, 0)),
        Pair("anchor_closure", "anchor", 0, 5, (0, 0, 0)),
    ]

    def accepted(shift):
        warp = np.column_stack((np.eye(2), shift))
        return EccMeasurement(
            "accepted_image_registration", reference_to_moving_px=warp.tolist()
        )

    measurements = [accepted(matrix @ pair.delta_xyz_um) for pair in pairs[:3]]
    measurements += [
        accepted(matrix @ pairs[3].delta_xyz_um + (1.2, -1.6)),
        accepted((0.6, 0.8)),
    ]
    report = verify_region(pairs, measurements)

    assert report["fit"]["rank"] == 3
    np.testing.assert_allclose(report["fit"]["jacobian_uv_per_xyz"], matrix)
    assert report["subsets"]["validation"]["residuals"]["rms_px"] == pytest.approx(2.0)
    assert report["subsets"]["anchor"]["residuals"]["rms_px"] == pytest.approx(1.0)

    measurements[2] = EccMeasurement("rejected", reason="out of focus")
    rank_deficient = verify_region(pairs, measurements)
    assert rank_deficient["fit"]["rank"] == 2
    assert rank_deficient["fit"]["jacobian_uv_per_xyz"] is None
    assert rank_deficient["subsets"]["fit"]["accepted"] == 2
    assert rank_deficient["subsets"]["validation"]["residuals"] is None
    assert rank_deficient["pairs"][2]["reason"] == "out of focus"


def test_gpu_ecc_inverts_the_initial_content_seed_for_reverse_measurement():
    ecc = RtasptGpuEcc.__new__(RtasptGpuEcc)
    frames = [np.zeros((64, 64)), np.ones((64, 64))]
    seen = []

    def fit(reference, moving, *, backend, pyramid_levels, warp):
        seen.append(warp[:, 2].copy())
        return warp, 0.99

    ecc._fit = fit
    result = ecc.measure(*frames, initial_uv_px=(2.5, -1))
    np.testing.assert_allclose(seen, [[2.5, -1], [-2.5, 1]])
    assert result.status == "accepted_image_registration"
    with pytest.raises(ValueError, match="finite reference-to-moving"):
        ecc.measure(*frames, initial_uv_px=(float("NaN"), 0))


def test_euclidean_ecc_inverts_the_full_warp_and_checks_corner_closure():
    ecc = RtasptGpuEcc.__new__(RtasptGpuEcc)
    theta = np.deg2rad(2.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    offset = np.array([3.0, -2.0])
    forward = np.column_stack((R, offset))
    inverse = np.column_stack((R.T, -R.T @ offset))
    images = [np.zeros((256, 256)), np.ones((256, 256))]

    def run(reverse):
        replies = iter((forward, reverse))

        def fit(reference, moving, *, motion, backend, pyramid_levels):
            assert motion == "euclidean" and backend == "cupy"
            return next(replies), 0.99

        ecc._fit = fit
        return ecc.measure(*images, motion="euclidean")

    good = run(inverse)
    assert good.status == "accepted_image_registration"
    np.testing.assert_allclose(good.moving_to_reference_px, inverse)
    assert good.round_trip_error_px < 1e-10
    bad = run(np.column_stack((np.eye(2), -R.T @ offset)))
    assert bad.status == "rejected" and bad.round_trip_error_px > 0.5


def test_euclidean_seed_uses_inverse_rigid_transform_for_the_reverse_call():
    ecc = RtasptGpuEcc.__new__(RtasptGpuEcc)
    image = np.zeros((128, 128))
    theta = np.deg2rad(5.0)
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    displacement = np.array([4.0, 6.0])
    forward = np.column_stack((rotation, displacement))
    reverse = np.column_stack((rotation.T, -rotation.T @ displacement))
    seen = []

    def fit(reference, moving, *, warp, **options):
        seen.append(warp)
        return warp, 0.99

    ecc._fit = fit
    assert (
        ecc.measure(image, image, motion="euclidean", initial_warp_px=forward).status
        == "accepted_image_registration"
    )
    np.testing.assert_allclose(seen, (forward, reverse))
    reflected = np.column_stack((np.diag([-1, 1]), displacement))
    with pytest.raises(ValueError, match="proper reference-to-moving rigid seed"):
        ecc.measure(image, image, motion="euclidean", initial_warp_px=reflected)
