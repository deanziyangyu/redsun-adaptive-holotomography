"""Prepare or register verified ARH hand-eye frames offline."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from redsun_aht.plans.hand_eye import HAND_EYE_AXES, prismatic_focus_path
from redsun_aht.storage.receipts import ClosedStore, RefusedStore, open_closed_store

FOCUS_SCHEMA = "redsun.hand_eye.prismatic_focus.v1"


@dataclass(frozen=True)
class Frame:
    """Describe an acquired calibration frame and its stage readback."""

    index: int
    waypoint: int
    camera_count: int
    xyz_um: tuple[float, float, float]
    site: str
    role: str
    plane: int


@dataclass(frozen=True)
class Pair:
    """Identify the reference and moving frames for one registration."""

    kind: str
    role: str
    reference_index: int
    moving_index: int
    delta_xyz_um: tuple[float, float, float]


@dataclass(frozen=True)
class RegistrationInput:
    """Describe a calibration capture and the registration inputs derived from it."""

    store: ClosedStore
    frames: tuple[Frame, ...]
    pairs: tuple[Pair, ...]
    sidecar_sha256: str
    exposure_ms: float | None
    roi: str | None

    def load_pair(self, pair: Pair):
        """Return the stored reference and moving images in that order."""
        return self.store.frame(pair.reference_index), self.store.frame(
            pair.moving_index
        )


def _xyz(point, phase):
    return tuple(float(point[f"{axis}_{phase}_um"]) for axis in "xyz")


def _frames(record, count):
    observations = record["observations"]
    captures = record["capture_waypoint_indices"]
    path = record["relative_waypoints"]
    origin = record["origin_um"]
    focus = record.get("focus_path_schema")
    if focus not in (None, FOCUS_SCHEMA):
        raise ValueError("Unknown hand-eye focus path schema")
    if (
        not 1 <= count == len(observations) == len(captures)
        or captures != sorted(set(captures))
        or any(type(i) is not int or not 0 <= i < len(path) for i in captures)
        or len(origin) != 3
        or not all(map(math.isfinite, origin))
        or any(
            len(pose) != 6 or not all(map(math.isfinite, pose)) or any(pose[3:])
            for pose in path
        )
    ):
        raise ValueError("Incomplete hand-eye capture record")
    if focus:
        expected = prismatic_focus_path(record["steps_um"], record["focus_planes"])
        if (
            tuple(map(tuple, path)) != expected.waypoints
            or tuple(captures) != expected.captures
            or tuple(map(tuple, record["focus_frame_labels"])) != expected.frames
        ):
            raise ValueError("Focus path or labels do not match the capture settings")
    labels = (
        record["focus_frame_labels"]
        if focus
        else [
            ("origin", "anchor", -1),
            *((f"probe-{i}", "legacy", -1) for i in range(1, count)),
        ]
    )
    previous = None
    for index, (point, waypoint, label) in enumerate(
        zip(observations, captures, labels, strict=True)
    ):
        before, after, target = (
            _xyz(point, phase) for phase in ("before", "after", "target")
        )
        camera_count = point["camera_frame_count"]
        site, role, plane = label
        if (
            point["stored_index"] != index
            or point["waypoint_index"] != waypoint
            or type(camera_count) is not int
            or camera_count < 0
            or (previous is not None and camera_count != previous + 1)
            or not all(map(math.isfinite, before + after + target))
            or any(abs(a - b) > 0.25 for a, b in zip(before, after, strict=True))
            or any(abs(a - b) > 0.5 for a, b in zip(before, target, strict=True))
            or any(
                abs(t - (o + d)) > 1e-6
                for t, o, d in zip(target, origin, path[waypoint][:3], strict=True)
            )
        ):
            raise ValueError(f"Invalid frame/encoder association at frame {index}")
        previous = camera_count
        xyz = tuple((a + b) / 2 for a, b in zip(before, after, strict=True))
        yield Frame(index, waypoint, camera_count, xyz, site, role, plane)


def _neighbor_sites(positions):
    """Yield consecutive sites sharing a planned X or Y coordinate."""
    for axis in range(2):
        lines = {}
        for site, xy in positions.items():
            lines.setdefault(xy[1 - axis], []).append((xy[axis], site))
        for line in lines.values():
            for (_, a), (_, b) in pairwise(sorted(line)):
                if "center" not in (a, b):
                    yield a, b


def _pairs(frames, plane_count, path):
    def pair(kind, role, reference, moving):
        delta = tuple(
            b - a for a, b in zip(reference.xyz_um, moving.xyz_um, strict=True)
        )
        return Pair(kind, role, reference.index, moving.index, delta)

    if not plane_count:
        for frame in frames[1:]:
            yield pair("signed_probe", "legacy", frames[0], frame)
        return

    sites = {}
    anchors = []
    for frame in frames:
        if frame.role == "anchor" and frame.plane == -1:
            anchors.append(frame)
        elif frame.role in ("fit", "validation"):
            sites.setdefault(frame.site, []).append(frame)
        else:
            raise ValueError(f"Unexpected focus label on frame {frame.index}")
    if (
        type(plane_count) is not int
        or not 3 <= plane_count <= 15
        or plane_count % 2 == 0
        or "center" not in sites
        or len(anchors) != len(sites) + 1
        or anchors[0].index != 0
        or anchors[-1].index != len(frames) - 1
    ):
        raise ValueError("Invalid focus stacks or anchor coverage")
    center = sites["center"]
    if any(frame.role != "fit" for frame in center):
        raise ValueError("Center stack must belong to the fit set")
    for site, stack in sites.items():
        if (
            [frame.plane for frame in stack] != list(range(plane_count))
            or len({frame.role for frame in stack}) != 1
            or any(a.xyz_um[2] >= b.xyz_um[2] for a, b in pairwise(stack))
        ):
            raise ValueError(f"Incomplete or unordered focus stack {site}")
        role = stack[0].role
        for a, b in pairwise(stack):
            yield pair("axial_neighbor", role, a, b)
        if site != "center":
            for a, b in zip(center, stack, strict=True):
                yield pair("lateral_same_plane", role, a, b)
    positions = {site: path[stack[0].waypoint][:2] for site, stack in sites.items()}
    for left, right in _neighbor_sites(positions):
        for a, b in zip(sites[left], sites[right], strict=True):
            role = "validation" if "validation" in (a.role, b.role) else "fit"
            yield pair("lateral_neighbor", role, a, b)
    for a, b in pairwise(anchors):
        yield pair("anchor_drift", "anchor", a, b)
    yield pair("anchor_closure", "anchor", anchors[0], anchors[-1])


def prepare_registration(directory: Path) -> RegistrationInput:
    """Open a completed capture and describe the registration inputs."""
    directory = directory.resolve()
    sidecar = (directory / "hand_eye_path.json").read_bytes()
    record = json.loads(sidecar)
    if (
        record.get("instrument") != "arh"
        or tuple(record["waypoint_axes"]) != HAND_EYE_AXES["arh"]
        or tuple(record["waypoint_units"]) != ("um", "um", "um", "deg", "deg", "deg")
        or set(record["calibration_axes"]) - {"x", "y", "z"}
    ):
        raise ValueError("Expected an ARH prismatic capture")
    store = open_closed_store(
        str(directory), data_key="software_snap", verify_checksums=True
    )
    if isinstance(store, RefusedStore):
        raise ValueError(f"Unusable hand-eye frame store: {store}")
    run = store.manifest.run
    if (
        run is None
        or run.run_id != record["capture_id"]
        or run.plan_name != "arh_hand_eye_3d"
        or store.manifest.detector_id != record["detector"]
        or store.manifest.planned_frames != store.frame_count
    ):
        raise ValueError("Hand-eye sidecar does not match a complete stored run")
    frames = tuple(_frames(record, store.frame_count))
    plane_count = record["focus_planes"] if record.get("focus_path_schema") else 0
    return RegistrationInput(
        store,
        frames,
        tuple(_pairs(frames, plane_count, record["relative_waypoints"])),
        hashlib.sha256(sidecar).hexdigest(),
        record.get("exposure_ms"),
        record.get("roi"),
    )


def main():
    """Write the registration input manifest from a completed capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=("prepare", "rtaspt-gpu"), default="prepare"
    )
    args = parser.parse_args()
    prepared = prepare_registration(args.store)
    report = {
        "schema": "redsun.hand_eye.registration_input.v1",
        "array_uri": prepared.store.array_uri,
        "array_checksum": prepared.store.manifest.array_checksum,
        "sidecar_sha256": prepared.sidecar_sha256,
        "detector_id": prepared.store.manifest.detector_id,
        "exposure_ms": prepared.exposure_ms,
        "roi": prepared.roi,
        "frames": [asdict(frame) for frame in prepared.frames],
        "pairs": [asdict(pair) for pair in prepared.pairs],
    }
    if args.backend == "rtaspt-gpu":
        from redsun_aht.plans.hand_eye_ecc import (
            MAX_ROUND_TRIP_PX,
            MIN_OVERLAP,
            MIN_SCORE,
            RtasptGpuEcc,
        )

        ecc = RtasptGpuEcc()
        report.update(
            {
                "schema": "redsun.hand_eye.registration_result.v1",
                "backend": ecc.backend,
                "warp_convention": "column vector [x, y, 1] maps to [x, y] in pixels",
                "motion_eligible": False,
                "quality_gates": {
                    "min_score": MIN_SCORE,
                    "max_round_trip_px": MAX_ROUND_TRIP_PX,
                    "min_overlap_fraction": MIN_OVERLAP,
                },
                "measurements": [
                    {
                        "pair_index": index,
                        **asdict(ecc.measure(*prepared.load_pair(pair))),
                    }
                    for index, pair in enumerate(prepared.pairs)
                ],
            }
        )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
