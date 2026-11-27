"""Axis definitions and single-axis sampling for 3D hand-eye acquisition."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

HAND_EYE_AXES = {
    "arh": ("x", "y", "z", "roll", "pitch", "yaw"),
    "holospim": ("x", "y", "z", "roll"),
}


def signed_offsets(
    instrument: str,
    steps: Mapping[str, float],
) -> Iterator[tuple[str | None, float]]:
    """Yield the anchor and signed offsets in instrument order.

    Linear offsets use micrometres and rotary offsets use degrees. A caller
    resolves each offset through its commissioned hardware axis mapping.
    """
    axes = HAND_EYE_AXES[instrument]
    if not steps or steps.keys() - set(axes):
        raise ValueError(
            f"Select supported {instrument} calibration axes: {', '.join(axes)}"
        )
    for step in steps.values():
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Calibration steps must be positive and finite")
    yield None, 0.0
    for axis in axes:
        if axis in steps:
            yield axis, -steps[axis]
            yield axis, steps[axis]


def calibration_waypoints(
    instrument: str,
    steps: Mapping[str, float],
) -> tuple[tuple[float, ...], ...]:
    """Return relative poses and an anchor after each move."""
    axes = HAND_EYE_AXES[instrument]
    anchor = (0.0,) * len(axes)
    path = [anchor]
    for axis, offset in signed_offsets(instrument, steps):
        if axis is not None:
            path.append(tuple(offset if key == axis else 0.0 for key in axes))
            path.append(anchor)
    return tuple(path)


@dataclass(frozen=True)
class FocusPath:
    """Hold focus calibration waypoints and their anchor indices."""

    waypoints: tuple[tuple[float, ...], ...]
    captures: tuple[int, ...]
    frames: tuple[tuple[str, str, int], ...]


def prismatic_focus_path(steps: Mapping[str, float], planes: int) -> FocusPath:
    """Build a bounded XYZ path with monotonic stacks and interleaved anchor snaps.

    Frame labels give the site, its fit/validation/anchor role, and plane index
    (-1 for an anchor snap). XY moves and their returns run at anchor Z, one
    axis at a time. Rotary offsets are zero throughout.
    """
    if type(planes) is not int or not 3 <= planes <= 15 or planes % 2 == 0:
        raise ValueError("Focus stacks require an odd number of planes from 3 to 15")
    if "z" not in steps or steps.keys() - {"x", "y", "z"}:
        raise ValueError("Focus stacks require the prismatic Z axis")
    if any(not math.isfinite(step) or step <= 0 for step in steps.values()):
        raise ValueError("Calibration steps must be positive and finite")

    sites = [("center", "fit", 0.0, 0.0)]
    if "x" in steps:
        sites.extend((("x-", "fit", -steps["x"], 0.0), ("x+", "fit", steps["x"], 0.0)))
    if "y" in steps:
        sites.extend((("y-", "fit", 0.0, -steps["y"]), ("y+", "fit", 0.0, steps["y"])))
    if "x" in steps and "y" in steps:
        sites.extend(
            (
                ("xy--", "validation", -steps["x"], -steps["y"]),
                ("xy++", "validation", steps["x"], steps["y"]),
            )
        )

    waypoints = [(0.0,) * 6]
    captures = [0]
    frames = [("origin", "anchor", -1)]

    def visit(x, y, z):
        pose = (x, y, z, 0.0, 0.0, 0.0)
        if waypoints[-1] != pose:
            waypoints.append(pose)

    for site, role, x, y in sites:
        visit(x, 0.0, 0.0)
        visit(x, y, 0.0)
        for plane in range(planes):
            visit(x, y, (plane - planes // 2) * steps["z"])
            captures.append(len(waypoints) - 1)
            frames.append((site, role, plane))
        visit(x, y, 0.0)
        visit(x, 0.0, 0.0)
        visit(0.0, 0.0, 0.0)
        captures.append(len(waypoints) - 1)
        frames.append((site, "anchor", -1))
    return FocusPath(tuple(waypoints), tuple(captures), tuple(frames))
