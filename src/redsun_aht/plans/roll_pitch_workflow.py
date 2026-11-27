"""Resolve the calibration chain against the files each stage actually consumes."""

from pathlib import Path

from redsun_aht.plans.reorientation_acquisition import (
    PREVIEW,
    _load_json,
    reviewed_preview,
)
from redsun_aht.plans.roll_pitch_calibration import (
    EXTENT,
    PROBES,
    RECIPE,
    _verified_capture,
    build_preview,
)

WORKFLOW_LAYER = "Roll/pitch workflow"
PREVIEW_PLAN = "arh_preview_roll_pitch_calibration"
ACQUIRE_PLAN = "arh_run_roll_pitch_calibration"
FIT_PLAN = "arh_fit_roll_pitch_calibration"


def workflow(directory, available_plans):
    """Resolve dependencies and verify hashes before marking steps ready or complete."""
    root = Path(directory).resolve()
    data, nodes = {}, {}

    def check(path, key, expected):
        row, digest = _load_json(path)
        if row.get(key) != expected:
            raise ValueError(f"{path.name} does not match its required {key}")
        return row, digest

    def preview(path, layout):
        row, digest = check(path, "layout", layout)
        if (
            row.get("schema") != PREVIEW
            or row.get("recipe_sha256") != data["recipe"][1]
        ):
            raise ValueError("Preview is for a different recipe")
        if layout == PROBES and row.get("extent_sha256") != data["extent"][1]:
            raise ValueError("Preview is for a different extent result")
        return row, digest

    def extent(path):
        capture, _, digest = _verified_capture(path.with_name("capture.json"), EXTENT)
        if capture["preview_sha256"] != data["extent-preview"][1]:
            raise ValueError("Extent capture used a different survey preview")
        return check(path, "capture_sha256", digest)

    def probes(path):
        capture, _, digest = _verified_capture(path, PROBES)
        if capture["preview_sha256"] != data["probe-preview"][1]:
            raise ValueError("Probe capture used a different preview")
        return capture, digest

    def fit(path):
        row, digest = check(path, "capture_sha256", data["probes"][1])
        if (
            row.get("schema") != "redsun.arh.roll-pitch-fit.v1"
            or row.get("status") != "fit"
        ):
            raise ValueError("Fit needs more qualified corner matches")
        return row, digest

    def recipe(path):
        row, digest = check(path, "schema", RECIPE)
        build_preview(row)
        return row, digest

    specs = (
        ("recipe", "Calibration recipe", None, "recipe.json", (), recipe),
        (
            "extent-preview",
            "Preview the extent survey",
            PREVIEW_PLAN,
            "extent-preview.json",
            ("recipe",),
            lambda p: preview(p, EXTENT),
        ),
        (
            "extent-review",
            "Review the extent route",
            None,
            "extent-review.json",
            ("extent-preview",),
            lambda p: reviewed_preview(root / "extent-preview.json", p),
        ),
        (
            "extent",
            "Survey extent and select corners",
            ACQUIRE_PLAN,
            "extent/extent.json",
            ("extent-review",),
            extent,
        ),
        (
            "probe-preview",
            "Preview corner stacks and probes",
            PREVIEW_PLAN,
            "probe-preview.json",
            ("recipe", "extent"),
            lambda p: preview(p, PROBES),
        ),
        (
            "probe-review",
            "Review the corner and rotary paths",
            None,
            "probe-review.json",
            ("probe-preview",),
            lambda p: reviewed_preview(root / "probe-preview.json", p),
        ),
        (
            "probes",
            "Capture ZDT stacks at four poses",
            ACQUIRE_PLAN,
            "probes/capture.json",
            ("probe-review",),
            probes,
        ),
        (
            "fit",
            "Fit paired roll/pitch displacement",
            FIT_PLAN,
            "probes/fit.json",
            ("probes",),
            fit,
        ),
    )
    for key, name, action, relative, dependencies, verify in specs:
        path = root / relative
        row = dict(
            id=key,
            label=name,
            plan=action,
            artifact=str(path),
            depends_on=list(dependencies),
        )
        nodes[key] = row
        missing = [name for name in dependencies if nodes[name]["status"] != "complete"]
        if missing:
            row.update(status="waiting", reason="Requires " + ", ".join(missing))
        elif path.is_file():
            try:
                data[key] = verify(path)
                row["status"] = "complete"
            except (OSError, ValueError, KeyError, TypeError) as error:
                row.update(status="invalid", reason=str(error))
        elif action is not None and action not in available_plans:
            row.update(
                status="unavailable", reason="Action is unavailable in this profile"
            )
        else:
            row["status"] = "ready"
    return list(nodes.values())


def workflow_image(nodes):
    """Draw the resolved chain on a separately named app image layer."""
    import cv2
    import numpy as np

    pixels = np.full((len(nodes) * 70 + 60, 850, 3), (21, 28, 38), dtype=np.uint8)
    colors = dict(
        complete=(89, 208, 145),
        ready=(102, 188, 241),
        waiting=(167, 176, 187),
        invalid=(249, 127, 107),
        unavailable=(241, 181, 94),
    )
    cv2.putText(
        pixels,
        "Roll/pitch calibration",
        (30, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (238, 241, 245),
        2,
        cv2.LINE_AA,
    )
    positions = {row["id"]: 55 + index * 70 for index, row in enumerate(nodes)}
    for index, row in enumerate(nodes):
        top = 55 + index * 70
        if index:
            cv2.arrowedLine(
                pixels,
                (48, top - 18),
                (48, top - 3),
                (154, 168, 182),
                2,
                tipLength=0.35,
            )
        cv2.rectangle(pixels, (27, top), (822, top + 48), (35, 47, 61), -1)
        color = colors[row["status"]]
        cv2.circle(pixels, (48, top + 23), 6, color, -1, cv2.LINE_AA)
        cv2.putText(
            pixels,
            row["label"],
            (70, top + 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (238, 241, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            pixels,
            row["status"].upper(),
            (635, top + 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv2.LINE_AA,
        )
        for parent in row["depends_on"]:
            before = positions[parent]
            if before < top - 70:
                points = np.array(
                    [(822, before + 24), (838, before + 24), (838, top + 24)],
                    dtype=np.int32,
                )
                cv2.polylines(pixels, [points], False, (154, 168, 182), 1)
                cv2.arrowedLine(
                    pixels,
                    (838, top + 24),
                    (822, top + 24),
                    (154, 168, 182),
                    1,
                    tipLength=0.35,
                )
    return pixels
