"""Track optical features and fit the local roll/pitch response from settled ZDT."""

import cv2
import numpy as np
from scipy.ndimage import label


def band(phase):
    """Band-pass the phase image with two Gaussian blurs."""
    phase = np.asarray(phase, dtype=np.float32)
    return cv2.GaussianBlur(phase, (0, 0), 1.2) - cv2.GaussianBlur(phase, (0, 0), 6)


def shot_texture_mask(shots):
    """Segment coherent differential contrast in the four Due semicircles."""
    height, width = shots.shape[-2:]
    binning = min(8, max(1, min(height, width) // 32))
    size = (width // binning, height // binning)
    reduced = np.stack(
        [
            cv2.resize(frame.astype(np.float32), size, interpolation=cv2.INTER_AREA)
            for frame in shots
        ]
    )
    ratios = (reduced[:2] - reduced[2:]) / np.maximum(reduced[:2] + reduced[2:], 1)
    diffuse = np.stack([cv2.GaussianBlur(pair, (0, 0), 8) for pair in ratios])
    score = cv2.GaussianBlur(np.sum((ratios - diffuse) ** 2, axis=0), (0, 0), 2) ** 0.5
    mask = (score >= 0.025).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Ignore edge-only regions and isolated pixels when identifying support.
    margin = min(8, min(mask.shape) // 10)
    mask[:margin] = mask[-margin:] = 0
    mask[:, :margin] = mask[:, -margin:] = 0
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    selected = int(np.argmax(sizes[1:, cv2.CC_STAT_AREA])) + 1
    if sizes[selected, cv2.CC_STAT_AREA] < 0.035 * mask.size:
        return None
    return cv2.resize(
        (labels == selected).astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def extent_feature(phase, floor, support=None):
    """Find a textured landmark inside the largest segmented phase region."""
    image = band(phase)
    energy = cv2.GaussianBlur(image**2, (0, 0), 5) ** 0.5
    seed = energy > floor
    if support is not None:
        seed &= support
    mask = cv2.morphologyEx(
        seed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    count, components, sizes, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    selected = int(np.argmax(sizes[1:, cv2.CC_STAT_AREA])) + 1
    area = int(sizes[selected, cv2.CC_STAT_AREA])
    half = min(36, min(image.shape) // 6)
    if half < 5 or area < max(32, image.size // 500):
        return None
    interior = np.zeros(image.shape, bool)
    interior[half:-half, half:-half] = True
    candidates = (components == selected) & interior
    if not candidates.any():
        return None
    y, x = np.unravel_index(np.argmax(np.where(candidates, energy, 0)), energy.shape)
    return dict(center_uv=[int(x), int(y)], half_width=half, area_px=area)


def select_corners(rows, corner_count):
    """Select dispersed features from the main connected encoder-grid footprint."""
    shape = tuple(np.max([row["grid"] for row in rows], axis=0) + 1)
    occupied = np.zeros(shape, bool)
    for row in rows:
        occupied[tuple(row["grid"])] = row.get("landmark") is not None
    labels, number = label(occupied)
    if not number:
        raise ValueError("No connected DPC sample extent was detected")
    principal = np.bincount(labels.ravel())[1:].argmax() + 1
    candidates = [row for row in rows if labels[tuple(row["grid"])] == principal]
    if len(candidates) < corner_count:
        raise ValueError(
            "The connected extent has too few textured fields for the requested corners"
        )
    positions = np.array([row["measured_lx4000_xyz_um"][:2] for row in candidates])
    if np.linalg.matrix_rank(positions - positions.mean(axis=0)) < 2:
        raise ValueError("The detected footprint does not span both XY axes")
    scaled = (positions - positions.min(axis=0)) / np.ptp(positions, axis=0)
    # Use separated outer corners, retaining a quadrilateral when available.
    picked = []
    for goal in ([0, 0], [1, 1], [0, 1], [1, 0]):
        ranked = np.argsort(np.sum((scaled - goal) ** 2, axis=1), kind="stable")
        index = next(
            int(index)
            for index in ranked
            if index not in picked
            and (
                len(picked) != 2
                or np.linalg.matrix_rank(
                    positions[[*picked, index]] - positions[picked[0]]
                )
                == 2
            )
        )
        picked.append(index)
        if len(picked) == corner_count:
            break
    locations = positions[picked]
    if np.linalg.matrix_rank(locations - locations.mean(axis=0)) < 2:
        raise ValueError("Selected corners are collinear. Enlarge the extent survey.")
    truncated = bool(
        np.any(labels[[0, -1], :] == principal)
        or np.any(labels[:, [0, -1]] == principal)
    )
    return [candidates[index] for index in picked], truncated


def tracker(reference, landmark):
    """Match one survey feature in phase images and score its local sharpness."""
    x, y = landmark["center_uv"]
    half = landmark["half_width"]
    template = band(reference)[y - half : y + half + 1, x - half : x + half + 1]

    def measure(phase):
        image = band(phase)
        response = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _, correlation, _, (left, top) = cv2.minMaxLoc(response)
        patch = phase[top : top + 2 * half + 1, left : left + 2 * half + 1].astype(
            np.float32
        )
        patch = cv2.GaussianBlur(patch, (0, 0), 1)
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
        return dict(
            uv=[left + half, top + half],
            correlation=float(correlation),
            energy=[
                float(np.mean(gx**2 + gy**2)),
                float(np.mean(cv2.Laplacian(patch, cv2.CV_32F) ** 2)),
            ],
        )

    return measure


def focus_peak(observations, *, drop_confirmations=1, min_correlation=0.55):
    """Require two interior, agreeing sharpness peaks at the same tracked feature."""
    if len(observations) < 3:
        return None
    z = np.array([row["zdt_um"] for row in observations])
    scores = np.array([row["energy"] for row in observations])
    peaks = scores.argmax(axis=0)
    if (
        np.any(peaks < 1)
        or np.any(peaks + drop_confirmations >= len(z))
        or abs(int(peaks[0]) - int(peaks[1])) > 1
        or np.any(np.diff(z) <= 0)
    ):
        return None
    positions = []
    for metric, index in enumerate(peaks):
        rows = observations[index - 1 : index + 2]
        peak = scores[index, metric]
        if min(row["correlation"] for row in rows) < min_correlation or peak <= 0:
            return None
        if np.min(scores[:index, metric]) >= 0.96 * peak or np.any(
            scores[-drop_confirmations:, metric] >= 0.96 * peak
        ):
            return None
        curve = scores[:, metric]
        for other in range(1, len(curve) - 1):
            if (
                abs(other - index) > 1
                and curve[other] >= 0.96 * peak
                and curve[other] > max(curve[other - 1], curve[other + 1])
            ):
                return None
        zz = z[index - 1 : index + 2] - z[index]
        a, b, _ = np.polyfit(zz, scores[index - 1 : index + 2, metric], 2)
        positions.append(
            float(z[index] + np.clip(-b / (2 * a), zz[0], zz[-1]))
            if a < 0
            else float(z[index])
        )
    best = observations[int(peaks[0])]
    return dict(
        zdt_um=float(np.mean(positions)),
        uv=best["uv"],
        peak_um=positions,
        correlation=best["correlation"],
    )


def plane(xy_um, z_um):
    """Fit a focus plane through the qualified sample observations."""
    xy = np.asarray(xy_um, dtype=float)
    z = np.asarray(z_um, dtype=float)
    if len(xy) < 3:
        return None
    center = xy.mean(axis=0)
    design = np.column_stack(((xy - center) / 1000, np.ones(len(xy))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank != 3:
        return None
    return dict(
        center_xy_um=center.tolist(),
        slope_um_per_mm=coefficients[:2].tolist(),
        center_z_um=float(coefficients[2]),
        residual_dof=len(z) - 3,
        rms_um=float(np.sqrt(np.mean((z - design @ coefficients) ** 2)))
        if len(z) > 3
        else None,
    )


def fit_response(rows, views):
    """Fit paired single-axis displacement, withholding the combined pose."""
    by_view = {view["id"]: {} for view in views}
    for row in rows:
        if row.get("focus") is not None:
            by_view[row["view"]][row["tile"]] = row["focus"]
    baseline = by_view["zero"]
    planes = {
        name: plane(
            [row["feature_xy_um"] for row in sites.values()],
            [row["zdt_um"] for row in sites.values()],
        )
        for name, sites in by_view.items()
    }
    report = dict(
        planes=planes,
        matched_displacements={},
        response={},
        holdout=None,
        suggested_delta_counts=None,
    )
    for view in views[1:]:
        name = view["id"]
        sites = by_view[name]
        matched = {}
        for key in sorted(baseline.keys() & sites.keys()):
            before, after = baseline[key], sites[key]
            matched[key] = dict(
                xy_um=before["feature_xy_um"],
                delta_xy_um=np.subtract(
                    after["feature_xy_um"], before["feature_xy_um"]
                ).tolist(),
                delta_z_um=after["zdt_um"] - before["zdt_um"],
            )
        report["matched_displacements"][name] = matched
        if name in ("roll", "pitch"):
            fitted = plane(
                [row["xy_um"] for row in matched.values()],
                [row["delta_z_um"] for row in matched.values()],
            )
            if fitted:
                counts = view["delta_counts"][name]
                fitted["probe_delta_counts"] = counts
                fitted["slope_um_per_mm_per_count"] = (
                    np.asarray(fitted["slope_um_per_mm"]) / counts
                ).tolist()
                fitted["median_lateral_um_per_count"] = (
                    np.median([row["delta_xy_um"] for row in matched.values()], axis=0)
                    / counts
                ).tolist()
                report["response"][name] = fitted
    responses = report["response"]
    if set(responses) == {"roll", "pitch"} and planes["zero"] is not None:
        matrix = np.column_stack(
            [responses[axis]["slope_um_per_mm_per_count"] for axis in ("roll", "pitch")]
        )
        if np.linalg.cond(matrix) < 100:
            correction = np.rint(
                np.linalg.solve(matrix, -np.asarray(planes["zero"]["slope_um_per_mm"]))
            )
            if np.all(
                abs(correction)
                <= [
                    abs(responses[axis]["probe_delta_counts"])
                    for axis in ("roll", "pitch")
                ]
            ):
                report["suggested_delta_counts"] = dict(
                    zip(("roll", "pitch"), correction.astype(int).tolist(), strict=True)
                )
        holdout = report["matched_displacements"].get("combined", {})
        errors = {}
        for key, row in holdout.items():
            predicted = sum(
                fit["center_z_um"]
                + np.dot(
                    np.subtract(row["xy_um"], fit["center_xy_um"]) / 1000,
                    fit["slope_um_per_mm"],
                )
                for fit in responses.values()
            )
            errors[key] = float(row["delta_z_um"] - predicted)
        if errors:
            report["holdout"] = dict(
                error_um=errors,
                rms_um=float(np.sqrt(np.mean(np.square(list(errors.values()))))),
            )
    report["status"] = "fit" if len(responses) == 2 else "insufficient_focus_matches"
    report["motion_eligible"] = False
    return report
