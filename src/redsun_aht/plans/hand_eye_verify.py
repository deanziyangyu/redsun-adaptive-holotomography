"""Fit local image displacement and score held-out ARH focus-stack pairs offline."""

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from redsun_aht.plans.hand_eye_ecc import RtasptGpuEcc
from redsun_aht.plans.hand_eye_registration import prepare_registration


def fit_image_response(delta_xyz_um, shift_uv_px):
    """Fit a 2x3 image response from reference-to-moving translations."""
    delta = np.asarray(delta_xyz_um, dtype=float).reshape(-1, 3)
    shift = np.asarray(shift_uv_px, dtype=float).reshape(-1, 2)
    if (
        len(delta) != len(shift)
        or not np.isfinite(delta).all()
        or not np.isfinite(shift).all()
    ):
        raise ValueError(
            "Expected paired, finite encoder displacements and image shifts"
        )
    scale = np.linalg.norm(delta, axis=0)
    normalized = delta / np.where(scale > 0, scale, 1)
    coeff, _, rank, singular = np.linalg.lstsq(normalized, shift, rcond=None)
    return {
        "rank": int(rank),
        "normalized_singular_values": singular.tolist(),
        "normalized_condition_number": float(singular[0] / singular[-1])
        if rank == 3
        else None,
        "jacobian_uv_per_xyz": (coeff.T / scale).tolist() if rank == 3 else None,
    }


def _summarize(residuals):
    magnitudes = np.linalg.norm(np.asarray(residuals).reshape(-1, 2), axis=1)
    if not len(magnitudes):
        return None
    return {
        "rms_px": float(np.sqrt(np.mean(magnitudes**2))),
        "max_px": float(max(magnitudes)),
    }


def verify_region(pairs, translations):
    """Keep the diagonal and repeated anchors out of the fit."""
    fit_delta = []
    fit_shift = []
    rows = []
    for pair, measurement in zip(pairs, translations, strict=True):
        forward = measurement.reference_to_moving_px
        observed = None if forward is None else np.asarray(forward)[:, 2]
        if pair.role == "fit" and observed is not None:
            fit_delta.append(pair.delta_xyz_um)
            fit_shift.append(observed)
        rows.append(
            {
                "kind": pair.kind,
                "role": pair.role,
                "reference_index": pair.reference_index,
                "moving_index": pair.moving_index,
                "delta_xyz_um": list(pair.delta_xyz_um),
                "status": measurement.status,
                "score": measurement.score,
                "reverse_score": measurement.reverse_score,
                "round_trip_error_px": measurement.round_trip_error_px,
                "overlap_fraction": measurement.overlap_fraction,
                "reason": measurement.reason,
                "observed_uv_px": None if observed is None else observed.tolist(),
            }
        )

    fit = fit_image_response(fit_delta, fit_shift)
    jacobian = fit["jacobian_uv_per_xyz"]
    subsets = {}
    for label in ("fit", "validation", "anchor"):
        subset = [row for row in rows if row["role"] == label]
        accepted = [row for row in subset if row["observed_uv_px"] is not None]
        residuals = []
        for row in accepted:
            if jacobian is not None:
                prediction = np.asarray(jacobian) @ row["delta_xyz_um"]
                residual = row["observed_uv_px"] - prediction
                row.update(
                    predicted_uv_px=prediction.tolist(),
                    residual_uv_px=residual.tolist(),
                )
                residuals.append(residual)
        subsets[label] = {
            "accepted": len(accepted),
            "planned": len(subset),
            "residuals": _summarize(residuals),
        }

    return {"fit": fit, "subsets": subsets, "pairs": rows}


def verify_capture(store, grid, ecc, *, retry_with_fit_seed=False):
    """Verify a completed hand-eye capture and report its measurement evidence."""
    prepared = prepare_registration(store)
    if not {"fit", "validation", "anchor"} <= {pair.role for pair in prepared.pairs}:
        raise ValueError("A full focus stack with reserved XY diagonals is required")
    grid_x, grid_y = grid
    height, width = prepared.store.frame(0).shape
    if not (1 <= grid_x <= width // 64 and 1 <= grid_y <= height // 64):
        raise ValueError(
            "Grid must leave at least 64 pixels on each side of each region"
        )

    x_edges = np.linspace(0, width, grid_x + 1, dtype=int).tolist()
    y_edges = np.linspace(0, height, grid_y + 1, dtype=int).tolist()
    regions = [
        (x1, y1, x2, y2)
        for y1, y2 in itertools.pairwise(y_edges)
        for x1, x2 in itertools.pairwise(x_edges)
    ]
    results = {region: [] for region in regions}
    for pair in prepared.pairs:
        ref, moving = prepared.load_pair(pair)
        for x1, y1, x2, y2 in regions:
            region = np.s_[y1:y2, x1:x2]
            results[x1, y1, x2, y2].append(ecc.measure(ref[region], moving[region]))

    reports = []
    for bounds, measurements in results.items():
        report = verify_region(prepared.pairs, measurements)
        retries = []
        jacobian = report["fit"]["jacobian_uv_per_xyz"]
        if retry_with_fit_seed and jacobian is not None:
            x1, y1, x2, y2 = bounds
            crop = np.s_[y1:y2, x1:x2]
            for index, (pair, original) in enumerate(
                zip(prepared.pairs, measurements, strict=True)
            ):
                if pair.role != "validation" or original.status != "rejected":
                    continue
                seed = np.asarray(jacobian) @ pair.delta_xyz_um
                ref, moving = prepared.load_pair(pair)
                retry = ecc.measure(ref[crop], moving[crop], initial_uv_px=seed)
                retries.append(
                    {
                        "pair_index": index,
                        "initial_uv_px": seed.tolist(),
                        **asdict(retry),
                    }
                )
            for retry in retries:
                warp = retry["reference_to_moving_px"]
                if warp is not None:
                    retry["residual_uv_px"] = (
                        np.asarray(warp)[:, 2] - retry["initial_uv_px"]
                    ).tolist()
        reports.append(
            {"bounds_xyxy": bounds, **report, "seeded_validation_retries": retries}
        )

    return {
        "schema": "redsun.hand_eye.prismatic_verification.v1",
        "motion_eligible": False,
        "model": "regional image translation from encoded XYZ",
        "array_uri": prepared.store.array_uri,
        "array_checksum": prepared.store.manifest.array_checksum,
        "sidecar_sha256": prepared.sidecar_sha256,
        "backend": ecc.backend,
        "exposure_ms": prepared.exposure_ms,
        "roi": prepared.roi,
        "frames": [asdict(frame) for frame in prepared.frames],
        "regions": reports,
    }


def main():
    """Check a saved hand-eye calibration capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument(
        "--grid", type=int, nargs=2, metavar=("COLS", "ROWS"), default=(1, 1)
    )
    parser.add_argument("--retry-with-fit-seed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify_capture(
        args.store,
        args.grid,
        RtasptGpuEcc(),
        retry_with_fit_seed=args.retry_with_fit_seed,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
