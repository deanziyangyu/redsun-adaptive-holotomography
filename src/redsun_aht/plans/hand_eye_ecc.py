"""RTASPT GPU ECC for recorded prismatic hand-eye observations."""

from dataclasses import dataclass

import numpy as np

MIN_SCORE = 0.8
MAX_ROUND_TRIP_PX = 0.5
MIN_OVERLAP = 0.6


@dataclass(frozen=True)
class EccMeasurement:
    """Report the fitted image displacement and its ECC score."""

    status: str
    score: float | None = None
    reverse_score: float | None = None
    round_trip_error_px: float | None = None
    overlap_fraction: float | None = None
    reference_to_moving_px: list[list[float]] | None = None
    moving_to_reference_px: list[list[float]] | None = None
    reason: str | None = None


def _valid_warp(matrix, motion):
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        return False
    linear = matrix[:, :2]
    if motion == "translation":
        return np.allclose(linear, np.eye(2))
    return np.allclose(linear.T @ linear, np.eye(2)) and np.isclose(
        np.linalg.det(linear), 1
    )


def _invert_rigid(warp):
    rotation = warp[:, :2]
    return np.column_stack((rotation.T, -rotation.T @ warp[:, 2]))


class RtasptGpuEcc:
    """Fit image displacement with GPU translation or Euclidean ECC."""

    def __init__(self):
        try:
            import cupy as cp
            from cupy_backends.cuda.libs import nvrtc
            from rtaspt.gpu_ecc import ecc_align, resolve_ecc_backend
        except ImportError as error:
            raise RuntimeError(
                "Install RTASPT with its CUDA extra in "
                "the offline registration environment"
            ) from error
        if resolve_ecc_backend("cupy") != "cupy":
            raise RuntimeError("RTASPT GPU ECC requires an available CUDA device")
        self._fit = ecc_align
        self.backend = {
            "name": "rtaspt_gpu_ecc",
            "resolved": "cupy",
            "cupy_version": cp.__version__,
            "cuda_driver_api": cp.cuda.runtime.driverGetVersion(),
            "cupy_cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "nvrtc_version": nvrtc.getVersion(),
        }

    def measure(
        self,
        reference,
        moving,
        *,
        initial_uv_px=None,
        initial_warp_px=None,
        motion="translation",
    ):
        """Estimate and check both directions of the image warp on the GPU."""
        if (
            reference.ndim != 2
            or reference.shape != moving.shape
            or min(reference.shape) < 8
        ):
            raise ValueError(
                "GPU ECC requires equal two-dimensional "
                "frames at least 8 pixels wide and high"
            )
        levels = min(3, min(reference.shape).bit_length() - 3)
        options = {"backend": "cupy", "pyramid_levels": levels}
        if motion == "euclidean":
            options["motion"] = motion
        elif motion != "translation":
            raise ValueError("ECC motion must be translation or euclidean")
        forward_options = options
        reverse_options = options
        if initial_warp_px is not None:
            seed = np.asarray(initial_warp_px, dtype=float)
            if (
                initial_uv_px is not None
                or motion != "euclidean"
                or not _valid_warp(seed, motion)
            ):
                raise ValueError(
                    "Use a single, proper reference-to-moving "
                    "rigid seed for Euclidean ECC"
                )
            forward_options = {**options, "warp": seed}
            reverse_options = {**options, "warp": _invert_rigid(seed)}
        elif initial_uv_px is not None:
            seed = np.asarray(initial_uv_px, dtype=float)
            if seed.shape != (2,) or not np.isfinite(seed).all():
                raise ValueError(
                    "ECC seed must be a finite reference-to-moving (u, v) translation"
                )
            forward_options = {**options, "warp": np.column_stack((np.eye(2), seed))}
            reverse_options = {**options, "warp": np.column_stack((np.eye(2), -seed))}
        try:
            forward, score = self._fit(reference, moving, **forward_options)
            backward, reverse_score = self._fit(moving, reference, **reverse_options)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            return EccMeasurement("rejected", reason=f"ECC failed: {error}")

        score, reverse_score = float(score), float(reverse_score)
        if not np.isfinite([score, reverse_score]).all() or not all(
            _valid_warp(matrix, motion) for matrix in (forward, backward)
        ):
            return EccMeasurement("rejected", reason=f"Invalid {motion} warp or score")

        linear = forward[:, :2]
        displacement = forward[:, 2]
        width, height = reference.shape[::-1]
        if motion == "translation":
            closure = float(np.linalg.norm(displacement + backward[:, 2]))
            overlap = float(
                np.prod(np.maximum(1 - abs(displacement) / [width, height], 0))
            )
        else:
            corners = np.array(
                [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]]
            )
            cycled = (corners @ linear.T + displacement) @ backward[:, :2].T + backward[
                :, 2
            ]
            closure = float(np.max(np.linalg.norm(cycled - corners, axis=1)))
            y, x = np.ogrid[:height, :width]
            u = linear[0, 0] * x + linear[0, 1] * y + displacement[0]
            v = linear[1, 0] * x + linear[1, 1] * y + displacement[1]
            overlap = float(
                np.mean((u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1))
            )
        if (
            min(score, reverse_score) < MIN_SCORE
            or closure > MAX_ROUND_TRIP_PX
            or overlap < MIN_OVERLAP
        ):
            return EccMeasurement(
                "rejected",
                score,
                reverse_score,
                closure,
                overlap,
                reason="ECC score, round-trip consistency or overlap below acceptance",
            )

        inverse = _invert_rigid(forward)
        return EccMeasurement(
            "accepted_image_registration",
            score,
            reverse_score,
            closure,
            overlap,
            forward.tolist(),
            inverse.tolist(),
        )
