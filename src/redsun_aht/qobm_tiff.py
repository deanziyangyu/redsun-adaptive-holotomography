"""Reconstruct recorded four-shot qOBM phase one plane at a time."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from redsun_aht.dpct_tiff import _mapped_tiff, _validate_channel_labels
from redsun_aht.scientific.reconstruction.plane_config import load_plane_config
from redsun_aht.scientific.reconstruction.quantitative import (
    CupyQuantitativeRuntime,
    QobmPlaneConfig,
    QobmPlaneSolver,
)


def reconstruct(
    sample_path: Path,
    reference_path: Path | None,
    config_path: Path,
    output: Path,
    *,
    backend: str = "numpy",
    gpu_id: int = 0,
) -> None:
    """Write float32 qOBM phase TIFF from CYX, ZCYX or TCYX acquisition data."""
    config, order, use_reference = load_plane_config(config_path, "qobm", "tikhonov")
    assert isinstance(config, QobmPlaneConfig)
    if (reference_path is not None) != use_reference:
        raise ValueError(
            "Supply --reference exactly when qOBM background removal is enabled"
        )
    if backend not in {"numpy", "cupy"}:
        raise ValueError("qOBM reconstruction supports NumPy and CuPy")

    with TemporaryDirectory(prefix="redsun-qobm-") as folder, ExitStack() as stack:
        scratch = Path(folder)
        sample, axes, labels = stack.enter_context(
            _mapped_tiff(sample_path, scratch / "sample.raw", {"CYX", "ZCYX", "TCYX"})
        )
        planes = sample[None] if axes == "CYX" else sample
        if planes.shape[1] != 4 or not len(planes):
            raise ValueError("qOBM requires four acquired illumination shots per plane")
        background = None
        if reference_path is not None:
            reference, ref_axes, ref_labels = stack.enter_context(
                _mapped_tiff(reference_path, scratch / "reference.raw", {"CYX", "TCYX"})
            )
            _validate_channel_labels(labels, ref_labels)
            if reference.shape[-3:] != planes.shape[1:]:
                raise ValueError(
                    "qOBM sample and reference must share the four-channel ROI"
                )
            # Reduce one channel at a time to bound the median scratch space.
            background = (
                reference[order]
                if ref_axes == "CYX"
                else np.stack(
                    [np.median(reference[:, index], axis=0) for index in order]
                )
            )
        output_axes = axes.replace("C", "")
        image_shape = (
            sample.shape[-2:] if axes == "CYX" else (len(planes), *sample.shape[-2:])
        )
        runtime = CupyQuantitativeRuntime(gpu_id) if backend == "cupy" else None
        if runtime is not None:
            stack.callback(runtime.close)
        solver = QobmPlaneSolver(config, sample.shape[-2:], background, runtime=runtime)
        stream = output.open("xb")
        try:
            with stream:
                tifffile.imwrite(
                    stream,
                    (solver.solve(plane[order]) for plane in planes),
                    shape=image_shape,
                    dtype=np.float32,
                    bigtiff=True,
                    photometric="minisblack",
                    metadata={
                        "axes": output_axes,
                        "unit": "radian",
                        "solver": "redsun_aht.qobm",
                        "backend": backend,
                        "source_azimuth_deg": config.source_azimuth_deg,
                        "shots_order": order,
                    },
                )
        except Exception:
            output.unlink(missing_ok=True)
            raise
