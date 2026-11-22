"""Characterize the native qOBM phase workflow."""

import numpy as np
import pytest
import tifffile
import yaml

from redsun_aht.__main__ import main
from redsun_aht.robotic.dpc_stream_worker import DpcStreamWorker, write_reference
from redsun_aht.scientific.reconstruction.quantitative import QobmPlaneConfig


@pytest.mark.parametrize("sample_axes", ["CYX", "ZCYX", "TCYX"])
def test_qobm_tiff_matches_stream_with_reference(tmp_path, sample_axes):
    optical = dict(wavelength_um=0.53, numerical_aperture=0.4, pixel_size_um=0.25)
    config = tmp_path / "qobm.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "optical_setup": optical,
                "solvers": {
                    "qobm": {
                        "src_azimuth_agl_deg": [45, 135, 225, 315],
                        "src_elev_angle_deg": 25,
                        "background_removal": True,
                        "background_removal_params": {
                            "shots_order": [2, 0, 3, 1],
                            "inv_bg_divide": False,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    background = np.broadcast_to(
        np.array([6000, 7000, 8000, 9000], dtype=np.uint16)[:, None, None], (4, 32, 40)
    ).copy()
    sample = background.copy()
    contrast = np.rint(300 * np.sin(2 * np.pi * np.arange(40) / 8)).astype(np.int32)
    sample[2] = background[2] + contrast
    sample[3] = background[3] - contrast
    source, reference, output = (
        tmp_path / filename for filename in ("sample.tif", "median.tif", "phase.tif")
    )
    sample_stack = sample if sample_axes == "CYX" else np.stack([sample, background])
    tifffile.imwrite(
        source, sample_stack, photometric="minisblack", metadata={"axes": sample_axes}
    )
    reference_format = "median"
    if sample_axes == "TCYX":
        tifffile.imwrite(
            reference,
            np.stack([background - 5, background + 5]),
            photometric="minisblack",
            metadata={"axes": "TCYX"},
        )
        reference_format = "cycles"
    elif sample_axes == "ZCYX":
        tifffile.imwrite(
            reference, background, photometric="minisblack", metadata={"axes": "CYX"}
        )
    else:
        write_reference(reference, background, {"illumination": "qobm_pwm"})
    args = [
        "reconstruct-tiff",
        "--solver",
        "qobm",
        "--sample",
        str(source),
        "--config",
        str(config),
        "--reference",
        str(reference),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    with tifffile.TiffFile(output) as image:
        assert image.series[0].axes == sample_axes.replace("C", "")
        result = image.asarray()
    assert result.dtype == np.float32
    phase = result if sample_axes == "CYX" else result[0]
    assert np.std(phase) > 1e-4
    if sample_axes != "CYX":
        np.testing.assert_array_equal(result[1], 0)
    worker = DpcStreamWorker(
        config, reference, reference_format, "tikhonov", "cpu", 0, model="qobm"
    )
    try:
        assert worker.prepare()["solver"] == "redsun_aht.qobm"
        np.testing.assert_allclose(phase, worker.solve(sample), atol=1e-7)
    finally:
        worker.close()


def test_qobm_accepts_wrapped_azimuths_and_rejects_unpaired_sources():
    QobmPlaneConfig(0.53, 0.4, 0.25, source_azimuth_deg=(225, 315, -315, 135))
    with pytest.raises(ValueError, match="opposed"):
        QobmPlaneConfig(0.53, 0.4, 0.25, source_azimuth_deg=(0, 90, 180, 90))
