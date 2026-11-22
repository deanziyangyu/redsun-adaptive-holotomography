"""Read a legacy dpm.py configuration for Redsun 2D reconstruction."""

from pathlib import Path
from typing import Literal

import yaml

from redsun_aht.scientific.reconstruction.quantitative import (
    DpcPlaneConfig,
    QobmPlaneConfig,
)


def load_plane_config(
    config: Path,
    model: Literal["dpc", "qobm"],
    method: Literal["tikhonov", "tv"],
) -> tuple[DpcPlaneConfig | QobmPlaneConfig, list[int], bool]:
    """Return optical settings, the shot permutation and reference policy."""
    configuration = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    settings = configuration["solvers"][model]
    optical = configuration["optical_setup"]
    bg_params = settings.get("background_removal_params") or {}
    order = list(bg_params.get("shots_order", [0, 1, 2, 3]))
    if any(type(number) is not int for number in order) or sorted(order) != [
        0,
        1,
        2,
        3,
    ]:
        raise ValueError("Phase config requires a four-pattern permutation")

    angles = (
        settings["src_azimuth_agl_deg"]
        if model == "dpc"
        else settings.get("src_azimuth_agl_deg", [0, 90, 180, 270])
    )
    properties = settings.get("properties") or {}
    regularization = properties.get("reg_params") or {}
    options = properties.get("solver_params") or {}
    pixel_size = optical.get("pixel_size_um")
    if pixel_size is None:
        pixel_size = (
            optical["pixel_size_detector_um"]
            / optical["mag"]
            / optical.get("mag_4f", 1.0)
        )
    optics = dict(
        wavelength_um=settings.get(
            "wavelength_um", optical.get("wavelength_um", 0.532)
        ),
        numerical_aperture=optical["numerical_aperture"],
        pixel_size_um=pixel_size,
        source_azimuth_deg=tuple(angles),
        background_division=(
            "background_over_sample"
            if bg_params.get("inv_bg_divide", True)
            else "sample_over_background"
        ),
    )
    parameters: DpcPlaneConfig | QobmPlaneConfig
    if model == "qobm":
        if method != "tikhonov":
            raise ValueError("qOBM supports Tikhonov reconstruction")
        parameters = QobmPlaneConfig(
            **optics,
            source_elevation_deg=settings.get("src_elev_angle_deg", 45.0),
            source_sigma=settings.get("src_sigma", 0.5),
            alpha=regularization.get("alpha", 1e-3),
        )
    else:
        parameters = DpcPlaneConfig(
            **optics,
            method=method,
            tv_order=options.get("tv_order", 1),
            tv_iter=options.get("tv_iter", 20),
            **{
                key: regularization[key]
                for key in ("reg_u", "reg_p", "tau_u", "tau_p", "rho")
                if key in regularization
            },
        )
    return parameters, order, bool(settings.get("background_removal", model == "dpc"))
