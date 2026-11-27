"""Exercise the Spectra intensity control through loopback PVAccess."""

import asyncio
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastcs.transports.epics.pva.transport import EpicsPVATransport
from redsun.presenter.plan_spec import create_plan_spec, resolve_arguments
from redsun.services import serve_controller
from redsun.services._transports import TRANSPORTS

from redsun_aht.configurations.arh_pva import arh_direct_pva
from redsun_aht.presenter.arh import ArhPresenter
from redsun_aht.robotic.device.auxiliary import LumencorSpectra
from redsun_aht.robotic.services.lumencor_spectra import LumencorController


def test_acquisition_intensity_parameter_uses_percent():
    """Reject out-of-range requests before submitting an illumination plan."""
    presenter = ArhPresenter("arh")
    plan = presenter.plan_map()["spectra_intensity"]["plan"]
    light = LumencorSpectra("TEST:", name="spectra")
    spec = create_plan_spec(plan, {"spectra": light})
    for percent in (0, 37, 100):
        assert resolve_arguments(spec, {"intensity": percent}, {}) == {
            "intensity": percent
        }
    for invalid in (-1, 101, 255):
        with pytest.raises(ValueError, match="intensity"):
            resolve_arguments(spec, {"intensity": invalid}, {})
        with pytest.raises(ValueError, match="0 to 100 percent"):
            next(plan(light, invalid))


@pytest.mark.integration
async def test_spectra_intensity_round_trip(monkeypatch):
    """Translate percentages to device levels and read back percentages."""
    prefix = "SPECTRA" + uuid4().hex[:10].upper()
    core = Mock()
    core.getLoadedDevices.return_value = ["Spectra"]
    core.getShutterOpen.return_value = False
    core.getAvailableConfigs.return_value = ["640_red"]
    core.getCurrentConfig.return_value = "640_red"
    core.getPropertyLowerLimit.return_value = 0
    core.getPropertyUpperLimit.return_value = 255
    core.getProperty.return_value = "0"

    def set_level(_device, _prop, level):
        core.getProperty.return_value = level

    core.setProperty.side_effect = set_level
    controller = LumencorController(
        lambda: core, "mock.cfg", "Spectra", "Spectra", "colors", {"640_red"}
    )
    with arh_direct_pva():
        transport = TRANSPORTS["pv-access"]
        for key, value in transport.reserve("spectra-test").items():
            monkeypatch.setenv(key, value)
        server = asyncio.create_task(
            serve_controller(controller, EpicsPVATransport(), prefix)
        )
        try:
            light = LumencorSpectra(prefix + ":", name="spectra")
            await asyncio.wait_for(light.connect(), 10)
            for percent, level in ((0, "0"), (37, "94"), (100, "255")):
                await light.intensity.set(percent, timeout=5)
                core.setProperty.assert_called_with("Spectra", "Red_Level", level)
                assert await light.intensity.get_value(cached=False) == percent
        finally:
            server.cancel()
            await asyncio.gather(server, return_exceptions=True)
            await controller.disconnect()
