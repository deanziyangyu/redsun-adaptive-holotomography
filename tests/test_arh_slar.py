"""Hardware-free application plan registration and isolated capture replay."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from redsun_aht.presenter.acquisition import ArhAcquisitionPresenter
from redsun_aht.presenter.arh import ArhPresenter
from redsun_aht.presenter.detector import DetectorPresenter
from redsun_aht.robotic.slar import _verified_receipt, reconstruct_capture


def test_reconstruction_is_opt_in() -> None:
    assert "arh_reconstruct_capture" not in ArhPresenter("arh").plan_map()
    assert (
        "arh_reconstruct_capture"
        in ArhPresenter(
            "arh",
            slar_python=sys.executable,
        ).plan_map()
    )


@pytest.mark.parametrize("modality", ["conventional", "lightfield", "invalid"])
def test_application_plan_to_installed_slar(tmp_path: Path, modality: str) -> None:
    python = os.environ.get("SLAR_TEST_PYTHON")
    if not python:
        pytest.skip("Set SLAR_TEST_PYTHON to a separately installed SLAR interpreter")
    python = str(Path(python).resolve(strict=True))
    demo = tmp_path / "completed"
    subprocess.run(
        [python, "-I", "-m", "slar.io.acquisition_example", "--output-dir", str(demo)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    presenter = ArhPresenter("arh", slar_python=python, include_due_plans=False)
    planner = ArhAcquisitionPresenter("acquisition", devices={})
    documents = []
    finished = Event()
    errors = []
    planner.sig_plan_done.connect(lambda name: finished.set())
    planner.sig_plan_failed.connect(
        lambda name, error: (errors.append(error), finished.set())
    )
    manifest = demo / f"{modality}.yml"
    if modality == "invalid":
        manifest.write_text("{}")
    output = tmp_path / "result"
    log = tmp_path / "worker.log"
    try:
        planner.setup(
            {"arh": presenter, "detector": DetectorPresenter("detector", detectors={})},
            {"record": lambda name, doc: documents.append((name, dict(doc)))},
            Mock(),
        )
        spec = planner.plans["arh_reconstruct_capture"]
        assert {"manifest_path", "output_dir", "log_path"} <= {
            parameter.name for parameter in spec.parameters
        }
        planner.launch(
            "arh_reconstruct_capture",
            {
                "manifest_path": str(manifest),
                "output_dir": str(output),
                "log_path": str(log),
                "steps": 2,
            },
            attached=("record",),
        )
        assert finished.wait(60), "Application plan did not finish"
        if modality != "invalid":
            assert not errors, errors
    finally:
        planner.shutdown()
    (tmp_path / "run-documents.json").write_text(json.dumps(documents, indent=2))
    if modality == "invalid":
        assert errors
        assert documents[-1][1]["exit_status"] == "fail"
        assert not any(name == "event" for name, _ in documents)
        assert not (output / "receipt.json").exists()
        assert "Traceback" in log.read_text()
        return
    receipt = _verified_receipt(output, manifest, 2, "cpu")
    assert receipt["status"] == "complete"
    assert json.loads(log.read_text().splitlines()[0])["argv"][:2] == [python, "-I"]
    assert documents[-1][0] == "stop"
    assert documents[-1][1]["exit_status"] == "success"
    event = next(doc for name, doc in documents if name == "event")
    assert event["data"]["receipt_path"] == str(output / "receipt.json")
    for path in output.rglob("*.npy"):
        array = np.load(path)
        assert array.dtype == (np.bool_ if "coverage" in path.name else np.float32)
        assert np.isfinite(array).all()
    # The application environment never imports the reconstruction package.
    assert not any(name == "slar" or name.startswith("slar.") for name in sys.modules)


def test_receipt_detects_corruption(tmp_path: Path) -> None:
    import hashlib

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    (tmp_path / "receipt.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "steps": 2,
                "backend": "cpu",
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "outputs_sha256": {"missing.npy": "bad"},
            }
        )
    )
    with pytest.raises(FileNotFoundError):
        _verified_receipt(tmp_path, manifest, 2, "cpu")


def test_worker_timeout_terminates_and_reaps(tmp_path: Path, monkeypatch) -> None:
    class WaitingProcess:
        returncode = None
        reaped = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self):
            self.reaped = True
            return self.returncode

    process = WaitingProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    manifest = tmp_path / "capture.json"
    manifest.write_text("{}")

    async def run():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                reconstruct_capture(
                    sys.executable,
                    str(manifest),
                    str(tmp_path / "result"),
                    log_path=str(tmp_path / "worker.log"),
                ),
                timeout=0.01,
            )

    asyncio.run(run())
    assert process.returncode == -9
    assert process.reaped
