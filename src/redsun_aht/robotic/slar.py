"""Completed-capture reconstruction in an independently installed SLAR worker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_receipt(
    output: Path, manifest: Path, steps: int, backend: str
) -> dict[str, Any]:
    receipt: dict[str, Any] = json.loads((output / "receipt.json").read_text())
    if (
        receipt.get("status") != "complete"
        or receipt.get("manifest_sha256") != _sha256(manifest)
        or receipt.get("steps") != steps
        or receipt.get("backend") != backend
    ):
        raise ValueError("SLAR receipt does not match the completed request")
    hashes = receipt.get("outputs_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("SLAR receipt has no output hashes")
    for relative, expected in hashes.items():
        path = (output / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(output):
            raise ValueError("SLAR receipt output escapes the result directory")
        if _sha256(path) != expected:
            raise ValueError(f"SLAR output hash mismatch: {relative}")
    return receipt


async def reconstruct_capture(
    python_executable: str,
    manifest_path: str,
    output_dir: str,
    *,
    log_path: str,
    steps: int = 2,
    backend: str = "cpu",
    device: str = "cuda:0",
    max_voxels: int = 128**3,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run installed SLAR and return its verified completed-capture receipt.

    The child uses isolated Python mode. Cancellation terminates and reaps it.
    Diagnostic logs and partial outputs survive failures for inspection.
    """
    python = Path(python_executable).resolve(strict=True)
    manifest = Path(manifest_path).resolve(strict=True)
    output = Path(output_dir).resolve()
    log = Path(log_path).resolve()
    if output.exists():
        raise FileExistsError(f"SLAR output directory must be fresh: {output}")
    if log.is_relative_to(output):
        raise ValueError("SLAR log must be outside the result directory")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(max_voxels) is not int or max_voxels < 1:
        raise ValueError("max_voxels must be a positive integer")
    if backend not in {"cpu", "cupy"}:
        raise ValueError("backend must be cpu or cupy")
    arguments = [
        str(python),
        "-I",
        "-m",
        "slar.io.acquisition_cli",
        "--manifest",
        str(manifest),
        "--execute",
        "--output-dir",
        str(output),
        "--steps",
        str(steps),
        "--backend",
        backend,
        "--device",
        device,
        "--max-voxels",
        str(max_voxels),
    ]
    child_environment = os.environ.copy()
    child_environment.update(environment or {})
    with log.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"argv": arguments}) + "\n")
        stream.flush()
        # Popen with file-backed logs works on the RunEngine's Windows selector
        # loop as well as on proactor loops, without subprocess pipe support.
        process = subprocess.Popen(
            arguments,
            cwd=log.parent,
            env=child_environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            while process.poll() is None:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await asyncio.to_thread(process.wait)
            raise
    if process.returncode:
        raise RuntimeError(f"SLAR worker exited {process.returncode}. See {log}")
    return await asyncio.to_thread(_verified_receipt, output, manifest, steps, backend)
