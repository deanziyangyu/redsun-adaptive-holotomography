"""Reconstruct calibrated phase in Redsun and replay a tiled capture in SLAR."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from contextlib import suppress
from hashlib import file_digest
from pathlib import Path


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contained(root, relative):
    path = (root / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Capture artifact escapes its directory")
    return path


async def _run_worker(argv, stream, environment):
    stream.write(json.dumps({"argv": argv}) + "\n")
    stream.flush()
    process = subprocess.Popen(
        argv,
        stdout=stream,
        stderr=subprocess.STDOUT,
        env=os.environ | dict(environment or {}),
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    try:
        while process.poll() is None:
            await asyncio.sleep(0.15)
    except asyncio.CancelledError:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.kill()
        await asyncio.to_thread(process.wait)
        raise
    if process.returncode:
        raise RuntimeError(
            f"Tiled worker exited {process.returncode}. See {stream.name}"
        )


async def replay_tiled(
    slar_python,
    capture_path,
    background_path,
    background_receipt_path,
    config_path,
    output_dir,
    *,
    max_voxels,
    environment=None,
    slar_checkout=None,
    backend="cupy",
    gpu_id=0,
):
    """Run both workers with file-backed logs and verify the reconstruction receipt."""
    capture = Path(capture_path).resolve(strict=True)
    output = Path(output_dir).resolve()
    output.mkdir(parents=False, exist_ok=False)
    phase = output / "phase"
    result = output / "slar"
    log = output / "worker.log"
    argv = [
        sys.executable,
        "-m",
        "redsun_aht.robotic.tiled_replay",
        "--capture",
        str(capture),
        "--phase-dir",
        str(phase),
        "--backend",
        backend,
        "--gpu-id",
        str(gpu_id),
        "--background",
        str(Path(background_path).resolve(strict=True)),
        "--background-receipt",
        str(Path(background_receipt_path).resolve(strict=True)),
        "--config",
        str(Path(config_path).resolve(strict=True)),
    ]
    with log.open("x", encoding="utf-8") as stream:
        await _run_worker(argv, stream, None)
        slar_command = [str(Path(slar_python).resolve(strict=True)), "-I"]
        if slar_checkout:
            checkout = Path(slar_checkout).resolve(strict=True)
            if not (checkout / "slar" / "io" / "tiled_reorientation.py").is_file():
                raise ValueError(
                    "The SLAR checkout does not include tiled reconstruction"
                )
            slar_command += [
                "-c",
                "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                "runpy.run_module('slar.io.tiled_reorientation',run_name='__main__')",
                str(checkout),
            ]
        else:
            slar_command += ["-m", "slar.io.tiled_reorientation"]
        await _run_worker(
            [
                *slar_command,
                "--capture",
                str(capture),
                "--phase-index",
                str(phase / "phase-index.json"),
                "--output",
                str(result),
                "--max-voxels",
                str(max_voxels),
            ],
            stream,
            environment,
        )
    return await asyncio.to_thread(_verified, result, capture)


def _verified(result, capture):
    receipt = result / "receipt.json"
    row = _read(receipt)
    if row.get("status") != "complete" or row.get("capture_sha256") != _hash(capture):
        raise ValueError("SLAR receipt does not identify the tiled capture")
    hashes = row.get("outputs_sha256", {})
    if not {"fused-tiled-volume.h5", "slar-tiled-scene.h5"} <= set(hashes):
        raise ValueError("SLAR receipt is missing a tiled fusion output")
    for relative, value in hashes.items():
        if _hash(_contained(result, relative)) != value:
            raise ValueError(f"SLAR output checksum mismatch: {relative}")
    return str(receipt)


def phase_worker(
    capture_path, phase_dir, reference, background_receipt, config, *, backend, gpu_id
):
    """Write signed phase in radians and bind each result to its five-channel source."""
    import numpy as np
    import tifffile

    from redsun_aht.robotic.dpc_stream_worker import prepare_solver

    root = capture_path.parent
    source = _read(capture_path)
    preview_path = root / "preview.json"
    if (
        source.get("schema") != "redsun.arh.tiled-reorientation.capture.v1"
        or source.get("status") != "complete"
        or source.get("preview_sha256") != _hash(preview_path)
    ):
        raise ValueError("A complete, verified tiled capture is required")
    preview = _read(preview_path)
    if preview.get("layout") == "single_field":
        if any(
            len(field["zdt_targets"]) < 3
            for view in preview["views"]
            for field in view["tiles"]
        ):
            raise ValueError(
                "SLAR volume replay requires three or more planes per view"
            )
        if preview.get("stage_xy_to_image_uv_px_per_um") is None:
            raise ValueError("SLAR volume replay requires a stage-to-image Jacobian")
    optics = preview["optics"]
    expected_shape = tuple(preview["camera_roi_yx"])
    background_settings = _read(background_receipt)
    if (
        background_settings["patterns"] != [1, 2, 3, 4]
        or background_settings["filter"] != optics["filter"]
        or background_settings["green_level"] != optics["dpc_panel_intensity"]
        or abs(background_settings["exposure_ms"] - preview["exposure_ms"]) > 0.15
    ):
        raise ValueError("Background optics differ from the tiled capture")
    with tifffile.TiffFile(reference) as stream:
        image = stream.series[0]
        if image.axes != "CYX" or image.shape != (4, *expected_shape):
            raise ValueError("Expected a four-pattern CYX median at the capture ROI")
    phase_dir.mkdir(exist_ok=False)
    tiles = {}
    planned = {
        f"{view['id']}/{tile['id']}"
        for view in preview["views"]
        for tile in view["tiles"]
    }
    if planned != {f"{tile['view']}/{tile['tile']}" for tile in source["tiles"]} or len(
        planned
    ) != len(source["tiles"]):
        raise ValueError("Capture has missing or duplicate tiles")
    with prepare_solver(
        config,
        reference,
        "median",
        "tikhonov",
        backend,
        gpu_id,
        median_in_acquisition_order=True,
    ) as (solve, prepared):
        for index, tile in enumerate(source["tiles"]):
            raw = _contained(root, tile["science"]["path"])
            if _hash(raw) != tile["science"]["sha256"]:
                raise ValueError(f"Science TIFF checksum mismatch: {raw.name}")
            with tifffile.TiffFile(raw) as stream:
                source_image = stream.series[0]
                if (
                    source_image.axes != "ZCYX"
                    or source_image.shape
                    != (len(tile["zdt_planes"]), 5, *expected_shape)
                    or source_image.dtype != np.uint16
                ):
                    raise ValueError(
                        f"Unexpected tiled science TIFF layout: {raw.name}"
                    )
            recorded = tifffile.memmap(raw, mode="r")
            path = phase_dir / f"tile-{index:03d}-phase.tif"
            phase = tifffile.memmap(
                path,
                dtype=np.float32,
                shape=(len(recorded), *expected_shape),
                photometric="minisblack",
                metadata={"axes": "ZYX", "unit": "radian"},
            )
            for plane, images in enumerate(recorded):
                phase[plane] = solve(images[1:])
            phase.flush()
            del phase
            key = f"{tile['view']}/{tile['tile']}"
            tiles[key] = dict(
                path=path.name,
                sha256=_hash(path),
                source_sha256=tile["science"]["sha256"],
            )
            print(f"Reconstructed {key}", flush=True)
        (phase_dir / "phase-index.json").write_text(
            json.dumps(
                dict(
                    capture_sha256=_hash(capture_path),
                    tiles=tiles,
                    method="Redsun 2D DPC Tikhonov",
                    backend=backend,
                    solver=prepared["solver"],
                    config_sha256=_hash(config),
                    background_sha256=_hash(reference),
                    background_receipt_sha256=_hash(background_receipt),
                    azimuths_deg=prepared["angles"],
                    shots_order=prepared["shots_order"],
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "phase-dir", "background", "background-receipt", "config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--backend", choices=("cupy", "cpu"), default="cupy")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    phase_worker(
        args.capture,
        args.phase_dir,
        args.background,
        args.background_receipt,
        args.config,
        backend=args.backend,
        gpu_id=args.gpu_id,
    )
