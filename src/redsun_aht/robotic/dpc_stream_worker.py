"""Prepare and stream phase through a persistent Redsun worker."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile

from redsun_aht.scientific.reconstruction.plane_config import load_plane_config
from redsun_aht.scientific.reconstruction.quantitative import (
    CupyQuantitativeRuntime,
    DpcPlaneSolver,
    QobmPlaneConfig,
    QobmPlaneSolver,
)

MAX_BACKGROUND_BYTES = 512 * 1024**2


def pattern_median(cycles):
    """Reduce complete four-pattern acquisitions along the repeat axis only."""
    if cycles.ndim != 4 or cycles.shape[0] < 1 or cycles.shape[1] != 4:
        raise ValueError(
            "DPC background cycles must have shape (cycles, 4, height, width)"
        )
    return np.median(cycles, axis=0, overwrite_input=True).astype(np.float32)


def read_reference(path, kind):
    """Load the standard median or complete raw cycles from one TIFF."""
    with tifffile.TiffFile(path) as stream:
        stack = stream.series[0]
        if len(stack.shape) not in (3, 4) or not stack.axes.endswith("YX"):
            raise ValueError(
                "DPC background TIFF must contain grayscale shots with trailing YX axes"
            )
        if stack.size * stack.dtype.itemsize > MAX_BACKGROUND_BYTES:
            raise ValueError("DPC background TIFF exceeds the 512 MiB reference buffer")
        pixels = stack.asarray()
        description = stream.pages[0].description
    try:
        metadata = json.loads(description).get("redsun_dpc_background")
    except (ValueError, AttributeError):
        metadata = None
    if kind == "median":
        if pixels.ndim != 3 or pixels.shape[0] != 4:
            raise ValueError(
                "A DPC median TIFF must contain exactly four pattern images"
            )
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Invalid Redsun DPC reference metadata")
        return pixels.astype(np.float32, copy=False), metadata, metadata is not None
    if metadata is not None:
        raise ValueError(
            "This Redsun TIFF already contains a pattern median. Select median."
        )
    if pixels.ndim == 3:
        if pixels.shape[0] % 4:
            raise ValueError("Background TIFF has an incomplete four-pattern cycle")
        pixels = pixels.reshape(-1, 4, *pixels.shape[1:])
    return pattern_median(pixels), None, True


def write_reference(path, median, settings):
    """Save a Redsun pattern median with the capture settings embedded."""
    path = Path(path)
    stream = path.open("xb")
    try:
        with stream:
            tifffile.imwrite(
                stream,
                median,
                photometric="minisblack",
                metadata={"axes": "CYX", "redsun_dpc_background": settings},
            )
    except Exception:
        path.unlink(missing_ok=True)
        raise


class DpcStreamWorker:
    """One synchronous request per cycle, with a fixed-size binary payload."""

    def __init__(
        self, config, reference, kind, method, backend, gpu_id, *, model="dpc"
    ):
        inputs = [str(Path(path).resolve(strict=True)) for path in (config, reference)]
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "redsun_aht.robotic.dpc_stream_worker",
                *inputs,
                kind,
                method,
                "--backend",
                backend,
                "--gpu-id",
                str(gpu_id),
                "--model",
                model,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def _response(self):
        pipe = self.process.stdout
        assert pipe is not None
        line = pipe.readline(8192)
        if not line:
            raise RuntimeError("The Redsun DPC worker exited without a response")
        row = json.loads(line)
        if "error" in row:
            raise RuntimeError(f"Redsun DPC worker: {row['error']}")
        return row

    def prepare(self):
        """Read and validate the worker's ready response."""
        row = self._response()
        if row["status"] != "ready":
            raise RuntimeError("The Redsun DPC worker did not finish preparation")
        self.shape = tuple(row["shape"])
        return row

    def solve(self, shots):
        """Send a complete four-shot cycle and read its phase plane."""
        if shots.shape != (4, *self.shape) or shots.dtype != np.uint16:
            raise ValueError(
                "DPC shots no longer match the calibrated camera ROI or dtype"
            )
        input_pipe, output_pipe = self.process.stdin, self.process.stdout
        assert input_pipe is not None and output_pipe is not None
        input_pipe.write(
            memoryview(np.asarray(shots, dtype="<u2", order="C")).cast("B")
        )
        input_pipe.flush()
        if self._response()["status"] != "phase":
            raise RuntimeError("The Redsun DPC worker did not return phase")
        size = 4 * self.shape[0] * self.shape[1]
        data = output_pipe.read(size)
        if len(data) != size:
            raise RuntimeError("The DPC phase response was truncated")
        return np.frombuffer(data, dtype="<f4").reshape(self.shape)

    def close(self):
        """Stop the worker subprocess and close both pipes."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                pipe.close()


@contextlib.contextmanager
def prepare_solver(
    config,
    reference,
    kind,
    method,
    backend,
    gpu_id,
    *,
    median_in_acquisition_order=False,
    model="dpc",
):
    """Read the existing DPC YAML and prepare Redsun's quantitative solver."""
    parameters, order, enabled = load_plane_config(Path(config), model, method)
    if not enabled:
        raise ValueError("Enable median background correction for the live phase plan")
    angles = parameters.source_azimuth_deg
    median, metadata, acquisition_order = read_reference(reference, kind)
    if acquisition_order or median_in_acquisition_order or model == "qobm":
        median = median[order]

    if backend not in ("cupy", "cpu"):
        raise ValueError("Choose the cupy or cpu DPC backend")
    runtime = CupyQuantitativeRuntime(gpu_id) if backend == "cupy" else None
    solver = None
    try:
        if isinstance(parameters, QobmPlaneConfig):
            solver = QobmPlaneSolver(
                parameters, median.shape[1:], median, runtime=runtime
            )
        else:
            solver = DpcPlaneSolver(parameters, median, runtime=runtime)

        def solve(shots):
            return solver.solve(shots[order])

        # Prepare FFT plans and CUDA kernels before touching live sample acquisition.
        solver.solve(median)
        yield (
            solve,
            dict(
                status="ready",
                shape=median.shape[1:],
                backend=backend,
                angles=angles,
                shots_order=order,
                reference_settings=metadata,
                solver=f"redsun_aht.{model}",
                runtime=dict(runtime.telemetry) if runtime else {},
            ),
        )
    finally:
        solver = None
        if runtime is not None:
            runtime.close()


def main():
    """Serve binary phase reconstruction requests on the worker pipes."""
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("config", "reference"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("kind", choices=("median", "cycles"))
    parser.add_argument("method", choices=("tikhonov", "tv"))
    parser.add_argument("--backend", choices=("cupy", "cpu"), default="cupy")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--model", choices=("dpc", "qobm"), default="dpc")
    args = parser.parse_args()
    reply = sys.stdout.buffer

    def send(row):
        reply.write(json.dumps(row).encode("utf-8") + b"\n")

    with contextlib.redirect_stdout(sys.stderr):
        try:
            with prepare_solver(
                args.config,
                args.reference,
                args.kind,
                args.method,
                args.backend,
                args.gpu_id,
                model=args.model,
            ) as (solve, settings):
                send(settings)
                reply.flush()
                shape = (4, *settings["shape"])
                size = int(np.prod(shape)) * 2
                while data := sys.stdin.buffer.read(size):
                    if len(data) != size:
                        raise ValueError("The DPC shot cycle was truncated")
                    phase = solve(np.frombuffer(data, dtype="<u2").reshape(shape))
                    send({"status": "phase"})
                    reply.write(memoryview(phase).cast("B"))
                    reply.flush()
        except Exception as error:
            send({"error": str(error) or type(error).__name__})
            reply.flush()


if __name__ == "__main__":
    main()
