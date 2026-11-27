# Redsun Adaptive Holotomography

Redsun Adaptive Holotomography (AHT) is the acquisition application for an adaptive
multimodal holotomographic microscope. It is built on
[Redsun](https://github.com/redsun-acquisition/redsun) and serves every device over
PVAccess: there is no Channel Access client, server or dependency in this package.

AHT provides desktop acquisition and control, checksummed frame storage,
calibration plans, and offline reconstruction. Instrument profiles select
the devices and services for each setup.

| Selector | Packaged profile | Device stack |
|---|---|---|
| `holospim` | [holospim.yaml](src/redsun_aht/profiles/holospim.yaml) | ESP300 survey XYZ, FLIR via Spinnaker, PVCAM via MMCore, AAAOTF laser shutter, and ESP32-S3 MCU for X28 fast Z, LED and rotation |
| `arh` | [arh_system.yaml](src/redsun_aht/profiles/arh_system.yaml) | ASI LX4000 XYZ and FW1000, DCAM and optional FLIR via MMCore, Lumencor Spectra, Arduino Due for ZDT and rotary control, and an optional workcell camera |

Both profiles use the same AHT installation. Keep host-specific settings in
an overlay on each instrument machine.

The HoloSPIM laser attaches to a separately supervised service. See the
[AAAOTF service instructions](docs/aaaotf.md) for startup and profile commands.

## Status

- **Acquisition and storage.** Camera and stage controls expose readbacks and
  limits over PVA. Acquisition records frame identity, settings and timestamps
  through Redsun run documents and stores finite runs with checksummed
  manifests. ARH's software ZDT stacks use the Due SHOT protocol by default.
  [Acquisition and storage](docs/index.md#acquisition-and-storage)
- **Live and offline phase.** ARH can capture a four-shot background median and
  stream DPC or qOBM phase in radians. With a matched reference for each mode,
  the Acquisition panel switches between them at a four-shot boundary.
  Redsun also reconstructs recorded DPCT, IDT and qOBM TIFFs.
  [Live DPC](docs/index.md#live-dpc-in-acquisition) ·
  [qOBM and mode switching](docs/index.md#qobm-reconstruction)
- **Calibration and multiview.** ARH provides hand-eye acquisition and
  registration, extent surveys, staged roll/pitch calibration, and
  single-field and tiled virtual reorientation. Tiled fluorescence and DPC
  captures can be fused with a configured SLAR installation.
  [Hand-eye acquisition](docs/index.md#arh-hand-eye-acquisition) ·
  [Roll/pitch calibration](docs/index.md#rollpitch-calibration) ·
  [Tiled reorientation and fusion](docs/index.md#tiled-virtual-reorientation-and-slar-fusion)

The headless suite covers synthetic and mock-device paths. Physical camera,
illumination, motion and trigger behavior are qualified per instrument profile.

## Install

```console
uv sync --locked
# For the camera GUI and MMCore support:
uv sync --locked --extra all
# Add GPU reconstruction and the OpenCV workcell camera as needed:
uv sync --locked --extra all --extra gpu-cupy --extra camera-webcam
```

## Run

On Windows, use the [PowerShell launcher](scripts/README.md).

```powershell
pwsh -NoProfile -File scripts/run_session.ps1 -Check
pwsh -NoProfile -File scripts/run_session.ps1 --list
pwsh -NoProfile -File scripts/run_session.ps1 session profile arh --check-profile
pwsh -NoProfile -File scripts/run_session.ps1 session profile holospim --check-profile
```

The profile checks build mock devices and shut down without launching services.
Pass `--overlay <path>` to layer host settings over the packaged profile.
Repeat a complete service entry in an overlay when changing its arguments.
For HoloSPIM, `--check-host` validates the resulting hardware settings without
starting the session. PowerShell's `-Check` checks the launcher environment.
`--check` forces mock mode even if an overlay sets `mock: false`. The direct CLI
uses a separator before profile arguments, for example
`aht session profile -- arh --check`.

For host deployment, install the `camera-mmcore` extra and the matching
Micro-Manager adapters used by the profile. ARH also needs the vendor PySpin
wheel for its FLIR service. The `profile` command builds a headless device
session. The `camera` and `dpct` commands are separate GUI entry points.

## Reconstruction

Use `aht reconstruct-tiff` with `--solver dpct`, `--solver idt`, or
`--solver qobm` and supply the sample and reconstruction configuration.
Add `--reference` when the configuration requires a background. Install
the `offline-idt` extra for IDT. Individual commands and axis layouts are in the
[DPCT](docs/index.md#offline-dpct-reconstruction),
[IDT](docs/index.md#offline-linear-idt-reconstruction) and
[qOBM](docs/index.md#qobm-reconstruction) guides.

For compatible Windows installations, the PowerShell launcher selects CUDA 12
when CuPy for CUDA 12 is installed. Use `-CudaToolkit` to select a specific
toolkit, or use the CPU backend where supported.

## Development

```console
pwsh -NoProfile -File scripts/dsh/run-tests.ps1 tests -q
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The runner keeps every temporary tree inside the checkout, refuses to start under an
elevated token, and deletes the DACL-bearing directories after each run. Do not run the
suite elevated. [GitHub Actions](.github/workflows/ci.yml) runs the quality
checks and tests across the configured Python versions.

## Licence

Apache-2.0. Adapted source is attributed in `NOTICE` and in each ported module's docstring.
