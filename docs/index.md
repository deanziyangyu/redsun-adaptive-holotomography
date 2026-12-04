# AHT architecture

AHT composes instruments from Redsun profiles. A FastCS service owns each
hardware connection and exposes device controls and readbacks over PVAccess.
Ophyd-async clients expose those signals to Bluesky plans and presenters.

## Instrument profiles

| Selector | Devices |
|---|---|
| `holospim` | ESP300 survey XYZ, FLIR via Spinnaker, PVCAM via MMCore, plus the ESP32-S3 MCU for X28 fast Z, LED illumination and rotation |
| `arh` | ASI LX4000 XYZ, FLIR via Spinnaker, Lumencor Spectra via MMCore, and Arduino Due via unified EMMSH |

The [README](../README.md#run) shows how to check either profile in mock mode
and layer in host settings. Both profiles build headless device sessions.
The camera and DPCT GUI sessions have separate entry points.

The HoloSPIM Hardware dock binds the profile's attached AAAOTF device to
laser presets, an All Off action and RF settings. Service readbacks populate
the status display. Button requests follow
`Hardware → AcquisitionPresenter → RunEngine → AttachedAAAOTF → persistent PVA service`.
The service retains ownership of its MMCore connection. See the
[AAAOTF setup and controls](aaaotf.md).

## ARH hand-eye acquisition

Hold LX4000 F fixed during ARH calibration to preserve the back focal plane.
Use ZDT for calibration focus sweeps. In Acquisition, `arh_hand_eye_3d`
can collect signed LX4000 XY samples with `sample_z=False`. Select the
LX4000 stage and DCAM, set illumination separately, and reserve the camera
for software snaps.

With `focus_planes=0`, the plan collects one anchor image and a positive and
negative probe per selected axis. Its `sample_z` moves and encoded focus
stacks use LX4000 F and are available for a separate F-axis cross-check.
For such a diagnostic stack, use an odd `focus_planes` count from 3 to 15
and first run with `preview_only=True`. Pass the resulting
`*.hand_eye_path.json` to the ARH simulator review with `--check-backlash`.
Use the original preview and review files for capture. The capture saves
camera frames in Zarr and encoder positions in `hand_eye_path.json`.

```text
ARH Acquisition → signed XY capture → Zarr + encoder positions → offline RTASPT ECC and fit
                → optional F diagnostic → preview and simulator review → reviewed stack
```

Use the offline commands below to register frames and fit the prismatic
response. Virtual reorientation consumes existing axis calibration. The
three- or four-point [roll/pitch calibration](#rollpitch-calibration) uses
ZDT focus at matched XY features with F and yaw held. Yaw base-frame
centering and metric rotary-axis fitting use separate experiment workflows.

## Roll/pitch calibration

```text
Recipe → extent preview → simulator review → DPC extent capture → extent.json
Recipe + extent.json → probe preview → simulator review → corner ZDT stacks
                                              → paired roll/pitch fit + combined-pose holdout
Saved probe capture → RedSun worker process → fit report → RunEngine writes JSON
Workspace receipts → dependency check → Roll/pitch workflow layer
```

Use a fresh workspace directory. Create `recipe.json` with schema
`redsun.arh.roll-pitch-calibration.recipe.v1`. The transferable inputs are:

| Fields | Use |
|---|---|
| `transfer_lx4000_xyz_um`, `transfer_zdt_tenths`, `zdt_um_per_tenth` | Measured transfer XY and fixed F, verified ZDT transfer, and the controller scale in µm per tenth-degree. |
| `reference_counts`, `rotary_takeup`, `maximum_xy_backlash_um` | Starting roll/pitch/yaw counts, each axis's Due `steps`, `reference` and `flank`, and reviewed XY backlash in µm. |
| `camera_roi_yx`, `camera_roi_xy_origin`, `exposure_ms`, `stage_xy_to_image_uv_px_per_um` | Measured camera height and width, optional ROI origin (default `[0,0]`), exposure, and the signed XY-to-image Jacobian. |
| `survey_center_xyz_um`, `survey_pitch_xy_um`, `survey_rows`, `survey_columns` | Survey center in controller X, Y and nominal ZDT µm, XY pitch and grid dimensions (defaults 3 × 3). |
| `corner_count`, `texture_floor_rad`, `min_correlation` | Choose 3 or 4 corners (default 4), DPC texture threshold (default 0.02 rad), and template correlation floor (default 0.55). |
| `roll_probe_counts`, `pitch_probe_counts`, `focus_planes`, `focus_step_um` | Signed individual probe sizes (default +6 counts each), focus planes (default 10), and nominal ZDT spacing (default 10 µm). The combined pose uses both probes as a holdout. |
| `probe_offsets_xyz_um`, `adaptive_focus` | Optional per-view XYZ center corrections keyed by `zero`, `roll`, `pitch`, or `combined`. Set `adaptive_focus` to stop after two confirming drops. By default the full window is sampled. |
| `dpc_panel_intensity`, `allow_reviewed_xy_override` | Green panel intensity (default 8) and optional reviewed XY travel override (default false). Park FW1000 at `518BP32`. |

1. Run `arh_preview_roll_pitch_calibration` with the recipe and output
   `extent-preview.json`. Use the ARH `check_tiled_reorientation.py` review
   with the surveyed simulator XY origin and the commissioned scene to write
   `extent-review.json`.
2. Run `arh_run_roll_pitch_calibration` with both files, output directory
   `extent/`, the DPC YAML and the matched median TIFF. It reconstructs a
   single DPC plane at each survey
   field and chooses separated landmarks from the main connected footprint.
   `extent/extent.json` flags when the footprint reaches the survey boundary.
3. Run the preview action again with `extent_path=extent/extent.json` and
   output `probe-preview.json`. Review this path into `probe-review.json`,
   then run acquisition into `probes/` with the same median, DPC YAML and backend.
   It holds F and yaw fixed and captures the baseline, roll, pitch and
   combined views. Each stack records settled ZDT, phase TIFFs and the two
   tracked focus scores. Unqualified corner heights remain in the receipt.
4. After return to transfer, `probes/fit.json` reports the baseline plane,
   paired XYZ changes, individual roll/pitch responses and mixed-pose
   residual. Three noncollinear heights fit a plane. A fourth supplies a
   residual check. The fitted count correction is a candidate for separate
   review. Use `arh_fit_roll_pitch_calibration` to rerun the fit from a
   complete saved capture. The ARH session runs the refit in one RedSun-managed
   worker process. The RunEngine writes a new report after the worker returns.

Run `arh_roll_pitch_workflow` on the workspace at any step. It verifies
the artifact dependencies, writes `workflow.json`, and updates the
**Roll/pitch workflow** image layer. The review and capture actions remain
explicit so an operator can check each proposed motion envelope.

## Offline hand-eye registration

```text
ARH hand-eye capture → closed Zarr and encoder sidecar → verified frame pairs
                                                        ├─ RTASPT GPU ECC → diagnostic registration
                                                        └─ regional GPU ECC → XYZ fit, holdouts and closure report
```

In an offline environment with RTASPT and its compatible CUDA extra available,
run `python -m redsun_aht.plans.hand_eye_registration STORE --backend rtaspt-gpu --output REPORT.json`.
This processes complete captures using translation ECC with a GPU availability
check. The default `prepare` backend exports the image pairs without importing
RTASPT. The registration report carries separately named reference-to-moving
and moving-to-reference pixel transforms and reports rejected pairs without
a transform. These image observations are inputs to calibration analysis.

For a full focus capture with reserved XY diagonals, run
`python -m redsun_aht.plans.hand_eye_verify STORE --grid 2 2 --output VERIFY.json`.
The offline verifier fits a local 2×3 image response per region using only
fit-labeled displacements. It reports normalized rank and conditioning,
rejected measurements, held-out prediction residuals and anchor closure.
`--retry-with-fit-seed` separately retries rejected validation pairs with the
training prediction as the initial translation. The retry retains the original
failure and cannot change the training fit.
It does not infer metric depth from focus travel or authorize motion.

The shared GPU ECC adapter also supports Euclidean warps for offline rotary
analysis. It checks the forward and reverse cycle at crop corners and reports
the inverse rigid warp. Callers should rectify anisotropic image coordinates
before using a Euclidean warp to fit a physical pivot.

## ARH virtual reorientation

The `arh_virtual_reorientation` plan takes a calibration JSON, a material point
in its physical reference frame, and signed rotary changes in controller
counts. The calibration provides the controller XYZ setting that centers the
chosen point at the reference count pose, the measured rotary lines, the
count-to-angle scales and the prismatic response in physical XYZ. XYZ targets
are LX4000 X/Y and ZDT focus, all in micrometres. Each uncalibrated rotary
axis must stay fixed. In particular, yaw requires a supplied yaw line.

```text
Redsun Acquisition or RunEngine
  → measured lines in the reference pose + specimen point + signed counts
  → yaw / pitch / roll transform composition + prismatic compensation
  → reference and predicted controller waypoints in JSON + calibration hash
```

This preview opens no devices. It emits a Bluesky run with the calibration
hash and receipt path. The receipt is marked `motion_eligible: false`.
A physical check consumes reviewed targets through a separate instrument
workflow with its own route, readback, optical verification and return.

## Single-field virtual reorientation

```text
One specimen field + requested poses → arh_preview_single_field_reorientation
  → ARH mesh review → arh_acquire_single_field_reorientation
  → shared Due, DCAM and optical controls → field TIFFs + pose journal + verified return
```

Use the single-field actions in Acquisition to revisit one material point
under one or more calibrated rotations. The recipe schema is
`redsun.arh.single-field-reorientation.recipe.v1`. Use the same calibration,
transfer, backlash and camera settings as the tiled recipe below. Set
`field_reference_xyz_um` to `[LX4000 X, LX4000 Y, ZDT focus]` at the selected
field in the calibrated reference pose. Give `calibrated_point_xyz_um` in
the calibration's physical frame at its controller reference. Omit rows,
columns, pitch, grid anchor and focus slope.

Each `views` entry gives an `id` and signed `delta_counts`. You can request
a tilted view directly. A yaw move requires a calibrated yaw line. By default
each view collects one fluorescence and four DPC frames at the predicted
focus. Set `planes` to an odd number from 3 to 31 and give `z_step_tenths`
for a stack. `scout_step_tenths` controls the optional focus scout and
defaults to 0 for a single plane and 12 for a stack.

Run the same simulator review and optional workcell monitoring described
below. In the viewer, `--tile field` displays the predicted science center.
The capture records the measured field and returns to the transfer pose
after each view. For SLAR volume replay, collect at least three planes in
each view and include `stage_xy_to_image_uv_px_per_um`. Those stacks use
the existing `arh_reconstruct_tiled_reorientation` action. A single-plane
run writes a five-channel `CYX` science TIFF and a paired dark TIFF per view.

## Tiled virtual reorientation and SLAR fusion

```text
Calibration + specimen grid recipe → arh_preview_tiled_reorientation → preview.json
  → ARH mesh review → exact-preview simulator receipt
  → arh_acquire_tiled_reorientation → Due service + LX4000 + DCAM + Spectra + FW1000
  → capture.json + five-channel science TIFFs + paired fluorescence dark TIFFs
      └─ settled poses and optional workcell stills → app Image panel + ARH viewer feed
  → arh_reconstruct_tiled_reorientation → Redsun quantitative DPC phase → SLAR
  → within-view mosaics → fluorescence pose fit → shared fluorescence / DPC fusion
```

`arh_preview_tiled_reorientation` takes the same calibration JSON as the
single-point preview, a grid recipe and a fresh output path. The recipe schema
is `redsun.arh.tiled-reorientation.recipe.v1`.

| Recipe fields | Meaning |
|---|---|
| `rows`, `columns`, `pitch_xy_um`, `anchor_grid` | Grid dimensions (default 3 × 3), X and Y pitch in µm, and the zero-based row and column corresponding to the selected point (default `[0, 0]`). Rows advance X and columns advance Y. |
| `calibrated_point_xyz_um`, `grid_reference_xyz_um` | Point used to define the virtual reorientation calibration and the new grid anchor's measured controller `[LX4000 X, LX4000 Y, ZDT focus]` in µm. |
| `transfer_lx4000_xyz_um`, `transfer_zdt_tenths`, `zdt_um_per_tenth` | Measured fixed-F transfer pose and Due-reported controller scale. ARH's nominal scale is `2540 / 3600` µm per tenth of a degree. |
| `stage_xy_to_image_uv_px_per_um`, `focus_slope_um_per_um` | Signed two-by-two camera Jacobian and optional `[dz/dx, dz/dy]` measured at zero. |
| `camera_roi_yx`, `camera_roi_xy_origin`, `exposure_ms` | Verified ROI height and width, sensor X and Y origin (default `[0, 0]`), and exposure in ms. |
| `rotary_takeup`, `maximum_xy_backlash_um` | Due `steps`, `reference` and `flank` for each rotary axis and reviewed X/Y backlash limits in µm. |
| `views` | Ordered objects with `id`, `delta_counts`, `z_step_tenths`, optional odd `planes` (default 21), `scout_step_tenths` (default 12, 0 disables the scout), and optional measured `controller_correction_xyz_um`. The first view has zero offsets. The tiled workflow holds yaw fixed. |
| `excitation_pct`, `dpc_panel_intensity`, `allow_reviewed_xy_override` | Optional 470 cyan percentage (default 100), green DPC panel byte (default 8), and temporary XY bounds override (default `false`). |

Run the ARH checkout's `05_simulations/check_tiled_reorientation.py` with
`--preview`, `--config`, `--simulator-zero-xy-um X Y` and `--review-out` using
the matched simulator camera/stage geometry and surveyed XY origin. The
checker covers the same-flank rotary approach and return, padded XY paths and
the full ZDT window including any adaptive scout shift.
For fixed-angle translation, the checker uses swept bounds or midpoint mesh
distance and maximum relative travel to certify whole segments. Inconclusive
segments and rotary sweeps use endpoint and midpoint checks first, followed by
the remaining samples. `--sample-every-pose` runs the reference mesh checks.
The receipt records covered samples, segment clearance attempts and individual
pose queries separately.

`arh_acquire_tiled_reorientation` takes the unchanged preview and its matching
review, a new output directory and `confirm_exclusive_camera=True`. It uses
the persistent Due service and firmware supporting `SHOTMEAS?` and `BC?`.
The plan verifies the transfer position, take-up settings, optics and exposure.
It holds the 518BP32 slot, records encoder and camera receipts, and returns to
the transfer pose after each view. Each completed tile appears in `capture.json`
with hashes for the unsigned 16-bit `ZCYX` science TIFF and paired `IYX` dark
TIFF. A failed run preserves completed tiles and stops the stages.

### Running from the Acquisition GUI

Start the ARH GUI with `aht session arh -- --profile PROFILE.yml`. Open the
Acquisition tab and select `arh_preview_tiled_reorientation`. Build the
preview with the calibration and recipe, then run the simulator mesh review.
Select `arh_acquire_tiled_reorientation`, choose LX4000, DCAM, Due, Spectra
and FW1000, and enter the reviewed files and a new output directory. Stop
the DCAM live stream first. With a separate idle workcell camera, select
`workcell` under `webcam` or choose the optional recorder under
`workcell_recorder`. The Image panel shows the still at each settled tilt
and return, and the run directory retains those PNGs. Observer errors appear
with the associated pose and acquisition continues.

Open the ARH simulator viewer with its `--unified` and `--listen` flags and
the same scene used in the mesh review. Use `05_simulations/show_tiled_reorientation.py`
to display a planned view or tile offline, or use `--follow` on the new
`capture.json` to display the last settled tilt, tile transfer or return as
the plan runs. It reads the run journal and sends virtual poses to the
simulator over loopback. Workcell images provide an independent physical
view of the gimbal.

`arh_reconstruct_tiled_reorientation` is available when the presenter has
`slar_python` configured. Provide the completed capture, the four-group `CYX`
background median and acquisition receipt, matching DPC YAML and a fresh
output directory. Redsun reconstructs each DPC plane before the SLAR fusion.
The selected SLAR interpreter must contain `slar.io.tiled_reorientation`.
For development, supply the matching SLAR repository with `slar_checkout`.
The process log records the two isolated workers. The result contains a phase
index, within-view mosaics, a native SLAR scene, and fused `ZYX` fluorescence,
DPC phase and view-count volumes. The SLAR receipt reports fallback to the
kinematic seeds if fluorescence coverage fails to connect the pose graph.

## Paired fluorescence and transmission mosaics

`arh_xy_multichannel` is available on the ARH Acquisition page when the Due
is included. Select the LX4000 stage, DCAM, Due, Spectra and FW1000. Enter
columns, rows and tile pitch to center a serpentine grid on the current
encoded XYZ position. Use the current DCAM exposure and reserve the camera
for software snaps. The plan checks XY travel with backlash allowance.

```text
ARH Acquisition → LX4000 XY grid at fixed focus
                → each tile: 470 cyan + 518BP32, then center LED + open wheel
                → paired Zarr arrays + xy_multichannel.json
```

The JSON stores channel and tile indices, measured XYZ on either side of
each image, frame indices and the final encoder return. Raw pixels stay in
one Zarr array per channel. The plan closes the Spectra shutter and blanks
the panel between tile moves, returning to the starting XY after the grid.
Image read failures are recorded with the tile and channel and mark the run
incomplete. Motion and encoder faults stop the stage. Stitching uses the
saved encoder coordinates and images offline.

## Sample extent search

`arh_sample_extent_search` records a directional scout from the current
encoded position. Select a signed stage axis and the start and reach distances
along it. Enter the tile pitch and number of positions across each strip.
Start at zero for a fresh survey or start at a known overlapping strip to
extend an existing mosaic. Choose a pitch that gives overlap for the current
objective and DCAM ROI. The final strip lands at the requested reach, after
checking the full route and backlash against the reported XY limits.

Supply `slar_scout_path` to reuse a position-calibrated SLAR segmentation
from a prior DPC scout of the same mounted sample. The plan checks focus,
camera ROI and rotary targets. It skips a tile only when its entire padded
footprint lies in observed scout coverage and clears the protected sample
mask. It keeps the first and last positions in every strip and any tile
that extends into unobserved space. The receipt records every decision
and the scout checksum. Leave the path empty for a full survey.

The headless boundary-scout prototype can use `plans.manhattan.manhattan_scan`
to request grid points one at a time from newly captured classifications.
It supports single-blank, two-blank and adjacent-strip cross-check stops.
The acquisition caller supplies the checked motion envelope, image classifier
and encoder-verified return. The planner itself performs no instrument I/O.

At each position the plan records the same two optical channels as
`arh_xy_multichannel`. The run sidecar identifies the search direction, the
planned and measured positions, the travel limits and the encoder return.
The extent plan uses the OpenCV dependency from the `camera-webcam` extra.
It thresholds a reduced fluorescence image relative to its 20th percentile,
applies morphological opening and closing, and labels connected components.
Each fluorescence tile records retained component areas and bounds, plus its
largest connected-component area fraction. Strips summarize that fraction
across tiles. Set the fluorescence margin in camera counts and the minimum
component area in full-resolution pixels. The defaults are 18 counts and
1600 pixels. Compare acquisitions made with the same exposure and excitation.

Edge review uses the registered paired mosaic to follow components across tile
boundaries. A compact fluorescent object can belong to the substrate. The
plan completes the requested route and leaves edge confirmation to transmission.

For specimens with interior openings, annular sections or separated lobes,
review the full cross-track strip and one overlapping strip farther out.
Use transmission to identify specimen material on both sides of weak
fluorescence. A region can be treated as exterior only where it connects
to known outside substrate in the overlapping images. A gap that reaches
an image border still needs a look-ahead because the opposite rim may be
outside the field. Report each confirmed edge for the cross-track span
actually imaged. Use a CAD outline as a geometry reference, and register it
to the optical field before using it to assign physical coordinates.

## LED pattern preview

The ARH and HoloSPIM desktops include a Matplotlib LED Pattern Preview dock.
Launch HoloSPIM with `aht session holospim --profile PATH`, or omit the path for its
packaged mock profile. ARH uses its existing `aht session arh` entry point.
The `pyqt` and `pyside` extras include Matplotlib.

The dock shows a diagnostic graded semicircle at startup. Open a JSON file
containing one 8-bit integer per hardware LED to inspect a pattern without
sending it to the instrument. To preload such files, set
`presenters.led_pattern_ctrl.sources` to a list of filenames in the profile.
Relative filenames resolve beside that profile. The ARH dock also receives
the last successful Hardware dock static-map upload. Firmware slots uploaded
by other tools cannot be reconstructed from the controller's slot bitmask.
The plot labels indices and units. Ring start angles and wiring order remain
schematic until measured on the panel.

## Due dynamic LED uploads

The ARH headless client can call
`await due.upload_dynamic_pattern(slot, pixels)` with a slot from 1 to 5 and
61 bytes in hardware LED order. The client uses the existing LED Array request
on the Due FastCS service. The service holds its serial lock until the complete
map is committed and returns a correlated receipt with the generation, firmware
CRC-32 and host SHA-256. Uploads do not display the map. The slots are volatile.
The desktop's existing static-map upload continues to display its selected map.

In the ARH desktop, the **Hardware → LED Array → Run dynamic DPCT demo**
control selects an idle MMCore camera. The plan shows the graded and solid
semicircles, then groups 1–4 graded and groups 1–4 solid. Each of the ten
patterns is displayed for three seconds before the software snap. The plan
records frames and pattern provenance through the normal acquisition path.
The Due FastCS service validates readiness and forwards the frame ACK only
after the plan acquires and stores the frame. The plan blanks on exit.

For stationary headless software snaps, the exclusive serial owner can also
use `UnifiedMcu.identify(due=True)` and `dynamic_shots` with published slot
receipts. The shared protocol also supports the ESP32-S3's 91-LED panel
through `UnifiedMcu.identify()`, `upload_dynamic_pattern` and
`dynamic_shots` on the exclusive serial owner. The desktop button described
above uses the ARH Due service and its native masks.

## Acquisition and storage

### ARH software ZDT stacks

`due_software_z_stack` defaults to the stage-bound Due SHOT handshake.
The camera takes one software snap after each settled plane readiness and
acknowledges it before the controller advances. The default SHOT panel
intensity is zero for external illumination such as Spectra. Set a nonzero
panel intensity to use the center LED. Select the legacy backend to use
the prior ZDT software stack protocol. A fault or cancelled SHOT requires
reconciliation before starting another SHOT run.

The Due service reads the nominal screw lead at startup with `?z`.
Software stacks record the lead and its source alongside the angular
definition and nominal micrometre targets. The relative ZDT stack uses
the same scale to quantize requested spacing. Earlier X-stack firmware
uses the historical 1 mm/rev assumption, labelled `legacy_assumption`
in software stack metadata.

### ARH completed-capture reconstruction

The ARH acquisition page offers `arh_reconstruct_capture` when its profile sets
`presenters.arh_ctrl.slar_python` to an independently installed SLAR Python
interpreter. The action takes a completed SLAR capture manifest, fresh output
directory and fresh worker log path. It defaults to two CPU steps. Optional
`backend`, `device`, `max_voxels` and `timeout_s` fields bound the selected job.

```yaml
presenters:
  arh_ctrl:
    slar_python: /path/to/slar/environment/python
```

SLAR must expose `slar.io.acquisition_cli` with completed-manifest execution.
The optional `slar_environment` mapping on the same presenter supplies child-only
environment settings, such as CUDA toolkit and DLL paths for CuPy LF replay.
The application invokes the installed CLI in isolated Python mode using the
configured interpreter. Source paths and dependency versions remain owned by
that environment. The bridge module uses the Python standard library.

```text
ARH acquisition page → registered completed-capture action → isolated SLAR CLI
                                                           ↓
RunEngine reconstruction event ← verified receipt and artifact hashes
```

The successful `reconstruction` event publishes the receipt path, manifest digest,
route and backend. Start metadata records the requested paths and options.
Worker errors produce a failed run and retain the log. The timeout cancels the
worker coroutine, terminates and reaps its process, and retains diagnostic files.
Existing output or log destinations are rejected. Retry with new destinations.
The caller selects an existing completed manifest explicitly. Acquisition
completion and reconstruction execution are distinct operator actions.

The hardware-free integration test uses the application's plan gathering and
`launch` entry point with empty device collections, then checks both synthetic
CPU routes, receipt hashes, output dtypes and RunEngine documents. Set
`SLAR_TEST_PYTHON` to the separate installed interpreter when running
`tests/test_arh_slar.py` with the headless runner. Test artifacts are retained
with `-KeepArtifacts`.

```text
FastCS service → ophyd-async device → Bluesky plan → RunEngine documents
                                                        ├─ preview events
                                                        └─ stream asset references
```

| Source area | Role |
|---|---|
| `configurations/`, `profiles/` | CLI dispatch, service selection and session wiring |
| `services/`, `device/`, `robotic/` | Service owners, PVA clients and instrument-specific adapters |
| `contracts/`, `plans/` | Acquisition requests, frame and run identity, and plan orchestration |
| `presenter/`, `view/` | Run-document routing, detector controls and image display |
| `storage/` | Zarr frame storage, manifests and plane receipts |
| `dpct_tiff.py`, `idt_tiff.py`, `scientific/reconstruction/` | Offline TIFF loading, quantitative DPC and DPCT, linear IDT kernels, and output provenance |

## Live DPC in Acquisition

```text
Four Due patterns + DCAM → blank-field cycles → one median per pattern → TIFF
Saved TIFF median or raw cycles → Redsun DPC worker → shared quantitative reconstruction
Shared optics, reference correction and CUDA runtime → DPC planes and offline DPCT volumes
Four fresh Due frames → DPC phase in radians → latest-frame buffer → DPC phase (rad) layer
Live mode request → next four-shot cycle → matching illumination and prepared DPC or qOBM worker
```

1. Stop the DCAM live view and set the exposure, ROI and filter for DPC.
   For a new reference, position the specimen off the field and run
   `arh_snap_dpc_background`. Select DCAM, Due, Spectra and FW1000. Give a
   fresh TIFF path and a cycle count (default 20). The plan closes the Spectra
   shutter, captures the four Due patterns for each cycle, and saves their
   separate medians with the acquisition settings.
2. Bring the specimen into view with the same optics, then run
   `arh_stream_dpc`. Select the same devices and provide the TIFF and DPC YAML. Use
   `background_format=median` for a saved Redsun or PyHoloLab median, or
   `cycles` to compute the pattern medians from a TIFF of complete raw cycles.
   Use flattened `TYX` shots or a `TCYX` stack with four channels per cycle.
   Raw cycles must follow Due command order `11, 12, 13, 14`. The YAML maps
   the four shots to its source azimuths. Legacy medians use the YAML's solver
   order and rely on the operator to match the original optics. Redsun TIFFs
   include the ROI origin, exposure, filter slot and panel settings for validation.
3. Confirm exclusive camera use. Leave `frames=0` to stream until Stop, or
   enter the number of phase images for a finite run. The Image panel updates the
   **DPC phase (rad)** layer after each four-shot cycle. The plan keeps the
   newest phase image and blanks the panel between cycles and at shutdown.

Tikhonov is the default. Select `tv` to use the DPC YAML's TV settings.
Streaming, roll/pitch calibration and tiled phase replay share the DPC
solver in `scientific/reconstruction/quantitative.py`. Their default is
`backend=cupy` with `gpu_id=0`, using the app environment's `gpu-cupy` extra.
On Windows, `scripts/run_session.ps1` selects an installed CUDA 12 toolkit
for the CuPy CUDA 12 wheel. Use `-CudaToolkit` to select a specific installation.
Select `backend=cpu` to use NumPy. The worker warms up before the
first sample cycle and keeps the median and transfer functions on the GPU
in CuPy mode.
The worker returns signed phase as float32. A slow preview drops display
updates through the existing one-slot buffer.

## qOBM reconstruction

Select `model=qobm` in both `arh_snap_dpc_background` and `arh_stream_dpc`.
This uses Due PWM channels 1–4 in acquisition order. Set the PWM level with
`panel_intensity` and use a matching qOBM median. The image appears in
**qOBM phase (rad)**. Keep the same exposure, camera ROI, filter and PWM
level for the blank and the sample.

To switch modes during one stream, set `model` to the starting mode and
give `alternate_background_path` the other mode's median TIFF. Set
`alternate_config_path` if the other mode uses a separate YAML and
`alternate_panel_intensity` if it uses a different LED level. Once both
references are prepared, **Live phase stream** in Acquisition
shows the DPC/qOBM selector. It takes effect after the current four-shot
cycle. The camera exposure, ROI and filter must match both references.
qOBM always uses Tikhonov, including when switching from DPC TV.

Redsun reads the PyHoloLab `solvers.qobm` YAML settings, including source
azimuth, elevation, Gaussian width, `shots_order`, `inv_bg_divide` and
Tikhonov `alpha`. The Gaussian source model is shared with qOBT. qOBM
computes two normalized differences from opposed sources and returns
signed float32 phase. Its supported method is Tikhonov.

```console
aht reconstruct-tiff --solver qobm --sample sample.tif --reference median.tif --config recon.yml --output phase.tif --backend cupy
```

The TIFF sample declares `CYX`, `ZCYX` or `TCYX` with four channels in
acquisition order. The reference is a `CYX` median or `TCYX` blank repeats
in acquisition order. Omit `--reference` if `background_removal` is disabled
in the YAML. The output retains the sample's time or Z axis when present.

## Offline DPCT reconstruction

```mermaid
flowchart LR
    I[Declared-axis TIFFs and YAML] --> P[DPCT normalization by Z plane]
    I --> Q[IDT channel-wise reference and illumination calibration]
    P --> T[Quantitative reconstruction: XY-tiled DPCT]
    S[Four-shot ARH DPC] --> D[Quantitative reconstruction: 2D DPC]
    B[Four-shot qOBM PWM or TIFF] --> M[Quantitative reconstruction: 2D qOBM]
    C[Shared optics, reference division and CUDA runtime] --> T
    C --> D
    C --> M
    M --> F[Phase layer or signed float32 TIFF]
    Q --> L[Linear Fourier IDT through optical defocus]
    T --> O[ImageJ RI TIFF and provenance]
    L --> O
```

```console
aht reconstruct-tiff --solver dpct --sample sample.tif --reference background.tif --config reconstruction.yaml --output ri.tif
```

The sample must declare `ZCYX` with four illumination channels. The matched
background can declare `CYX` for a broadcast reference, `TCYX` for a per-shot
median over repeats, or `ZCYX` for one reference per plane. Supply a legacy DPCT
YAML directly or export the schema
version 1 form with `aht migrate-recon-config --solver dpct --input legacy.yaml
--output reconstruction.yaml`. Set `--roi Y,X,HEIGHT,WIDTH` to select the same
zero-based region in both TIFFs. DPCT supports `--method tikhonov` and `--method tv`.
The method and tile geometry can also come from the YAML. Override tile size with
`--tile-size HEIGHT,WIDTH`. Legacy migration preserves the effective TV weight
used by the legacy 3D solver. In native YAML, `dpct_tv_weight`, `dpct_admm_rho`,
and `dpct_tv_iterations` explicitly control the solve.

Normalization rejects zero-valued sample or reference pixels by default. Use
`--zero-policy neutral` to replace their ratios with 1. The JSON provenance
records how many values were replaced, input and output SHA-256 digests,
optical settings and the tile layout.

Both NumPy and CuPy run offline. Install the `gpu-cupy` extra for CUDA 12 and
select `--backend cupy --gpu-id 0` to use a GPU. Scratch files are created beside
the output. DPCT writes an ImageJ `ZYX` TIFF in legacy `uint16` RI × 10,000
encoding by default. Use `--output-dtype float32` for absolute RI. Both solvers
refuse existing output or provenance files. The DPCT transfer functions and tiler come from AHT
revision `cbc0b4ed4d1c4c0d04afedcd6106e38fbf234e4c`.

## Offline linear IDT reconstruction

```console
aht reconstruct-tiff --solver idt --sample sample.tif --reference repeats.tif --config idt.yaml --backend cupy --median-output median.tif --output ri.tif
```

IDT expects a single-focus `CYX` sample and a matching `CYX` reference or
`TCYX` repeats. The optional `--median-output` writes the exact per-shot reference
in float32, beside the reconstruction. The float32 reconstruction contains
absolute RI evaluated at the model defocus values in the provenance JSON.
The illumination file must follow the TIFF channel order. Named sample and
reference channels must agree. IDT also checks its calibration LED indices when
the TIFFs and calibration supply them. Paths in YAML are
relative to the YAML file. Install `offline-idt` for HDF5 and MATLAB calibration
imports and the optional detector taper.

```yaml
schema_version: 1
optics:
  wavelength_um: 0.465
  pixel_size_um: 0.18333333333333332
  pixel_size_z_um: 0.25
  numerical_aperture: 0.95
  refractive_index_medium: 1.35
idt:
  illumination_file: ordered_led_directions.mat
  depth_range_um: [-3, 3]
  regularization_phase: 2
  regularization_absorption: 100
```

Use `na_list` in a MAT file for wavelength-independent directions or ordered
`(fx, fy)` in cycles per micrometre in `.npy` or `illumination_fxy` in `.npz`.
An HDF5 file with `Sorted_Pos` uses `illumination_geometry_na` to convert positions,
with a default of 0.9. Keep `legacy_led_rotation: false` when the calibration
has already been ordered in the reconstruction coordinate system. The pupil NA
is independently specified in `optics`. An optional
`background_footprint_fraction` rejects pixels that are below that fraction of
their shot median in any reference shot. `background_taper_px` applies a Gaussian
taper of the selected footprint. `--zero-policy` controls zero-valued ratios
inside the usable footprint.

## Acquisition and live preview

Live preview follows per-detector Events from the run. The camera service can
write frames directly, and software DPCT writes frames by illumination pattern.
`RunFrameStore` records frame checksums and preserves partial captures. Frame
counts and host-ordered associations do not establish exposure timing.

The experimental stack and time-lapse paths coordinate camera capture,
illumination and motion through the selected service owners. The Due service
exposes commanded rotary counts, stop and LED blanking. Calibrate physical
axes, shutter behavior and trigger timing on each setup before use.

## Testing

Use the [Windows headless runner](../scripts/dsh/README.md) for pytest. The suite
uses synthetic inputs, fake backends and loopback PVAccess. Keep GUI windows
and physical devices out of headless checks.

## HoloSPIM desktop session

```mermaid
flowchart LR
    J["Positioner and foreground Xbox input"] --> P["Survey XYZ axes in micrometres"]
    J --> X["Optional X28 axis and roll axis"]
    A["Acquisition plans and device locks"] --> P
    A --> M["Unified MCU client"]
    A --> L["AAAOTF laser client"] --> LP["Persistent FastCS/PVA service"] --> LA["PyMMCore AAAOTF owner"]
    A --> C["FLIR or PVCAM service over PVAccess"]
    X --> M
    P --> S["ESP300 service over PVAccess"] --> O["ESP300 serial owner"]
    M --> U["Unified MCU service over PVAccess"] --> F["One ESP32-S3 serial owner"]
    F --> H["X28, roll, LED panel and trigger outputs"]
```

The survey service requires the axis identities and configured travel bounds
for all three axes. It issues sequential moves and uses controller encoder
readback. An explicit stop latches the service until restart after
reconciliation. RunEngine cleanup checks for an unresolved move on the
touched axis before sending a stop, so completed acquisitions leave the
survey stage available for the next bounded operation.

The desktop routes survey XYZ, roll and the optional X28 axis through the
Positioner. The
`holospim_led_blank` acquisition action blanks the panel through the MCU
service. The LED pattern preview displays files without sending commands.
The `holospim_laser_profile` action offers **All Off**, **488 nm**, and
**561 nm** through the attached AAAOTF service. See the
[laser service instructions](aaaotf.md).
Acquisition device locks also disable the corresponding detector, positioner
and ROI controls.

HoloSPIM's survey stack, X28 stack, dynamic DPCT and hand-eye capture check
that the selected camera reports both an idle service and internal trigger
mode before starting acquisition.

`holospim_survey_z_stack` captures internal-trigger frames at bounded ESP300
Z positions and returns Z to its starting position after a successful run.
Select the camera and confirm the optical setup before running. The plan
records the ordered frame count and controller Z reading for each plane.

For HoloSPIM roll motion, configure the MCU service's `roll-bounds-steps`
with the commissioned lower and upper counter values. The service checks
both the reported counter and the target. Re-zeroing changes the reference
for those limits and is refused while they are configured.

`holospim_x28_readback` records the controller-reported position, target,
speed, position error and drive flags without commanding motion.

The unified MCU service accepts X28 point-move requests only when the host
configures `x28-jog-bounds-tenths` and requires HoloSPIM panel capabilities.
The service checks its own bounds and refuses point moves during a reservation.
It verifies zero reported speed, valid drive flags and target and position
within one controller count for at least 150 ms before reporting settlement.
The client can cancel a matching move by request ID. When motion may have
started, cancellation requests a controller stop and quarantines the owner.
Physical stop remains unverified. The endpoint takes controller tenths of a
degree. The optional X28 Positioner row uses micrometres and requires both
`x28_um_per_turn` and `x28_jog_bounds_tenths` on the MCU device. The signed
scale sets the direction. Use the same angular bounds on the device and the
service. When adding these settings in an overlay, repeat the MCU device's
`plugin_name`, `plugin_id`, and `service` fields. The live profile check
requires matching bounds and verifies that the configured range and maximum
point move fit the 1 mm envelope at the supplied scale. Keep the row disabled
on the instrument until the linear travel and stop checks are complete.

In the foreground Positioner, hold A to jog. The left stick controls survey
X/Y, and the vertical D-pad controls survey Z. The horizontal D-pad controls
X28 when its row is configured. The right stick controls roll in mock
sessions or when the live overlay sets `enable_controller_jog` on the
rotation device and supplies the commissioned service `roll-bounds-steps`.
Releasing A, disconnecting the controller, losing foreground focus, or
locking a jog device for acquisition requests a stop for any unsettled jog.

Set `presenters.holospim_ctrl.x28_bounds_tenths` in the host overlay to expose
`holospim_x28_software_stack`. Limits and requested positions are in tenths
of a degree at the X28 controller. Select a camera configured for internal
trigger and confirm camera, illumination and travel readiness. The plan holds
camera, survey and roll controls, disables MCU trigger pulses, and records a
separate store per plane. A successful run leaves the LEDs blank, pulses
disabled and X28 at the final plane.

Set `presenters.holospim_ctrl.enable_x28_triggered_stack` to expose
`holospim_x28_triggered_stack` with the configured X28 bounds. This plan
requires FLIR FrameStart, Line0 and FallingEdge readbacks before enabling
GPIO13 camera pulses. It writes one continuous capture and reconciles
stored frames with the camera count and MCU pulse-attempt count.
Frame-to-plane association follows host order. A successful run blanks
illumination, disables automatic pulses and leaves X28 at the last plane.

The `holospim_dynamic_dpct` plan is available when
`presenters.holospim_ctrl.enable_dynamic_dpct` is enabled. Supply a JSON file
containing one to five arrays of 91 integer weights from 0 to 255, in panel
index order. The camera must be configured for internal trigger. The run
saves a frame store and recipe hashes. Each frame event records the
zero-based store index, camera service count, slot, generation and CRC.
The run marks the association as inferred from host snap order.

The `holospim_hand_eye_preview` action exports a signed XYZ/roll path for
simulator review. Zero omits an axis. Set `hand_eye_roll_limits_deg` in the
presenter configuration to include roll and enter the parked X28 simulator
coordinate in millimetres. The action reads the current anchor without
moving the devices or taking frames.

`holospim_hand_eye_capture` takes the preview and its sampled simulator
review. After operator confirmation it checks the current anchor and limits,
captures the designated waypoints and records before/after positions in the
camera store. The roll reading is the controller's step counter.

## ARH desktop session

Run `aht session arh --profile PATH` with the ARH instrument profile supplied by
the instrument checkout. The profile owns device identity, service endpoints,
commissioning bounds and mock mode. Use the Qt extra and the instrument's
startup recipe for an operator session.

```mermaid
flowchart LR
    D["Detector settings and preview"] --> C["MMCore camera PVs"]
    P["Acquisition page"] --> A["ARH plans on the shared RunEngine"]
    A --> C
    A --> S["LX4000 stage and wheel PVs"]
    A --> L["Spectra channel and shutter PVs"]
    H["Hardware dock LED Array"] --> A
    H --> LP["LED pattern presenter"] --> PL["Matplotlib LED Pattern Preview"]
    F["Profile or imported pattern files"] --> LP
    A --> M["Due rotary, LED Array and ZDT PVs"]
    M --> N["Due service serial owner"]
    N --> FWD["Due firmware and nominal ZDT lead"]
    J["XYZ positioner"] --> S
    W["Workcell recording PVs"] --> V["OpenCV worker"]
    A --> Q["Workcell Snap and Status PVs"] --> V
    A --> W
    C --> B["OpenCV workcell backend in the ARH profile"]
    A --> E["Rotary observation events with PNG paths"]
    V --> R["Finite AVI clips"]
    P -. "Plan locks" .-> J
    P -. "Plan locks" .-> D
```

The Hardware dock shows LED Array controls when the Due service detects the
compact LED protocol. Enable discovery using the service's `--led-array` option.
Pattern, pixel, L4, PWM, color, intensity and blanking requests go through the
shared RunEngine and the Due service. To load a static map, select a JSON file
containing a single array of integers from 0 to 255, one per physical pixel in
zero-based order. The service stages and commits the whole map over the same
serial connection. The map is volatile and should be loaded after startup.

The acquisition page provides typed controls for channel, shutter, wheel slot,
and absolute Due roll, pitch and yaw targets. The Due service must explicitly
enable bounded rotary targets. They are commanded steps. XYZ jogs and absolute
moves use the positioner and the LX4000 service's commissioning limits.

The optional `workcell-webcam` service uses the `camera-webcam` extra. It
exposes independent Start, Finish and Status PVs for sample-handler monitoring.
Each recording runs in its own OpenCV process and writes an MJPEG AVI clip
directly to the configured output directory. The service starts idle and opens
the video source on request. The `workcell_record` plan starts recording through
the service and reports the AVI path. The ARH profile instead uses an OpenCV
backend for the MM camera PV contract by default. Select `workcell` alongside
the microscope cameras in the `live_stream` **Detectors** field. This backend
publishes 1920 × 1080 Mono8 frames, supports software ROI, and reports exposure
as unavailable because the backend does not expose it in milliseconds. The
optional legacy recorder profile replaces the OpenCV streaming service to keep
one owner of the physical webcam.

With both Due and workcell devices configured, `workcell_rotary_check` captures
three workcell stills around a rotary round trip. The default is one controller
count. Angular requests up to 10 degrees use an explicit per-axis count scale.
Each event pairs its PNG path with the phase and Due commanded-step readback.
The operator confirms clearance and chooses an enabled axis with room inside
its service limits.

`lx4000_z_stack` begins at the current LX4000 Z coordinate, settles and checks
readback, then software-snaps the selected idle MMCore camera. It records
host-ordered plane metadata and writes a separate Zarr frame store. The
operator confirms exclusive software-snap use and sets illumination before
launch. The stack is bounded to 32 planes and 1 mm total span, additionally
subject to the service limits, and leaves Z at the last target. This is the
LX4000 stack path. Due ZDT hardware-triggered stacks require a qualified
controller/session binding.

`arh_dpct` checks the Due service's opt-in software DPCT capability, blanks
the panel, and then selects each of its four non-triggering patterns before
software-snapping the selected camera. The plan checks frame counts and
records pattern commands and frame indices with the store. It blanks the
panel during cleanup. The separate `dpct` entry is for a declared legacy
four-pattern LED device with its own matching service.
