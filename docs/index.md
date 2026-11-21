# AHT architecture

AHT composes instruments from Redsun profiles. A FastCS service owns each
hardware connection and exposes device controls and readbacks over PVAccess.
Ophyd-async clients expose those signals to Bluesky plans and presenters.

## Instrument profiles

| Selector | Devices |
|---|---|
| `holospim` | MMCore camera and survey stage, plus the ESP32-S3 MCU for X28 fast Z, LED illumination and rotation |
| `arh` | ASI LX4000 XYZ, FLIR via Spinnaker, Lumencor Spectra via MMCore, and Arduino Due via unified EMMSH |

The [README](../README.md#run) shows how to check either profile in mock mode
and layer in host settings. Both profiles build headless device sessions.
The camera and DPCT GUI sessions have separate entry points.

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
    A --> M["Due rotary and LED Array PVs"]
    M --> N["Due service serial owner"]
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
