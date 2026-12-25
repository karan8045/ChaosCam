# ChaosCam Troubleshooting Guide

## Camera Access & Live Capture

### macOS: Camera opens black or fails to capture
- Check **System Settings → Privacy & Security → Camera** and allow your terminal/IDE/app.
- Close other apps currently holding the camera (browser tabs, video conferencing tools).
- Confirm the camera index (`0`, `1`, ...) matches your connected device.

### Variable Frame Rate (VFR) or dropped frames
- Prefer constant-frame-rate recordings when analyzing real video files.
- High resolution + slow USB bandwidth can introduce frame jitter; lower camera resolution or target FPS.

## Video Export (MP4) Issues

### `Could not open OpenCV VideoWriter`
- ChaosCam tries codecs in order: `mp4v`, `avc1`, `XVID`.
- On minimal Linux builds without H.264/MPEG-4 encoders, install system codec libraries (`ffmpeg` / `libavcodec`) or pass `codec_candidates=("MJPG",)` with an `.avi` extension.
- Ensure the output directory is writable and has sufficient disk space.

## GUI / Headless Environment Issues

### `Matplotlib` or Qt backend errors on headless servers
- ChaosCam's `export.figures` module selects the non-interactive `Agg` backend automatically for PNG/SVG/PDF export.
- For running pytest in headless Linux environments, set `QT_QPA_PLATFORM=offscreen`.

## Storage & Data Integrity

### `Checksum mismatch` when loading JSON / HDF5 / NPZ or experiment bundles
- Files saved by `chaoscam.storage` embed SHA-256 digests to guard against silent corruption or accidental edits.
- Re-export or restore the original unedited file; do not manually edit JSON/NPZ/HDF5 payloads without re-generating checksums.
- To inspect a damaged bundle, call:
  ```python
  from chaoscam.storage import verify_bundle
  print(verify_bundle("path/to/bundle"))
  ```

### `ExperimentDatabase connection is closed` or SQLite lock errors
- Always use `ExperimentDatabase` as a context manager (`with ExperimentDatabase(...) as db:`) or call `db.close()` cleanly.
- Avoid writing to the same SQLite file simultaneously from multiple processes on network filesystems.

### `h5py` fails to open an `.h5` file
- Verify the file is complete and not truncated.
- Confirm `h5py` matches the installed `numpy` ABI (`pip install --upgrade --force-reinstall h5py`).

## Scientific Diagnostics & Reporting

### Lyapunov exponent reports `status="inconclusive"`
- This is expected and honest behavior for short, noisy, strongly damped, or regular (non-chaotic) trajectories.
- ChaosCam never forces a positive Lyapunov exponent. Increase observation duration, reduce measurement noise, or check whether the initial condition is in a regular regime.

### Energy drift is larger than expected
- For conservative parameters (`c1=c2=coulomb1=coulomb2=drag_coeff=0`), tighten `rtol`/`atol` or switch to `DOP853` or `IMPLICIT_MIDPOINT`.
- Confirm calibration scale and frame timestamps are accurate when evaluating experimental trajectories.

### PDF report shows `"Not provided"` / `"Not computed"`
- ChaosCam reports strictly reflect data present in the supplied `ExperimentRecord` and never fabricate measurements, error metrics, or citations.
- Attach `calibration`, `params`, `solver_config`, `observations`, `forecasts`, `forecast_errors`, `energy_report`, and `lyapunov_result` before calling `generate_pdf_report()`.

## Tracking & Calibration

### Markers frequently labeled `MISSING`
- Increase lighting contrast between markers (`P0`, `P1`, `P2`) and the background.
- Avoid strong motion blur (shorter shutter exposure helps dramatically on fast swings).
- Re-check camera focus and ensure the pendulum swings in a plane parallel to the camera sensor.

### High calibration reprojection error (`> 1 px`)
- Re-capture calibration points spanning the full swing area.
- Confirm arm lengths (`L1`, `L2`) were entered in meters (SI units), not centimeters or millimeters.
