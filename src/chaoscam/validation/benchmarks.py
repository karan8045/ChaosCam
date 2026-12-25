"""Real measured performance benchmark runner for Project ChaosCam.

All timings and memory deltas are measured live using ``time.perf_counter`` and
``tracemalloc`` — never hardcoded or fabricated. Optional sibling subsystems
(tracking, physics, solvers, prediction) are benchmarked automatically when
importable, and explicitly marked ``status="skipped"`` with the import error
when not yet installed in the workspace.
"""

from __future__ import annotations

import datetime as dt
import importlib
import platform
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import scipy

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.validation.analytical_limits import sympy_derivatives
from chaoscam.validation.ground_truth import generate_ground_truth_trajectory
from chaoscam.validation.synthetic_video import SyntheticVideoConfig, generate_synthetic_video


def _measure_block(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run ``fn`` under wall-clock timer and tracemalloc peak tracking."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        details = fn()
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        return {
            "status": "ok",
            "elapsed_ms": elapsed_s * 1000.0,
            "peak_memory_kb": peak_bytes / 1024.0,
            **details,
        }
    except Exception as exc:
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        return {
            "status": "error",
            "elapsed_ms": elapsed_s * 1000.0,
            "peak_memory_kb": peak_bytes / 1024.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        tracemalloc.stop()


def _try_import(module_name: str) -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module(module_name), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _bench_oracle_derivatives(params: PendulumParameters, n_evals: int = 2000) -> dict[str, Any]:
    state = np.array([1.1, 0.3, -0.7, -0.4], dtype=np.float64)
    # Warm up SymPy compilation outside timed region.
    _ = sympy_derivatives(state, params)

    def _run() -> dict[str, Any]:
        for _ in range(n_evals):
            _ = sympy_derivatives(state, params)
        return {"n_evals": n_evals}

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["evals_per_sec"] = n_evals / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_oracle_dop853(params: PendulumParameters, sim_duration_s: float = 10.0) -> dict[str, Any]:
    state0 = np.array([1.2, 0.0, -0.8, 0.0], dtype=np.float64)
    # Warm up
    _ = sympy_derivatives(state0, params)

    def _run() -> dict[str, Any]:
        gt = generate_ground_truth_trajectory(
            params=params,
            state0=state0,
            t_span=(0.0, sim_duration_s),
            dt=0.01,
            rtol=1e-9,
            atol=1e-11,
        )
        return {
            "sim_duration_s": sim_duration_s,
            "samples": len(gt),
            "nfev": int(gt.metadata.get("nfev", 0)),
            "max_energy_drift_j": float(gt.metadata.get("max_energy_drift_j", 0.0)),
        }

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["realtime_factor"] = sim_duration_s / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_physics_derivatives(params: PendulumParameters, n_evals: int = 10000) -> dict[str, Any]:
    mod, err = _try_import("chaoscam.physics.lagrangian")
    if mod is None:
        return {"status": "skipped", "reason": f"chaoscam.physics.lagrangian unavailable ({err})"}

    state = np.array([1.1, 0.3, -0.7, -0.4], dtype=np.float64)
    _ = mod.derivatives(state, params)

    def _run() -> dict[str, Any]:
        for _ in range(n_evals):
            _ = mod.derivatives(state, params)
        return {"n_evals": n_evals}

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["evals_per_sec"] = n_evals / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_dop853_solver(params: PendulumParameters, sim_duration_s: float = 10.0) -> dict[str, Any]:
    mod, err = _try_import("chaoscam.solvers.adaptive")
    if mod is None:
        return {"status": "skipped", "reason": f"chaoscam.solvers.adaptive unavailable ({err})"}

    state0 = np.array([1.2, 0.0, -0.8, 0.0], dtype=np.float64)
    cfg = SolverConfig(method=SolverMethod.DOP853, rtol=1e-9, atol=1e-11, max_step=0.01)

    def _run() -> dict[str, Any]:
        traj = mod.solve_trajectory(state0, (0.0, sim_duration_s), params, config=cfg)
        return {"sim_duration_s": sim_duration_s, "samples": len(traj)}

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["realtime_factor"] = sim_duration_s / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_ensemble_throughput(
    params: PendulumParameters,
    n_members: int = 256,
    n_steps: int = 500,
    dt_step: float = 0.002,
) -> dict[str, Any]:
    mod, err = _try_import("chaoscam.physics.lagrangian")
    if mod is None or not hasattr(mod, "derivatives_batch"):
        return {
            "status": "skipped",
            "reason": f"chaoscam.physics.lagrangian.derivatives_batch unavailable ({err})",
        }

    rng = np.random.default_rng(0)
    states0 = np.tile(np.array([1.0, 0.0, 0.8, 0.0], dtype=np.float64), (n_members, 1))
    states0 += rng.normal(0.0, 1e-3, size=states0.shape)

    def _run() -> dict[str, Any]:
        y = states0.copy()
        for _ in range(n_steps):
            k1 = mod.derivatives_batch(y, params)
            k2 = mod.derivatives_batch(y + 0.5 * dt_step * k1, params)
            k3 = mod.derivatives_batch(y + 0.5 * dt_step * k2, params)
            k4 = mod.derivatives_batch(y + dt_step * k3, params)
            y = y + (dt_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return {
            "n_members": n_members,
            "n_steps": n_steps,
            "dt_s": dt_step,
            "total_state_steps": n_members * n_steps,
        }

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["member_steps_per_sec"] = (n_members * n_steps) / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_tracking_throughput(params: PendulumParameters, n_frames: int = 60) -> dict[str, Any]:
    tracker_mod, err = _try_import("chaoscam.tracking.marker_tracker")
    if tracker_mod is None:
        return {"status": "skipped", "reason": f"chaoscam.tracking.marker_tracker unavailable ({err})"}

    frame_mod, ferr = _try_import("chaoscam.contracts.frame")
    if frame_mod is None:
        return {"status": "skipped", "reason": f"chaoscam.contracts.frame unavailable ({ferr})"}

    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "bench.mp4"
        info = generate_synthetic_video(
            vid_path,
            params,
            state0=[1.0, 0.0, -0.5, 0.0],
            config=SyntheticVideoConfig(
                width=640,
                height=480,
                fps=60.0,
                duration_s=n_frames / 60.0,
                export_ground_truth=False,
                export_calibration=False,
            ),
        )
        cap = cv2.VideoCapture(str(info["video_path"]))
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()

    if not frames:
        return {"status": "error", "error": "Synthetic benchmark video produced 0 readable frames."}

    # Look for a standard tracker class without assuming unverified signatures.
    tracker_cls = getattr(tracker_mod, "MarkerTracker", None) or getattr(tracker_mod, "PendulumTracker", None)
    if tracker_cls is None:
        return {
            "status": "skipped",
            "reason": "No MarkerTracker/PendulumTracker class found in chaoscam.tracking.tracker",
        }

    def _run() -> dict[str, Any]:
        tracker = tracker_cls()
        processed = 0
        for idx, img in enumerate(frames):
            t = idx / 60.0
            if hasattr(tracker, "process_frame"):
                frame_obj = frame_mod.CaptureFrame(
                    frame_index=idx,
                    timestamp=t,
                    image=img,
                    source_type=frame_mod.FrameSourceType.SYNTHETIC,
                    is_synthetic=True,
                )
                tracker.process_frame(frame_obj)
            elif hasattr(tracker, "track_frame"):
                tracker.track_frame(img, timestamp=t, frame_index=idx)
            else:
                raise RuntimeError("Tracker does not expose process_frame or track_frame.")
            processed += 1
        return {"frames_processed": processed}

    res = _measure_block(_run)
    if res["status"] == "ok" and res["elapsed_ms"] > 0:
        res["fps"] = res["frames_processed"] / (res["elapsed_ms"] / 1000.0)
    return res


def _bench_forecast_latency(params: PendulumParameters, horizon_s: float = 3.0) -> dict[str, Any]:
    mod, err = _try_import("chaoscam.prediction.forecaster")
    if mod is None or not hasattr(mod, "Forecaster"):
        return {"status": "skipped", "reason": f"chaoscam.prediction.forecaster unavailable ({err})"}

    origin = PhysicalState(timestamp=0.0, theta1=1.1, omega1=0.0, theta2=-0.6, omega2=0.0)

    def _run() -> dict[str, Any]:
        forecaster = mod.Forecaster(params=params)
        forecast = forecaster.issue_forecast(origin, horizon_s=horizon_s)
        return {
            "horizon_s": horizon_s,
            "samples": int(len(forecast.timestamps)),
        }

    return _measure_block(_run)


def _bench_synthetic_video_generation(params: PendulumParameters, n_frames: int = 60) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "synth_bench.mp4"

        def _run() -> dict[str, Any]:
            info = generate_synthetic_video(
                vid_path,
                params,
                state0=[1.0, 0.2, -0.7, -0.1],
                config=SyntheticVideoConfig(
                    width=640,
                    height=480,
                    fps=60.0,
                    duration_s=n_frames / 60.0,
                    export_ground_truth=False,
                    export_calibration=False,
                ),
            )
            return {
                "frames_written": int(info["written_frame_count"]),
                "resolution": f"{info['width']}x{info['height']}",
                "codec": info["codec"],
            }

        res = _measure_block(_run)
        if res["status"] == "ok" and res["elapsed_ms"] > 0:
            res["fps"] = res["frames_written"] / (res["elapsed_ms"] / 1000.0)
        return res


def run_benchmarks(
    params: PendulumParameters | None = None,
    include_optional: bool = True,
) -> dict[str, Any]:
    """Execute real measured ChaosCam performance benchmarks.

    Returns a JSON-serializable dictionary containing platform metadata and
    measured timings/memory deltas for each benchmark section.
    """
    p = params if params is not None else PendulumParameters()
    results: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "opencv_version": cv2.__version__,
            "is_measured": True,
        },
        "benchmarks": {
            "oracle_derivatives": _bench_oracle_derivatives(p),
            "oracle_dop853": _bench_oracle_dop853(p),
            "synthetic_video_generation": _bench_synthetic_video_generation(p),
        },
    }
    if include_optional:
        results["benchmarks"]["physics_derivatives"] = _bench_physics_derivatives(p)
        results["benchmarks"]["dop853_solver"] = _bench_dop853_solver(p)
        results["benchmarks"]["ensemble_integration"] = _bench_ensemble_throughput(p)
        results["benchmarks"]["tracking_throughput"] = _bench_tracking_throughput(p)
        results["benchmarks"]["forecast_latency"] = _bench_forecast_latency(p)
    return results


def format_benchmark_markdown(results: dict[str, Any]) -> str:
    """Render measured benchmark results dictionary into a Markdown summary table."""
    meta = results["metadata"]
    lines = [
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Platform**: `{meta['platform']}` (`{meta['machine']}`)",
        f"- **Python / NumPy / SciPy / OpenCV**: `{meta['python_version']}` / `{meta['numpy_version']}` / `{meta['scipy_version']}` / `{meta['opencv_version']}`",
        "",
        "| Benchmark | Status | Elapsed (ms) | Peak Memory (KB) | Key Throughput / Detail |",
        "|---|---|---:|---:|---|",
    ]
    for name, entry in results["benchmarks"].items():
        status = entry.get("status", "unknown")
        elapsed = f"{entry['elapsed_ms']:.2f}" if "elapsed_ms" in entry else "—"
        mem = f"{entry['peak_memory_kb']:.1f}" if "peak_memory_kb" in entry else "—"
        if status == "ok":
            if "fps" in entry:
                detail = f"{entry['fps']:.1f} FPS"
            elif "evals_per_sec" in entry:
                detail = f"{entry['evals_per_sec']:,.0f} evals/s"
            elif "member_steps_per_sec" in entry:
                detail = f"{entry['member_steps_per_sec']:,.0f} member-steps/s"
            elif "realtime_factor" in entry:
                detail = f"{entry['realtime_factor']:.1f}× realtime"
            elif "samples" in entry:
                detail = f"{entry['samples']} samples"
            else:
                detail = "ok"
        else:
            detail = entry.get("reason") or entry.get("error") or status
        lines.append(f"| `{name}` | `{status}` | {elapsed} | {mem} | {detail} |")
    return "\n".join(lines)
