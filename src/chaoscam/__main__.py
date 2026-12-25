"""ChaosCam command-line research interface (`python -m chaoscam`)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from chaoscam import __tagline__, __version__
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverConfig, SolverMethod


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chaoscam",
        description=f"ChaosCam {__version__} — {__tagline__}",
    )
    parser.add_argument("--version", action="version", version=f"ChaosCam {__version__}")
    sub = parser.add_subparsers(dest="command")

    # simulate
    p_sim = sub.add_parser("simulate", help="Integrate a double pendulum trajectory and export CSV")
    p_sim.add_argument("--theta1-deg", type=float, default=120.0)
    p_sim.add_argument("--theta2-deg", type=float, default=80.0)
    p_sim.add_argument("--omega1", type=float, default=0.0)
    p_sim.add_argument("--omega2", type=float, default=0.0)
    p_sim.add_argument("--L1", type=float, default=0.25)
    p_sim.add_argument("--L2", type=float, default=0.25)
    p_sim.add_argument("--m1", type=float, default=0.1)
    p_sim.add_argument("--m2", type=float, default=0.1)
    p_sim.add_argument("--c1", type=float, default=0.0)
    p_sim.add_argument("--c2", type=float, default=0.0)
    p_sim.add_argument("--model", choices=["point_mass", "rigid_body"], default="point_mass")
    p_sim.add_argument("--solver", choices=["RK4", "RK45", "DOP853", "IMPLICIT_MIDPOINT"], default="DOP853")
    p_sim.add_argument("--duration", type=float, default=20.0)
    p_sim.add_argument("--fps", type=float, default=120.0)
    p_sim.add_argument("--output", type=str, default="simulation.csv")

    # analyze
    p_ana = sub.add_parser("analyze", help="Analyze a recorded video with CV tracking, EKF, forecasting, and PDF report")
    p_ana.add_argument("video", type=str, help="Path to video file (MP4/MOV/AVI/MKV/WebM)")
    p_ana.add_argument("--calibration", type=str, default=None, help="Optional calibration JSON path")
    p_ana.add_argument("--output", type=str, default="results", help="Output directory")
    p_ana.add_argument("--horizon", type=float, default=2.0, help="Open-loop forecast horizon (s)")
    p_ana.add_argument("--tolerance-mm", type=float, default=10.0, help="Predictability horizon tolerance (mm)")
    p_ana.add_argument("--synthetic", action="store_true", help="Explicitly tag input video as synthetic")
    p_ana.add_argument("--no-pdf", action="store_true", help="Skip PDF report generation")

    # butterfly
    p_but = sub.add_parser("butterfly", help="Run vectorized Butterfly Effect ensemble simulation")
    p_but.add_argument("--theta1-deg", type=float, default=120.0)
    p_but.add_argument("--theta2-deg", type=float, default=120.0)
    p_but.add_argument("--perturbation", type=float, default=1e-6)
    p_but.add_argument("--count", type=int, default=100)
    p_but.add_argument("--duration", type=float, default=15.0)
    p_but.add_argument("--output", type=str, default=None)

    # lyapunov
    p_lyap = sub.add_parser("lyapunov", help="Estimate Lyapunov exponent / spectrum")
    p_lyap.add_argument("--method", choices=["variational", "benettin"], default="variational")
    p_lyap.add_argument("--theta1-deg", type=float, default=126.0)
    p_lyap.add_argument("--theta2-deg", type=float, default=126.0)
    p_lyap.add_argument("--duration", type=float, default=60.0)
    p_lyap.add_argument("--output", type=str, default="lyapunov.csv")

    # chaos-map
    p_map = sub.add_parser("chaos-map", help="Generate FTLE initial-condition chaos map")
    p_map.add_argument("--resolution", type=int, default=64)
    p_map.add_argument("--duration", type=float, default=10.0)
    p_map.add_argument("--output", type=str, default="chaos_map.png")

    # validate
    sub.add_parser("validate", help="Run independent scientific validation suite")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run live performance benchmarks")
    p_bench.add_argument("--output", type=str, default=None, help="Optional JSON output path")

    # report
    p_rep = sub.add_parser("report", help="Generate publication-style PDF report from saved experiment JSON")
    p_rep.add_argument("experiment_json", type=str)
    p_rep.add_argument("--output", type=str, default="report.pdf")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        from chaoscam.application.app import launch_desktop_app

        return launch_desktop_app()

    from chaoscam.application.controller import ChaosCamController

    ctrl = ChaosCamController()

    if args.command == "simulate":
        params = PendulumParameters(
            m1=args.m1,
            m2=args.m2,
            L1=args.L1,
            L2=args.L2,
            c1=args.c1,
            c2=args.c2,
            model_type=ModelType(args.model),
        )
        cfg = SolverConfig(method=SolverMethod(args.solver))
        s0 = np.array([math.radians(args.theta1_deg), args.omega1, math.radians(args.theta2_deg), args.omega2])
        traj = ctrl.run_simulation(s0, args.duration, params=params, solver_config=cfg, fps=args.fps)
        from chaoscam.export.csv_export import export_trajectory_csv

        out = export_trajectory_csv(traj, args.output)
        print(f"Simulated {len(traj)} samples ({args.duration:.2f} s, {args.solver}) -> {out}")
        return 0

    if args.command == "analyze":
        calib = None
        if args.calibration:
            calib = CalibrationData.from_dict(json.loads(Path(args.calibration).read_text(encoding="utf-8")))
        res = ctrl.analyze_video(
            video_path=args.video,
            calibration=calib,
            output_dir=args.output,
            forecast_horizon_s=args.horizon,
            tolerance_m=args.tolerance_mm / 1000.0,
            is_synthetic=args.synthetic,
            export_pdf=not args.no_pdf,
        )
        es = res["error_summary"]
        h = res["horizon"]
        print(f"Analysis complete -> {args.output}")
        print(f"  Frames tracked : {len(res['observations'])}")
        print(f"  Forecast RMSE  : {es.rmse_m * 1000:.2f} mm")
        print(f"  Horizon ({args.tolerance_mm:.1f}mm): {getattr(h, 'first_crossing_s', None)} s")
        print(f"  Lyapunov (exp) : {res['lyapunov_result'].status} ({res['lyapunov_result'].exponent})")
        return 0

    if args.command == "butterfly":
        s0 = np.array([math.radians(args.theta1_deg), 0.0, math.radians(args.theta2_deg), 0.0])
        res = ctrl.run_butterfly(
            state0=s0,
            params=PendulumParameters(),
            perturbation=args.perturbation,
            count=args.count,
            duration_s=args.duration,
        )
        ens = res["ensemble"]
        spread = float(ens.endpoint_spread()[-1]) if hasattr(ens, "endpoint_spread") else 0.0
        print(f"Butterfly ensemble complete: count={args.count}, eps={args.perturbation}, final_spread={spread:.4f} m")
        if args.output:
            Path(args.output).write_text(
                json.dumps(
                    {
                        "count": args.count,
                        "perturbation": args.perturbation,
                        "duration_s": args.duration,
                        "final_spread_m": spread,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return 0

    if args.command == "lyapunov":
        s0 = np.array([math.radians(args.theta1_deg), 0.0, math.radians(args.theta2_deg), 0.0])
        res = ctrl.run_lyapunov(args.method, s0, PendulumParameters(), duration_s=args.duration)
        from chaoscam.export.csv_export import export_lyapunov_csv

        out = export_lyapunov_csv(res, args.output)
        print(f"Lyapunov ({args.method}): status={res.status}, exponent={res.exponent}, spectrum={res.spectrum} -> {out}")
        return 0

    if args.command == "chaos-map":
        cmap = ctrl.run_chaos_map(resolution=args.resolution, duration_s=args.duration)
        from chaoscam.export.figures import export_chaos_map_figure

        out_base = Path(args.output)
        paths = export_chaos_map_figure(
            cmap.theta1_grid,
            cmap.theta2_grid,
            cmap.values,
            out_base.with_suffix(""),
            cbar_label=r"FTLE $\lambda$ ($\mathrm{s}^{-1}$)",
            title=f"ChaosCam FTLE Map ({args.resolution}x{args.resolution}, T={args.duration:.1f}s)",
            formats=("png",),
        )
        print(f"Chaos map ({args.resolution}x{args.resolution}) saved -> {paths[0]}")
        return 0

    if args.command == "validate":
        import pytest

        return int(pytest.main(["tests/scientific", "tests/physics", "tests/integration", "-v"]))

    if args.command == "benchmark":
        from chaoscam.validation.benchmarks import format_benchmark_markdown, run_benchmarks

        results = run_benchmarks()
        print(format_benchmark_markdown(results))
        if args.output:
            Path(args.output).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        return 0

    if args.command == "report":
        from chaoscam.export.pdf_report import generate_pdf_report
        from chaoscam.storage.experiment import ExperimentRecord

        data = json.loads(Path(args.experiment_json).read_text(encoding="utf-8"))
        record = ExperimentRecord.from_dict(data)
        out = generate_pdf_report(record, args.output)
        print(f"PDF report generated -> {out}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
