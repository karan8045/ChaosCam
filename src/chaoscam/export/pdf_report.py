"""Publication-style 22-section scientific PDF report generator via ReportLab.

Strictly renders measured and supplied values from `ExperimentRecord`. Never
fabricates measurements, results, error metrics, or external citations. Clearly
distinguishes synthetic experiments from physical video experiments.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from chaoscam.contracts.observation import MarkerID, SampleStatus
from chaoscam.contracts.parameters import ModelType
from chaoscam.core.exceptions import StorageError
from chaoscam.export.figures import (
    build_energy_figure,
    build_lyapunov_figure,
    build_phase_space_figure,
    build_prediction_error_figure,
    build_trajectory_figure,
    figure_to_png_bytes,
)
from chaoscam.storage.experiment import ExperimentRecord

_NAVY = colors.HexColor("#0B1628")
_SLATE = colors.HexColor("#2C3E50")
_ACCENT_PHYSICAL = colors.HexColor("#0F766E")
_ACCENT_SYNTH = colors.HexColor("#B45309")
_LIGHT_BG = colors.HexColor("#F4F6F9")
_BORDER = colors.HexColor("#CBD5E1")
_MUTED = colors.HexColor("#64748B")

SECTION_TITLES: tuple[str, ...] = (
    "Title",
    "Abstract",
    "Research Question",
    "Apparatus",
    "Physical Parameters",
    "Mathematical Derivation",
    "Procedure",
    "Calibration",
    "Tracking",
    "State Estimation",
    "Numerical Integration",
    "Initial Conditions",
    "Prediction Results",
    "Error Analysis",
    "Energy Analysis",
    "Phase Space",
    "Lyapunov Analysis",
    "Uncertainty",
    "Limitations",
    "Conclusion",
    "Reproducibility",
    "References",
)


def _esc(value: Any) -> str:
    return escape(str(value))


def _fmt_float(value: float | None, fmt: str = ".6g", unit: str = "") -> str:
    if value is None or not np.isfinite(value):
        return "Not provided"
    suffix = f" {unit}" if unit else ""
    return f"{value:{fmt}}{suffix}"


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "CC_Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=_NAVY,
            spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "CC_Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=_MUTED,
            spaceAfter=16,
        ),
        "badge_synth": ParagraphStyle(
            "CC_BadgeSynth",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=colors.white,
            backColor=_ACCENT_SYNTH,
            borderPadding=6,
            spaceAfter=12,
        ),
        "badge_phys": ParagraphStyle(
            "CC_BadgePhys",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=colors.white,
            backColor=_ACCENT_PHYSICAL,
            borderPadding=6,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "CC_H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=_NAVY,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "CC_Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        ),
        "mono": ParagraphStyle(
            "CC_Mono",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.2,
            leading=11.0,
            textColor=colors.HexColor("#0F172A"),
            backColor=_LIGHT_BG,
            borderColor=_BORDER,
            borderWidth=0.5,
            borderPadding=6,
            spaceAfter=6,
        ),
        "caption": ParagraphStyle(
            "CC_Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=10.5,
            textColor=_MUTED,
            spaceAfter=8,
        ),
    }


def _make_table(rows: Sequence[Sequence[str]], col_widths: Sequence[float] | None = None) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, _BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _embed_figure(fig: Any, width_in: float = 6.4) -> Image:
    try:
        png_bytes = figure_to_png_bytes(fig, dpi=180)
    finally:
        plt.close(fig)
    buf = io.BytesIO(png_bytes)
    img = Image(buf)
    aspect = img.imageHeight / float(max(img.imageWidth, 1))
    img.drawWidth = width_in * inch
    img.drawHeight = (width_in * aspect) * inch
    return img


def _status_counts(record: ExperimentRecord) -> dict[str, int]:
    counts: dict[str, int] = {s.value: 0 for s in SampleStatus}
    for obs in record.observations:
        for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2):
            det = obs.get(mid)
            counts[det.status.value] = counts.get(det.status.value, 0) + 1
    return counts


def generate_pdf_report(
    record: ExperimentRecord,
    output_path: str | Path,
    *,
    include_figures: bool = True,
) -> Path:
    """Generate a publication-style 22-section PDF report strictly from `record` data.

    Every missing quantity is explicitly reported as not provided / not computed.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_styles()
    story: list[Any] = []

    exp_kind = "SYNTHETIC (SIMULATED DATA)" if record.is_synthetic else "PHYSICAL (MEASURED DATA)"
    badge_style = styles["badge_synth"] if record.is_synthetic else styles["badge_phys"]
    report_title = record.title.strip() or f"ChaosCam Double-Pendulum Experiment Report ({record.id})"

    def _add_section(num: int, title: str, elements: Sequence[Any]) -> None:
        heading = Paragraph(f"{num}. {_esc(title)}", styles["h1"])
        block = [heading, *elements]
        if len(elements) == 1 and isinstance(elements[0], Paragraph):
            story.append(KeepTogether(block))
        else:
            story.append(heading)
            story.extend(elements)

    # 1. Title
    story.append(Paragraph(f"1. {_esc(SECTION_TITLES[0])}: {_esc(report_title)}", styles["title"]))
    story.append(Paragraph(exp_kind, badge_style))
    story.append(
        Paragraph(
            f"Experiment ID: <b>{_esc(record.id)}</b> &nbsp;|&nbsp; "
            f"Created (UTC): <b>{_esc(record.created_at)}</b> &nbsp;|&nbsp; "
            f"Software: <b>ChaosCam v{_esc(record.software_version)}</b>",
            styles["subtitle"],
        )
    )
    meta_rows = [
        ["Field", "Value"],
        ["Experiment ID", _esc(record.id)],
        ["Experiment Classification", exp_kind],
        ["Created Timestamp", _esc(record.created_at)],
        ["Software Version", f"ChaosCam v{_esc(record.software_version)}"],
        ["Random Seed", "Not set" if record.random_seed is None else str(record.random_seed)],
        ["Source Video Path", _esc(record.video_path) if record.video_path else "Not provided"],
        ["Tags", _esc(", ".join(record.tags)) if record.tags else "None"],
        ["Observations Recorded", str(len(record.observations))],
        ["Estimated States Recorded", str(len(record.estimated_states))],
        ["Forecasts Recorded", str(len(record.forecasts))],
    ]
    story.append(_make_table(meta_rows, col_widths=[2.3 * inch, 4.4 * inch]))
    story.append(Spacer(1, 0.16 * inch))
    if record.notes:
        story.append(Paragraph(f"<b>Operator Notes:</b> {_esc(record.notes)}", styles["body"]))
    story.append(PageBreak())

    # 2. Abstract
    abstract_parts = [
        f"This report documents ChaosCam experiment <b>{_esc(record.id)}</b>, classified strictly as a "
        f"<b>{_esc(exp_kind)}</b> record."
    ]
    if record.observations:
        abstract_parts.append(
            f"The record contains {len(record.observations)} frame observation(s) spanning "
            f"t = {record.observations[0].timestamp:.4f} s to {record.observations[-1].timestamp:.4f} s."
        )
    else:
        abstract_parts.append("No frame observations were attached to this experiment record.")
    if record.forecasts:
        abstract_parts.append(f"{len(record.forecasts)} immutable open-loop forecast(s) are included.")
    if record.energy_report is not None:
        abstract_parts.append(
            f"Measured/simulated energy drift relative to reference scale is "
            f"{record.energy_report.relative_drift:.4e}."
        )
    if record.lyapunov_result is not None:
        exp_str = (
            f"{record.lyapunov_result.exponent:.4f} {record.lyapunov_result.units}"
            if record.lyapunov_result.exponent is not None
            else "no converged exponent"
        )
        abstract_parts.append(
            f"Lyapunov analysis ({_esc(record.lyapunov_result.method)}) returned status "
            f"<b>{_esc(record.lyapunov_result.status.upper())}</b> ({_esc(exp_str)})."
        )
    _add_section(2, SECTION_TITLES[1], [Paragraph(" ".join(abstract_parts), styles["body"])])

    # 3. Research Question
    rq = record.metadata.get("research_question")
    if rq:
        rq_text = _esc(rq)
    else:
        rq_text = (
            "No custom research question was supplied in experiment metadata. "
            "ChaosCam investigates the predictability horizon, state-reconstruction accuracy, "
            "mechanical energy balance, and divergence behavior of a planar double pendulum."
        )
    _add_section(3, SECTION_TITLES[2], [Paragraph(rq_text, styles["body"])])

    # 4. Apparatus
    if record.is_synthetic:
        app_text = (
            "<b>Synthetic data source:</b> No physical camera or pendulum hardware was used for "
            "this run. Observations and/or trajectories were generated computationally."
        )
    else:
        app_text = (
            "<b>Physical data source:</b> Planar double pendulum observed via optical video/camera "
            f"source ({_esc(record.video_path) if record.video_path else 'source path not recorded'})."
        )
    app_desc = record.metadata.get("apparatus")
    app_elems: list[Any] = [Paragraph(app_text, styles["body"])]
    if app_desc:
        app_elems.append(Paragraph(f"<b>Supplied Apparatus Details:</b> {_esc(app_desc)}", styles["body"]))
    elif not record.is_synthetic:
        app_elems.append(
            Paragraph("Detailed physical apparatus measurements/hardware specs were not supplied.", styles["body"])
        )
    _add_section(4, SECTION_TITLES[3], app_elems)

    # 5. Physical Parameters
    if record.params is not None:
        p = record.params
        p_rows = [
            ["Parameter", "Symbol", "Value", "Units"],
            ["Upper mass", "m1", f"{p.m1:.6g}", "kg"],
            ["Lower mass", "m2", f"{p.m2:.6g}", "kg"],
            ["Upper length", "L1", f"{p.L1:.6g}", "m"],
            ["Lower length", "L2", f"{p.L2:.6g}", "m"],
            ["Gravity", "g", f"{p.g:.6g}", "m/s^2"],
            ["Upper viscous damping", "c1", f"{p.c1:.6g}", "N*m*s/rad"],
            ["Lower relative viscous damping", "c2", f"{p.c2:.6g}", "N*m*s/rad"],
            ["Upper Coulomb torque", "tau_c1", f"{p.coulomb1:.6g}", "N*m"],
            ["Lower Coulomb torque", "tau_c2", f"{p.coulomb2:.6g}", "N*m"],
            ["Aerodynamic drag", "k_d", f"{p.drag_coeff:.6g}", "kg/m"],
            ["Model formulation", "model", _esc(p.model_type.value), "-"],
            ["Effective COM distance 1", "r1", f"{p.effective_r1:.6g}", "m"],
            ["Effective COM distance 2", "r2", f"{p.effective_r2:.6g}", "m"],
            ["Effective COM inertia 1", "I1", f"{p.effective_I1:.6g}", "kg*m^2"],
            ["Effective COM inertia 2", "I2", f"{p.effective_I2:.6g}", "kg*m^2"],
            ["Conservative flag", "-", str(p.is_conservative), "-"],
        ]
        p_elems: list[Any] = [_make_table(p_rows, col_widths=[2.4 * inch, 1.0 * inch, 1.7 * inch, 1.6 * inch])]
    else:
        p_elems = [Paragraph("Physical parameters were not provided in this experiment record.", styles["body"])]
    _add_section(5, SECTION_TITLES[4], p_elems)

    # 6. Mathematical Derivation
    model_note = (
        "Rigid-body distributed-mass double pendulum formulation (r1, r2, I1, I2)."
        if record.params is not None and record.params.model_type == ModelType.RIGID_BODY
        else "Point-mass double pendulum formulation (r1 = L1, r2 = L2, I1 = I2 = 0)."
        if record.params is not None
        else "Double pendulum Euler-Lagrange formulation (model parameters not supplied)."
    )
    eq_text = (
        "Generalized coordinates: q = [theta1, theta2]^T  (absolute angles from -Y, + toward +X)<br/>"
        "State vector:            x = [theta1, omega1, theta2, omega2]^T<br/>"
        "Kinematics:              x1 = L1 sin(theta1),  y1 = -L1 cos(theta1)<br/>"
        "                         x2 = x1 + L2 sin(theta2),  y2 = y1 - L2 cos(theta2)<br/>"
        "Lagrangian:              L(q, q_dot) = T(q, q_dot) - V(q)<br/>"
        "Euler-Lagrange EOM:      d/dt(dL/dq_dot) - dL/dq = Q_nc<br/>"
        "Matrix form:             M(q) q_ddot = b(q, q_dot) + Q_nc"
    )
    deriv_elems: list[Any] = [
        Paragraph(_esc(model_note), styles["body"]),
        Paragraph(eq_text, styles["mono"]),
    ]
    if record.params is not None and not record.params.is_conservative:
        deriv_elems.append(
            Paragraph(
                "Non-conservative dissipation power (viscous-only component): "
                "dE/dt = -c1 * omega1^2 - c2 * (omega2 - omega1)^2. "
                "Additional Coulomb/drag terms are included according to Section 5.",
                styles["body"],
            )
        )
    _add_section(6, SECTION_TITLES[5], deriv_elems)

    # 7. Procedure
    proc = record.metadata.get("procedure")
    if proc:
        proc_elems = [Paragraph(_esc(proc), styles["body"])]
    else:
        steps = [
            f"Data source mode: {'Synthetic generation' if record.is_synthetic else 'Physical video/camera acquisition'}.",
            "Spatial calibration: " + ("applied." if record.calibration is not None else "not recorded."),
            f"Marker observations logged: {len(record.observations)} frames.",
            f"Estimated dynamical states logged: {len(record.estimated_states)} samples.",
            f"Open-loop forecasts generated: {len(record.forecasts)}.",
            "Energy report: " + ("computed." if record.energy_report is not None else "not computed."),
            "Lyapunov analysis: " + ("computed." if record.lyapunov_result is not None else "not computed."),
        ]
        proc_elems = [Paragraph("<br/>".join(f"&bull; {_esc(s)}" for s in steps), styles["body"])]
    _add_section(7, SECTION_TITLES[6], proc_elems)

    # 8. Calibration
    if record.calibration is not None:
        cal = record.calibration
        c_rows = [
            ["Calibration Field", "Value"],
            ["Method", _esc(cal.method)],
            ["Valid", str(cal.is_valid)],
            ["Pixels per meter", f"{cal.pixels_per_meter:.4f} px/m"],
            ["Pivot (px)", f"({cal.pivot_px[0]:.2f}, {cal.pivot_px[1]:.2f})"],
            ["Image size (px)", f"{cal.image_size[0]} x {cal.image_size[1]}"],
            ["Reprojection error", f"{cal.reprojection_error_px:.4f} px"],
            ["Scale uncertainty", f"{cal.scale_uncertainty_pct:.3f}%"],
            ["Homography matrix", "Present (3x3)" if cal.homography is not None else "Not supplied"],
            ["Camera matrix / distortion", "Present" if cal.camera_matrix is not None else "Not supplied"],
            ["Notes", _esc(cal.notes) if cal.notes else "None"],
        ]
        cal_elems: list[Any] = [_make_table(c_rows, col_widths=[2.5 * inch, 4.2 * inch])]
    else:
        cal_elems = [Paragraph("No calibration record was attached to this experiment.", styles["body"])]
    _add_section(8, SECTION_TITLES[7], cal_elems)

    # 9. Tracking
    if record.observations:
        counts = _status_counts(record)
        qual = np.array([o.quality_score for o in record.observations], dtype=np.float64)
        all_ok = sum(1 for o in record.observations if o.has_all_markers)
        t_rows = [
            ["Metric", "Value"],
            ["Total frames observed", str(len(record.observations))],
            ["Frames with all 3 markers valid", f"{all_ok} ({100.0 * all_ok / len(record.observations):.1f}%)"],
            ["Mean / Min quality score", f"{np.mean(qual):.3f} / {np.min(qual):.3f}"],
            ["MEASURED marker samples", str(counts.get("measured", 0))],
            ["ESTIMATED marker samples", str(counts.get("estimated", 0))],
            ["INTERPOLATED marker samples", str(counts.get("interpolated", 0))],
            ["MISSING marker samples", str(counts.get("missing", 0))],
            ["SYNTHETIC marker samples", str(counts.get("synthetic", 0))],
        ]
        trk_elems: list[Any] = [_make_table(t_rows, col_widths=[3.0 * inch, 3.7 * inch])]
    else:
        trk_elems = [Paragraph("No marker tracking observations were recorded.", styles["body"])]
    _add_section(9, SECTION_TITLES[8], trk_elems)

    # 10. State Estimation
    if record.estimated_states:
        cov_count = sum(1 for s in record.estimated_states if s.covariance is not None)
        est_status: dict[str, int] = {}
        for s in record.estimated_states:
            est_status[s.status.value] = est_status.get(s.status.value, 0) + 1
        est_rows = [
            ["Metric", "Value"],
            ["Estimated state count", str(len(record.estimated_states))],
            ["Time span", f"{record.estimated_states[0].timestamp:.4f} s to {record.estimated_states[-1].timestamp:.4f} s"],
            ["States with covariance matrix", f"{cov_count} / {len(record.estimated_states)}"],
            ["Status breakdown", _esc(", ".join(f"{k}={v}" for k, v in sorted(est_status.items())))],
        ]
        est_elems: list[Any] = [_make_table(est_rows, col_widths=[3.0 * inch, 3.7 * inch])]
    else:
        est_elems = [Paragraph("No estimated physical states were recorded.", styles["body"])]
    _add_section(10, SECTION_TITLES[9], est_elems)

    # 11. Numerical Integration
    if record.solver_config is not None:
        sc = record.solver_config
        s_rows = [
            ["Solver Parameter", "Value"],
            ["Method", _esc(sc.method.value)],
            ["Relative tolerance (rtol)", f"{sc.rtol:.3e}"],
            ["Absolute tolerance (atol)", f"{sc.atol:.3e}"],
            ["Nominal step dt", f"{sc.dt:.6g} s"],
            ["Maximum step max_step", f"{sc.max_step:.6g} s"],
        ]
        sol_elems: list[Any] = [_make_table(s_rows, col_widths=[2.8 * inch, 3.9 * inch])]
    else:
        sol_elems = [Paragraph("No numerical solver configuration was attached.", styles["body"])]
    _add_section(11, SECTION_TITLES[10], sol_elems)

    # 12. Initial Conditions
    ic_state = None
    ic_source = ""
    if record.estimated_states:
        ic_state = record.estimated_states[0]
        ic_source = f"first estimated state ({ic_state.status.value})"
    elif record.forecasts:
        ic_state = record.forecasts[0].origin_state
        ic_source = f"first forecast origin state ({ic_state.status.value})"
    elif record.reference_trajectory is not None and len(record.reference_trajectory) > 0:
        r0 = record.reference_trajectory.states[0]
        ic_rows = [
            ["Component", "Value", "Units"],
            ["Source", "reference_trajectory[0]", "-"],
            ["t0", f"{record.reference_trajectory.timestamps[0]:.6f}", "s"],
            ["theta1(t0)", f"{r0[0]:.6f}", "rad"],
            ["omega1(t0)", f"{r0[1]:.6f}", "rad/s"],
            ["theta2(t0)", f"{r0[2]:.6f}", "rad"],
            ["omega2(t0)", f"{r0[3]:.6f}", "rad/s"],
        ]
        ic_elems: list[Any] = [_make_table(ic_rows, col_widths=[2.2 * inch, 2.8 * inch, 1.7 * inch])]
    else:
        ic_elems = [Paragraph("No initial condition state was recorded.", styles["body"])]

    if ic_state is not None:
        ic_rows = [
            ["Component", "Value", "Units"],
            ["Source", _esc(ic_source), "-"],
            ["t0", f"{ic_state.timestamp:.6f}", "s"],
            ["theta1(t0)", f"{ic_state.theta1:.6f}", "rad"],
            ["omega1(t0)", f"{ic_state.omega1:.6f}", "rad/s"],
            ["theta2(t0)", f"{ic_state.theta2:.6f}", "rad"],
            ["omega2(t0)", f"{ic_state.omega2:.6f}", "rad/s"],
        ]
        ic_elems = [_make_table(ic_rows, col_widths=[2.2 * inch, 2.8 * inch, 1.7 * inch])]
    _add_section(12, SECTION_TITLES[11], ic_elems)

    # 13. Prediction Results
    pred_elems: list[Any] = []
    if record.forecasts:
        fc_rows = [["Forecast ID", "Origin t (s)", "Horizon (s)", "Retrospective", "Label", "Samples"]]
        for fc in record.forecasts:
            fc_rows.append(
                [
                    _esc(fc.forecast_id),
                    f"{fc.origin_time:.4f}",
                    f"{fc.horizon_seconds:.4f}",
                    "Yes" if fc.is_retrospective else "No",
                    _esc(fc.label),
                    str(len(fc.timestamps)),
                ]
            )
        pred_elems.append(
            _make_table(
                fc_rows,
                col_widths=[1.2 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.9 * inch, 0.9 * inch],
            )
        )
    else:
        pred_elems.append(Paragraph("No open-loop forecasts were recorded in this experiment.", styles["body"]))
    if include_figures and record.reference_trajectory is not None and len(record.reference_trajectory) > 0:
        fig_traj = build_trajectory_figure(
            record.reference_trajectory,
            observations=record.observations or None,
            calibration=record.calibration,
            title="Trajectory Overview (Reference vs Observed)",
        )
        pred_elems.append(Spacer(1, 0.08 * inch))
        pred_elems.append(_embed_figure(fig_traj, width_in=6.5))
        pred_elems.append(
            Paragraph(
                "Figure 1: Generalized angles vs time and distal bob trajectory in the physical plane (+Y up).",
                styles["caption"],
            )
        )
    _add_section(13, SECTION_TITLES[12], pred_elems)

    # 14. Error Analysis
    err_elems: list[Any] = []
    if record.forecast_errors:
        e_rows = [
            ["Forecast ID", "MAE (mm)", "RMSE (mm)", "Max Err (mm)", "Angular RMSE (rad)", "Obs Horizon (s)", "Reliable"]
        ]
        for err in record.forecast_errors:
            e_rows.append(
                [
                    _esc(err.forecast_id),
                    f"{err.mae_m * 1e3:.3f}",
                    f"{err.rmse_m * 1e3:.3f}",
                    f"{err.max_error_m * 1e3:.3f}",
                    f"{err.angular_rmse_rad:.4f}",
                    "N/A" if err.observed_horizon_s is None else f"{err.observed_horizon_s:.3f}",
                    "Yes" if err.is_reliable else "No",
                ]
            )
        err_elems.append(
            _make_table(
                e_rows,
                col_widths=[1.05 * inch, 0.85 * inch, 0.85 * inch, 0.9 * inch, 1.15 * inch, 1.1 * inch, 0.8 * inch],
            )
        )
        if include_figures:
            fig_err = build_prediction_error_figure(record.forecast_errors)
            err_elems.append(Spacer(1, 0.08 * inch))
            err_elems.append(_embed_figure(fig_err, width_in=6.4))
            err_elems.append(
                Paragraph(
                    "Figure 2: Open-loop distal bob position error vs lead time with tolerance threshold.",
                    styles["caption"],
                )
            )
    else:
        err_elems.append(Paragraph("No forecast error summaries were computed or supplied.", styles["body"]))
    _add_section(14, SECTION_TITLES[13], err_elems)

    # 15. Energy Analysis
    en_elems: list[Any] = []
    if record.energy_report is not None:
        er = record.energy_report
        en_rows = [
            ["Energy Metric", "Value"],
            ["Samples", str(len(er.timestamps))],
            ["Initial total energy E(t0)", f"{er.initial_energy:.6g} J"],
            ["Maximum |E(t) - E(t0)| drift", f"{er.max_drift:.6e} J"],
            ["Relative drift", f"{er.relative_drift:.6e}"],
            ["Reference energy scale", f"{er.reference_scale:.6g} J"],
            ["Expected dissipation series", "Present" if er.expected_dissipation is not None else "Not supplied"],
            ["Residual discrepancy series", "Present" if er.residual_discrepancy is not None else "Not supplied"],
        ]
        en_elems.append(_make_table(en_rows, col_widths=[3.0 * inch, 3.7 * inch]))
        if include_figures:
            fig_en = build_energy_figure(er)
            en_elems.append(Spacer(1, 0.08 * inch))
            en_elems.append(_embed_figure(fig_en, width_in=6.4))
            en_elems.append(
                Paragraph("Figure 3: Kinetic, potential, and total mechanical energy and drift.", styles["caption"])
            )
    else:
        en_elems.append(Paragraph("No energy analysis report was computed or supplied.", styles["body"]))
    _add_section(15, SECTION_TITLES[14], en_elems)

    # 16. Phase Space
    ps_source = record.reference_trajectory if record.reference_trajectory is not None else record.estimated_states
    ps_elems: list[Any] = []
    if ps_source:
        if include_figures:
            fig_ps = build_phase_space_figure(ps_source)
            ps_elems.append(_embed_figure(fig_ps, width_in=6.5))
            ps_elems.append(
                Paragraph("Figure 4: Phase portraits (theta1, omega1) and (theta2, omega2).", styles["caption"])
            )
        else:
            ps_elems.append(
                Paragraph(
                    f"Phase-space data present ({len(ps_source)} samples); figure rendering disabled.",
                    styles["body"],
                )
            )
    else:
        ps_elems.append(Paragraph("No trajectory or state series available for phase-space plotting.", styles["body"]))
    _add_section(16, SECTION_TITLES[15], ps_elems)

    # 17. Lyapunov Analysis
    ly_elems: list[Any] = []
    if record.lyapunov_result is not None:
        lr = record.lyapunov_result
        ly_rows = [
            ["Lyapunov Field", "Value"],
            ["Method", _esc(lr.method)],
            ["Status", _esc(lr.status.upper())],
            ["Largest exponent lambda_1", _fmt_float(lr.exponent, ".6f", lr.units)],
            [
                "Confidence interval",
                "Not supplied"
                if lr.confidence_interval is None
                else f"[{lr.confidence_interval[0]:.6f}, {lr.confidence_interval[1]:.6f}] {lr.units}",
            ],
            [
                "Spectrum",
                "Not computed"
                if lr.spectrum is None
                else ", ".join(f"{v:.5f}" for v in lr.spectrum) + f" {lr.units}",
            ],
            ["Notes", _esc(lr.notes) if lr.notes else "None"],
        ]
        ly_elems.append(_make_table(ly_rows, col_widths=[2.6 * inch, 4.1 * inch]))
        if include_figures:
            fig_ly = build_lyapunov_figure(lr)
            ly_elems.append(Spacer(1, 0.08 * inch))
            ly_elems.append(_embed_figure(fig_ly, width_in=6.4))
            ly_elems.append(
                Paragraph("Figure 5: Finite-time Lyapunov exponent diagnostic plot.", styles["caption"])
            )
    else:
        ly_elems.append(Paragraph("Lyapunov analysis was not computed for this experiment.", styles["body"]))
    _add_section(17, SECTION_TITLES[16], ly_elems)

    # 18. Uncertainty
    unc_lines: list[str] = []
    if record.calibration is not None:
        unc_lines.append(
            f"Spatial calibration scale uncertainty: {record.calibration.scale_uncertainty_pct:.3f}% "
            f"(reprojection error: {record.calibration.reprojection_error_px:.4f} px)."
        )
    else:
        unc_lines.append("Spatial calibration uncertainty: not provided.")
    cov_n = sum(1 for s in record.estimated_states if s.covariance is not None)
    unc_lines.append(
        f"State-estimate covariance matrices recorded: {cov_n} of {len(record.estimated_states)} states."
    )
    fc_unc_n = sum(1 for f in record.forecasts if f.uncertainty_xy2 is not None)
    unc_lines.append(
        f"Forecast radial uncertainty envelopes (uncertainty_xy2): {fc_unc_n} of {len(record.forecasts)} forecasts."
    )
    if record.lyapunov_result is not None and record.lyapunov_result.confidence_interval is not None:
        lo, hi = record.lyapunov_result.confidence_interval
        unc_lines.append(
            f"Lyapunov exponent confidence interval: [{lo:.6f}, {hi:.6f}] {record.lyapunov_result.units}."
        )
    _add_section(18, SECTION_TITLES[17], [Paragraph("<br/>".join(f"&bull; {_esc(x)}" for x in unc_lines), styles["body"])])

    # 19. Limitations
    lims = [
        "All findings in this report are strictly bounded by the data attached to ExperimentRecord "
        f"'{record.id}'. Unrecorded measurements are explicitly omitted rather than imputed.",
    ]
    if record.is_synthetic:
        lims.append(
            "SYNTHETIC EXPERIMENT LIMITATION: Data were generated computationally and do not capture "
            "unmodeled physical effects such as bearing play, out-of-plane wobble, air currents, "
            "camera rolling shutter, or marker occlusion."
        )
    else:
        lims.append(
            "PHYSICAL EXPERIMENT LIMITATION: Planar 2D projection neglects out-of-plane motion; "
            "finite frame rate, motion blur, lighting variation, and parameter uncertainty limit "
            "long-horizon predictability."
        )
    if record.lyapunov_result is not None and record.lyapunov_result.status != "converged":
        lims.append(
            f"Lyapunov diagnostic status is '{record.lyapunov_result.status.upper()}'; "
            "no definitive positive-exponent chaos claim should be drawn from this run."
        )
    extra_lims = record.metadata.get("limitations")
    if extra_lims:
        lims.append(str(extra_lims))
    _add_section(19, SECTION_TITLES[18], [Paragraph("<br/>".join(f"&bull; {_esc(x)}" for x in lims), styles["body"])])

    # 20. Conclusion
    concl_parts = [
        f"Experiment <b>{_esc(record.id)}</b> ({_esc(exp_kind)}) has been archived with "
        f"{len(record.observations)} observation(s), {len(record.estimated_states)} estimated state(s), "
        f"and {len(record.forecasts)} forecast(s)."
    ]
    if record.forecast_errors:
        best_h = [e.observed_horizon_s for e in record.forecast_errors if e.observed_horizon_s is not None]
        if best_h:
            concl_parts.append(
                f"Observed predictability horizon(s) within tolerance range from "
                f"{min(best_h):.3f} s to {max(best_h):.3f} s."
            )
    if record.lyapunov_result is not None:
        concl_parts.append(
            f"Lyapunov diagnosis status: <b>{_esc(record.lyapunov_result.status.upper())}</b>."
        )
    custom_conc = record.metadata.get("conclusion")
    if custom_conc:
        concl_parts.append(_esc(custom_conc))
    _add_section(20, SECTION_TITLES[19], [Paragraph(" ".join(concl_parts), styles["body"])])

    # 21. Reproducibility
    repro_rows = [
        ["Reproducibility Item", "Recorded Value"],
        ["Experiment ID", _esc(record.id)],
        ["Software Version", f"ChaosCam v{_esc(record.software_version)}"],
        ["Created Timestamp (UTC)", _esc(record.created_at)],
        ["Random Seed", "Not set" if record.random_seed is None else str(record.random_seed)],
        ["Source Video Path", _esc(record.video_path) if record.video_path else "Not provided"],
        [
            "Solver Method / rtol / atol",
            "Not provided"
            if record.solver_config is None
            else f"{record.solver_config.method.value} / {record.solver_config.rtol:.2e} / {record.solver_config.atol:.2e}",
        ],
        ["Bundle Integrity", "SHA-256 per-file checksums written by ExperimentRecord.save_bundle()"],
    ]
    _add_section(21, SECTION_TITLES[20], [_make_table(repro_rows, col_widths=[2.5 * inch, 4.2 * inch])])

    # 22. References (strictly internal software attribution + user-supplied citations only)
    ref_items = [
        f"[1] ChaosCam v{_esc(record.software_version)} — Local scientific software record (Experiment ID: {_esc(record.id)})."
    ]
    supplied_refs = record.metadata.get("references")
    if isinstance(supplied_refs, (list, tuple)) and supplied_refs:
        for idx, ref in enumerate(supplied_refs, start=2):
            ref_items.append(f"[{idx}] {_esc(ref)}")
    else:
        ref_items.append(
            "No external bibliographic citations were supplied in experiment metadata; "
            "none were generated automatically."
        )
    _add_section(22, SECTION_TITLES[21], [Paragraph("<br/>".join(ref_items), styles["body"])])

    # Running header/footer callback
    def _decorate_page(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        w, h = letter
        canvas.setStrokeColor(_BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.65 * inch, h - 0.55 * inch, w - 0.65 * inch, h - 0.55 * inch)
        canvas.line(0.65 * inch, 0.55 * inch, w - 0.65 * inch, 0.55 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(_MUTED)
        canvas.drawString(0.65 * inch, h - 0.45 * inch, f"ChaosCam Scientific Report — {record.id}")
        canvas.drawRightString(
            w - 0.65 * inch,
            h - 0.45 * inch,
            "SYNTHETIC" if record.is_synthetic else "PHYSICAL",
        )
        canvas.drawString(0.65 * inch, 0.38 * inch, f"Generated by ChaosCam v{record.software_version}")
        canvas.drawRightString(w - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
        canvas.restoreState()

    try:
        doc = SimpleDocTemplate(
            str(dest),
            pagesize=letter,
            leftMargin=0.65 * inch,
            rightMargin=0.65 * inch,
            topMargin=0.72 * inch,
            bottomMargin=0.72 * inch,
            title=report_title,
            author=f"ChaosCam v{record.software_version}",
            subject=f"Double Pendulum Experiment Report ({exp_kind})",
        )
        doc.build(story, onFirstPage=_decorate_page, onLaterPages=_decorate_page)
    except Exception as exc:
        raise StorageError(f"Failed generating PDF report at {dest}: {exc}") from exc

    if not dest.is_file() or dest.stat().st_size == 0:
        raise StorageError(f"PDF report output is missing or empty: {dest}")
    return dest
