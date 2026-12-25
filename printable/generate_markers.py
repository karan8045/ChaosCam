#!/usr/bin/env python3
"""Generate print-ready 1:1 physical-scale tracking markers & calibration targets.

Outputs (written into the same directory as this script, ``printable/``):
  - ``markers_sheet.pdf`` / ``markers_sheet.png``
  - ``marker_P0_blue.svg`` / ``marker_P0_blue.png``
  - ``marker_P1_green.svg`` / ``marker_P1_green.png``
  - ``marker_P2_red.svg`` / ``marker_P2_red.png``
  - ``calibration_ruler_10cm.pdf`` / ``.svg`` / ``.png``
  - ``perspective_target_4pt.pdf`` / ``.svg`` / ``.png``

All PDF sheets fit within the intersection of A4 (210x297 mm) and US Letter
(215.9x279.4 mm) so they print at exact 100% / Actual Size without clipping.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from reportlab.lib.colors import Color, HexColor, black, white
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

OUT_DIR = Path(__file__).resolve().parent

# Saturated, HSV-separable marker hues tuned for OpenCV color tracking.
MARKER_SPECS = [
    ("P0", "blue", "Pivot (Stationary)", "#0057FF", "#0039A6"),
    ("P1", "green", "Middle Joint", "#00C853", "#008E3A"),
    ("P2", "red", "Distal Bob", "#FF1744", "#B8002A"),
]

# Page safe size = intersection of A4 and US Letter.
PAGE_W_MM = 210.0
PAGE_H_MM = 279.0


def _write_single_marker_svg(
    path: Path,
    marker_id: str,
    color_name: str,
    role: str,
    fill_hex: str,
    border_hex: str,
    diameter_mm: float = 25.0,
) -> None:
    pad = 8.0
    size = diameter_mm + 2 * pad
    cx = size / 2.0
    cy = size / 2.0
    r_outer = diameter_mm / 2.0
    r_ring = r_outer + 2.5
    cross_arm = r_outer * 0.42
    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{size:.2f}mm" height="{size:.2f}mm" viewBox="0 0 {size:.2f} {size:.2f}">
  <title>ChaosCam Marker {marker_id} ({color_name.title()}) - {diameter_mm:.0f} mm</title>
  <rect x="0" y="0" width="{size:.2f}" height="{size:.2f}" fill="#FFFFFF"/>
  <!-- High-contrast isolation border for cut-out alignment -->
  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_ring:.2f}" fill="#FFFFFF" stroke="#222222" stroke-width="0.35" stroke-dasharray="1.5,1.2"/>
  <!-- Primary HSV tracking disc -->
  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r_outer:.2f}" fill="{fill_hex}" stroke="{border_hex}" stroke-width="0.3"/>
  <!-- Fine alignment crosshair at exact bearing center -->
  <line x1="{cx - cross_arm:.2f}" y1="{cy:.2f}" x2="{cx + cross_arm:.2f}" y2="{cy:.2f}" stroke="#FFFFFF" stroke-width="0.45"/>
  <line x1="{cx:.2f}" y1="{cy - cross_arm:.2f}" x2="{cx:.2f}" y2="{cy + cross_arm:.2f}" stroke="#FFFFFF" stroke-width="0.45"/>
  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="0.85" fill="#111111" stroke="#FFFFFF" stroke-width="0.3"/>
  <text x="{cx:.2f}" y="{size - 2.2:.2f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="2.6" fill="#222222">{marker_id} {color_name.upper()} ({diameter_mm:.0f} mm) — {role}</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def _render_single_marker_png(
    path: Path,
    marker_id: str,
    color_name: str,
    role: str,
    fill_hex: str,
    border_hex: str,
    diameter_mm: float = 25.0,
    dpi: int = 300,
) -> None:
    pad = 8.0
    size_mm = diameter_mm + 2 * pad
    size_in = size_mm / 25.4
    fig, ax = plt.subplots(figsize=(size_in, size_in), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, size_mm)
    ax.set_ylim(0, size_mm)
    ax.set_aspect("equal")
    ax.axis("off")

    cx = cy = size_mm / 2.0
    r_outer = diameter_mm / 2.0
    r_ring = r_outer + 2.5

    ax.add_patch(
        mpatches.Circle(
            (cx, cy), r_ring, facecolor="white", edgecolor="#222222", linewidth=0.9, linestyle="--"
        )
    )
    ax.add_patch(
        mpatches.Circle(
            (cx, cy), r_outer, facecolor=fill_hex, edgecolor=border_hex, linewidth=0.8
        )
    )
    arm = r_outer * 0.42
    ax.plot([cx - arm, cx + arm], [cy, cy], color="white", linewidth=1.2)
    ax.plot([cx, cx], [cy - arm, cy + arm], color="white", linewidth=1.2)
    ax.add_patch(
        mpatches.Circle((cx, cy), 0.85, facecolor="#111111", edgecolor="white", linewidth=0.8)
    )
    ax.text(
        cx,
        2.2,
        f"{marker_id} {color_name.upper()} ({diameter_mm:.0f} mm) - {role}",
        ha="center",
        va="center",
        fontsize=5.5,
        color="#222222",
    )
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def _draw_pdf_marker(
    c: canvas.Canvas,
    cx_mm: float,
    cy_mm: float,
    diameter_mm: float,
    fill_hex: str,
    border_hex: str,
    label: str,
) -> None:
    r = (diameter_mm / 2.0) * mm
    r_ring = r + 2.2 * mm
    cx, cy = cx_mm * mm, cy_mm * mm

    c.setStrokeColor(HexColor("#333333"))
    c.setLineWidth(0.4)
    c.setDash(2, 2)
    c.setFillColor(white)
    c.circle(cx, cy, r_ring, stroke=1, fill=1)
    c.setDash()

    c.setFillColor(HexColor(fill_hex))
    c.setStrokeColor(HexColor(border_hex))
    c.setLineWidth(0.5)
    c.circle(cx, cy, r, stroke=1, fill=1)

    arm = r * 0.42
    c.setStrokeColor(white)
    c.setLineWidth(0.8)
    c.line(cx - arm, cy, cx + arm, cy)
    c.line(cx, cy - arm, cx, cy + arm)
    c.setFillColor(black)
    c.circle(cx, cy, 0.8 * mm, stroke=1, fill=1)

    c.setFillColor(HexColor("#222222"))
    c.setFont("Helvetica", 7.0)
    c.drawCentredString(cx, cy - r_ring - 4.2 * mm, label)


def _draw_scale_verification_box(c: canvas.Canvas, x_mm: float, y_mm: float) -> None:
    side = 50.0
    c.setStrokeColor(black)
    c.setLineWidth(1.0)
    c.setFillColor(HexColor("#F8F9FA"))
    c.rect(x_mm * mm, y_mm * mm, side * mm, side * mm, stroke=1, fill=1)

    c.setStrokeColor(HexColor("#0057FF"))
    c.setLineWidth(0.5)
    c.line((x_mm + 25.0) * mm, y_mm * mm, (x_mm + 25.0) * mm, (y_mm + side) * mm)
    c.line(x_mm * mm, (y_mm + 25.0) * mm, (x_mm + side) * mm, (y_mm + 25.0) * mm)

    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 8.0)
    c.drawCentredString((x_mm + side / 2.0) * mm, (y_mm + 31.0) * mm, "PRINT SCALE CHECK")
    c.setFont("Helvetica", 7.5)
    c.drawCentredString((x_mm + side / 2.0) * mm, (y_mm + 21.0) * mm, "MUST MEASURE")
    c.setFont("Helvetica-Bold", 9.0)
    c.drawCentredString((x_mm + side / 2.0) * mm, (y_mm + 14.5) * mm, "50.0 mm x 50.0 mm")
    c.setFont("Helvetica", 6.5)
    c.drawCentredString((x_mm + side / 2.0) * mm, (y_mm + 8.0) * mm, "Print at 100% / Actual Size")


def generate_markers_sheet(pdf_path: Path, png_path: Path) -> None:
    c = canvas.Canvas(str(pdf_path), pagesize=(PAGE_W_MM * mm, PAGE_H_MM * mm))
    c.setTitle("ChaosCam Printable Tracking Markers Sheet")

    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(16 * mm, 260 * mm, "CHAOSCAM — Printable Tracking Markers (1:1 Scale)")
    c.setFont("Helvetica", 9.5)
    c.setFillColor(HexColor("#333333"))
    c.drawString(
        16 * mm,
        252 * mm,
        "Print at 100% / Actual Size (disable 'Fit to Page'). Verify the 50 mm square below with a ruler.",
    )
    c.drawString(
        16 * mm,
        246 * mm,
        "Cut along dashed outer rings. Align each white crosshair center directly onto its pivot/joint axis.",
    )

    diameters = [15.0, 20.0, 25.0, 30.0]
    row_ys = [214.0, 166.0, 118.0]
    col_xs = [36.0, 76.0, 120.0, 170.0]

    for (marker_id, color_name, role, fill_hex, border_hex), cy in zip(MARKER_SPECS, row_ys):
        c.setFillColor(black)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(16 * mm, (cy + 20.0) * mm, f"{marker_id} — {color_name.upper()} ({role})")
        c.setStrokeColor(HexColor("#DDDDDD"))
        c.setLineWidth(0.5)
        c.line(16 * mm, (cy + 18.0) * mm, (PAGE_W_MM - 16) * mm, (cy + 18.0) * mm)
        for cx, diam in zip(col_xs, diameters):
            _draw_pdf_marker(
                c,
                cx,
                cy - 4.0,
                diam,
                fill_hex,
                border_hex,
                f"{marker_id} · {diam:.0f} mm",
            )

    _draw_scale_verification_box(c, 16.0, 22.0)

    c.setFillColor(HexColor("#111111"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(78 * mm, 63 * mm, "Marker Mounting & Lighting Tips")
    c.setFont("Helvetica", 8.2)
    tips = [
        "• Use matte paper or cardstock (avoid glossy lamination that causes glare).",
        "• Choose 15–20 mm markers for fast swings (less overlap) or 25–30 mm for wide shots.",
        "• Keep a neutral white, gray, or matte black backdrop behind the swing plane.",
        "• Avoid clothing/background colors matching Blue (P0), Green (P1), or Red (P2).",
        "• Use bright, flicker-free diffuse lighting and shutter speed <= 1/250 s.",
    ]
    for i, line in enumerate(tips):
        c.drawString(78 * mm, (54 - i * 6.5) * mm, line)

    c.setFont("Helvetica", 7.0)
    c.setFillColor(HexColor("#666666"))
    c.drawString(16 * mm, 11 * mm, "ChaosCam v1.0 | Coordinate convention: physical +X right, +Y upward; image +Y downward")
    c.save()

    # Render crisp PNG preview sheet via matplotlib.
    fig, ax = plt.subplots(figsize=(PAGE_W_MM / 25.4, PAGE_H_MM / 25.4), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, PAGE_W_MM)
    ax.set_ylim(0, PAGE_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(16, 260, "CHAOSCAM — Printable Tracking Markers (1:1 Scale)", fontsize=13.5, fontweight="bold")
    ax.text(
        16,
        252,
        "Print markers_sheet.pdf at 100% / Actual Size. Verify 50.0 x 50.0 mm square before use.",
        fontsize=8,
        color="#333333",
    )
    for (marker_id, color_name, role, fill_hex, border_hex), cy in zip(MARKER_SPECS, row_ys):
        ax.text(16, cy + 20, f"{marker_id} — {color_name.upper()} ({role})", fontsize=10, fontweight="bold")
        ax.plot([16, PAGE_W_MM - 16], [cy + 18, cy + 18], color="#DDDDDD", linewidth=0.7)
        for cx, diam in zip(col_xs, diameters):
            r = diam / 2.0
            r_ring = r + 2.2
            ax.add_patch(
                mpatches.Circle(
                    (cx, cy - 4), r_ring, facecolor="white", edgecolor="#333333", linewidth=0.6, linestyle="--"
                )
            )
            ax.add_patch(
                mpatches.Circle((cx, cy - 4), r, facecolor=fill_hex, edgecolor=border_hex, linewidth=0.7)
            )
            arm = r * 0.42
            ax.plot([cx - arm, cx + arm], [cy - 4, cy - 4], color="white", linewidth=1.0)
            ax.plot([cx, cx], [cy - 4 - arm, cy - 4 + arm], color="white", linewidth=1.0)
            ax.add_patch(mpatches.Circle((cx, cy - 4), 0.8, facecolor="black", edgecolor="white", linewidth=0.4))
            ax.text(cx, cy - 4 - r_ring - 4.2, f"{marker_id} · {diam:.0f} mm", ha="center", fontsize=6.5)

    ax.add_patch(mpatches.Rectangle((16, 22), 50, 50, facecolor="#F8F9FA", edgecolor="black", linewidth=1.0))
    ax.plot([41, 41], [22, 72], color="#0057FF", linewidth=0.6)
    ax.plot([16, 66], [47, 47], color="#0057FF", linewidth=0.6)
    ax.text(41, 52, "PRINT SCALE CHECK", ha="center", fontsize=6.5, fontweight="bold")
    ax.text(41, 38, "50.0 mm x 50.0 mm", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(41, 30, "100% / Actual Size", ha="center", fontsize=6)

    ax.text(78, 63, "Marker Mounting & Lighting Tips", fontsize=8.5, fontweight="bold")
    for i, line in enumerate(tips):
        ax.text(78, 54 - i * 6.5, line, fontsize=7.2, color="#222222")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(png_path, dpi=180, facecolor="white")
    plt.close(fig)


def generate_calibration_ruler_10cm(pdf_path: Path, svg_path: Path, png_path: Path) -> None:
    """Generate an exact 100.0 mm (10 cm = 0.100 m) calibration ruler bar."""
    bar_x0 = 55.0
    bar_len = 100.0
    bar_y0 = 160.0
    bar_h = 24.0

    # PDF (exact 1:1 scale)
    c = canvas.Canvas(str(pdf_path), pagesize=(PAGE_W_MM * mm, PAGE_H_MM * mm))
    c.setTitle("ChaosCam 10 cm Calibration Ruler (0.100 m)")
    c.setFont("Helvetica-Bold", 15)
    c.drawString(16 * mm, 255 * mm, "CHAOSCAM — 10 cm Calibration Ruler (0.100 m)")
    c.setFont("Helvetica", 9.5)
    c.setFillColor(HexColor("#333333"))
    c.drawString(16 * mm, 247 * mm, "Hold flat inside the pendulum swing plane. Click the two crosshair centers (0 cm and 10 cm).")
    c.drawString(16 * mm, 241 * mm, "Print at 100% / Actual Size. Distance between red target centers MUST equal 100.0 mm.")

    # Ruler outline
    c.setStrokeColor(black)
    c.setLineWidth(1.0)
    c.setFillColor(white)
    c.rect((bar_x0 - 15) * mm, (bar_y0 - 10) * mm, (bar_len + 30) * mm, (bar_h + 24) * mm, stroke=1, fill=1)

    # Shaded 100 mm span bar
    c.setFillColor(HexColor("#F0F4FF"))
    c.setStrokeColor(HexColor("#0057FF"))
    c.setLineWidth(0.7)
    c.rect(bar_x0 * mm, bar_y0 * mm, bar_len * mm, 8.0 * mm, stroke=1, fill=1)

    # Alternating 10 mm black/white contrast blocks
    for cm in range(10):
        c.setFillColor(black if cm % 2 == 0 else white)
        c.setStrokeColor(black)
        c.setLineWidth(0.3)
        c.rect((bar_x0 + cm * 10) * mm, bar_y0 * mm, 10.0 * mm, 4.0 * mm, stroke=1, fill=1)

    # Ticks (1 mm, 5 mm, 10 mm)
    c.setStrokeColor(black)
    for mm_i in range(101):
        x = (bar_x0 + mm_i) * mm
        if mm_i % 10 == 0:
            tick_h = 12.0 * mm
            c.setLineWidth(0.8)
            c.line(x, (bar_y0 + 8.0) * mm, x, (bar_y0 + 8.0) * mm + tick_h)
            c.setFillColor(black)
            c.setFont("Helvetica-Bold", 7.5)
            c.drawCentredString(x, (bar_y0 + 22.0) * mm, f"{mm_i // 10}")
        elif mm_i % 5 == 0:
            tick_h = 8.0 * mm
            c.setLineWidth(0.55)
            c.line(x, (bar_y0 + 8.0) * mm, x, (bar_y0 + 8.0) * mm + tick_h)
        else:
            tick_h = 4.5 * mm
            c.setLineWidth(0.35)
            c.line(x, (bar_y0 + 8.0) * mm, x, (bar_y0 + 8.0) * mm + tick_h)

    c.setFont("Helvetica-Bold", 8.5)
    c.setFillColor(black)
    c.drawCentredString((bar_x0 + 50.0) * mm, (bar_y0 - 6.0) * mm, "SPAN = 100.0 mm  (0.100 m)")

    # Endpoint clicking crosshair bullseyes
    for tx, lbl in ((bar_x0, "A: 0.0 mm"), (bar_x0 + bar_len, "B: 100.0 mm")):
        cy = bar_y0 + 4.0
        c.setFillColor(HexColor("#FF1744"))
        c.setStrokeColor(black)
        c.setLineWidth(0.5)
        c.circle(tx * mm, cy * mm, 3.2 * mm, stroke=1, fill=1)
        c.setStrokeColor(white)
        c.setLineWidth(0.7)
        c.line((tx - 2.4) * mm, cy * mm, (tx + 2.4) * mm, cy * mm)
        c.line(tx * mm, (cy - 2.4) * mm, tx * mm, (cy + 2.4) * mm)
        c.setFillColor(black)
        c.setFont("Helvetica-Bold", 7.0)
        c.drawCentredString(tx * mm, (bar_y0 - 15.0) * mm, lbl)

    _draw_scale_verification_box(c, 80.0, 60.0)
    c.save()

    # SVG (exact 100 mm span in physical units)
    svg_w, svg_h = 140.0, 52.0
    ox = 20.0
    oy = 30.0
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w:.1f}mm" height="{svg_h:.1f}mm" viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">',
        "  <title>ChaosCam 10 cm Calibration Ruler (0.100 m)</title>",
        f'  <rect x="0" y="0" width="{svg_w:.1f}" height="{svg_h:.1f}" fill="#FFFFFF" stroke="#222222" stroke-width="0.4"/>',
    ]
    for cm in range(10):
        fill = "#111111" if cm % 2 == 0 else "#FFFFFF"
        lines.append(
            f'  <rect x="{ox + cm*10:.1f}" y="{oy:.1f}" width="10.0" height="4.5" fill="{fill}" stroke="#111111" stroke-width="0.25"/>'
        )
    for mm_i in range(101):
        x = ox + mm_i
        if mm_i % 10 == 0:
            th, sw = 10.0, 0.45
            lines.append(
                f'  <text x="{x:.1f}" y="{oy - 12.0:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="3.2" font-weight="bold">{mm_i // 10}</text>'
            )
        elif mm_i % 5 == 0:
            th, sw = 6.5, 0.3
        else:
            th, sw = 3.8, 0.2
        lines.append(f'  <line x1="{x:.1f}" y1="{oy:.1f}" x2="{x:.1f}" y2="{oy - th:.1f}" stroke="#111111" stroke-width="{sw}"/>')

    for tx, lbl in ((ox, "0.0 mm"), (ox + 100.0, "100.0 mm")):
        lines.append(f'  <circle cx="{tx:.1f}" cy="{oy + 2.25:.2f}" r="3.0" fill="#FF1744" stroke="#111111" stroke-width="0.25"/>')
        lines.append(f'  <line x1="{tx - 2.3:.2f}" y1="{oy + 2.25:.2f}" x2="{tx + 2.3:.2f}" y2="{oy + 2.25:.2f}" stroke="#FFFFFF" stroke-width="0.4"/>')
        lines.append(f'  <line x1="{tx:.2f}" y1="{oy - 0.05:.2f}" x2="{tx:.2f}" y2="{oy + 4.55:.2f}" stroke="#FFFFFF" stroke-width="0.4"/>')
        lines.append(f'  <text x="{tx:.1f}" y="{oy + 10.0:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="2.8" font-weight="bold">{lbl}</text>')

    lines.append(
        f'  <text x="{ox + 50.0:.1f}" y="{oy + 14.5:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="3.2" font-weight="bold">CHAOSCAM 10 cm CALIBRATION RULER (0.100 m EXACT SPAN)</text>'
    )
    lines.append(
        f'  <text x="{ox + 50.0:.1f}" y="{oy + 18.8:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="2.3" fill="#444444">Print at 100% / Actual Size — measure between red crosshair centers</text>'
    )
    lines.append("</svg>")
    svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # PNG at 300 DPI matching physical mm dimensions
    fig, ax = plt.subplots(figsize=(svg_w / 25.4, svg_h / 25.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, svg_w)
    ax.set_ylim(svg_h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle((0.3, 0.3), svg_w - 0.6, svg_h - 0.6, fill=False, edgecolor="#222222", linewidth=0.8))
    for cm in range(10):
        ax.add_patch(
            mpatches.Rectangle(
                (ox + cm * 10, oy), 10.0, 4.5, facecolor="#111111" if cm % 2 == 0 else "white", edgecolor="#111111", linewidth=0.6
            )
        )
    for mm_i in range(101):
        x = ox + mm_i
        if mm_i % 10 == 0:
            ax.plot([x, x], [oy, oy - 10.0], color="#111111", linewidth=1.0)
            ax.text(x, oy - 12.2, f"{mm_i // 10}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        elif mm_i % 5 == 0:
            ax.plot([x, x], [oy, oy - 6.5], color="#111111", linewidth=0.7)
        else:
            ax.plot([x, x], [oy, oy - 3.8], color="#111111", linewidth=0.45)
    for tx, lbl in ((ox, "0.0 mm"), (ox + 100.0, "100.0 mm")):
        ax.add_patch(mpatches.Circle((tx, oy + 2.25), 3.0, facecolor="#FF1744", edgecolor="#111111", linewidth=0.6))
        ax.plot([tx - 2.3, tx + 2.3], [oy + 2.25, oy + 2.25], color="white", linewidth=0.9)
        ax.plot([tx, tx], [oy - 0.05, oy + 4.55], color="white", linewidth=0.9)
        ax.text(tx, oy + 10.0, lbl, ha="center", va="top", fontsize=6.5, fontweight="bold")
    ax.text(ox + 50.0, oy + 14.5, "CHAOSCAM 10 cm CALIBRATION RULER (0.100 m)", ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax.text(ox + 50.0, oy + 18.8, "Print at 100% / Actual Size", ha="center", va="top", fontsize=5.8, color="#444444")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_perspective_target_4pt(pdf_path: Path, svg_path: Path, png_path: Path) -> None:
    """Generate a 4-point planar perspective homography sheet (160 x 160 mm square)."""
    cx_mm, cy_mm = PAGE_W_MM / 2.0, 148.0
    half_mm = 80.0  # 160 mm x 160 mm square => (-0.08, ±0.08) to (+0.08, ±0.08) m

    corners = [
        ("TL", -half_mm, +half_mm, "(-0.08, +0.08) m"),
        ("TR", +half_mm, +half_mm, "(+0.08, +0.08) m"),
        ("BR", +half_mm, -half_mm, "(+0.08, -0.08) m"),
        ("BL", -half_mm, -half_mm, "(-0.08, -0.08) m"),
    ]

    # PDF (exact 1:1 scale)
    c = canvas.Canvas(str(pdf_path), pagesize=(PAGE_W_MM * mm, PAGE_H_MM * mm))
    c.setTitle("ChaosCam 4-Point Planar Perspective Target (160 x 160 mm)")
    c.setFont("Helvetica-Bold", 15)
    c.drawString(16 * mm, 261 * mm, "CHAOSCAM — 4-Point Planar Perspective Target")
    c.setFont("Helvetica", 9.0)
    c.setFillColor(HexColor("#333333"))
    c.drawString(16 * mm, 253 * mm, "Place flat in the pendulum swing plane with +Y pointing UP. Click TL, TR, BR, BL fiducial centers.")
    c.drawString(16 * mm, 247 * mm, "Print at 100% / Actual Size. Target square side length MUST measure 160.0 mm (0.160 m).")

    # Light reference grid (20 mm spacing)
    c.setStrokeColor(HexColor("#DDE3EC"))
    c.setLineWidth(0.4)
    for offset in range(-80, 81, 20):
        c.line((cx_mm + offset) * mm, (cy_mm - half_mm) * mm, (cx_mm + offset) * mm, (cy_mm + half_mm) * mm)
        c.line((cx_mm - half_mm) * mm, (cy_mm + offset) * mm, (cx_mm + half_mm) * mm, (cy_mm + offset) * mm)

    # Outer square border
    c.setStrokeColor(black)
    c.setLineWidth(1.2)
    c.rect((cx_mm - half_mm) * mm, (cy_mm - half_mm) * mm, 2 * half_mm * mm, 2 * half_mm * mm, stroke=1, fill=0)

    # +X right and +Y upward axes
    c.setStrokeColor(HexColor("#0057FF"))
    c.setLineWidth(1.0)
    c.line((cx_mm - 55) * mm, cy_mm * mm, (cx_mm + 58) * mm, cy_mm * mm)
    c.line(cx_mm * mm, (cy_mm - 55) * mm, cx_mm * mm, (cy_mm + 58) * mm)
    c.setFillColor(HexColor("#0057FF"))
    c.setFont("Helvetica-Bold", 9.0)
    c.drawString((cx_mm + 60) * mm, (cy_mm - 2.5) * mm, "+X (m)")
    c.drawCentredString(cx_mm * mm, (cy_mm + 61) * mm, "+Y UP (m)")

    # Center origin marker (0, 0)
    c.setFillColor(HexColor("#0057FF"))
    c.circle(cx_mm * mm, cy_mm * mm, 3.0 * mm, stroke=0, fill=1)
    c.setStrokeColor(white)
    c.setLineWidth(0.8)
    c.line((cx_mm - 2.2) * mm, cy_mm * mm, (cx_mm + 2.2) * mm, cy_mm * mm)
    c.line(cx_mm * mm, (cy_mm - 2.2) * mm, cx_mm * mm, (cy_mm + 2.2) * mm)
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 8.0)
    c.drawString((cx_mm + 4.5) * mm, (cy_mm + 3.5) * mm, "Origin (0, 0)")

    # 4 corner fiducial checker-crosshair targets
    for tag, dx, dy, coord_txt in corners:
        px, py = (cx_mm + dx) * mm, (cy_mm + dy) * mm
        r = 6.5 * mm
        c.setFillColor(white)
        c.setStrokeColor(black)
        c.setLineWidth(0.9)
        c.circle(px, py, r, stroke=1, fill=1)
        # Checkerboard quadrants inside circle
        c.setFillColor(black)
        c.wedge(px - r, py - r, px + r, py + r, 0, 90, stroke=0, fill=1)
        c.wedge(px - r, py - r, px + r, py + r, 180, 270, stroke=0, fill=1)
        c.setFillColor(HexColor("#FF1744"))
        c.circle(px, py, 1.0 * mm, stroke=0, fill=1)

        label_y = (cy_mm + dy + (9.0 if dy > 0 else -11.5)) * mm
        c.setFillColor(black)
        c.setFont("Helvetica-Bold", 8.0)
        c.drawCentredString(px, label_y, f"{tag}: {coord_txt}")

    _draw_scale_verification_box(c, 16.0, 14.0)
    c.setFont("Helvetica", 8.0)
    c.setFillColor(HexColor("#222222"))
    c.drawString(76 * mm, 48 * mm, "Corner order (world_points_m, meters, +Y UP):")
    c.setFont("Courier", 8.0)
    c.drawString(76 * mm, 41 * mm, "TL: [-0.08, +0.08]   TR: [+0.08, +0.08]")
    c.drawString(76 * mm, 35 * mm, "BR: [+0.08, -0.08]   BL: [-0.08, -0.08]")
    c.setFont("Helvetica", 7.5)
    c.drawString(76 * mm, 25 * mm, "Use homography_4pt in Calibration Wizard if camera is tilted or off-axis.")
    c.save()

    # SVG (exact 200 x 200 mm viewBox containing 160 x 160 mm square)
    size_mm = 200.0
    mid = size_mm / 2.0
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_mm:.1f}mm" height="{size_mm:.1f}mm" viewBox="0 0 {size_mm:.1f} {size_mm:.1f}">',
        "  <title>ChaosCam 4-Point Planar Perspective Target (160 x 160 mm)</title>",
        f'  <rect x="0" y="0" width="{size_mm:.1f}" height="{size_mm:.1f}" fill="#FFFFFF"/>',
    ]
    for offset in range(-80, 81, 20):
        lines.append(
            f'  <line x1="{mid + offset:.1f}" y1="{mid - 80:.1f}" x2="{mid + offset:.1f}" y2="{mid + 80:.1f}" stroke="#DDE3EC" stroke-width="0.3"/>'
        )
        lines.append(
            f'  <line x1="{mid - 80:.1f}" y1="{mid + offset:.1f}" x2="{mid + 80:.1f}" y2="{mid + offset:.1f}" stroke="#DDE3EC" stroke-width="0.3"/>'
        )
    lines.append(
        f'  <rect x="{mid - 80:.1f}" y="{mid - 80:.1f}" width="160.0" height="160.0" fill="none" stroke="#111111" stroke-width="0.7"/>'
    )
    lines.append(f'  <line x1="{mid - 55:.1f}" y1="{mid:.1f}" x2="{mid + 58:.1f}" y2="{mid:.1f}" stroke="#0057FF" stroke-width="0.6"/>')
    lines.append(f'  <line x1="{mid:.1f}" y1="{mid - 58:.1f}" x2="{mid:.1f}" y2="{mid + 55:.1f}" stroke="#0057FF" stroke-width="0.6"/>')
    lines.append(f'  <text x="{mid + 60:.1f}" y="{mid + 1.5:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="3.8" font-weight="bold" fill="#0057FF">+X (m)</text>')
    lines.append(f'  <text x="{mid:.1f}" y="{mid - 61:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="3.8" font-weight="bold" fill="#0057FF">+Y UP (m)</text>')
    lines.append(f'  <circle cx="{mid:.1f}" cy="{mid:.1f}" r="2.6" fill="#0057FF"/>')
    for tag, dx, dy, coord_txt in corners:
        px = mid + dx
        py = mid - dy  # SVG +Y downward
        r = 6.5
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="#FFFFFF" stroke="#111111" stroke-width="0.5"/>')
        lines.append(f'  <path d="M {px:.1f} {py:.1f} L {px + r:.1f} {py:.1f} A {r:.1f} {r:.1f} 0 0 0 {px:.1f} {py - r:.1f} Z" fill="#111111"/>')
        lines.append(f'  <path d="M {px:.1f} {py:.1f} L {px - r:.1f} {py:.1f} A {r:.1f} {r:.1f} 0 0 0 {px:.1f} {py + r:.1f} Z" fill="#111111"/>')
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="1.0" fill="#FF1744"/>')
        ly = py - 9.0 if dy > 0 else py + 11.5
        lines.append(
            f'  <text x="{px:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="3.3" font-weight="bold">{tag}: {coord_txt}</text>'
        )
    lines.append("</svg>")
    svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # PNG preview at 220 DPI
    fig, ax = plt.subplots(figsize=(size_mm / 25.4, size_mm / 25.4), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(-100, 100)
    ax.set_ylim(-100, 100)
    ax.set_aspect("equal")
    ax.axis("off")
    for offset in range(-80, 81, 20):
        ax.plot([offset, offset], [-80, 80], color="#DDE3EC", linewidth=0.6)
        ax.plot([-80, 80], [offset, offset], color="#DDE3EC", linewidth=0.6)
    ax.add_patch(mpatches.Rectangle((-80, -80), 160, 160, fill=False, edgecolor="#111111", linewidth=1.2))
    ax.plot([-55, 58], [0, 0], color="#0057FF", linewidth=1.0)
    ax.plot([0, 0], [-55, 58], color="#0057FF", linewidth=1.0)
    ax.text(60, 0, "+X (m)", va="center", fontsize=8, fontweight="bold", color="#0057FF")
    ax.text(0, 62, "+Y UP (m)", ha="center", fontsize=8, fontweight="bold", color="#0057FF")
    ax.add_patch(mpatches.Circle((0, 0), 2.8, facecolor="#0057FF", edgecolor="white", linewidth=0.5))
    ax.text(4.5, 4.5, "Origin (0, 0)", fontsize=7, fontweight="bold")
    for tag, dx, dy, coord_txt in corners:
        r = 6.5
        ax.add_patch(mpatches.Circle((dx, dy), r, facecolor="white", edgecolor="#111111", linewidth=0.9))
        ax.add_patch(mpatches.Wedge((dx, dy), r, 0, 90, facecolor="#111111", edgecolor="none"))
        ax.add_patch(mpatches.Wedge((dx, dy), r, 180, 270, facecolor="#111111", edgecolor="none"))
        ax.add_patch(mpatches.Circle((dx, dy), 1.0, facecolor="#FF1744", edgecolor="none"))
        ax.text(dx, dy + (9.5 if dy > 0 else -11.5), f"{tag}: {coord_txt}", ha="center", fontsize=7.0, fontweight="bold")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(png_path, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for marker_id, color_name, role, fill_hex, border_hex in MARKER_SPECS:
        _write_single_marker_svg(
            OUT_DIR / f"marker_{marker_id}_{color_name}.svg",
            marker_id,
            color_name,
            role,
            fill_hex,
            border_hex,
        )
        _render_single_marker_png(
            OUT_DIR / f"marker_{marker_id}_{color_name}.png",
            marker_id,
            color_name,
            role,
            fill_hex,
            border_hex,
        )
    generate_markers_sheet(
        OUT_DIR / "markers_sheet.pdf",
        OUT_DIR / "markers_sheet.png",
    )
    generate_calibration_ruler_10cm(
        OUT_DIR / "calibration_ruler_10cm.pdf",
        OUT_DIR / "calibration_ruler_10cm.svg",
        OUT_DIR / "calibration_ruler_10cm.png",
    )
    generate_perspective_target_4pt(
        OUT_DIR / "perspective_target_4pt.pdf",
        OUT_DIR / "perspective_target_4pt.svg",
        OUT_DIR / "perspective_target_4pt.png",
    )
    print(f"Generated printable assets in {OUT_DIR}")


if __name__ == "__main__":
    main()
