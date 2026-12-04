"""Generate the six manuscript figures from the archived evaluation tables.

Outputs:
  fig1_mechanism_pipeline          : Pure-vector shoreline mechanism and fixed-weight pipeline schematic
  fig2_component_contrasts         : 20-component x 10-condition heatmap and paired 95% CIs
  fig3_shoreline_enrichment        : 7-band FP rate profile and cross-model <=60 m enrichment
  fig4_snapshot_cancellation       : 44-acquisition error decomposition and opposing-change quadrant
  fig5_emsr479_blind_spatial_map   : Held-out spatial case study EMSR479-2-124 (native 520x520 rasters + vector labels; requires checkpoint + tile)
  fig6_temporal_and_sen1_transfer  : February-April 2026 holdout and external Sen1Floods11 evaluation

Figures 1-4 and 6 are pure vector PDFs (TrueType embedded fonts, pdf.fonttype=42); Figure 5 combines
native-resolution 520x520 raster maps with vector annotations. High-DPI PNG previews are also saved to:
  paper/figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from mst_flood.data import ChannelNormalizer, load_geoid_tile  # noqa: E402
from mst_flood.metrics import compute_mechanism_metrics  # noqa: E402
from mst_flood.models import predict_whole_tile_stitched  # noqa: E402
from mst_flood.shift_sim import get_direction_vectors  # noqa: E402
from train_benchmark import build_model  # noqa: E402

ART_ROOT = ROOT / "results" / "full_benchmark" / "paper_artifacts"
SP_DIR = ART_ROOT / "final_test_spatial"
TP_DIR = ART_ROOT / "final_test_temporal_2026"
STATS_JSON = ROOT / "results" / "full_benchmark" / "final_stats.json"
CKPT_DIR = ROOT / "results" / "full_benchmark" / "checkpoints"
FIG_DIR = ROOT / "paper" / "figures"

# Tuned for full-width (~6.5 in) SPIE JARS reproduction (vector PDF + TrueType embedded fonts).
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
    }
)

# Unified Okabe-Ito / restrained teal-slate palette
C_TEAL_DARK = "#12485B"
C_TEAL_MID = "#2E7D7B"
C_TEAL_LIGHT = "#7EBDB3"
C_NAVY = "#2B5C8F"
C_VERMILION = "#D55E00"
C_CORAL = "#C0392B"
C_GREEN = "#009E73"
C_PURPLE = "#7B3294"
C_AMBER = "#E69F00"
C_SLATE = "#6C7A89"


def _save(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size:,} B) + {png_p.name}")


def _paired_boot_ci(vals: np.ndarray, reps: int = 50000, seed: int = 20261201) -> tuple[float, float, float]:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        raise ValueError("A paired interval requires at least two defined component differences")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)), dtype=np.int16)
    draws = a[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(a.mean()), float(lo), float(hi)


def _format_s1_short_date(snapshot_id: str) -> str:
    """Extract post-event Sentinel-1 date (mm/dd) consistently from snapshot_id."""
    parts = snapshot_id.split("__")
    s1_token = parts[1].split("_")[0] if len(parts) >= 2 else ""
    if len(s1_token) == 8 and s1_token.isdigit():
        return f"S1 {s1_token[4:6]}/{s1_token[6:8]}"
    return snapshot_id


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.0,
    ls: str = "-",
    pad: float = 0.08,
    zorder: int = 2,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size=0.16",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)


def make_fig1_mechanism_pipeline() -> None:
    """Fig 1: Pure-vector 2-row full-width overview of shoreline misregistration mechanism and M1 pipeline."""
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(9.5, 6.75),
        gridspec_kw={"height_ratios": [1.06, 1.08], "hspace": 0.16},
    )
    ax1.set_xlim(0.0, 12.0)
    ax1.set_ylim(0.0, 6.15)
    ax1.axis("off")

    ax2.set_xlim(0.0, 12.0)
    ax2.set_ylim(0.0, 5.70)
    ax2.axis("off")

    # ==================================================================
    # Panel a (top): Shoreline misregistration & conditional cancellation
    # ==================================================================
    ax1.set_title("a   Shoreline misregistration and area-cancellation mechanism (1-direction schematic)", loc="left", pad=5, fontsize=10.6)

    # Vertical dashed reference boundaries drawn ONLY in strip gaps (never crossing headings)
    for xv in (1.80, 4.95):
        ax1.plot([xv, xv], [3.78, 4.45], color="#555555", linestyle="--", linewidth=0.9, zorder=1)
        ax1.plot([xv, xv], [1.62, 2.40], color="#555555", linestyle="--", linewidth=0.9, zorder=1)

    # Strip 1 (y = 4.45 .. 5.42): Post-event Sentinel-1 (fixed reference grid)
    ax1.text(0.05, 5.58, "Post-event Sentinel-1 (fixed reference grid)", fontsize=8.8, fontweight="bold", color="#222222")
    s1_segs = [
        (0.05, 1.75, "#EDEAE4", "#8C857B", "Dry land\n(high σ⁰)", "#333333", "normal"),
        (1.80, 3.15, "#4C78A8", "#2B5C8F", "Permanent water\n(low σ⁰, ref. y = 1)", "white", "bold"),
        (4.95, 1.70, "#009E73", "#006D50", "New flood\n(low σ⁰, y = 2)", "white", "bold"),
        (6.65, 0.80, "#EDEAE4", "#8C857B", "Land", "#333333", "normal"),
    ]
    for x0, w, fc, ec, txt, tc, fw in s1_segs:
        ax1.add_patch(mpatches.Rectangle((x0, 4.45), w, 0.97, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2))
        ax1.text(x0 + w / 2, 4.935, txt, ha="center", va="center", fontsize=7.9, color=tc, fontweight=fw, zorder=3)

    # Shift arrow between Strip 1 and Strip 2
    ax1.annotate(
        "",
        xy=(3.05, 4.06),
        xytext=(1.80, 4.06),
        arrowprops={"arrowstyle": "-|>", "color": C_VERMILION, "lw": 1.8, "mutation_scale": 11},
        zorder=4,
    )
    ax1.text(
        3.18,
        4.06,
        "Imposed optical shift +Δ (30 or 60 m)",
        ha="left",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=C_VERMILION,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1},
        zorder=4,
    )

    # Strip 2 (y = 2.40 .. 3.36): Pre-event Sentinel-2 shifted right by +Δ
    ax1.text(0.05, 3.50, "Pre-event Sentinel-2 (shifted right by +Δ)", fontsize=8.8, fontweight="bold", color="#222222")
    ax1.add_patch(mpatches.Rectangle((0.05, 2.40), 3.00, 0.96, facecolor="#F6E3CC", edgecolor="#B87A3D", linewidth=0.95, zorder=2))
    ax1.text(0.925, 2.88, "Land refl.\n(shifted +Δ)", ha="center", va="center", fontsize=7.7, color="#4A2E11", zorder=3)
    ax1.text(2.425, 2.88, "Overhang\n(+Δ)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#8F2D00", zorder=3)

    ax1.add_patch(mpatches.Rectangle((3.05, 2.40), 3.15, 0.96, facecolor="#B8D2EA", edgecolor="#4C78A8", linewidth=0.95, zorder=2))
    ax1.text(4.625, 2.88, "Water reflectance (shifted)", ha="center", va="center", fontsize=7.8, color="#1A3654", zorder=3)

    ax1.add_patch(mpatches.Rectangle((6.20, 2.40), 1.25, 0.96, facecolor="#F6E3CC", edgecolor="#B87A3D", linewidth=0.95, zorder=2))
    ax1.text(6.825, 2.88, "Land refl.", ha="center", va="center", fontsize=7.8, color="#4A2E11", zorder=3)

    # Dashed overhang highlight box on permanent-water margin (x=1.80..3.05), zero text crossing
    ax1.add_patch(mpatches.Rectangle((1.80, 2.40), 1.25, 0.96, facecolor="none", edgecolor=C_VERMILION, linewidth=1.8, linestyle="--", zorder=4))

    # Downward causal arrow in clear corridor (y = 1.62 .. 2.38)
    ax1.annotate(
        "",
        xy=(2.425, 1.62),
        xytext=(2.425, 2.38),
        arrowprops={"arrowstyle": "-|>", "color": C_VERMILION, "lw": 1.6, "mutation_scale": 10},
        zorder=4,
    )
    ax1.text(
        2.60,
        2.00,
        "Land reflectance + low SAR → mimics new flood",
        ha="left",
        va="center",
        fontsize=7.65,
        color="#8F2D00",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1},
        zorder=4,
    )

    # Strip 3 (y = 0.25 .. 1.22): Resulting unaligned fusion errors
    ax1.text(0.05, 1.36, "Example flood-class errors (unaligned fusion)", fontsize=8.8, fontweight="bold", color="#222222")
    err_segs = [
        (0.05, 1.75, "#F5F5F5", "#BBBBBB", "Background", "#444444", "normal"),
        (1.80, 1.25, C_VERMILION, "#993B00", r"$+\mathrm{FP}_{\mathrm{perm}}$" + "\n(≤60 m)", "white", "bold"),
        (3.05, 1.90, "#D6E4F2", "#4C78A8", "Other perm. water\n(in this example)", "#1E3A5F", "normal"),
        (4.95, 0.65, "#009E73", "#006D50", "TP", "white", "bold"),
        (5.60, 1.05, C_PURPLE, "#511F63", "Pre-exist.\nFN", "white", "bold"),
        (6.65, 0.80, "#F5F5F5", "#BBBBBB", "Bg", "#444444", "normal"),
    ]
    for x0, w, fc, ec, txt, tc, fw in err_segs:
        ax1.add_patch(mpatches.Rectangle((x0, 0.25), w, 0.97, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2))
        ax1.text(x0 + w / 2, 0.735, txt, ha="center", va="center", fontsize=7.5, color=tc, fontweight=fw, zorder=3)

    # Right side card (x = 7.72 .. 11.95): Conditional Algebraic Area-Cancellation Summary
    _rbox(ax1, 7.72, 0.25, 4.23, 5.17, fc="#FAF8F5", ec="#A8A095", lw=1.05, zorder=2)
    ax1.text(9.835, 5.02, "Conditional Error Cancellation", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#222222", zorder=3)
    ax1.text(9.835, 4.52, r"(Eqs. 1–3;  $P = \mathrm{FP}_{\mathrm{perm}}+\mathrm{FP}_{\mathrm{bg}}$,  $F = \mathrm{FN}$)", ha="center", va="center", fontsize=7.4, color="#555555", zorder=3)
    ax1.plot([7.96, 11.71], [4.18, 4.18], color="#D6CFC4", linewidth=0.9, zorder=3)

    _rbox(ax1, 7.94, 2.80, 3.79, 1.15, fc="#FFF2EA", ec=C_VERMILION, lw=0.9, pad=0.06, zorder=3)
    ax1.text(9.835, 3.60, r"Gross error:  $E_{\mathrm{gross}} = P + F$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#8F2D00", zorder=4)
    ax1.text(
        9.835,
        3.12,
        r"Added commission ($\delta > 0$) raises $E_{\mathrm{gross}}$" + "\n" + r"if $\mathrm{FP}_{\mathrm{bg}}$ and $\mathrm{FN}$ stay unchanged",
        ha="center",
        va="center",
        fontsize=7.25,
        color="#333333",
        linespacing=1.22,
        zorder=4,
    )

    _rbox(ax1, 7.94, 1.44, 3.79, 1.15, fc="#F5EEF8", ec=C_PURPLE, lw=0.9, pad=0.06, zorder=3)
    ax1.text(9.835, 2.24, r"Net |error|:  $E_{\mathrm{net}} = |P - F|$", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#4B1D5E", zorder=4)
    ax1.text(
        9.835,
        1.76,
        r"With $\mathrm{FP}_{\mathrm{bg}}$, $\mathrm{FN}$ fixed and baseline $F > P$,"
        + "\n"
        + r"$E_{\mathrm{net}}$ falls if and only if $0 < \delta < 2(F - P)$",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#333333",
        linespacing=1.22,
        zorder=4,
    )

    ax1.text(
        9.835,
        0.80,
        r"In general, changes in $\mathrm{FP}_{\mathrm{bg}}$ or $\mathrm{FN}$ also"
        + "\n"
        + r"enter $P$ and $F$ (e.g., EMSR442).",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#333333",
        linespacing=1.25,
        zorder=3,
    )

    # ==================================================================
    # Panel b (bottom): Left-to-right fixed-weight M1 intervention pipeline
    # ==================================================================
    ax2.set_title("b   Whole-tile fixed-weight intervention and evaluation pipeline (M1)", loc="left", pad=5, fontsize=10.6)

    # Col 1 (x = 0.05 .. 2.30): Dual Inputs
    _rbox(ax2, 0.05, 3.55, 2.25, 1.70, fc="#FFF3E6", ec=C_VERMILION, lw=1.1, zorder=2)
    ax2.text(1.175, 4.86, "Pre-event S2", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#8F2D00", zorder=3)
    ax2.text(
        1.175,
        4.14,
        "6 bands + mask (1024²)\n" + r"Shift $\Delta \in \{0, 3, 6\}$ px" + "\n(4 dirs at 3 and 6 px;\n2 opposing pairs)",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#333333",
        linespacing=1.24,
        zorder=3,
    )

    _rbox(ax2, 0.05, 0.55, 2.25, 1.48, fc="#EBF2F7", ec=C_NAVY, lw=1.1, zorder=2)
    ax2.text(1.175, 1.62, "Post-event S1", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1A3A5C", zorder=3)
    ax2.text(1.175, 1.02, "VV, VH backscatter\n(fixed reference grid)", ha="center", va="center", fontsize=7.15, color="#333333", linespacing=1.28, zorder=3)

    # Col 2 (x = 2.74 .. 7.36, width 4.62): No-Warp bypass (top) + 3 warped modes -> resampling bar
    # Direct No-Warp bypass pill above the warp block
    _rbox(ax2, 2.74, 4.62, 4.62, 0.63, fc="#FFF2EA", ec=C_VERMILION, lw=1.05, pad=0.05, zorder=2)
    _rbox(ax2, 2.86, 4.72, 1.06, 0.43, fc=C_VERMILION, ec=C_VERMILION, lw=0.6, pad=0.03, zorder=3)
    ax2.text(3.39, 4.935, "No-Warp", ha="center", va="center", fontsize=7.15, fontweight="bold", color="white", zorder=4)
    ax2.text(4.08, 4.935, r"no corrective warp; gate input $1$", ha="left", va="center", fontsize=7.05, color="#333333", zorder=4)

    # PhaseCorrAlign / Warped modes container (Est-Warp, conf=1, Known-Inv)
    _rbox(ax2, 2.74, 2.02, 4.62, 2.40, fc="#F2F9F8", ec=C_TEAL_MID, lw=1.15, zorder=2)
    ax2.text(5.05, 4.13, "Correction branches (0 learnable params)", ha="center", va="center", fontsize=7.55, fontweight="bold", color=C_TEAL_DARK, zorder=3)

    modes = [
        (3.58, C_TEAL_DARK, "#E9F4F2", "Est-Warp", r"estimated $-w_a\hat{\Delta}$; gate input $c$"),
        (2.98, C_TEAL_MID, "#E9F4F2", "conf=1", r"same warp $-w_a\hat{\Delta}$; gate input $1$"),
        (2.38, C_PURPLE, "#F4ECF7", "Known-Inv", r"inverse $-\Delta$; gate input $1$"),
    ]
    for yc, badge_c, row_fc, m_name, desc in modes:
        _rbox(ax2, 2.86, yc - 0.16, 1.06, 0.44, fc=badge_c, ec=badge_c, lw=0.6, pad=0.03, zorder=3)
        ax2.text(3.39, yc + 0.06, m_name, ha="center", va="center", fontsize=7.1, fontweight="bold", color="white", zorder=4)
        _rbox(ax2, 4.02, yc - 0.16, 3.20, 0.44, fc=row_fc, ec="#CCCCCC", lw=0.6, pad=0.03, zorder=3)
        ax2.text(4.14, yc + 0.06, desc, ha="left", va="center", fontsize=7.05, color="#222222", zorder=4)

    # Resampling rule bar below warped modes (generous horizontal margins)
    _rbox(ax2, 2.74, 0.96, 4.62, 0.80, fc="white", ec="#6C7A89", lw=1.0, zorder=2)
    ax2.text(
        5.05,
        1.36,
        "Apply selected warp (zero-padded bilinear)\nRetain pixels with valid interpolation support",
        ha="center",
        va="center",
        fontsize=7.15,
        fontweight="bold",
        color="#222222",
        linespacing=1.28,
        zorder=3,
    )

    # Col 3 (x = 7.72 .. 9.68): Frozen Dual-Stream U-Net + Stitching
    _rbox(ax2, 7.72, 1.24, 1.96, 3.92, fc="#E8EEF5", ec=C_NAVY, lw=1.2, zorder=2)
    ax2.text(8.70, 4.58, "Dual-Stream U-Net\n(M1 frozen)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#143252", linespacing=1.25, zorder=3)
    ax2.plot([7.88, 9.52], [3.98, 3.98], color="#B7C8DC", linewidth=0.9, zorder=3)
    ax2.text(
        8.70,
        2.68,
        "• Separate S1 and S2\n  encoder stems\n• Learned spatial\n  confidence gate\n• 256×256 cosine\n  stitch (stride 192)",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#222222",
        linespacing=1.36,
        zorder=3,
    )

    # Col 4 (x = 9.98 .. 11.95): Disaggregated Scoring
    _rbox(ax2, 9.98, 1.24, 1.97, 3.92, fc="#F7F8FA", ec="#555555", lw=1.05, zorder=2)
    ax2.text(10.965, 4.58, "Disaggregated\nEvaluation", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#222222", linespacing=1.25, zorder=3)
    ax2.plot([10.14, 11.79], [3.98, 3.98], color="#CCCCCC", linewidth=0.9, zorder=3)
    ax2.text(
        10.965,
        2.66,
        r"Fixed $\Omega_{\mathrm{val}}$ and $\Omega_{\mathrm{sup}}$:"
        + "\n"
        + r"• $\mathrm{FP}_{\mathrm{perm}}$, $\mathrm{FP}_{\mathrm{bg}}$, $\mathrm{FN}$"
        + "\n• Gross vs. net error\n"
        + r"• 8-conn. 30 m $\mathrm{BF}_1$"
        + "\n• 7-band shoreline\n• 20-component CI",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#222222",
        linespacing=1.34,
        zorder=3,
    )

    # Clean orthogonal connecting arrows in Panel b
    # S2 splits to (1) No-Warp direct bypass and (2) Correction branches
    ax2.plot([2.30, 2.52, 2.52], [4.40, 4.40, 4.935], color=C_VERMILION, linewidth=1.4, zorder=3)
    ax2.annotate("", xy=(2.74, 4.935), xytext=(2.52, 4.935), arrowprops={"arrowstyle": "-|>", "color": C_VERMILION, "lw": 1.4, "mutation_scale": 9}, zorder=4)
    ax2.plot([2.52, 2.52], [4.40, 3.60], color=C_VERMILION, linewidth=1.4, zorder=3)
    ax2.annotate("", xy=(2.74, 3.60), xytext=(2.52, 3.60), arrowprops={"arrowstyle": "-|>", "color": C_VERMILION, "lw": 1.4, "mutation_scale": 9}, zorder=4)

    # No-Warp direct bypass arrow straight into U-Net (skips 2nd warp box!)
    ax2.annotate("", xy=(7.72, 4.935), xytext=(7.36, 4.935), arrowprops={"arrowstyle": "-|>", "color": C_VERMILION, "lw": 1.45, "mutation_scale": 10}, zorder=4)

    # Correction branches -> Zero-padded bilinear warp -> U-Net
    ax2.annotate("", xy=(5.05, 1.76), xytext=(5.05, 2.02), arrowprops={"arrowstyle": "-|>", "color": C_TEAL_DARK, "lw": 1.4, "mutation_scale": 9}, zorder=4)
    ax2.plot([7.36, 7.54, 7.54], [1.36, 1.36, 3.16], color=C_TEAL_DARK, linewidth=1.35, zorder=3)
    ax2.annotate("", xy=(7.72, 3.16), xytext=(7.52, 3.16), arrowprops={"arrowstyle": "-|>", "color": C_TEAL_DARK, "lw": 1.5, "mutation_scale": 10}, zorder=4)

    # S1 dashed structural cue into PhaseCorrAlign + S1 bottom bus to U-Net
    ax2.plot([1.175, 1.175], [2.03, 2.74], color=C_NAVY, linewidth=1.15, linestyle="--", zorder=3)
    ax2.annotate("", xy=(2.74, 2.74), xytext=(1.175, 2.74), arrowprops={"arrowstyle": "-|>", "color": C_NAVY, "lw": 1.15, "ls": "--", "mutation_scale": 9}, zorder=4)
    ax2.text(1.94, 2.83, "VV & NDWI\nstruct. cues", ha="center", va="bottom", fontsize=6.75, color=C_NAVY, fontweight="bold", linespacing=1.12)

    ax2.plot([2.30, 8.70], [0.64, 0.64], color=C_NAVY, linewidth=1.45, zorder=3)
    ax2.annotate("", xy=(8.70, 1.24), xytext=(8.70, 0.64), arrowprops={"arrowstyle": "-|>", "color": C_NAVY, "lw": 1.45, "mutation_scale": 10}, zorder=4)
    ax2.text(5.50, 0.45, "Post-event S1 (unshifted reference stream)", ha="center", va="top", fontsize=7.4, color=C_NAVY, fontweight="bold")

    ax2.annotate("", xy=(9.98, 3.18), xytext=(9.68, 3.18), arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.5, "mutation_scale": 10}, zorder=4)

    _save(fig, "fig1_mechanism_pipeline")


def make_fig2_component_contrasts(sp_snap: pd.DataFrame) -> None:
    """Fig 2: Pure-vector 20-component x 10-condition heatmap of 6-vs-0 px Perm-FP change + paired 95% CI."""
    sp = sp_snap.copy()
    sp["m"] = sp["model"].str.split("_").str[0]
    percomp = (
        sp.groupby(["m", "align_mode", "shift_px", "seed", "component_id"], as_index=False)["Perm_FP_km2"]
        .mean()
        .groupby(["m", "align_mode", "shift_px", "component_id"], as_index=False)["Perm_FP_km2"]
        .mean()
    )

    row_specs = [
        ("M1", "force_align_off", "M1  No-Warp (fixed wt.)"),
        ("M1", "force_align_on", "M1  Est-Warp"),
        ("M1", "force_align_on_conf1", "M1  Est-Warp (conf=1)"),
        ("M1", "known_inverse", "M1  Known-Inverse"),
        ("M2", "model_default", "M2  Align-ON"),
        ("M3", "model_default", "M3  Jitter-ON"),
        ("M4", "model_default", "M4  Align + Jitter"),
        ("M6", "model_default", "M6  ResNet-34 early"),
        ("M0", "model_default", "M0  Post-SAR only"),
        ("M5", "model_default", "M5  Bi-temp. SAR only"),
    ]
    comps = sorted(percomp["component_id"].unique().tolist())
    n_rows, n_cols = len(row_specs), len(comps)
    mat = np.zeros((n_rows, n_cols), dtype=float)
    ci_stats = []

    for r_i, (m, am, _lbl) in enumerate(row_specs):
        sub = percomp[(percomp["m"] == m) & (percomp["align_mode"] == am)]
        v0 = sub[sub["shift_px"] == 0.0].set_index("component_id")["Perm_FP_km2"].reindex(comps).to_numpy()
        v6 = sub[sub["shift_px"] == 6.0].set_index("component_id")["Perm_FP_km2"].reindex(comps).to_numpy()
        diff = v6 - v0
        mat[r_i, :] = diff
        ci_stats.append(_paired_boot_ci(diff))

    bounds = [-1.0, 0.01, 0.05, 0.20, 0.50, 10.0]
    bin_colors = ["#F4F2EB", "#C5DFDA", "#7BBDB3", "#2E7D7B", "#12485B"]
    cmap = mcolors.ListedColormap(bin_colors)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(9.2, 4.55),
        gridspec_kw={"width_ratios": [2.35, 1.05], "wspace": 0.14},
    )

    # Pure-vector heatmap cells via pcolormesh
    x_edges = np.arange(n_cols + 1) - 0.5
    y_edges = np.arange(n_rows + 1) - 0.5
    ax1.pcolormesh(x_edges, y_edges, mat, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.1, shading="flat")
    ax1.set_xlim(-0.5, n_cols - 0.5)
    ax1.set_ylim(n_rows - 0.5, -0.5)
    ax1.set_xticks(np.arange(n_cols))
    ax1.set_xticklabels([str(c) for c in comps], rotation=90, fontsize=8.8)
    ax1.set_yticks(np.arange(n_rows))
    ax1.set_yticklabels([r[2] for r in row_specs], fontsize=9.2)
    ax1.set_xlabel("Held-Out Spatial Component ID (n = 20)", labelpad=6)
    ax1.set_title("a   Per-component ΔPerm-FP (6 px − 0 px)", loc="left", pad=8)
    for sp_name in ("top", "right", "bottom", "left"):
        ax1.spines[sp_name].set_visible(False)
    ax1.tick_params(length=0)

    for sep_y in (3.5, 7.5):
        ax1.axhline(sep_y, color="#555555", linewidth=1.0, zorder=5)

    for r_i in range(n_rows):
        for c_i in range(n_cols):
            if abs(mat[r_i, c_i]) <= 1e-10:
                ax1.scatter(c_i, r_i, s=14, marker="s", color="#5B6168", zorder=4)

    # Panel b: paired component mean + 95% bootstrap CI
    ys = np.arange(n_rows)
    ax2.axvline(0.0, color="#555555", linewidth=0.9, zorder=1)
    for sep_y in (3.5, 7.5):
        ax2.axhline(sep_y, color="#888888", linewidth=0.8, linestyle="-", zorder=1)

    max_hi = max(max(hi_v, mean_v) for mean_v, _, hi_v in ci_stats)
    for r_i, (mean_v, lo_v, hi_v) in enumerate(ci_stats):
        col = C_VERMILION if r_i in (0, 5, 7) else (C_SLATE if r_i >= 8 else C_TEAL_DARK)
        ax2.errorbar(
            mean_v,
            r_i,
            xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
            fmt="D",
            color=col,
            markersize=5.2,
            elinewidth=1.5,
            capsize=2.8,
            capthick=1.2,
            zorder=4,
        )
        txt = "0.00" if abs(mean_v) < 1e-6 else f"{mean_v:+.2f}"
        x_txt = max(hi_v, mean_v) + 0.025
        ax2.text(x_txt, r_i, txt, va="center", ha="left", fontsize=8.8, color="#222222")

    ax2.set_ylim(n_rows - 0.5, -0.5)
    ax2.set_xlim(-0.04, max(0.76, max_hi + 0.17))
    ax2.set_yticks(ys)
    ax2.set_yticklabels([])
    ax2.tick_params(axis="y", length=0)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax2.set_xlabel(r"Mean $\Delta\mathrm{FP}_{\mathrm{perm}}$ per acquisition ($\mathrm{km}^2$, 95% CI)", labelpad=6)
    ax2.set_title("b   Paired mean (95% CI)", loc="left", pad=8)
    ax2.spines["left"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)

    legend_handles = [
        mpatches.Patch(facecolor="#F4F2EB", edgecolor="#BBBBBB", label=">0 to <0.01 km²"),
        mpatches.Patch(facecolor="#C5DFDA", edgecolor="#BBBBBB", label="0.01–<0.05"),
        mpatches.Patch(facecolor="#7BBDB3", edgecolor="#BBBBBB", label="0.05–<0.20"),
        mpatches.Patch(facecolor="#2E7D7B", edgecolor="#BBBBBB", label="0.20–<0.50"),
        mpatches.Patch(facecolor="#12485B", edgecolor="#BBBBBB", label="≥ 0.50 km²"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#5B6168", markersize=5.2, label="Zero change"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.48, -0.22),
        fontsize=8.8,
        columnspacing=1.5,
        handletextpad=0.5,
        title=r"Permanent-water false-positive change at 6 px minus 0 px ($\mathrm{km}^2$, 3-seed mean)",
        title_fontsize=9.2,
    )
    _save(fig, "fig2_component_contrasts")


def make_fig3_shoreline_enrichment(stats_data: dict) -> None:
    """Fig 3: (a) M1 7-band FP rate profile; (b) Cross-model <=60 m share with per-model n and Comp. 3803 support."""
    bands_df = pd.DataFrame(stats_data["spatial"]["shoreline_bands_m1"])
    band_labels = ["(0,10]", "(10,20]", "(20,30]", "(30,40]", "(40,50]", "(50,60]", ">60"]
    x = np.arange(len(band_labels))

    sh_df = pd.DataFrame(stats_data["spatial"]["shoreline_enrichment"])
    sh6 = sh_df[(sh_df["shift_px"] == 6.0) & (sh_df["align_mode"].isin(["force_align_off", "model_default"]))]
    m1_row = sh6[(sh6["m"] == "M1") & (sh6["align_mode"] == "force_align_off")].iloc[0]
    elig_60_pct = float(m1_row["pooled_support_pct"])
    m1_share_pct = float(m1_row["pooled_share_pct"])
    m1_enrich = float(m1_row["enrichment_ratio"])
    gt60_row = bands_df[bands_df["band"] == "gt60m"].iloc[0]
    gt60_0 = float(gt60_row["NoWarp_0_rate_pct"])
    gt60_6 = float(gt60_row["NoWarp_6_rate_pct"])

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(9.4, 4.45),
        gridspec_kw={"width_ratios": [1.22, 1.05], "wspace": 0.25},
    )

    # Panel a: Band-normalized FP rate (%) across M1 conditions
    ax1.axvspan(-0.48, 5.48, color="#FFF3E6", alpha=0.85, zorder=0)
    ax1.axvline(5.5, color="#B26A00", linestyle="--", linewidth=1.05, zorder=1)

    series_specs = [
        ("NoWarp_0_rate_pct", "0 px No-Warp", C_NAVY, "o", "-", 1.8),
        ("NoWarp_3_rate_pct", "3 px No-Warp", C_AMBER, "^", "--", 1.8),
        ("NoWarp_6_rate_pct", "6 px No-Warp", C_VERMILION, "s", "-", 2.3),
        ("EstWarp_6_rate_pct", "6 px Est-Warp", C_GREEN, "D", "-", 1.8),
        ("KnownInv_6_rate_pct", "6 px Known-Inv", C_PURPLE, "v", ":", 1.7),
    ]
    for col, lbl, color, mk, ls, lw in series_specs:
        ax1.plot(x, bands_df[col].to_numpy(), color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, label=lbl, zorder=4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(band_labels, fontsize=8.8)
    ax1.set_xlabel("Interior Distance from Reference Perm.-Water Edge (m)")
    ax1.set_ylabel("Permanent Water Predicted as Flood (%)")
    ax1.set_ylim(0, 48.0)
    ax1.set_title("a   M1 FP rate across shoreline distance bands", loc="left", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, columnspacing=0.8, handletextpad=0.4)

    ax1.text(
        2.5,
        46.2,
        f"≤60 m shift zone ({elig_60_pct:.2f}% of eligible water):\n{m1_share_pct:.2f}% of M1 new perm.-water FPs ({m1_enrich:.2f}×)",
        ha="center",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": C_VERMILION, "alpha": 0.96},
        zorder=5,
    )
    # Placed in clear upper-right space above the >60 m point (zero line overlap)
    ax1.annotate(
        f">60 m interior:\n{gt60_0:.2f}% → {gt60_6:.2f}%",
        xy=(6.0, gt60_6 + 0.7),
        xytext=(5.82, 31.5),
        ha="center",
        va="center",
        fontsize=8.2,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#888888", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        zorder=5,
    )

    # Panel b: Cross-model <=60 m share of newly induced perm-water FPs at 6 px
    order = ["M1", "M3", "M6", "M2", "M4"]
    base_labels = ["M1\nNo-Warp", "M3\nJitter", "M6\nResNet", "M2\nAlign-ON", "M4\nAlign+Jit"]
    colors_b = [C_VERMILION, C_AMBER, C_CORAL, C_TEAL_MID, C_TEAL_DARK]

    sp_snap = pd.read_csv(SP_DIR / "mechanism_per_snapshot.csv")
    sp_snap["m"] = sp_snap["model"].str.split("_").str[0]

    # Compute Comp. 3803 local eligible shoreline share directly from stats data
    c3803_elig_pct = float(
        [x["support_pct"] for x in stats_data["spatial"]["shoreline_comp_detail_6px"] if x["component_id"] == 3803][0]
    )

    ax2.axhline(elig_60_pct, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
    ax2.text(4.48, elig_60_pct + 1.5, f"Pooled eligible ≤60 m ({elig_60_pct:.2f}%)", ha="right", va="bottom", fontsize=7.8, color="#333333")

    ax2.axhline(c3803_elig_pct, color="#8F1D14", linestyle=":", linewidth=1.15, zorder=1)
    ax2.text(4.48, c3803_elig_pct + 1.4, f"Comp. 3803 eligible ≤60 m ({c3803_elig_pct:.2f}%)", ha="right", va="bottom", fontsize=7.8, color="#8F1D14")

    rng = np.random.default_rng(7)
    x_tick_labels = []
    m1_c3803_y = None
    max_q = 0.0
    for i, (m, blbl, col) in enumerate(zip(order, base_labels, colors_b)):
        am = "force_align_off" if m == "M1" else "model_default"
        row = sh6[(sh6["m"] == m) & (sh6["align_mode"] == am)].iloc[0]
        max_q = max(max_q, float(row["q_holm"]))
        g = sp_snap[(sp_snap["m"] == m) & (sp_snap["align_mode"] == am) & (sp_snap["shift_px"] == 6.0)]
        uc = g.groupby(["seed", "component_id"], as_index=False)[["new_perm_fp_60m_px", "new_perm_fp_px"]].sum()
        uc["share"] = np.where(uc["new_perm_fp_px"] > 0, 100.0 * uc["new_perm_fp_60m_px"] / uc["new_perm_fp_px"], np.nan)
        cc = uc.groupby("component_id")["share"].mean().dropna()
        x_tick_labels.append(f"{blbl}\n(n={len(cc)})")

        # Separate non-3803 points from 3803 marker
        other_cc = cc.drop(index=3803, errors="ignore")
        jitter_x = i + rng.uniform(-0.13, 0.13, size=len(other_cc))
        ax2.scatter(jitter_x, other_cc.to_numpy(), s=20, color=col, alpha=0.48, edgecolor="white", linewidth=0.35, zorder=3)
        if 3803 in cc.index:
            y3803 = float(cc.loc[3803])
            ax2.scatter(i, y3803, s=44, marker="x", color="#111111", linewidths=1.4, zorder=5)
            if m == "M1":
                m1_c3803_y = y3803

        pooled = float(row["pooled_share_pct"])
        enrich = float(row["enrichment_ratio"])
        ax2.scatter(i, pooled, s=72, marker="D", color=col, edgecolor="black", linewidth=0.85, zorder=6)
        y_lbl = pooled - 9.5 if pooled > 80 else pooled - 11.0
        ax2.text(
            i,
            y_lbl,
            f"{pooled:.1f}%\n({enrich:.1f}×)",
            ha="center",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color="#1A1A1A",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            zorder=7,
        )

    if m1_c3803_y is not None:
        ax2.annotate(
            "Comp. 3803 (all < 34.58%)",
            xy=(0.0, m1_c3803_y - 0.8),
            xytext=(0.22, 6.2),
            ha="left",
            va="center",
            fontsize=7.9,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.85},
            zorder=6,
        )

    q_bound_str = f"{np.ceil(max_q * 1e5) / 1e5:.5f}"
    ax2.set_xticks(np.arange(len(order)))
    ax2.set_xticklabels(x_tick_labels, fontsize=8.4)
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 121)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("New Perm.-Water FPs ≤60 m (%)")
    ax2.set_title(f"b   Cross-model enrichment (all q < {q_bound_str})", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)

    leg_b = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=6.0, label="Pooled share"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888", alpha=0.70, markersize=5.2, label="Component"),
        plt.Line2D([0], [0], marker="x", color="#111111", linestyle="None", markersize=5.8, label="Comp. 3803"),
    ]
    ax2.legend(handles=leg_b, loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, columnspacing=0.8, handletextpad=0.4)
    _save(fig, "fig3_shoreline_enrichment")


def make_fig4_snapshot_cancellation(sp_snap: pd.DataFrame, stats_data: dict) -> None:
    """Fig 4: (a) 44-snapshot M1 error decomposition; (b) 44-snapshot ΔGross vs ΔNet cancellation quadrant."""
    sums = pd.DataFrame(stats_data["spatial"]["snapshot_sums"])
    m1_s = sums[sums["m"] == "M1"]
    m1_cancel = [x for x in stats_data["spatial"]["cancellation"] if x["m"] == "M1" and x["align_mode"] == "force_align_off"][0]

    conds = [
        ("force_align_off", 0.0, "0 px\nNo-Warp"),
        ("force_align_off", 6.0, "6 px\nNo-Warp"),
        ("force_align_on", 6.0, "6 px\nEst-Warp"),
        ("force_align_on_conf1", 6.0, "6 px\nconf=1"),
        ("known_inverse", 6.0, "6 px\nKnown-Inv"),
    ]
    pfp, bgfp, fn, net_e = [], [], [], []
    for am, sh, _ in conds:
        r = m1_s[(m1_s["align_mode"] == am) & (m1_s["shift_px"] == sh)].iloc[0]
        pfp.append(float(r["Perm_FP_km2"]))
        bgfp.append(float(r["Bg_FP_km2"]))
        fn.append(float(r["FN_km2"]))
        net_e.append(float(r["Net_Abs_Error_km2"]))

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(9.8, 4.55),
        gridspec_kw={"width_ratios": [1.0, 1.24], "wspace": 0.30},
    )

    x = np.arange(len(conds))
    w = 0.52
    ax1.bar(x, pfp, width=w, color=C_VERMILION, label="Perm.-water FP", zorder=3)
    ax1.bar(x, bgfp, width=w, bottom=pfp, color="#87B8D8", label="Background FP", zorder=3)
    b_fn = np.array(pfp) + np.array(bgfp)
    ax1.bar(x, fn, width=w, bottom=b_fn, color="#9D76B8", label="Flood omission (FN)", zorder=3)
    gross = b_fn + np.array(fn)

    ax1.plot(x, net_e, color="#111111", marker="D", markersize=5.6, linewidth=1.5, linestyle="--", label="Summed Net |Error|", zorder=5)

    for i in range(len(conds)):
        ax1.text(i, gross[i] + 4.2, f"{gross[i]:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")
        ax1.text(i, pfp[i] * 0.5, f"{pfp[i]:.1f}", ha="center", va="center", fontsize=8.1, fontweight="bold", color="white")
        ax1.text(
            i,
            net_e[i] - 12.5,
            f"{net_e[i]:.1f}",
            ha="center",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color="#111111",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[2] for c in conds], fontsize=8.6)
    ax1.set_ylabel(r"44-Acquisition Summed Area ($\mathrm{km}^2$, 3-seed mean)")
    ax1.set_ylim(0, 315)
    ax1.set_title("a   M1 gross vs. net |error| (44 acquisitions)", loc="left", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.1)

    # Panel b: 44-snapshot ΔGross vs ΔNet |Err| (M1 No-Warp, 6 - 0 px, 3-seed mean)
    m1_snap = sp_snap[(sp_snap["model"] == "M1_Dual_AlignOFF_JitterOFF") & (sp_snap["align_mode"] == "force_align_off")]
    s0 = m1_snap[m1_snap["shift_px"] == 0.0].groupby(["component_id", "emsr_id", "snapshot_id"])[["Gross_Error_km2", "Net_Abs_Error_km2"]].mean()
    s6 = m1_snap[m1_snap["shift_px"] == 6.0].groupby(["component_id", "emsr_id", "snapshot_id"])[["Gross_Error_km2", "Net_Abs_Error_km2"]].mean()
    diff = (s6 - s0).reset_index()
    diff["cancel"] = (diff["Gross_Error_km2"] > 1e-10) & (diff["Net_Abs_Error_km2"] < -1e-10)

    gx = diff["Gross_Error_km2"].to_numpy()
    ny = diff["Net_Abs_Error_km2"].to_numpy()
    c_mask = diff["cancel"].to_numpy()

    xlim = (-1.05, 2.75)
    ylim = (-1.15, 3.05)
    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)

    rect = mpatches.Rectangle((0.0, ylim[0]), xlim[1], -ylim[0], facecolor="#FDECEA", alpha=0.85, zorder=0)
    ax2.add_patch(rect)
    ax2.axhline(0.0, color="#444444", linewidth=0.9, zorder=1)
    ax2.axvline(0.0, color="#444444", linewidth=0.9, zorder=1)
    diag = np.linspace(-0.85, 2.55, 50)
    ax2.plot(diag, diag, linestyle="--", color="#666666", linewidth=1.05, label=r"$\Delta\mathrm{Net} = \Delta\mathrm{Gross}$", zorder=1)

    ax2.scatter(gx[~c_mask], ny[~c_mask], s=36, color=C_NAVY, marker="s", alpha=0.72, edgecolor="white", linewidth=0.55,
                label=f"Other acquisitions ({int((~c_mask).sum())}/44)", zorder=4)
    ax2.scatter(gx[c_mask], ny[c_mask], s=54, color=C_CORAL, marker="o", edgecolor="white", linewidth=0.75,
                label=f"+Gross, −Net ({int(c_mask.sum())}/44)", zorder=5)

    # Uniform post-event Sentinel-1 short date (S1 mm/dd) across all labeled acquisitions
    callout_specs = [
        ("EMSR479__20201109__2020-11-08", "EMSR479 (Fig. 5, ", (1.02, -0.88), "left", True),
        ("EMSR238__20170913__2017-09-12", "EMSR238 (", (1.02, -0.50), "left", False),
        ("EMSR280__20180423__2018-04-22", "EMSR280 (", (1.02, -0.16), "left", False),
        ("EMSR203__20170504__2017-05-03", "EMSR203 (", (1.88, 2.86), "center", False),
        ("EMSR280__20180422__2018-04-22", "EMSR280 (", (1.35, 1.38), "left", False),
        ("EMSR199__20170323__2017-03-26", "EMSR199\n(", (-0.99, -0.25), "left", False),
    ]
    diff_idx = diff.set_index("snapshot_id")
    for sid, prefix, xy_t, ha_m, bold in callout_specs:
        if sid not in diff_idx.index:
            continue
        r = diff_idx.loc[sid]
        label = f"{prefix}{_format_s1_short_date(sid)})"
        ax2.annotate(
            label,
            xy=(float(r["Gross_Error_km2"]), float(r["Net_Abs_Error_km2"])),
            xytext=xy_t,
            ha=ha_m,
            va="center",
            fontsize=8.0,
            fontweight="bold" if bold else "normal",
            color="#8F1D14" if bool(r["cancel"]) else "#1D3C5E",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.8},
            zorder=6,
        )

    tot_dg = float(gx.sum())
    tot_dn = float(ny.sum())
    masked_pct = 100.0 * (1.0 - tot_dn / tot_dg) if abs(tot_dg) > 1e-10 else float("nan")
    ci_lo = float(m1_cancel["snap_masked_ci_lo"])
    ci_hi = float(m1_cancel["snap_masked_ci_hi"])
    seed_paradox = [int(v["paradox_n"]) for v in m1_cancel["per_seed"].values()]
    ci_lo_s = f"−{abs(ci_lo):.2f}%" if ci_lo < 0 else f"{ci_lo:.2f}%"
    ci_hi_s = f"−{abs(ci_hi):.2f}%" if ci_hi < 0 else f"{ci_hi:.2f}%"
    ax2.text(
        0.025,
        0.675,
        f"44-acquisition sum:\n"
        f"$\\Delta$Gross = +{tot_dg:.2f} km$^2$\n"
        f"$\\Delta$Net |error| = +{tot_dn:.2f} km$^2$\n"
        f"{masked_pct:.2f}% masked\n"
        f"(95% CI {ci_lo_s} to {ci_hi_s})\n"
        f"{min(seed_paradox)}–{max(seed_paradox)}/44 opposing by seed",
        transform=ax2.transAxes,
        ha="left",
        va="center",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": C_CORAL, "alpha": 0.96},
        zorder=7,
    )
    ax2.set_xlabel(r"$\Delta\mathrm{Gross\ Error} = \Delta(\mathrm{FP} + \mathrm{FN})$ ($\mathrm{km}^2$)")
    ax2.set_ylabel(r"$\Delta\mathrm{Net\ |\!Error\!|} = \Delta|\mathrm{Pred} - \mathrm{True}|$ ($\mathrm{km}^2$)")
    ax2.set_title("b   ΔGross vs. ΔNet |error| (6 − 0 px, n = 44)", loc="left", pad=8)
    ax2.grid(linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9)
    _save(fig, "fig4_snapshot_cancellation")


def _encode_error_map(pred: np.ndarray, lbl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    h, w = lbl.shape
    rgb = np.full((h, w, 3), [189, 189, 189], dtype=np.uint8)
    rgb[valid & (lbl == 0) & (pred != 2)] = [245, 245, 245]
    rgb[valid & (lbl == 1) & (pred != 2)] = [214, 228, 242]
    rgb[valid & (lbl == 2) & (pred == 2)] = [0, 158, 115]
    rgb[valid & (lbl == 1) & (pred == 2)] = [213, 94, 0]
    rgb[valid & (lbl == 0) & (pred == 2)] = [230, 159, 0]
    rgb[valid & (lbl == 2) & (pred != 2)] = [123, 50, 148]
    return rgb


def _encode_reference_map(lbl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    h, w = lbl.shape
    rgb = np.full((h, w, 3), [189, 189, 189], dtype=np.uint8)
    rgb[valid & (lbl == 0)] = [245, 245, 245]
    rgb[valid & (lbl == 1)] = [76, 120, 168]
    rgb[valid & (lbl == 2)] = [0, 158, 115]
    return rgb


def make_fig5_emsr479_blind_spatial_map() -> bool:
    """Fig 5: Held-out spatial case study tile EMSR479-2-124 reproduced with M1 seed 42."""
    ckpt_p = CKPT_DIR / "M1_Dual_AlignOFF_JitterOFF_seed42.pt"
    norm_p = ROOT / "results" / "full_benchmark" / "normalizer_s2_s1post.json"
    tile_dir = ROOT / "data" / "geoid_clean" / "geoid-flood" / "EMSR479-2"
    if not (ckpt_p.exists() and norm_p.exists() and tile_dir.exists()):
        print("Skipping Fig 5 (requires local M1 seed-42 checkpoint, normalizer, and EMSR479-2-124 GeoTIFFs).")
        return False

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    norm = ChannelNormalizer.from_dict(json.loads(norm_p.read_text(encoding="utf-8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(ckpt["model"], base_ch=int(ckpt["base_ch"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Match blind evaluation loader settings exactly (require_common_pre=True)
    tile = load_geoid_tile(
        ROOT / "data" / "geoid_clean",
        "geoid-flood",
        "EMSR479-2-124",
        use_pre_sar=False,
        require_common_pre=True,
    )
    lbl = tile["label"]
    valid = lbl != 255
    valid[:8, :] = valid[-8:, :] = valid[:, :8] = valid[:, -8:] = False

    vec = [v for v in get_direction_vectors(6.0) if abs(v[0] - 120.0) < 1e-6][0]
    lg0, _ = predict_whole_tile_stitched(model, tile, norm, device, 0.0, 0.0, align_mode="force_align_off")
    lg6, _ = predict_whole_tile_stitched(model, tile, norm, device, vec[1], vec[2], align_mode="force_align_off")
    lg_on, _ = predict_whole_tile_stitched(model, tile, norm, device, vec[1], vec[2], align_mode="force_align_on")

    md0 = compute_mechanism_metrics(lg0, lbl, margin=8, gsd_m=tile["gsd_m"], pixel_area_km2=tile["pixel_area_km2"])
    md6 = compute_mechanism_metrics(lg6, lbl, margin=8, gsd_m=tile["gsd_m"], pixel_area_km2=tile["pixel_area_km2"])
    mdon = compute_mechanism_metrics(lg_on, lbl, margin=8, gsd_m=tile["gsd_m"], pixel_area_km2=tile["pixel_area_km2"])

    # Check full-tile pixel counts and areas against the archived direction-level table
    published = pd.read_csv(SP_DIR / "mechanism_per_tile_dir.csv")
    for mode, sh, deg, metrics in [
        ("force_align_off", 0, 0, md0),
        ("force_align_off", 6, 120, md6),
        ("force_align_on", 6, 120, mdon),
    ]:
        row = published[
            (published.model == ckpt["model"])
            & (published.seed == ckpt["seed"])
            & (published.tile_key == "EMSR479-2-124")
            & (published.shift_px == sh)
            & (published.dir_deg == deg)
            & (published.align_mode == mode)
        ]
        if len(row) != 1:
            raise ValueError(f"Expected 1 archived row for {mode} shift={sh}, found {len(row)}")
        r0 = row.iloc[0]
        for col in ("valid_px", "perm_fp_px", "bg_fp_px", "fn_px"):
            if int(r0[col]) != int(metrics[col]):
                raise ValueError(f"Case-map pixel count mismatch on {col} for {mode} shift={sh}: {metrics[col]} != {r0[col]}")
        for col in ("Gross_Error_km2", "Net_Abs_Error_km2"):
            if abs(float(r0[col]) - float(metrics[col])) > 1e-9:
                raise ValueError(f"Case-map area mismatch on {col} for {mode} shift={sh}: {metrics[col]} != {r0[col]}")

    # 520x520 crop (5.2 km x 5.2 km) capturing river shoreline ribbon + adjacent floodplain omission
    y0, x0, win = 16, 190, 520
    sl = (slice(y0, y0 + win), slice(x0, x0 + win))
    lbl_c, val_c = lbl[sl], valid[sl]

    panels = [
        (
            _encode_reference_map(lbl_c, val_c),
            f"a  Reference (EMSR479-2-124)\nPerm: {int((valid & (lbl == 1)).sum()):,} | Flood: {md0['true_flood_px']:,}\n(full-tile valid pixels)",
        ),
        (
            _encode_error_map(lg0.argmax(axis=0)[sl], lbl_c, val_c),
            f"b  0 px (No-Warp)\nPerm FP: {md0['perm_fp_px']:,} | FN: {md0['fn_px']:,}\nGross {md0['Gross_Error_km2']:.3f} | Net {md0['Net_Abs_Error_km2']:.3f} km²",
        ),
        (
            _encode_error_map(lg6.argmax(axis=0)[sl], lbl_c, val_c),
            f"c  6 px (No-Warp, 120°)\nPerm FP: {md6['perm_fp_px']:,} | FN: {md6['fn_px']:,}\nGross {md6['Gross_Error_km2']:.3f} | Net {md6['Net_Abs_Error_km2']:.3f} km²",
        ),
        (
            _encode_error_map(lg_on.argmax(axis=0)[sl], lbl_c, val_c),
            f"d  6 px (Est-Warp, 120°)\nPerm FP: {mdon['perm_fp_px']:,} | FN: {mdon['fn_px']:,}\nGross {mdon['Gross_Error_km2']:.3f} | Net {mdon['Net_Abs_Error_km2']:.3f} km²",
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.65), gridspec_kw={"wspace": 0.09})
    for idx, (ax, (img, title)) in enumerate(zip(axes, panels)):
        # interpolation="none" embeds exact native 520x520 raster XObjects in PDF backend
        ax.imshow(img, interpolation="none")
        ax.set_title(title, fontsize=8.8, pad=6, linespacing=1.25)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#444444")
            sp.set_linewidth(0.75)
        if idx == 0:
            ax.plot([win - 135, win - 35], [win - 28, win - 28], color="black", linewidth=2.6)
            ax.text(win - 85, win - 42, "1 km", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="black")

    legend_items = [
        mpatches.Patch(color="#4C78A8", label="Ref. permanent water (a)"),
        mpatches.Patch(color="#D6E4F2", label="Ref. permanent water predicted as non-flood (b–d)"),
        mpatches.Patch(color="#009E73", label="Ref. flood (a) / correctly mapped flood (b–d)"),
        mpatches.Patch(color="#D55E00", label="Perm.-water FP (shoreline)"),
        mpatches.Patch(color="#E69F00", label="Background FP"),
        mpatches.Patch(color="#7B3294", label="Flood omission (FN)"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.6,
        columnspacing=1.2,
        handletextpad=0.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    _save(fig, "fig5_emsr479_blind_spatial_map", dpi=400)
    return True


def make_fig6_temporal_and_sen1(stats_data: dict) -> None:
    """Fig 6: (a) Pure-2026 temporal holdout (4 EMSRs); (b) External Sen1Floods11 dot-and-SD transfer plot."""
    tp_cm = pd.DataFrame(stats_data["temporal_2026"]["component_means"])
    sen_df = pd.read_csv(SP_DIR / "sen1floods11_total_water_appendix.csv")
    sen_df["m"] = sen_df["model"].str.split("_").str[0]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(9.9, 4.45),
        gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.29},
    )

    # Panel a: Pure-2026 temporal holdout
    tp_specs = [
        ("M1", "force_align_off", "M1 No-Warp"),
        ("M1", "force_align_on", "M1 Est-Warp"),
        ("M2", "model_default", "M2 Align-ON"),
        ("M3", "model_default", "M3 Jitter-ON"),
        ("M4", "model_default", "M4 Align+Jit"),
        ("M6", "model_default", "M6 ResNet-34"),
        ("M5", "model_default", "M5 BiTemp-SAR"),
        ("M0", "model_default", "M0 Post-SAR"),
    ]
    ys = np.arange(len(tp_specs))
    for i, (m, am, lbl) in enumerate(tp_specs):
        v0 = float(tp_cm[(tp_cm["m"] == m) & (tp_cm["align_mode"] == am) & (tp_cm["shift_px"] == 0.0)]["Perm_FP_km2"].iloc[0])
        v6 = float(tp_cm[(tp_cm["m"] == m) & (tp_cm["align_mode"] == am) & (tp_cm["shift_px"] == 6.0)]["Perm_FP_km2"].iloc[0])
        delta = v6 - v0
        col = C_VERMILION if delta > 0.10 else (C_SLATE if m in ("M0", "M5") else C_TEAL_MID)
        if abs(delta) > 1e-4:
            ax1.plot([v0, v6], [i, i], color=col, linewidth=2.3, zorder=3)
        ax1.scatter(v0, i, s=52, facecolors="white", edgecolors=C_NAVY, linewidths=1.6, zorder=5)
        ax1.scatter(v6, i, s=54, color=col, edgecolor="white", linewidth=0.6, zorder=6)
        tag = f"{delta:+.2f}" if abs(delta) > 0.01 else (f"{delta:+.3f}" if abs(delta) > 1e-4 else "0.00")
        ax1.text(
            max(v0, v6) + 0.025,
            i,
            tag,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if delta > 0.10 else "normal",
            color="#222222",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([t[2] for t in tp_specs], fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.16, 0.96)
    ax1.set_xlabel(r"Component Mean $\mathrm{FP}_{\mathrm{perm}}$ ($\mathrm{km}^2$, 3-seed mean)")
    ax1.set_title("a   Feb–Apr 2026 holdout (EMSR866/868/870/871)", loc="left", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.55, zorder=0)
    leg_a = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_NAVY, markeredgewidth=1.5, markersize=6.2, label="0 px (native)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VERMILION, markersize=6.6, label="6 px (unaligned)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL_MID, markersize=6.6, label="6 px (aligned)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markersize=6.6, label="6 px (SAR-only)"),
    ]
    ax1.legend(handles=leg_a, loc="upper right", bbox_to_anchor=(0.99, 0.88), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    # Panel b: External Sen1Floods11 total-water IoU (mean +/- SD and individual seeds)
    n_valid = sen_df["n_valid_tiles"].unique()
    if len(n_valid) != 1:
        raise ValueError("External rows do not share a scoring footprint")
    n_iou = sen_df["n_iou_tiles"]

    sen_models = ["M0", "M1", "M2", "M3", "M4", "M6"]
    sen_labels = ["M0\nSAR", "M1\nNo-Warp", "M2\nAlign-ON", "M3\nJitter", "M4\nAl.+Jit", "M6\nResNet"]
    xs = np.arange(len(sen_models))
    dx = 0.16

    for i, m in enumerate(sen_models):
        g0 = sen_df[(sen_df["m"] == m) & (sen_df["shift_px"] == 0.0)]["TotalWater_IoU"].to_numpy()
        g6 = sen_df[(sen_df["m"] == m) & (sen_df["shift_px"] == 6.0)]["TotalWater_IoU"].to_numpy()
        m0, sd0 = float(g0.mean()), float(g0.std(ddof=1))
        m6, sd6 = float(g6.mean()), float(g6.std(ddof=1))
        diou = m6 - m0
        col6 = C_VERMILION if diou < -0.01 else (C_SLATE if m == "M0" else C_TEAL_MID)
        mk6 = "s" if m == "M0" else "D"

        # Subtle connecting line between 0 px and 6 px mean
        ax2.plot([i - dx, i + dx], [m0, m6], color=col6, linewidth=1.4, alpha=0.8, zorder=2)

        # 0 px mean ± SD + individual seeds
        ax2.errorbar(
            i - dx,
            m0,
            yerr=sd0,
            fmt="o",
            color=C_NAVY,
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=6.2,
            elinewidth=1.25,
            capsize=3.0,
            zorder=4,
        )
        ax2.scatter(np.full(len(g0), i - dx), g0, s=16, color=C_NAVY, alpha=0.55, zorder=3)

        # 6 px mean ± SD + individual seeds
        ax2.errorbar(
            i + dx,
            m6,
            yerr=sd6,
            fmt=mk6,
            color=col6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=6.4,
            elinewidth=1.25,
            capsize=3.0,
            zorder=5,
        )
        ax2.scatter(np.full(len(g6), i + dx), g6, s=16, color=col6, alpha=0.55, zorder=3)

        top_y = max(m0 + sd0, m6 + sd6, float(g0.max()), float(g6.max())) + 0.008
        if abs(diou) < 1e-6:
            d_txt = "0.000"
        elif abs(diou) < 0.001:
            d_txt = f"−{abs(diou):.4f}" if diou < 0 else f"+{diou:.4f}"
        else:
            d_txt = f"−{abs(diou):.3f}" if diou < 0 else f"+{diou:.3f}"
        ax2.text(
            i,
            top_y,
            d_txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if diou < -0.01 else "normal",
            color="#901B1B" if diou < -0.01 else "#222222",
        )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(sen_labels, fontsize=8.4)
    ax2.set_xlim(-0.55, len(sen_models) - 0.45)
    ax2.set_ylim(0.285, 0.485)
    ax2.set_ylabel("Total-Water IoU (mean ± SD; individual seeds)")
    ax2.set_title(f"b   Sen1Floods11 ({n_valid[0]} valid; {n_iou.min()}–{n_iou.max()} IoU chips)", loc="left", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_NAVY, markeredgewidth=1.5, markersize=5.8, label="0 px (native)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_VERMILION, markersize=6.0, label="6 px (unaligned)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_TEAL_MID, markersize=6.0, label="6 px (aligned)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=C_SLATE, markersize=5.8, label="6 px (M0 SAR-only)"),
    ]
    ax2.legend(handles=leg_b, loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3, columnspacing=0.9, handletextpad=0.4)
    _save(fig, "fig6_temporal_and_sen1_transfer")


def main() -> None:
    stats_data = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    sp_snap = pd.read_csv(SP_DIR / "mechanism_per_snapshot.csv")
    make_fig1_mechanism_pipeline()
    make_fig2_component_contrasts(sp_snap)
    make_fig3_shoreline_enrichment(stats_data)
    make_fig4_snapshot_cancellation(sp_snap, stats_data)
    fig5_ok = make_fig5_emsr479_blind_spatial_map()
    make_fig6_temporal_and_sen1(stats_data)
    if fig5_ok:
        print("Generated 6/6 manuscript figures successfully.")
    else:
        print("Generated 5/6 manuscript figures (Figures 1-4 and 6; Fig. 5 skipped without local case inputs).")


if __name__ == "__main__":
    main()
