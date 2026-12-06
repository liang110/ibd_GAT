"""Generate publication-grade manuscript figures (Figures 1-6) and
Supplementary Figures 1-5 directly from repository CSVs.

Guarantees:
- Minimum text font size >= 6.5 pt across all 11 vector figures (Figures 1-6 and S1-S5).
- Zero cross-table drift: Figure 6 and Supplementary Figure 5a use the single-stream
  minibatch_topology_* and scope_weight_platt_* CSVs anchored to primary GATv2.
- Figure 1: Explicit 'med. mass', Z_{s,r}^{train}, 'Depth · Abx status' in Panel (P),
  omega in origin-pair AUROC, clear 100% CLR · MI XGBoost & 20%-val. Platt paths,
  |rho| > 0 Spearman edges, 45 within · 100 cross Jaccard, and matched Minibatch
  Scalar vs +8D Taxon-Embedding graph-input tier.
- Figure 2d: Explicitly annotates 'HMP2 known-age: n = 124 (6 IBD unrec.)'.
- Figure 6a: Contrasts Primary Scalar-Node Minibatch GATv2 vs Matched Minibatch
  +8D Taxon-Identity Embedding GATv2 under identical optimization schedules.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

SKILL_SCRIPTS = Path(r"C:\Users\12142\.gemini\config\skills\nature-figure\scripts")
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
GH_RESULTS = REPO_ROOT / "results"
ROUTE_B_DIR = Path(
    r"C:\Users\12142\.gemini\antigravity\brain\e1d19ef0-dac8-493a-8c01-30668818dadc\scratch\route_b_results"
)
OUT_DIR = REPO_ROOT / "figures"
QA_DIR = REPO_ROOT / "figures" / "qa_reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8.1,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

INK = "#1E293B"
MUTED = "#526071"
BLUE = "#2B6C94"
BLUE_MID = "#4C8CB4"
BLUE_FILL = "#EEF6FB"
TEAL = "#2A847D"
TEAL_MID = "#4AA39C"
TEAL_FILL = "#EDF7F6"
ORANGE = "#B26430"
ORANGE_MID = "#C97D45"
ORANGE_FILL = "#FCF5EB"
PURPLE = "#6F5096"
PURPLE_MID = "#947AB3"
PURPLE_FILL = "#F6F1FB"
GREEN = "#36735B"
GREEN_MID = "#5B957E"
GREEN_FILL = "#F0F8F4"
RED_MUTED = "#B45454"
GRAY = "#64748B"
GRAY_LIGHT = "#CBD5E1"
GRAY_BG = "#F8FAFC"


def save_figure(
    fig: plt.Figure,
    stem: str,
    *,
    main_fig: bool = True,
    tight: bool = True,
    alignment_kwargs: dict | None = None,
) -> None:
    fig.canvas.draw()
    akw = alignment_kwargs or {}
    require_matplotlib_panel_alignment(
        fig,
        json_out=QA_DIR / f"{stem}.alignment.json",
        overlay_svg=QA_DIR / f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        **akw,
    )
    save_kw = {"bbox_inches": "tight", "pad_inches": 0.04} if tight else {}
    fig.savefig(OUT_DIR / f"{stem}.pdf", **save_kw)
    fig.savefig(OUT_DIR / f"{stem}.svg", **save_kw)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, **save_kw)
    if main_fig:
        fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, **save_kw)
    plt.close(fig)
    print(f"SAVED & ALIGNMENT-VERIFIED {stem}")


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=INK, length=3.0)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


# ===========================================================================
# FIGURE 1 — Native 183 mm (7.20 in) protocol schematic (all fonts >= 6.5 pt)
# ===========================================================================
def build_figure1() -> None:
    W, H = 720.0, 488.0
    fig = plt.figure(figsize=(7.20, 4.88), dpi=300)
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def sy(y_td: float) -> float:
        return H - y_td

    def rbox(x, y_td, w, h, fill="#FFFFFF", edge=GRAY_LIGHT, lw=0.95, rad=3.5, zorder=2, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x, sy(y_td + h)),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rad}",
                facecolor=fill,
                edgecolor=edge,
                linewidth=lw,
                linestyle=ls,
                zorder=zorder,
            )
        )

    def arr(x1, y1_td, x2, y2_td, color=GRAY, lw=1.05, ls="-", zorder=4):
        ax.add_patch(
            FancyArrowPatch(
                (x1, sy(y1_td)),
                (x2, sy(y2_td)),
                arrowstyle="-|>,head_length=4.2,head_width=2.7",
                linewidth=lw,
                linestyle=ls,
                color=color,
                zorder=zorder,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def txt(x, y_td, s, size=6.6, color=INK, weight="normal", ha="center", va="center", zorder=6):
        assert size >= 6.5, f"Font size {size} < 6.5 pt for '{s}'"
        ax.text(x, sy(y_td), s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=zorder)

    # Top-tier headers
    txt(52, 15, "Cohorts", size=7.6, weight="bold", color=INK)
    txt(166, 15, "(1) Harmonization", size=7.5, weight="bold", color=GREEN)
    txt(348, 15, "(2) Source-only fitting", size=7.5, weight="bold", color=BLUE)
    txt(595, 15, "(3) Target evaluation & decomposition", size=7.4, weight="bold", color=PURPLE)

    # --- Col 0: Cohorts ---
    rbox(5, 28, 94, 250, fill=GRAY_BG, edge=GRAY_LIGHT)
    rbox(10, 38, 84, 98, fill=BLUE_FILL, edge=BLUE_MID)
    txt(52, 52, "HMP2", size=7.3, weight="bold", color=BLUE)
    txt(52, 70, "1,638 → 1,626", size=6.6, color=INK)
    txt(52, 86, "eligible profiles", size=6.5, color=MUTED)
    txt(52, 103, "130 participants", size=6.5, color=INK)
    txt(52, 120, "5 US centres", size=6.5, color=MUTED)

    rbox(10, 146, 84, 98, fill=PURPLE_FILL, edge=PURPLE_MID)
    txt(52, 160, "Franzosa", size=7.3, weight="bold", color=PURPLE)
    txt(52, 178, "220 profiles", size=6.6, color=INK)
    txt(52, 194, "PRISM 155 · NL 65", size=6.5, color=MUTED)
    txt(52, 211, "220 participants", size=6.5, color=INK)
    txt(52, 228, "US & NL adults", size=6.5, color=MUTED)
    txt(52, 263, "IBD vs non-IBD", size=6.5, color=MUTED)

    # --- Col (1): Shared taxa & closure ---
    rbox(110, 28, 112, 250, fill=GREEN_FILL, edge=GREEN_MID)
    ax.add_patch(Circle((150.5, sy(67)), 26.5, facecolor="#DCEFF9", edgecolor=BLUE_MID, lw=0.85, alpha=0.85, zorder=3))
    ax.add_patch(Circle((181.5, sy(67)), 26.5, facecolor="#F3E5D5", edgecolor=ORANGE_MID, lw=0.85, alpha=0.85, zorder=3))
    txt(139.0, 67, "578", size=6.6, color=BLUE, weight="bold")
    txt(193.0, 67, "201", size=6.6, color=ORANGE, weight="bold")
    txt(166.0, 67, "126", size=6.7, color=INK, weight="bold")
    txt(166, 104, "Shared species U", size=6.6, weight="bold", color=INK)
    txt(166, 120, "93.9% / 81.8% med. mass", size=6.5, color=MUTED)
    txt(166, 136, "(published; 12 zero-mass)", size=6.5, color=MUTED)

    rbox(116, 154, 100, 112, fill="#FFFFFF", edge=GREEN_MID)
    txt(166, 170, "Sample closure", size=6.7, weight="bold", color=GREEN)
    txt(166, 191, r"$\tilde{\mathbf{x}} = \mathbf{x} / \Sigma \mathbf{x}$", size=7.8, color=INK)
    txt(166, 212, "Over 126 species (U)", size=6.5, color=MUTED)
    txt(166, 230, "Before splitting", size=6.5, weight="bold", color=GREEN)
    txt(166, 248, "1,846 profiles", size=6.5, color=MUTED)

    arr(99, 150, 110, 150)

    # --- Col (2): Source-only fitting ---
    rbox(232, 28, 232, 250, fill=GRAY_BG, edge=GRAY_LIGHT)

    rbox(239, 38, 68, 70, fill="#FFFFFF", edge=GRAY_LIGHT)
    txt(273, 52, "Group split", size=6.6, weight="bold", color=INK)
    txt(273, 70, "r = 1, …, 10", size=6.5, color=INK)
    txt(273, 88, "80% / 20% val.", size=6.5, color=MUTED)

    rbox(314, 38, 74, 70, fill="#FFFFFF", edge=BLUE_MID)
    txt(351, 52, "Source fit", size=6.6, weight="bold", color=BLUE)
    txt(351, 70, "Prev. ≥ 10%", size=6.5, color=INK)
    txt(351, 90, r"$\mathrm{CLR}_{\delta}$ · z", size=9.4, color=MUTED)

    rbox(395, 38, 62, 70, fill="#FFFFFF", edge=GREEN_MID)
    txt(426, 52, "MI select", size=6.6, weight="bold", color=GREEN)
    txt(426, 70, "d ≤ 100", size=6.5, color=INK)
    txt(426, 91, r"$\mathbf{Z}_{s,r}^{\mathrm{train}}$", size=9.4, weight="bold", color=GREEN)

    arr(222, 73, 239, 73)
    arr(307, 73, 314, 73)
    arr(388, 73, 395, 73)

    # Learners row: XGBoost (left), GATv2 (middle), EN/RF & MLP (right)
    rbox(239, 126, 70, 84, fill="#FFF8EE", edge=ORANGE, ls="--")
    txt(274, 141, "XGBoost", size=6.7, weight="bold", color=ORANGE)
    txt(274, 159, "80% 3-fold CV", size=6.5, color=INK)
    txt(274, 177, "100% CLR · MI", size=6.5, color=MUTED)
    txt(274, 194, "(+80% scope)", size=6.5, color=MUTED)

    rbox(315, 126, 72, 84, fill=BLUE_FILL, edge=BLUE_MID)
    txt(351, 141, "GATv2", size=6.9, weight="bold", color=BLUE)
    txt(351, 159, "Spearman k=8", size=6.5, color=INK)
    txt(351, 177, "batch 32", size=6.5, color=MUTED)
    txt(351, 194, "auto loops", size=6.5, color=MUTED)

    rbox(393, 126, 64, 84, fill=ORANGE_FILL, edge=ORANGE_MID)
    txt(425, 141, "EN · RF", size=6.6, weight="bold", color=INK)
    txt(425, 159, "(±unwt.)", size=6.5, color=MUTED)
    txt(425, 177, "MLP", size=6.6, weight="bold", color=INK)
    txt(425, 194, "80% split", size=6.5, color=MUTED)

    arr(273, 108, 273, 126, color=ORANGE, lw=0.95, ls="--")
    ax.plot([426, 426], [sy(108), sy(116)], color=GRAY, lw=0.95, zorder=3)
    ax.plot([351, 426], [sy(116), sy(116)], color=GRAY, lw=0.95, zorder=3)
    arr(351, 116, 351, 126)
    arr(425, 116, 425, 126)

    # External predictions bar
    rbox(239, 224, 218, 44, fill="#FFFFFF", edge=PURPLE_MID)
    txt(348, 237, "External predictions (5 models × 10 splits)", size=6.6, weight="bold", color=INK)
    txt(348, 255, "HMP2 ↔ Franzosa (+ 20%-val. Platt audit)", size=6.5, color=MUTED)
    arr(274, 210, 274, 224, color=ORANGE)
    arr(351, 210, 351, 224)
    arr(425, 210, 425, 224)

    # --- Col (3): Target-specific evaluation & decomposition ---
    rbox(474, 28, 241, 250, fill=PURPLE_FILL, edge=PURPLE_MID, lw=1.1)

    rbox(481, 38, 76, 72, fill="#FFFFFF", edge=BLUE_MID)
    txt(519, 51, "Panel (P)", size=6.6, weight="bold", color=BLUE)
    txt(519, 68, "Origin · Site", size=6.5, color=INK)
    txt(519, 84, "Age · Subtype", size=6.5, color=MUTED)
    txt(519, 100, "Depth · Abx status", size=6.5, color=MUTED)

    rbox(561, 38, 76, 72, fill="#FFFFFF", edge=GREEN_MID)
    txt(599, 52, "Rules (u, w, ρ)", size=6.6, weight="bold", color=GREEN)
    txt(599, 71, "Unit · weight", size=6.5, color=INK)
    txt(599, 90, "aggregation", size=6.5, color=MUTED)

    rbox(641, 38, 67, 72, fill="#FFFFFF", edge=PURPLE_MID)
    txt(674.5, 52, "Metrics (M)", size=6.6, weight="bold", color=PURPLE)
    txt(674.5, 71, "AUROC · AP", size=6.5, color=INK)
    txt(674.5, 90, "Brier score", size=6.5, color=MUTED)

    rbox(481, 118, 227, 44, fill="#FFFFFF", edge=PURPLE_MID)
    txt(594.5, 132, "Paired contrast ΔM(θ; m, c) over R = 10 splits", size=6.6, weight="bold", color=INK)
    txt(594.5, 150, "5,000 paired participant draws → 95% CI", size=6.5, color=MUTED)

    rbox(481, 170, 110, 98, fill="#FFFFFF", edge=BLUE, lw=1.05)
    txt(536, 185, "Origin-pair AUROC", size=6.6, weight="bold", color=BLUE)
    txt(536, 207, r"$\Delta A_{\mathrm{pooled}} = \Sigma \omega \Delta A$", size=9.4, color=INK)
    txt(536, 229, "Within vs cross-origin", size=6.5, color=MUTED)
    txt(536, 248, "+ paired 95% CIs", size=6.5, weight="bold", color=BLUE)

    rbox(598, 170, 110, 98, fill="#FFFFFF", edge=ORANGE, lw=1.05)
    txt(653, 185, "Two-stage Brier", size=6.6, weight="bold", color=ORANGE)
    txt(653, 207, r"$\Delta\mathrm{BS}_C - \Delta\mathrm{BS}_A$", size=9.4, color=INK)
    txt(653, 229, "Weight + variance", size=6.5, color=MUTED)
    txt(653, 248, "+ paired 95% CIs", size=6.5, weight="bold", color=ORANGE)

    arr(457, 246, 474, 246, color=PURPLE, lw=1.3)

    # --- Bottom tier: Matched Minibatch Scalar vs +8D Taxon-Embedding Topology ---
    ax.plot([457, 466, 466, 52], [sy(73), sy(73), sy(296), sy(296)], color=GREEN, lw=1.05, ls="--", zorder=4)
    arr(52, 296, 52, 328, color=GREEN, lw=1.05, ls="--")
    txt(262, 288, "Branches from post-MI source training matrices across all ten splits", size=6.5, weight="bold", color=GREEN)
    txt(68, 314, "Graph-input ablations: primary scalar GATv2 & matched +8D taxon-embedding control", size=6.7, weight="bold", color=INK, ha="left")

    rbox(5, 328, 710, 150, fill=GRAY_BG, edge=GRAY_LIGHT)

    rbox(14, 340, 76, 126, fill="#FFFFFF", edge=GREEN_MID)
    txt(52, 362, r"$\mathbf{Z}_{s,r}^{\mathrm{train}}$", size=9.4, weight="bold", color=GREEN)
    txt(52, 386, "Source split", size=6.5, color=INK)
    txt(52, 405, "r = 1, …, 10", size=6.5, color=MUTED)
    txt(52, 427, r"$d_{s,r}$", size=9.4, color=MUTED)
    txt(52, 447, "nodes", size=6.5, color=MUTED)

    rbox(100, 340, 110, 68, fill=GREEN_FILL, edge=GREEN_MID)
    txt(155, 356, r"Spearman $E_{s,r}$", size=9.4, weight="bold", color=GREEN)
    txt(155, 377, "Top-8 |ρ| > 0", size=6.5, color=INK)
    txt(155, 394, "Directed graph", size=6.5, color=MUTED)

    rbox(100, 416, 110, 50, fill="#FFFFFF", edge=TEAL_MID)
    txt(155, 432, "Taxon Jaccard", size=6.6, weight="bold", color=TEAL)
    txt(155, 450, "45 within · 100 cross", size=6.5, color=MUTED)
    arr(155, 408, 155, 416, color=TEAL)

    rbox(222, 338, 244, 130, fill="#FFFFFF", edge=GRAY_LIGHT)
    txt(344, 351, "Graph topology intervention (matched splits)", size=6.5, weight="bold", color=MUTED)

    rbox(229, 364, 73, 94, fill=BLUE_FILL, edge=BLUE_MID)
    txt(265.5, 379, "Real", size=6.8, weight="bold", color=BLUE)
    txt(265.5, 402, r"$E_{s,r}$", size=9.4, color=INK)
    txt(265.5, 424, "Directed top-8", size=6.5, color=MUTED)
    txt(265.5, 442, "Spearman", size=6.5, color=MUTED)

    rbox(308, 364, 73, 94, fill=ORANGE_FILL, edge=ORANGE_MID)
    txt(344.5, 379, "Rewired", size=6.8, weight="bold", color=ORANGE)
    txt(344.5, 402, "5-rewire ens.", size=6.5, color=INK)
    txt(344.5, 422, "& single rewired", size=6.5, color=MUTED)
    txt(344.5, 442, "deg.-swap graph", size=6.5, color=MUTED)

    rbox(387, 364, 72, 94, fill=GRAY_BG, edge=GRAY)
    txt(423, 379, "Identity", size=6.8, weight="bold", color=GRAY)
    txt(423, 402, r"$E_I$", size=9.4, color=INK)
    txt(423, 424, "Self-loops", size=6.5, color=MUTED)
    txt(423, 442, "only", size=6.5, color=MUTED)

    rbox(478, 340, 96, 126, fill=BLUE_FILL, edge=BLUE_MID)
    txt(526, 358, "GATv2", size=7.0, weight="bold", color=BLUE)
    txt(526, 379, "Minibatch (32)", size=6.5, weight="bold", color=INK)
    txt(526, 398, "auto loops", size=6.5, color=MUTED)
    txt(526, 420, "Scalar nodes", size=6.5, color=INK)
    txt(526, 440, "vs +8D emb.", size=6.5, weight="bold", color=ORANGE)

    rbox(586, 340, 120, 126, fill=PURPLE_FILL, edge=PURPLE_MID)
    txt(646, 356, "Paired ΔAUROC", size=6.7, weight="bold", color=PURPLE)
    rbox(594, 370, 104, 24, fill="#FFFFFF", edge=PURPLE_MID, lw=0.8)
    txt(646, 382, "Real − Rewired", size=6.5, weight="bold", color=INK)
    rbox(594, 400, 104, 24, fill="#FFFFFF", edge=PURPLE_MID, lw=0.8)
    txt(646, 412, "Real − Identity", size=6.5, weight="bold", color=INK)
    txt(646, 436, "5,000-draw 95% CI", size=6.5, color=INK)
    txt(646, 453, "& split SD (R = 10)", size=6.5, color=MUTED)

    arr(90, 374, 100, 374)
    arr(210, 374, 222, 374)
    arr(466, 403, 478, 403)
    arr(574, 403, 586, 403)

    save_figure(fig, "Figure1", main_fig=True, tight=False)


# ===========================================================================
# FIGURE 2 — Harmonization, complete pipeline, retained mass & cohort strata
# ===========================================================================
def build_figure2() -> None:
    df_mass = pd.read_csv(GH_RESULTS / "source_data/Figure2_retained_abundance_mass.csv")

    fig = plt.figure(figsize=(7.20, 5.25), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.11, right=0.98, top=0.93, bottom=0.09, wspace=0.30, hspace=0.38
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    ax_a.set_title("(a) Input scales, exclusions and preparation", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)

    ax_a.add_patch(FancyBboxPatch((0, 70), 50, 23, boxstyle="round,pad=0,rounding_size=2", fc=BLUE_FILL, ec=BLUE_MID, lw=0.85))
    ax_a.text(3, 84.5, "HMP2 (0–100%)", fontsize=6.7, fontweight="bold", color=BLUE)
    ax_a.text(3, 74.0, "MetaPhlAn3 species", fontsize=6.5, color=INK)

    ax_a.add_patch(FancyBboxPatch((0, 43), 50, 23, boxstyle="round,pad=0,rounding_size=2", fc=PURPLE_FILL, ec=PURPLE_MID, lw=0.85))
    ax_a.text(3, 57.5, "Franzosa (0–1)", fontsize=6.7, fontweight="bold", color=PURPLE)
    ax_a.text(3, 47.0, "MetaPhlAn2 species", fontsize=6.5, color=INK)

    ax_a.add_patch(FancyBboxPatch((52, 43), 48, 50, boxstyle="round,pad=0,rounding_size=2.5", fc=GRAY_BG, ec=BLUE_MID, lw=0.85))
    ax_a.text(76.0, 86, "Zero-mass excl.", fontsize=6.6, fontweight="bold", color=INK, ha="center")
    ax_a.text(77, 74, "HMP2", fontsize=6.5, fontweight="bold", color=BLUE, ha="center")
    ax_a.text(92, 74, "Franz.", fontsize=6.5, fontweight="bold", color=PURPLE, ha="center")
    ax_a.text(54, 62, "Raw", fontsize=6.5, color=INK)
    ax_a.text(77, 62, "11", fontsize=6.8, fontweight="bold", color=INK, ha="center")
    ax_a.text(92, 62, "0", fontsize=6.8, fontweight="bold", color=INK, ha="center")
    ax_a.text(54, 49, "Shared", fontsize=6.5, color=INK)
    ax_a.text(77, 49, "12", fontsize=6.8, fontweight="bold", color=RED_MUTED, ha="center")
    ax_a.text(92, 49, "0", fontsize=6.8, fontweight="bold", color=INK, ha="center")

    steps = [
        ("Closure", r"$\tilde{\mathbf{x}}$ (U)", GREEN_FILL, GREEN_MID, False),
        ("Split", "80% grp.", ORANGE_FILL, ORANGE_MID, True),
        ("Prev.", r"$\mathrm{CLR}_{\delta}$", BLUE_FILL, BLUE_MID, False),
        ("z & MI", "d ≤ 100", PURPLE_FILL, PURPLE_MID, False),
    ]
    bw, gap = 22.0, 3.8
    for idx, (l1, l2, fc, ec, is_b) in enumerate(steps):
        x0 = idx * (bw + gap)
        ax_a.add_patch(FancyBboxPatch((x0, 3), bw, 33, boxstyle="round,pad=0,rounding_size=2.0", fc=fc, ec=ec, lw=0.85))
        ax_a.text(x0 + bw / 2, 25.5, l1, fontsize=6.5, color=INK, ha="center", va="center", fontweight="bold" if is_b else "normal")
        f2 = 9.4 if "_" in l2 else (7.6 if "$" in l2 else 6.5)
        ax_a.text(x0 + bw / 2, 12.5, l2, fontsize=f2, color=INK, ha="center", va="center", fontweight="bold" if is_b else "normal")
        if idx < len(steps) - 1:
            ax_a.annotate(
                "", xy=(x0 + bw + gap - 0.3, 19.5), xytext=(x0 + bw + 0.3, 19.5),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color=GRAY, lw=0.85),
            )

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.axis("off")
    ax_b.set_title("(b) Shared species registry intersection", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)

    ax_b.add_patch(FancyBboxPatch((0, 56), 46, 35, boxstyle="round,pad=0,rounding_size=2.5", fc=BLUE_FILL, ec=BLUE_MID, lw=0.9))
    ax_b.text(3, 80, "HMP2 registry", fontsize=6.8, fontweight="bold", color=BLUE)
    ax_b.text(3, 65, "578 species", fontsize=6.5, color=INK)

    ax_b.add_patch(FancyBboxPatch((0, 9), 46, 38, boxstyle="round,pad=0,rounding_size=2.5", fc=PURPLE_FILL, ec=PURPLE_MID, lw=0.9))
    ax_b.text(3, 36, "Franzosa registry", fontsize=6.8, fontweight="bold", color=PURPLE)
    ax_b.text(3, 24, "209 → 201 rows", fontsize=6.5, color=INK)
    ax_b.text(3, 13.5, "(8 metadata excl.)", fontsize=6.5, color=MUTED)

    ax_b.add_patch(FancyBboxPatch((54, 10), 45, 80, boxstyle="round,pad=0,rounding_size=3.0", fc=GREEN_FILL, ec=GREEN_MID, lw=1.0))
    ax_b.text(76.5, 73, "126", fontsize=13.5, fontweight="bold", color=GREEN, ha="center")
    ax_b.text(76.5, 57, "shared species (U)", fontsize=6.6, fontweight="bold", color=INK, ha="center")
    ax_b.text(76.5, 42, "Across 20 source fits:", fontsize=6.5, fontweight="bold", color=MUTED, ha="center")
    ax_b.text(76.5, 30, "74–78 HMP2 · 97–100 Fr.", fontsize=6.5, color=MUTED, ha="center")
    ax_b.text(76.5, 18, "60 taxa · 46 edges (20/20)", fontsize=6.5, fontweight="bold", color=TEAL, ha="center")

    ax_b.plot([46, 50.5, 50.5, 46], [73, 73, 28, 28], color=GRAY, lw=0.95)
    ax_b.annotate("", xy=(54, 50), xytext=(50.5, 50), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color=GRAY, lw=0.95))

    ax_c = fig.add_subplot(gs[1, 0])
    style_axes(ax_c, grid_axis="none")
    ax_c.set_title("(c) Pre-closure abundance mass retained", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)

    groups_c = [
        ("HMP2 IBD\n(1,199)", df_mass[(df_mass["cohort_label"] == "HMP2") & (df_mass["outcome_ibd"] == 1)]["retained_fraction"].to_numpy() * 100.0, BLUE),
        ("HMP2 ctrl\n(427)", df_mass[(df_mass["cohort_label"] == "HMP2") & (df_mass["outcome_ibd"] == 0)]["retained_fraction"].to_numpy() * 100.0, BLUE_MID),
        ("PRISM\n(155)", df_mass[(df_mass["cohort_label"] == "Franzosa") & (df_mass["origin"] == "discovery")]["retained_fraction"].to_numpy() * 100.0, PURPLE),
        ("Netherlands\n(65)", df_mass[(df_mass["cohort_label"] == "Franzosa") & (df_mass["origin"] == "validation")]["retained_fraction"].to_numpy() * 100.0, TEAL),
    ]
    yc = np.arange(len(groups_c))[::-1]
    for yi, (lbl, vals, col) in zip(yc, groups_c):
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        w_lo, w_hi = np.percentile(vals, 5), np.percentile(vals, 95)
        ax_c.hlines(yi, w_lo, w_hi, color=col, lw=1.05, zorder=2)
        ax_c.add_patch(Rectangle((q25, yi - 0.22), q75 - q25, 0.44, facecolor=col, alpha=0.28, edgecolor=col, lw=1.0, zorder=3))
        ax_c.vlines(med, yi - 0.24, yi + 0.24, color=INK, lw=1.5, zorder=4)
        ax_c.text(101.2, yi, f"med. {med:.1f}%", ha="left", va="center", fontsize=6.5, fontweight="bold", color=INK)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([g[0] for g in groups_c], fontsize=6.6)
    ax_c.set_xlabel("Retained microbial abundance (%)")
    ax_c.set_xlim(46, 125)
    ax_c.set_xticks([50, 60, 70, 80, 90, 100])
    ax_c.set_ylim(-0.6, 3.6)

    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="y")
    ax_d.set_title("(d) Recruitment & known-age strata", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    x = np.arange(4)
    ctrl = np.array([34, 22, 14, 13])
    ibd = np.array([121, 43, 52, 45])
    ax_d.bar(x, ctrl, width=0.52, color="#AED0E5", edgecolor="white", linewidth=0.8, label="Non-IBD", zorder=3)
    ax_d.bar(x, ibd, bottom=ctrl, width=0.52, color=BLUE, edgecolor="white", linewidth=0.8, label="IBD", zorder=3)
    for xi, c, d in zip(x, ctrl, ibd):
        ax_d.text(xi, c / 2, str(c), ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=4)
        ax_d.text(xi, c + d / 2, str(d), ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=4)
        pct = 100.0 * d / (c + d)
        ax_d.text(xi, c + d + 4, f"{pct:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=BLUE)
    ax_d.text(2.5, 110, "HMP2 known-age:\nn = 124 (6 IBD unrec.)", ha="center", va="center", fontsize=6.5, color=MUTED, bbox=dict(boxstyle="round,pad=0.2", fc=GRAY_BG, ec=GRAY_LIGHT, lw=0.6))
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(["PRISM\n(155)", "NL\n(65)", "HMP2 ≥18y\n(66)", "HMP2 <18y\n(58)"], fontsize=6.5)
    ax_d.set_ylabel("Participants")
    ax_d.set_yticks([0, 50, 100, 150])
    ax_d.set_ylim(0, 188)
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.legend(loc="upper right", fontsize=6.5, ncol=2, columnspacing=0.8, handletextpad=0.4)

    save_figure(fig, "Figure2", main_fig=True)


# ===========================================================================
# FIGURE 3 — Synthetic hygiene + known-truth validation
# ===========================================================================
def build_figure3() -> None:
    df_leak = pd.read_csv(GH_RESULTS / "source_data/Figure3_repeated_leakage.csv", keep_default_na=False)
    df_ctrl = pd.read_csv(GH_RESULTS / "source_data/Figure3_synthetic_controls.csv", keep_default_na=False)
    df_dec = pd.read_csv(GH_RESULTS / "source_data/Figure3_decomposition_validation.csv")

    df_leak["group_split_roc_auc"] = df_leak["group_split_roc_auc"].astype(float)
    df_leak["random_split_roc_auc"] = df_leak["random_split_roc_auc"].astype(float)
    df_leak["random_split_subject_overlap"] = df_leak["random_split_subject_overlap"].astype(float)
    df_leak["group_split_subject_overlap"] = df_leak["group_split_subject_overlap"].astype(float)
    df_ctrl["target_roc_auc"] = df_ctrl["target_roc_auc"].astype(float)
    df_ctrl["n_disease_features_recovered"] = df_ctrl["n_disease_features_recovered"].astype(float)
    df_ctrl["acceptance_pass"] = df_ctrl["acceptance_pass"].astype(str).str.lower() == "true"

    assert len(df_dec) == 10 and df_dec["d1_passed"].all() and df_dec["d2_passed"].all() and df_dec["d3_passed"].all()

    fig = plt.figure(figsize=(7.20, 6.30), dpi=300)
    gs = gridspec.GridSpec(
        3, 2, figure=fig, left=0.11, right=0.97, top=0.94, bottom=0.08, wspace=0.32, hspace=0.46
    )
    jit10 = np.linspace(-0.15, 0.15, 10)

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    ax_a.set_title("(a) 1-NN repeat-sampling leakage", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    y_rec = df_leak["random_split_roc_auc"].to_numpy()
    y_grp = df_leak["group_split_roc_auc"].to_numpy()
    ax_a.axhline(0.50, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    ax_a.scatter(0 + jit10, y_rec, s=17, color=RED_MUTED, alpha=0.9, edgecolors="white", lw=0.35, zorder=3)
    ax_a.scatter(1 + jit10, y_grp, s=17, color=BLUE, alpha=0.9, edgecolors="white", lw=0.35, zorder=3)
    ax_a.hlines(y_rec.mean(), -0.24, 0.24, color=INK, lw=1.4, zorder=4)
    ax_a.hlines(y_grp.mean(), 0.76, 1.24, color=INK, lw=1.4, zorder=4)
    ax_a.text(0, 0.33, f"mean {y_rec.mean():.3f}", ha="center", va="center", fontsize=6.5, color=RED_MUTED, fontweight="bold")
    ax_a.text(1, 0.33, f"mean {y_grp.mean():.3f}", ha="center", va="center", fontsize=6.5, color=BLUE, fontweight="bold")
    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(["Record-level split", "Participant-grouped"], fontsize=6.6)
    ax_a.set_ylabel("Null-label AUROC")
    ax_a.set_ylim(0.26, 1.05)
    ax_a.set_xlim(-0.48, 1.48)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="none")
    ax_b.set_title("(b) Partition participant overlap", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    o_rec = df_leak["random_split_subject_overlap"].to_numpy()
    o_grp = df_leak["group_split_subject_overlap"].to_numpy()
    ax_b.scatter(0 + jit10, o_rec, s=17, color=RED_MUTED, alpha=0.9, edgecolors="white", lw=0.35, zorder=3)
    ax_b.scatter(1 + jit10, o_grp, s=17, color=BLUE, alpha=0.9, edgecolors="white", lw=0.35, zorder=3)
    ax_b.hlines(o_rec.mean(), -0.24, 0.24, color=INK, lw=1.4, zorder=4)
    ax_b.text(0, 53.5, f"mean {o_rec.mean():.1f}", ha="center", va="center", fontsize=6.5, color=RED_MUTED, fontweight="bold")
    ax_b.text(1, 9.0, "Zero overlap (10/10)", ha="center", va="center", fontsize=6.5, color=BLUE, fontweight="bold")
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Record-level split", "Participant-grouped"], fontsize=6.6)
    ax_b.set_ylabel("Shared participants")
    ax_b.set_ylim(-3.5, 60)
    ax_b.set_xlim(-0.48, 1.52)

    ax_c = fig.add_subplot(gs[1, 0])
    style_axes(ax_c, grid_axis="y")
    ax_c.set_title("(c) 126-taxon known-truth pipeline controls", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    scens = [
        ("null", "Null", GRAY),
        ("batch_only", "Batch", GRAY),
        ("signal_only", "Signal", TEAL),
        ("signal_reversing_batch", "Rev.\nbatch", TEAL),
        ("signal_topology_shift", "Column\nperm.", TEAL),
    ]
    ax_c.axhline(0.50, color=GRAY_LIGHT, ls=":", lw=0.9, zorder=1)
    ax_c.axhline(0.70, color=ORANGE_MID, ls="--", lw=0.9, zorder=1)
    for idx, (key, lbl, col) in enumerate(scens):
        sub = df_ctrl[df_ctrl["scenario"] == key].sort_values("seed")
        ys = sub["target_roc_auc"].to_numpy()
        order = np.argsort(ys)
        xs = np.zeros(10)
        xs[order] = idx + np.linspace(-0.17, 0.17, 10)
        ax_c.scatter(xs, ys, s=15, color=col, alpha=0.9, edgecolors="white", lw=0.3, zorder=3)
        ax_c.hlines(ys.mean(), idx - 0.25, idx + 0.25, color=INK, lw=1.35, zorder=4)
        ax_c.text(idx, 0.875, f"{ys.mean():.3f}", ha="center", va="center", fontsize=6.5, color=INK, fontweight="bold")
    ax_c.set_xticks(range(len(scens)))
    ax_c.set_xticklabels([s[1] for s in scens], fontsize=6.5)
    ax_c.set_ylabel("Target AUROC")
    ax_c.set_ylim(0.39, 0.92)
    ax_c.set_xlim(-0.55, 4.55)

    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="x")
    ax_d.set_title("(d) Acceptance and implanted taxon recall", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    y_pos = np.arange(len(scens))[::-1]
    full_names = ["Null", "Batch-only", "Signal-only", "Reversing batch", "Column perm."]
    for y_i, (key, _, col) in zip(y_pos, scens):
        sub = df_ctrl[df_ctrl["scenario"] == key]
        acc = int(sub["acceptance_pass"].sum())
        ax_d.barh(y_i, 10, height=0.56, color="#E8EDF2", edgecolor="none", zorder=2)
        ax_d.barh(y_i, acc, height=0.56, color=col, edgecolor="none", zorder=3)
        in_lbl = "NA" if key in ("null", "batch_only") else f"{sub['n_disease_features_recovered'].mean():.1f}/6"
        ax_d.text(0.4, y_i, in_lbl, ha="left", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=4)
        ax_d.text(10.2, y_i, f"{acc}/10", ha="left", va="center", fontsize=6.5, color=INK, zorder=4)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(full_names, fontsize=6.5)
    ax_d.set_xlabel("Accepted seeds (n = 10)")
    ax_d.set_xlim(0, 11.8)
    ax_d.set_xticks([0, 2, 4, 6, 8, 10])
    ax_d.set_ylim(-0.6, 4.6)

    ax_e = fig.add_subplot(gs[2, 0])
    style_axes(ax_e, grid_axis="none")
    ax_e.set_title("(e) Origin-pair AUROC decomposition truth test", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    ax_e.axhline(0.0, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    d1_p = df_dec["d1_confounded_pooled"].to_numpy()
    d1_w = df_dec["d1_confounded_within"].to_numpy()
    d2_p = df_dec["d2_genuine_pooled"].to_numpy()
    d2_w = df_dec["d2_genuine_within"].to_numpy()
    series_e = [
        (0, d1_p, ORANGE, "Confounded\n" + r"$\Delta A_{\mathrm{pooled}}$"),
        (1, d1_w, BLUE, "Confounded\n" + r"$\Delta A_{\mathrm{within}}$"),
        (2, d2_p, PURPLE, "Genuine\n" + r"$\Delta A_{\mathrm{pooled}}$"),
        (3, d2_w, TEAL, "Genuine\n" + r"$\Delta A_{\mathrm{within}}$"),
    ]
    for xi, vals, col, _ in series_e:
        ax_e.scatter(xi + jit10 * 0.9, vals, s=16, color=col, alpha=0.9, edgecolors="white", lw=0.3, zorder=3)
        ax_e.hlines(vals.mean(), xi - 0.24, xi + 0.24, color=INK, lw=1.4, zorder=4)
        y_txt = float(vals.max()) + 0.016 if xi != 1 else float(vals.max()) + 0.022
        ax_e.text(xi, y_txt, f"{vals.mean():+.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col)
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_xticklabels([s[3] for s in series_e], fontsize=6.8)
    ax_e.set_ylabel("ΔAUROC (10 seeds)")
    ax_e.set_ylim(-0.045, 0.31)
    ax_e.set_xlim(-0.52, 3.52)

    ax_f = fig.add_subplot(gs[2, 1])
    style_axes(ax_f, grid_axis="y")
    ax_f.set_title("(f) Two-stage Brier decomposition truth test", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
    ax_f.axhline(0.0, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    xf = np.array([0, 1, 2])
    sa = df_dec["d3_stage_A"].to_numpy()
    sb = df_dec["d3_stage_B"].to_numpy()
    sc = df_dec["d3_stage_C"].to_numpy()
    for i in range(len(df_dec)):
        ax_f.plot(xf, [sa[i], sb[i], sc[i]], color=BLUE_MID, alpha=0.34, lw=0.85, zorder=2)
    means_f = np.array([sa.mean(), sb.mean(), sc.mean()])
    ax_f.plot(xf, means_f, color=BLUE, lw=1.8, marker="o", ms=5.0, zorder=4)
    ax_f.text(0.0, float(sa.max()) + 0.006, f"+{means_f[0]:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=BLUE)
    ax_f.text(1.0, float(sb.min()) - 0.007, f"{means_f[1]:+.3f}".replace("-", "−"), ha="center", va="top", fontsize=6.5, fontweight="bold", color=INK)
    ax_f.text(2.0, float(sc.min()) - 0.007, f"{means_f[2]:+.3f}".replace("-", "−"), ha="center", va="top", fontsize=6.5, fontweight="bold", color=BLUE)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["Stage A\n(records)", "Stage B\n(part. loss)", "Stage C\n(part. prob.)"], fontsize=6.5)
    ax_f.set_ylabel("ΔBrier (cand. − ref.)")
    ax_f.set_ylim(-0.058, 0.128)
    ax_f.set_xlim(-0.35, 2.35)

    save_figure(fig, "Figure3", main_fig=True)


# ===========================================================================
# FIGURE 4 — Bidirectional paired record-level contrasts
# ===========================================================================
def build_figure4() -> None:
    df_p = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")
    df_x = pd.read_csv(GH_RESULTS / "comparisons/xgboost_paired_common_draw.csv")
    df = pd.concat([df_p, df_x], ignore_index=True)

    refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("capacity_matched_no_message_passing", "MLP"),
        ("xgboost", "XGBoost"),
    ]

    def get_row(direction: str, ref: str, metric: str):
        sub = df[
            (df["direction"] == direction)
            & (df["target_stratum"] == "pooled")
            & (df["analysis_level"] == "visit")
            & (df["reference"] == ref)
            & (df["metric"] == metric)
        ]
        r = sub.iloc[0]
        return float(r["split_mean_point_delta"]), float(r["ci_low"]), float(r["ci_high"])

    fig = plt.figure(figsize=(7.20, 4.85), dpi=300)
    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.16, right=0.97, top=0.87, bottom=0.53)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.16, right=0.97, top=0.40, bottom=0.11, wspace=0.34)

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])

    panels = [
        (ax_a, "roc_auc", "(a) Discrimination · AUROC", "ΔAUROC (GATv2 − reference)", (-0.18, 0.25)),
        (ax_b, "average_precision", "(b) Ranking · AP", "ΔAP (GATv2 − reference)", (-0.11, 0.155)),
        (ax_c, "brier", "(c) Squared probability error · Brier", "ΔBrier (GATv2 − reference)", (-0.21, 0.055)),
    ]

    y_base = np.arange(len(refs))[::-1]
    for ax, metric, title, xlabel, xlim in panels:
        style_axes(ax, grid_axis="x")
        ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
        ax.axvline(0.0, color=GRAY, lw=0.85, zorder=1)
        for y_i, (rkey, _) in zip(y_base, refs):
            for direction, offset, col in [("HMP2_to_PRISM", +0.14, BLUE), ("PRISM_to_HMP2", -0.14, ORANGE)]:
                pt, lo, hi = get_row(direction, rkey, metric)
                crosses = lo <= 0.0 <= hi
                ax.errorbar(
                    pt, y_i + offset, xerr=[[pt - lo], [hi - pt]],
                    fmt="o", color=col, mfc="white" if crosses else col, mec=col,
                    mew=1.1, ms=4.6, lw=1.15, capsize=2.2, zorder=4,
                )
        ax.set_yticks(y_base)
        ax.set_yticklabels([r[1] for r in refs], fontsize=6.8)
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, len(refs) - 0.45)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=4.8, mfc=BLUE, label="HMP2 → Franzosa"),
        Line2D([0], [0], color=ORANGE, lw=1.4, marker="o", ms=4.8, mfc=ORANGE, label="Franzosa → HMP2"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.8, mfc="white", mec=INK, mew=1.1, label="95% CI crosses 0"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.985), ncol=3, fontsize=6.8, handletextpad=0.5, columnspacing=1.4)

    save_figure(fig, "Figure4", main_fig=True, alignment_kwargs={"panel_ids": ["a", "b", "c"], "row_groups": [["b", "c"]]})


# ===========================================================================
# FIGURE 5 — Stratified contrasts + CI-equipped decompositions
# ===========================================================================
def build_figure5() -> None:
    df_p = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")
    df_auroc_comp = pd.read_csv(GH_RESULTS / "comparisons/auroc_decomposition_components_all_models.csv")
    df_auroc_sum = pd.read_csv(GH_RESULTS / "comparisons/auroc_decomposition_all_models.csv")
    df_brier_all = pd.read_csv(GH_RESULTS / "comparisons/brier_decomposition_all_models.csv")

    targets = [
        ("HMP2_to_PRISM", "pooled", "visit", "Franzosa pooled\n(n = 220)", BLUE),
        ("HMP2_to_PRISM", "discovery", "visit", "PRISM discovery\n(n = 155)", BLUE),
        ("HMP2_to_PRISM", "validation", "visit", "Netherlands val.\n(n = 65)", BLUE),
        ("PRISM_to_HMP2", "pooled", "visit", "HMP2 records\n(1,626 / 130)", ORANGE),
        ("PRISM_to_HMP2", "pooled", "participant", "HMP2 participants\n(n = 130)", ORANGE),
    ]

    def get_rf(direction, stratum, level, metric):
        sub = df_p[
            (df_p["direction"] == direction)
            & (df_p["target_stratum"] == stratum)
            & (df_p["analysis_level"] == level)
            & (df_p["reference"] == "random_forest")
            & (df_p["metric"] == metric)
        ]
        r = sub.iloc[0]
        return float(r["split_mean_point_delta"]), float(r["ci_low"]), float(r["ci_high"])

    fig = plt.figure(figsize=(7.20, 5.55), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.19, right=0.97, top=0.92, bottom=0.10, wspace=0.28, hspace=0.44)

    y_pos = np.arange(len(targets))[::-1]
    for col_idx, (metric, title, xlabel, xlim) in enumerate(
        [
            ("roc_auc", "(a) Discrimination by target", "Observed ΔAUROC (GATv2 − RF)", (-0.19, 0.195)),
            ("brier", "(b) Squared error by target", "Observed ΔBrier (GATv2 − RF)", (-0.058, 0.036)),
        ]
    ):
        ax = fig.add_subplot(gs[0, col_idx])
        style_axes(ax, grid_axis="x")
        ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
        ax.axvline(0.0, color=GRAY, lw=0.85, zorder=1)
        ax.axhline(1.5, color=GRAY_LIGHT, ls="--", lw=0.8, zorder=1)
        for y_i, (d, st, lv, _, col) in zip(y_pos, targets):
            pt, lo, hi = get_rf(d, st, lv, metric)
            crosses = lo <= 0.0 <= hi
            ax.errorbar(
                pt, y_i, xerr=[[pt - lo], [hi - pt]],
                fmt="o", color=col, mfc="white" if crosses else col, mec=col,
                mew=1.1, ms=4.8, lw=1.2, capsize=2.3, zorder=4,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([t[3] for t in targets] if col_idx == 0 else [], fontsize=6.6)
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, 4.6)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=4.8, mfc=BLUE, label="HMP2 → Franzosa"),
        Line2D([0], [0], color=ORANGE, lw=1.4, marker="o", ms=4.8, mfc=ORANGE, label="Franzosa → HMP2"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.8, mfc="white", mec=INK, mew=1.1, label="Hollow: 95% CI crosses 0"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.58, 0.99), ncol=3, fontsize=6.8, handletextpad=0.45, columnspacing=1.3)

    ax_c = fig.add_subplot(gs[1, 0])
    style_axes(ax_c, grid_axis="none")
    ax_c.set_title("(c) Origin-pair ΔAUROC contributions", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    ax_c.axvline(0.0, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    sub_rf = df_auroc_comp[(df_auroc_comp["candidate"] == "GATv2") & (df_auroc_comp["reference"] == "Random forest")].reset_index(drop=True)
    sum_rf = df_auroc_sum[(df_auroc_sum["candidate"] == "GATv2") & (df_auroc_sum["reference"] == "Random forest")].iloc[0]
    yc = np.arange(len(sub_rf))[::-1]
    labels_c = []
    for yi, row in zip(yc, sub_rf.itertuples()):
        c_short = "NL" if row.case_origin == "Netherlands" else "PRISM"
        k_short = "NL" if row.control_origin == "Netherlands" else "PRISM"
        labels_c.append(f"{c_short} / {k_short}")
        is_within = row.case_origin == row.control_origin
        col = BLUE if is_within else TEAL
        mk = "o" if is_within else "D"
        val, lo, hi = float(row.weighted_delta), float(row.weighted_delta_ci_low), float(row.weighted_delta_ci_high)
        crosses = lo <= 0.0 <= hi
        ax_c.errorbar(
            val, yi, xerr=[[val - lo], [hi - val]],
            fmt=mk, color=col, mfc="white" if crosses else col, mec=col,
            mew=1.1, ms=4.8, lw=1.2, capsize=2.2, zorder=4,
        )
    ax_c.text(
        0.084, 0.25,
        f"Within-origin ΔA: +{sum_rf['delta_within']:.4f}\n[+{sum_rf['delta_within_ci_low']:.4f}, +{sum_rf['delta_within_ci_high']:.4f}]",
        ha="right", va="center", fontsize=6.5, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=BLUE_FILL, ec=BLUE_MID, lw=0.7),
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(labels_c, fontsize=6.6)
    ax_c.set_xlabel("Weighted ΔAUROC contribution (95% CI)")
    ax_c.set_xlim(-0.015, 0.088)
    ax_c.set_ylim(-0.6, 3.6)
    c_handles = [
        Line2D([0], [0], color=BLUE, lw=0, marker="o", ms=4.8, label="Within share (53.7%)"),
        Line2D([0], [0], color=TEAL, lw=0, marker="D", ms=4.6, label="Cross share (46.3%)"),
    ]
    ax_c.legend(handles=c_handles, loc="lower right", bbox_to_anchor=(1.0, 0.37), fontsize=6.5, handletextpad=0.3)

    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="none")
    ax_d.set_title("(d) Longitudinal Brier stages (95% CI)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    ax_d.axhline(0.0, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    trajs = [
        ("GATv2", "Random forest", "GATv2 − RF (+0.0147*)", ORANGE, "o", -0.07),
        ("GATv2", "XGBoost", "GATv2 − XGB (+0.0281*)", PURPLE, "s", 0.00),
        ("MLP", "Random forest", "MLP − RF (−0.0133*)", TEAL, "^", +0.07),
    ]
    xd = np.array([0.0, 1.0, 2.0])
    d_handles = []
    for cand, ref, lbl, col, mk, xoff in trajs:
        r = df_brier_all[(df_brier_all["candidate"] == cand) & (df_brier_all["reference"] == ref)].iloc[0]
        pts = [float(r["stage_A"]), float(r["stage_B"]), float(r["stage_C"])]
        los = [float(r["stage_A_ci_low"]), float(r["stage_B_ci_low"]), float(r["stage_C_ci_low"])]
        his = [float(r["stage_A_ci_high"]), float(r["stage_B_ci_high"]), float(r["stage_C_ci_high"])]
        ax_d.plot(xd + xoff, pts, color=col, lw=1.25, zorder=3)
        for xi, pt, lo, hi in zip(xd + xoff, pts, los, his):
            crosses = lo <= 0.0 <= hi
            ax_d.errorbar(
                xi, pt, yerr=[[pt - lo], [hi - pt]],
                fmt=mk, color=col, mfc="white" if crosses else col, mec=col,
                mew=1.05, ms=4.6, lw=0.95, capsize=2.0, zorder=4,
            )
        d_handles.append(Line2D([0], [0], color=col, lw=1.2, marker=mk, ms=4.5, mfc=col, label=lbl))

    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels(["Stage A\n(records)", "Stage B\n(part. loss)", "Stage C\n(part. prob.)"], fontsize=6.5)
    ax_d.set_ylabel("Observed ΔBrier")
    ax_d.set_ylim(-0.132, 0.062)
    ax_d.set_xlim(-0.35, 2.35)
    ax_d.legend(handles=d_handles, loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.5, handletextpad=0.35, labelspacing=0.25)

    save_figure(fig, "Figure5", main_fig=True)


# ===========================================================================
# FIGURE 6 — Primary Scalar vs Matched +8D Taxon-Embedding Minibatch Topology
# ===========================================================================
def build_figure6() -> None:
    df_ci = pd.read_csv(GH_RESULTS / "comparisons/minibatch_topology_paired_ci.csv")
    df_m = pd.read_csv(GH_RESULTS / "comparisons/minibatch_topology_metrics.csv")
    df_g = pd.read_csv(GH_RESULTS / "topology/graphs.csv")
    df_f = pd.read_csv(GH_RESULTS / "topology/features.csv")
    df_e = pd.read_csv(GH_RESULTS / "topology/edges.csv")

    splits = sorted(df_m["split"].unique())
    sc_diffs: dict[tuple[str, str], np.ndarray] = {}
    for d_key in ("HMP2_to_PRISM", "PRISM_to_HMP2"):
        for ref_cond in ("rewired_ens5", "identity"):
            vals = []
            for sp in splits:
                sub = df_m[(df_m["direction"] == d_key) & (df_m["split"] == sp) & (df_m["variant"] == "scalar")]
                r_v = float(sub[sub["condition"] == "real_spearman"]["roc_auc"].iloc[0])
                c_v = float(sub[sub["condition"] == ref_cond]["roc_auc"].iloc[0])
                vals.append(r_v - c_v)
            sc_diffs[(d_key, ref_cond)] = np.asarray(vals)

    def compute_jaccard_matrix(d_key: str) -> np.ndarray:
        sub_g = df_g[(df_g["direction"] == d_key) & (df_g["condition"] == "real_spearman")].sort_values("split")
        edge_sets = []
        for row in sub_g.itertuples():
            fmap = df_f[(df_f["direction"] == d_key) & (df_f["split"] == row.split)].set_index("node")["taxon"].to_dict()
            eg = df_e[df_e["graph_id"] == row.graph_id]
            eset = {(fmap[int(s)], fmap[int(t)]) for s, t in zip(eg["source"], eg["target"])}
            edge_sets.append(eset)
        mat = np.full((10, 10), np.nan)
        for i in range(10):
            for j in range(10):
                if i != j:
                    mat[i, j] = len(edge_sets[i] & edge_sets[j]) / len(edge_sets[i] | edge_sets[j])
        return mat

    j_fwd = compute_jaccard_matrix("HMP2_to_PRISM")
    j_rev = compute_jaccard_matrix("PRISM_to_HMP2")

    fig = plt.figure(figsize=(7.20, 5.70), dpi=300)
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.24, right=0.96, top=0.88, bottom=0.55, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.14, right=0.87, top=0.43, bottom=0.08, wspace=0.28)
    cax = fig.add_axes([0.90, 0.10, 0.018, 0.31])

    ax_a = fig.add_subplot(gs_top[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) Conditional 95% intervals by node representation", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=6)
    ax_a.axvline(0.0, color=GRAY, lw=0.85, zorder=1)
    combos = [
        ("HMP2_to_PRISM", "rewired_ens5", "HMP2 → Franzosa | Rewired"),
        ("HMP2_to_PRISM", "identity", "HMP2 → Franzosa | Identity"),
        ("PRISM_to_HMP2", "rewired_ens5", "Franzosa → HMP2 | Rewired"),
        ("PRISM_to_HMP2", "identity", "Franzosa → HMP2 | Identity"),
    ]
    ya = np.arange(len(combos))[::-1]
    all_x_vals = []
    for yi, (d_key, ref_tag, _) in zip(ya, combos):
        for var, off, col, mk in [
            ("scalar", +0.14, BLUE, "o"),
            ("emb8d", -0.14, ORANGE, "s"),
        ]:
            r = df_ci[
                (df_ci["direction"] == d_key)
                & (df_ci["stratum"] == "pooled")
                & (df_ci["analysis_level"] == "visit")
                & (df_ci["candidate"] == f"{var}_real")
                & (df_ci["reference"] == f"{var}_{ref_tag}")
                & (df_ci["metric"] == "roc_auc")
            ].iloc[0]
            pt, lo, hi = float(r["point_delta"]), float(r["ci_low"]), float(r["ci_high"])
            cr = lo <= 0.0 <= hi
            ax_a.errorbar(
                pt, yi + off, xerr=[[pt - lo], [hi - pt]],
                fmt=mk, color=col, mfc="white" if cr else col, mec=col,
                mew=1.1, ms=4.7, lw=1.2, capsize=2.2, zorder=4,
            )
            all_x_vals.extend([lo, hi])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([c[2] for c in combos], fontsize=6.5)
    ax_a.set_xlabel("Observed ΔAUROC (Real − comparator)")
    ax_a.set_xlim(min(-0.08, float(min(all_x_vals)) - 0.025), max(0.30, float(max(all_x_vals)) + 0.025))
    ax_a.set_ylim(-0.55, 3.55)

    ax_b = fig.add_subplot(gs_top[0, 1])
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("(b) Split-level ΔAUROC (primary scalar GATv2)", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=6)
    ax_b.axhline(0.0, color=GRAY, lw=0.85, zorder=1)
    x_cats = [
        ("HMP2_to_PRISM", "rewired_ens5", "Forward\nRewired", BLUE),
        ("HMP2_to_PRISM", "identity", "Forward\nIdentity", BLUE),
        ("PRISM_to_HMP2", "rewired_ens5", "Reverse\nRewired", TEAL),
        ("PRISM_to_HMP2", "identity", "Reverse\nIdentity", TEAL),
    ]
    all_b_vals = []
    for xi, (d_key, ref_c, _, col) in enumerate(x_cats):
        vals = sc_diffs[(d_key, ref_c)]
        all_b_vals.extend(vals.tolist())
        order = np.argsort(vals)
        xs = np.zeros(10)
        xs[order] = xi + np.linspace(-0.18, 0.18, 10)
        ax_b.scatter(xs, vals, s=17, color=col, alpha=0.88, edgecolors="white", lw=0.3, zorder=3)
        ax_b.scatter([xi], [vals.mean()], s=44, marker="D", facecolor="white", edgecolor=col, lw=1.35, zorder=5)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels([c[2] for c in x_cats], fontsize=6.5)
    ax_b.set_ylabel("Split-level ΔAUROC")
    pad_b = max(0.03, 0.18 * (max(all_b_vals) - min(all_b_vals) + 1e-6))
    ax_b.set_ylim(min(-0.04, float(min(all_b_vals)) - pad_b), max(0.05, float(max(all_b_vals)) + pad_b))
    ax_b.set_xlim(-0.5, 3.5)

    top_handles = [
        Line2D([0], [0], color=BLUE, lw=1.2, marker="o", ms=4.7, mfc=BLUE, label="Primary scalar-node GATv2"),
        Line2D([0], [0], color=ORANGE, lw=1.2, marker="s", ms=4.5, mfc=ORANGE, label="Matched +8D taxon-embedding GATv2"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.6, mfc="white", mec=INK, mew=1.1, label="Hollow: 95% CI crosses 0"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.55, 0.985), ncol=3, fontsize=6.6, handletextpad=0.35, columnspacing=1.0)

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#E2E8F0")
    for idx, (mat, title) in enumerate([(j_fwd, "(c) Taxon-aligned overlap: HMP2"), (j_rev, "(d) Taxon-aligned overlap: Franzosa")]):
        ax_h = fig.add_subplot(gs_bot[0, idx])
        im = ax_h.imshow(mat, vmin=0.0, vmax=1.0, cmap=cmap, aspect="equal", interpolation="nearest")
        for diag_i in range(10):
            ax_h.add_patch(Rectangle((diag_i - 0.5, diag_i - 0.5), 1.0, 1.0, facecolor="#E2E8F0", edgecolor="white", lw=0.6, zorder=3))
        ax_h.set_title(title, loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=6)
        ax_h.set_xticks(range(10))
        ax_h.set_yticks(range(10))
        ax_h.set_xticklabels(range(1, 11), fontsize=6.5)
        ax_h.set_yticklabels(range(1, 11), fontsize=6.5)
        ax_h.set_xlabel("Source split")
        if idx == 0:
            ax_h.set_ylabel("Source split")
        ax_h.spines["top"].set_visible(True)
        ax_h.spines["right"].set_visible(True)
        for sp_name in ("top", "right", "left", "bottom"):
            ax_h.spines[sp_name].set_color(GRAY_LIGHT)
            ax_h.spines[sp_name].set_linewidth(0.7)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Directed-edge Jaccard", fontsize=6.8, color=INK)
    cb.ax.tick_params(labelsize=6.5, colors=INK)

    save_figure(
        fig,
        "Figure6",
        main_fig=True,
        alignment_kwargs={"exclude_axes": [cax], "panel_ids": ["a", "b", "c", "d"], "row_groups": [["a", "b"], ["c", "d"]]},
    )


# ===========================================================================
# SUPPLEMENTARY FIGURES 1-5
# ===========================================================================
def build_supp_figure1() -> None:
    df = pd.read_csv(GH_RESULTS / "source_data/supplementary_figure1_selector.csv")
    scens = [
        ("signal_topology_shift", "Target-column\npermutation", PURPLE),
        ("signal_reversing_batch", "Reversing batch", TEAL),
        ("signal_only", "Signal-only", BLUE),
        ("batch_only", "Batch-only", ORANGE),
        ("null_control", "Null", GRAY),
    ]
    y_pos = np.arange(len(scens))[::-1]
    jit = np.linspace(-0.14, 0.14, 10)

    fig = plt.figure(figsize=(7.20, 3.40), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.19, right=0.97, top=0.88, bottom=0.17, wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    style_axes(ax1, grid_axis="none")
    ax1.set_title("(a) Disease-feature recall (6 implanted)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    ax1.axvline(0.50, color=GRAY, ls="--", lw=0.9, zorder=1)
    ax1.text(0.54, 0.25, "Random expectation\n(3/6 = 0.50)", fontsize=6.5, color=MUTED, va="bottom")
    for yi, (key, _, col) in zip(y_pos, scens):
        sub = df[df["scenario"] == key].sort_values("seed")
        vals = sub["disease_recall"].dropna().to_numpy()
        if len(vals) == 0:
            ax1.text(0.24, yi, "NA (no signal)", ha="center", va="center", fontsize=6.5, color=MUTED)
        else:
            ax1.scatter(vals, yi + jit, s=18, color=col, alpha=0.9, edgecolors="white", lw=0.3, zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[1] for s in scens], fontsize=6.6)
    ax1.set_xlabel("Recall fraction")
    ax1.set_xlim(-0.04, 1.08)
    ax1.set_ylim(-0.6, 4.6)

    ax2 = fig.add_subplot(gs[0, 1])
    style_axes(ax2, grid_axis="x")
    ax2.set_title("(b) Batch-candidate selection fraction", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    for yi, (key, _, col) in zip(y_pos, scens):
        sub = df[df["scenario"] == key].sort_values("seed")
        vals = sub["batch_candidate_fraction"].to_numpy()
        ax2.scatter(vals, yi + jit * 0.7, s=16, facecolor="white", edgecolor=col, lw=0.85, zorder=3)
        m, sd = vals.mean(), vals.std(ddof=1)
        ax2.errorbar(m, yi, xerr=sd, fmt="o", color=col, ms=5.0, lw=1.25, capsize=2.4, zorder=4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Selected fraction of 6 batch candidates")
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(-0.6, 4.6)

    save_figure(fig, "Supplementary_Figure1", main_fig=False)


def build_supp_figure2() -> None:
    df_fit = pd.read_csv(GH_RESULTS / "source_data/record_scores_by_fit.csv")
    df_p = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")

    fig = plt.figure(figsize=(7.20, 5.15), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.14, right=0.97, top=0.88, bottom=0.09, wspace=0.28, hspace=0.36)

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="y")
    ax_a.set_title("(a) Split-level AUROC (GATv2 vs MLP)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=5)
    ax_a.axhline(0.50, color=GRAY_LIGHT, ls="--", lw=0.85)
    for d_idx, d_key in enumerate(["HMP2_to_PRISM", "PRISM_to_HMP2"]):
        x0 = d_idx * 11
        for m_key, col, lbl in [("no_prior_gat", BLUE, "GATv2"), ("capacity_matched_no_message_passing", ORANGE, "MLP")]:
            sub = df_fit[(df_fit["direction"] == d_key) & (df_fit["model"] == m_key)].sort_values("split")
            ax_a.scatter(x0 + np.arange(1, 11), sub["roc_auc"], s=18, color=col, label=lbl if d_idx == 0 else None, zorder=3)
    ax_a.set_xticks([5.5, 16.5])
    ax_a.set_xticklabels(["HMP2 → Franzosa", "Franzosa → HMP2"], fontsize=6.6)
    ax_a.set_ylabel("AUROC per source split")
    ax_a.set_ylim(0.47, 0.90)
    s2_handles = [
        Line2D([0], [0], color=BLUE, lw=0, marker="o", ms=5.0, label="GATv2"),
        Line2D([0], [0], color=ORANGE, lw=0, marker="o", ms=5.0, label="MLP"),
    ]
    fig.legend(handles=s2_handles, loc="upper center", bbox_to_anchor=(0.55, 0.975), ncol=2, fontsize=7.0, columnspacing=1.6)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("(b) Mean AUROC ± source-split SD", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=5)
    ax_b.axhline(0.50, color=GRAY_LIGHT, ls="--", lw=0.85)
    for d_idx, d_key in enumerate(["HMP2_to_PRISM", "PRISM_to_HMP2"]):
        for m_off, (m_key, col) in zip([-0.14, +0.14], [("no_prior_gat", BLUE), ("capacity_matched_no_message_passing", ORANGE)]):
            sub = df_fit[(df_fit["direction"] == d_key) & (df_fit["model"] == m_key)]
            ax_b.errorbar(d_idx + m_off, sub["roc_auc"].mean(), yerr=sub["roc_auc"].std(ddof=1), fmt="o", color=col, ms=5.0, lw=1.3, capsize=2.6, zorder=4)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["HMP2 → Franzosa", "Franzosa → HMP2"], fontsize=6.6)
    ax_b.set_ylabel("AUROC (mean ± SD)")
    ax_b.set_ylim(0.47, 0.90)
    ax_b.set_xlim(-0.5, 1.5)

    ax_c = fig.add_subplot(gs[1, 0])
    style_axes(ax_c, grid_axis="x")
    ax_c.set_title("(c) Paired ΔAUROC (GATv2 − MLP)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=5)
    ax_c.axvline(0.0, color=GRAY, lw=0.85)
    for yi, (d_key, col) in enumerate([("PRISM_to_HMP2", TEAL), ("HMP2_to_PRISM", BLUE)]):
        r = df_p[
            (df_p["direction"] == d_key)
            & (df_p["target_stratum"] == "pooled")
            & (df_p["analysis_level"] == "visit")
            & (df_p["reference"] == "capacity_matched_no_message_passing")
            & (df_p["metric"] == "roc_auc")
        ].iloc[0]
        pt, lo, hi = float(r["split_mean_point_delta"]), float(r["ci_low"]), float(r["ci_high"])
        crosses = lo <= 0.0 <= hi
        ax_c.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, mfc="white" if crosses else col, mec=col, mew=1.1, ms=5.0, lw=1.25, capsize=2.5, zorder=4)
    ax_c.set_yticks([0, 1])
    ax_c.set_yticklabels(["Franzosa → HMP2", "HMP2 → Franzosa"], fontsize=6.6)
    ax_c.set_xlabel("Observed ΔAUROC (5,000-draw 95% CI)")
    ax_c.set_xlim(-0.18, 0.17)
    ax_c.set_ylim(-0.55, 1.55)

    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="y")
    ax_d.set_title("(d) Split-level ΔBrier (GATv2 − MLP)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=5)
    ax_d.axhline(0.0, color=GRAY, lw=0.85)
    for d_idx, d_key in enumerate(["HMP2_to_PRISM", "PRISM_to_HMP2"]):
        x0 = d_idx * 11
        g_s = df_fit[(df_fit["direction"] == d_key) & (df_fit["model"] == "no_prior_gat")].sort_values("split")["brier"].to_numpy()
        m_s = df_fit[(df_fit["direction"] == d_key) & (df_fit["model"] == "capacity_matched_no_message_passing")].sort_values("split")["brier"].to_numpy()
        ax_d.scatter(x0 + np.arange(1, 11), g_s - m_s, s=18, color=PURPLE, zorder=3)
    ax_d.set_xticks([5.5, 16.5])
    ax_d.set_xticklabels(["HMP2 → Franzosa", "Franzosa → HMP2"], fontsize=6.6)
    ax_d.set_ylabel("Brier(GATv2) − Brier(MLP)")
    ax_d.set_ylim(-0.14, 0.015)

    save_figure(fig, "Supplementary_Figure2", main_fig=False)


def build_supp_figure3() -> None:
    df_p = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")
    df_x = pd.read_csv(GH_RESULTS / "comparisons/xgboost_paired_common_draw.csv")
    df = pd.concat([df_p, df_x], ignore_index=True)

    refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("capacity_matched_no_message_passing", "MLP"),
        ("xgboost", "XGBoost"),
    ]

    def get_row(direction, stratum, level, ref):
        r = df[
            (df["direction"] == direction)
            & (df["target_stratum"] == stratum)
            & (df["analysis_level"] == level)
            & (df["reference"] == ref)
            & (df["metric"] == "roc_auc")
        ].iloc[0]
        return float(r["split_mean_point_delta"]), float(r["ci_low"]), float(r["ci_high"])

    fig = plt.figure(figsize=(7.20, 4.15), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.15, right=0.97, top=0.77, bottom=0.14, wspace=0.28)
    y_pos = np.arange(len(refs))[::-1]

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) Franzosa recruitment strata", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=22)
    ax_a.axvline(0.0, color=GRAY, lw=0.85)
    for yi, (rkey, _) in zip(y_pos, refs):
        pt1, lo1, hi1 = get_row("HMP2_to_PRISM", "discovery", "visit", rkey)
        pt2, lo2, hi2 = get_row("HMP2_to_PRISM", "validation", "visit", rkey)
        c1, c2 = lo1 <= 0.0 <= hi1, lo2 <= 0.0 <= hi2
        ax_a.errorbar(pt1, yi + 0.14, xerr=[[pt1 - lo1], [hi1 - pt1]], fmt="o", color=BLUE, mfc="white" if c1 else BLUE, mec=BLUE, mew=1.15, ms=4.8, lw=1.15, capsize=2.2, zorder=4)
        ax_a.errorbar(pt2, yi - 0.14, xerr=[[pt2 - lo2], [hi2 - pt2]], fmt="s", color=TEAL, mfc="white" if c2 else TEAL, mec=TEAL, mew=1.15, ms=4.8, lw=1.15, capsize=2.2, zorder=4)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[1] for r in refs], fontsize=6.7)
    ax_a.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_a.set_xlim(-0.055, 0.28)
    ax_a.set_ylim(-0.55, 3.55)
    ha = [
        Line2D([0], [0], color=BLUE, lw=1.2, marker="o", ms=4.8, mfc=BLUE, label="PRISM (155)"),
        Line2D([0], [0], color=TEAL, lw=1.2, marker="s", ms=4.8, mfc=TEAL, label="Netherlands (65)"),
    ]
    ax_a.legend(handles=ha, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.5, handletextpad=0.35, columnspacing=0.8)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("(b) HMP2 scoring units", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=22)
    ax_b.axvline(0.0, color=GRAY, lw=0.85)
    for yi, (rkey, _) in zip(y_pos, refs):
        pt1, lo1, hi1 = get_row("PRISM_to_HMP2", "pooled", "visit", rkey)
        pt2, lo2, hi2 = get_row("PRISM_to_HMP2", "pooled", "participant", rkey)
        c1, c2 = lo1 <= 0.0 <= hi1, lo2 <= 0.0 <= hi2
        ax_b.errorbar(pt1, yi + 0.14, xerr=[[pt1 - lo1], [hi1 - pt1]], fmt="o", color=ORANGE, mfc="white" if c1 else ORANGE, mec=ORANGE, mew=1.15, ms=4.8, lw=1.15, capsize=2.2, zorder=4)
        ax_b.errorbar(pt2, yi - 0.14, xerr=[[pt2 - lo2], [hi2 - pt2]], fmt="s", color=PURPLE, mfc="white" if c2 else PURPLE, mec=PURPLE, mew=1.15, ms=4.8, lw=1.15, capsize=2.2, zorder=4)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([])
    ax_b.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_b.set_xlim(-0.215, 0.065)
    ax_b.set_ylim(-0.55, 3.55)
    hb = [
        Line2D([0], [0], color=ORANGE, lw=1.2, marker="o", ms=4.8, mfc=ORANGE, label="Records (1,626)"),
        Line2D([0], [0], color=PURPLE, lw=1.2, marker="s", ms=4.8, mfc=PURPLE, label="Participants (130)"),
    ]
    ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.5, handletextpad=0.35, columnspacing=0.8)

    h_zero = [Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.8, mfc="white", mec=INK, mew=1.15, label="Hollow marker: 95% interval crosses 0")]
    fig.legend(handles=h_zero, loc="upper center", bbox_to_anchor=(0.56, 0.99), ncol=1, fontsize=6.6, handletextpad=0.45)

    save_figure(fig, "Supplementary_Figure3", main_fig=False)


def build_supp_figure4() -> None:
    df_abs = pd.read_csv(GH_RESULTS / "comparisons/clinical_geographic_strata_summary.csv")
    df_pair = pd.read_csv(GH_RESULTS / "comparisons/clinical_geographic_strata_paired.csv")

    fig = plt.figure(figsize=(7.20, 4.40), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.16, right=0.97, top=0.81, bottom=0.13, wspace=0.32)

    models_order = ["GATv2", "Elastic net", "Random forest", "MLP", "XGBoost"]
    ym = np.arange(len(models_order))[::-1]

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) HMP2 age and site sensitivity", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=22)
    ax_a.axvline(0.50, color=GRAY_LIGHT, ls="--", lw=0.85)
    strata_a = [
        ("HMP2 Adult (>=18 years)", +0.18, BLUE, "o", "Adult ≥18y (66)"),
        ("HMP2 Paediatric (<18 years)", -0.18, ORANGE, "s", "Paed. <18y (58)"),
        ("HMP2 Non-Boston sites (Cedars-Sinai, Cincinnati, Emory)", 0.0, TEAL, "D", "Non-Boston (77)"),
    ]
    ha = []
    for sname, off, col, mk, lbl in strata_a:
        sub = df_abs[(df_abs["stratum"] == sname) & (df_abs["level"] == "participant")].set_index("model")
        for yi, mname in zip(ym, models_order):
            r = sub.loc[mname]
            ax_a.errorbar(float(r["auroc_mean"]), yi + off, xerr=float(r["auroc_sd"]), fmt=mk, color=col, ms=4.5, lw=1.05, capsize=2.0, zorder=4)
        ha.append(Line2D([0], [0], color=col, lw=1.1, marker=mk, ms=4.5, label=lbl))
    ax_a.set_yticks(ym)
    ax_a.set_yticklabels(models_order, fontsize=6.6)
    ax_a.set_xlabel("Participant AUROC (mean ± split SD)")
    ax_a.set_xlim(0.46, 0.85)
    ax_a.set_ylim(-0.55, 4.55)
    ax_a.legend(handles=ha, loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=6.5, handletextpad=0.22, columnspacing=0.45)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("(b) Clinical subtype paired ΔAUROC", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=22)
    ax_b.axvline(0.0, color=GRAY, lw=0.85)
    sub_rows = [
        ("Franzosa CD vs Control", "visit", "Franzosa CD\n(88 / 56)"),
        ("Franzosa UC vs Control", "visit", "Franzosa UC\n(76 / 56)"),
        ("HMP2 CD vs non-IBD", "participant", "HMP2 CD\n(65 / 27)"),
        ("HMP2 UC vs non-IBD", "participant", "HMP2 UC\n(38 / 27)"),
    ]
    ys = np.arange(len(sub_rows))[::-1]
    for yi, (sname, lvl, _) in zip(ys, sub_rows):
        for rname, off, col, mk in [("Random forest", +0.13, BLUE, "o"), ("XGBoost", -0.13, PURPLE, "s")]:
            r = df_pair[(df_pair["stratum"] == sname) & (df_pair["level"] == lvl) & (df_pair["reference"] == rname)].iloc[0]
            pt, lo, hi = float(r["delta_auroc"]), float(r["auroc_ci_low"]), float(r["auroc_ci_high"])
            crosses = lo <= 0.0 <= hi
            ax_b.errorbar(pt, yi + off, xerr=[[pt - lo], [hi - pt]], fmt=mk, color=col, mfc="white" if crosses else col, mec=col, mew=1.1, ms=4.7, lw=1.15, capsize=2.1, zorder=4)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([s[2] for s in sub_rows], fontsize=6.5)
    ax_b.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_b.set_xlim(-0.27, 0.33)
    ax_b.set_ylim(-0.55, 3.55)
    hb = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.5, mfc=BLUE, label="vs RF"),
        Line2D([0], [0], color=PURPLE, lw=1.1, marker="s", ms=4.5, mfc=PURPLE, label="vs XGBoost"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, label="Crosses 0"),
    ]
    ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=6.5, handletextpad=0.3, columnspacing=0.65)

    save_figure(fig, "Supplementary_Figure4", main_fig=False)


def build_supp_figure5() -> None:
    df_b3 = pd.read_csv(GH_RESULTS / "comparisons/scope_weight_platt_paired_ci.csv")
    df_b4 = pd.read_csv(GH_RESULTS / "comparisons/b4_nonboston_hmp2_forward_paired_ci.csv")

    fig = plt.figure(figsize=(7.20, 4.65), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.25, right=0.97, top=0.79, bottom=0.13, wspace=0.33)

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) Scope, weight & Platt Brier sensitivity", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=22)
    ax_a.axvline(0.0, color=GRAY, lw=0.85)
    b3_specs = [
        ("gatv2", "xgboost_80pct", "vs 80%-split XGBoost"),
        ("gatv2", "random_forest_unweighted", "vs Unweighted RF"),
        ("gatv2", "elastic_net_unweighted", "vs Unweighted EN"),
        ("platt_mono_gatv2", "platt_mono_random_forest", "Platt GATv2 − Platt RF"),
        ("platt_mono_gatv2", "platt_mono_elastic_net", "Platt GATv2 − Platt EN"),
        ("platt_mono_gatv2", "platt_mono_mlp", "Platt GATv2 − Platt MLP"),
        ("platt_mono_gatv2", "platt_mono_xgboost_80pct", "Platt GATv2 − Platt XGB (80%)"),
    ]
    ya = np.arange(len(b3_specs))[::-1]
    xa_vals = []
    for yi, (cand, ref, _) in zip(ya, b3_specs):
        for d_key, lv, off, col, mk in [
            ("HMP2_to_PRISM", "visit", +0.15, BLUE, "o"),
            ("PRISM_to_HMP2", "visit", -0.15, ORANGE, "s"),
        ]:
            r = df_b3[
                (df_b3["direction"] == d_key)
                & (df_b3["stratum"] == "pooled")
                & (df_b3["analysis_level"] == lv)
                & (df_b3["candidate"] == cand)
                & (df_b3["reference"] == ref)
                & (df_b3["metric"] == "brier")
            ].iloc[0]
            pt, lo, hi = float(r["point_delta"]), float(r["ci_low"]), float(r["ci_high"])
            cr = lo <= 0.0 <= hi
            ax_a.errorbar(pt, yi + off, xerr=[[pt - lo], [hi - pt]], fmt=mk, color=col, mfc="white" if cr else col, mec=col, mew=1.05, ms=4.3, lw=1.1, capsize=2.0, zorder=4)
            xa_vals.extend([lo, hi])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([s[2] for s in b3_specs], fontsize=6.5)
    ax_a.set_xlabel("Observed record ΔBrier (negative favours GATv2)")
    ax_a.set_xlim(min(-0.145, float(min(xa_vals)) - 0.015), max(0.048, float(max(xa_vals)) + 0.015))
    ax_a.set_ylim(-0.55, len(b3_specs) - 0.45)
    ha = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.4, mfc=BLUE, label="Forward (Franzosa)"),
        Line2D([0], [0], color=ORANGE, lw=1.1, marker="s", ms=4.4, mfc=ORANGE, label="Reverse (HMP2 Stage A)"),
    ]
    ax_a.legend(handles=ha, loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=2, fontsize=6.5, handletextpad=0.25, columnspacing=0.55)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("(b) Non-Boston HMP2 → Franzosa", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=22)
    ax_b.axvline(0.0, color=GRAY, lw=0.85)
    b4_refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("mlp", "MLP"),
        ("xgboost_full_source", "XGBoost (100%)"),
        ("xgboost_80pct", "XGBoost (80%)"),
    ]
    yb = np.arange(len(b4_refs))[::-1]
    xb_vals = []
    for yi, (rkey, _) in zip(yb, b4_refs):
        for strat, off, col, mk in [
            ("pooled", +0.20, BLUE, "o"),
            ("discovery", 0.00, TEAL, "D"),
            ("validation", -0.20, PURPLE, "^"),
        ]:
            r = df_b4[
                (df_b4["stratum"] == strat)
                & (df_b4["reference"] == rkey)
                & (df_b4["metric"] == "roc_auc")
            ].iloc[0]
            pt, lo, hi = float(r["point_delta"]), float(r["ci_low"]), float(r["ci_high"])
            cr = lo <= 0.0 <= hi
            ax_b.errorbar(pt, yi + off, xerr=[[pt - lo], [hi - pt]], fmt=mk, color=col, mfc="white" if cr else col, mec=col, mew=1.05, ms=4.3, lw=1.05, capsize=1.9, zorder=4)
            xb_vals.extend([lo, hi])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([s[1] for s in b4_refs], fontsize=6.5)
    ax_b.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_b.set_xlim(min(-0.08, float(min(xb_vals)) - 0.02), max(0.26, float(max(xb_vals)) + 0.02))
    ax_b.set_ylim(-0.55, len(b4_refs) - 0.45)
    hb = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.3, mfc=BLUE, label="Pooled (220)"),
        Line2D([0], [0], color=TEAL, lw=1.1, marker="D", ms=4.2, mfc=TEAL, label="PRISM (155)"),
        Line2D([0], [0], color=PURPLE, lw=1.1, marker="^", ms=4.4, mfc=PURPLE, label="NL (65)"),
    ]
    ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=6.5, handletextpad=0.22, columnspacing=0.45)

    h_zero = [Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, label="Hollow marker: 95% interval crosses 0")]
    fig.legend(handles=h_zero, loc="upper center", bbox_to_anchor=(0.58, 0.99), ncol=1, fontsize=6.6, handletextpad=0.4)

    save_figure(fig, "Supplementary_Figure5", main_fig=False)


if __name__ == "__main__":
    build_figure1()
    build_figure2()
    build_figure3()
    build_figure4()
    build_figure5()
    build_figure6()
    build_supp_figure1()
    build_supp_figure2()
    build_supp_figure3()
    build_supp_figure4()
    build_supp_figure5()
    print("ALL 11 PUBLICATION FIGURES GENERATED AND ALIGNMENT-VERIFIED SUCCESSFULLY.")
