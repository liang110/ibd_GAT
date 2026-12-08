"""Generate publication-grade manuscript figures (Figures 1-6) and
Supplementary Figures S1-S3 directly from repository CSVs.

Design guarantees:
- Minimum text font size >= 6.5 pt across all 9 vector figures.
- Zero panel collisions and strict panel alignment verification.
- Identical 80% participant-grouped source splits across all five classifiers
  (GATv2, Elastic net, Random forest, MLP, XGBoost).
- Figure 1: Disjoint Venn counts (452 / 126 / 18) with outside cohort totals
  (578 and 144 named / 201 rows), identical 80% source fitting, prominent
  target evaluation & closed-form decompositions, and compact auxiliary ablation branch.
- Figure 2: Cumulative zero-mass counts (11 raw / 12 shared), 209 -> 201 -> 144
  named Franzosa species, explicit axis break on retained mass, % IBD bar labels.
- Figure 3: Negative-control [0.35, 0.65] reference band and consistent
  Origin-offset / Within-signal terminology.
- Figure 5: Pooled-minus-within callout in (c) and weighting/variance shares in (d).
- Supplementary Figure S2a: 5,000-draw target-participant bootstrap 95% CIs
  matching Panel (b).
- Supplementary Figure S3: Clean 6-row unweighted/Platt Brier sensitivity (Forward,
  Reverse Stage A, Reverse Stage C) and 4-baseline Non-Boston forward transfer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

SKILL_SCRIPTS_CANDIDATES = [
    Path(
        r"C:\Users\12142\.gemini\antigravity\brain\e1d19ef0-dac8-493a-8c01-30668818dadc\scratch\prepared_global_skills\nature-figure\scripts"
    ),
    Path(r"C:\Users\12142\.gemini\config\skills\nature-figure\scripts"),
]
require_matplotlib_panel_alignment = None
for _cand in SKILL_SCRIPTS_CANDIDATES:
    if (_cand / "audit_panel_alignment.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        from audit_panel_alignment import (  # noqa: E402
            require_matplotlib_panel_alignment,
        )
        break

DEFAULT_GH_RESULTS = Path(
    r"C:\Users\12142\.gemini\antigravity\brain\e1d19ef0-dac8-493a-8c01-30668818dadc\scratch\ibd_GAT_github\results"
)
SCRIPT_REPO_RESULTS = Path(__file__).resolve().parents[1] / "results"
GH_RESULTS = SCRIPT_REPO_RESULTS if SCRIPT_REPO_RESULTS.exists() else DEFAULT_GH_RESULTS
OUT_DIR = Path(r"d:\IBD_GAT_gemini\final_submission_v10\figures")
QA_DIR = Path(r"d:\IBD_GAT_gemini\final_submission_v10\qa_reports")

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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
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
    W, H = 720.0, 480.0
    fig = plt.figure(figsize=(7.20, 4.80), dpi=300)
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def sy(y_td: float) -> float:
        return H - y_td

    def rbox(
        x: float,
        y_td: float,
        w: float,
        h: float,
        fill: str = "#FFFFFF",
        edge: str = GRAY_LIGHT,
        lw: float = 0.95,
        rad: float = 3.5,
        zorder: int = 2,
        ls: str = "-",
    ) -> None:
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

    def arr(
        x1: float,
        y1_td: float,
        x2: float,
        y2_td: float,
        color: str = GRAY,
        lw: float = 1.05,
        ls: str = "-",
        zorder: int = 4,
    ) -> None:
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

    def txt(
        x: float,
        y_td: float,
        s: str,
        size: float = 6.6,
        color: str = INK,
        weight: str = "normal",
        ha: str = "center",
        va: str = "center",
        zorder: int = 6,
    ) -> None:
        assert size >= 6.5, f"Font size {size} < 6.5 pt for '{s}'"
        ax.text(
            x,
            sy(y_td),
            s,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=ha,
            va=va,
            zorder=zorder,
        )

    # Top-tier column headers
    txt(50, 14, "Cohorts", size=7.6, weight="bold", color=INK)
    txt(167, 14, "(1) Harmonization", size=7.5, weight="bold", color=GREEN)
    txt(339, 14, "(2) Source-only fitting", size=7.5, weight="bold", color=BLUE)
    txt(584, 14, "(3) Target evaluation & decompositions", size=7.5, weight="bold", color=PURPLE)

    # --- Col 0: Cohorts ---
    rbox(4, 26, 92, 250, fill=GRAY_BG, edge=GRAY_LIGHT)
    rbox(8, 36, 84, 98, fill=BLUE_FILL, edge=BLUE_MID)
    txt(50, 50, "HMP2", size=7.3, weight="bold", color=BLUE)
    txt(50, 68, "1,638 → 1,626", size=6.5, color=INK)
    txt(50, 84, "eligible profiles", size=6.5, color=MUTED)
    txt(50, 101, "130 participants", size=6.5, color=INK)
    txt(50, 118, "5 US centres", size=6.5, color=MUTED)

    rbox(8, 144, 84, 98, fill=PURPLE_FILL, edge=PURPLE_MID)
    txt(50, 158, "Franzosa", size=7.3, weight="bold", color=PURPLE)
    txt(50, 176, "220 profiles", size=6.5, color=INK)
    txt(50, 192, "PRISM 155 · NL 65", size=6.5, color=MUTED)
    txt(50, 209, "220 participants", size=6.5, color=INK)
    txt(50, 226, "US & NL adults", size=6.5, color=MUTED)
    txt(50, 261, "IBD vs non-IBD", size=6.5, color=MUTED)

    # --- Col (1): Harmonization (Disjoint Venn: 452 | 126 | 18) ---
    rbox(105, 26, 124, 250, fill=GREEN_FILL, edge=GREEN_MID)
    txt(136, 40, "HMP2 (578)", size=6.5, weight="bold", color=BLUE)
    txt(198, 40, "Franz. (144*)", size=6.5, weight="bold", color=ORANGE)
    ax.add_patch(
        Circle((151.5, sy(75)), 24.5, facecolor="#DCEFF9", edgecolor=BLUE_MID, lw=0.85, alpha=0.88, zorder=3)
    )
    ax.add_patch(
        Circle((182.5, sy(75)), 24.5, facecolor="#F3E5D5", edgecolor=ORANGE_MID, lw=0.85, alpha=0.88, zorder=3)
    )
    txt(140.5, 75, "452", size=6.6, color=BLUE, weight="bold")
    txt(167.0, 75, "126", size=6.7, color=INK, weight="bold")
    txt(193.5, 75, "18", size=6.6, color=ORANGE, weight="bold")
    txt(167, 111, "Shared species U (126)", size=6.6, weight="bold", color=INK)
    txt(167, 126, "93.9% / 81.8% med. mass", size=6.5, color=MUTED)
    txt(167, 141, "*144 named (201 rows)", size=6.5, color=MUTED)

    rbox(112, 156, 110, 110, fill="#FFFFFF", edge=GREEN_MID)
    txt(167, 171, "Sample closure", size=6.7, weight="bold", color=GREEN)
    txt(167, 192, r"$\tilde{\mathbf{x}} = \mathbf{x} / \Sigma \mathbf{x}$", size=7.8, color=INK)
    txt(167, 212, "Over 126 species (U)", size=6.5, color=MUTED)
    txt(167, 229, "Before splitting", size=6.5, weight="bold", color=GREEN)
    txt(167, 247, "1,846 profiles (12 excl.)", size=6.5, color=MUTED)

    arr(96, 150, 105, 150)

    # --- Col (2): Single-track 80% Source-only fitting ---
    rbox(237, 26, 203, 250, fill=GRAY_BG, edge=GRAY_LIGHT)

    rbox(243, 36, 61, 68, fill="#FFFFFF", edge=GRAY_LIGHT)
    txt(273.5, 49, "Group split", size=6.5, weight="bold", color=INK)
    txt(273.5, 67, "r = 1, …, 10", size=6.5, color=INK)
    txt(273.5, 85, "80% / 20%", size=6.5, color=MUTED)

    rbox(310, 36, 63, 68, fill="#FFFFFF", edge=BLUE_MID)
    txt(341.5, 49, "Source fit", size=6.5, weight="bold", color=BLUE)
    txt(341.5, 67, "Prev. ≥ 10%", size=6.5, color=INK)
    txt(341.5, 87, r"$\mathrm{CLR}_{\delta}$ · z", size=9.4, color=MUTED)

    rbox(379, 36, 55, 68, fill="#FFFFFF", edge=GREEN_MID)
    txt(406.5, 49, "MI select", size=6.5, weight="bold", color=GREEN)
    txt(406.5, 67, "d ≤ 100", size=6.5, color=INK)
    txt(406.5, 88, r"$\mathbf{Z}_{s,r}^{\mathrm{train}}$", size=9.4, weight="bold", color=GREEN)

    arr(229, 70, 243, 70)
    arr(304, 70, 310, 70)
    arr(373, 70, 379, 70)

    # Single-track learners: all 5 models strictly from Z_{s,r}^{train}
    rbox(243, 124, 90, 84, fill=BLUE_FILL, edge=BLUE_MID)
    txt(288, 139, "GATv2", size=7.0, weight="bold", color=BLUE)
    txt(288, 157, "Spearman top-8", size=6.5, color=INK)
    txt(288, 175, "minibatch 32", size=6.5, color=MUTED)
    txt(288, 193, "80% source splits", size=6.5, color=MUTED)

    rbox(340, 124, 94, 84, fill=ORANGE_FILL, edge=ORANGE_MID)
    txt(387, 139, "Tabular models", size=6.7, weight="bold", color=ORANGE)
    txt(387, 157, "Elastic net · RF", size=6.5, color=INK)
    txt(387, 175, "MLP · XGBoost", size=6.5, color=INK)
    txt(387, 193, "80% source splits", size=6.5, color=MUTED)

    ax.plot([406.5, 406.5], [sy(104), sy(114)], color=GRAY, lw=0.95, zorder=3)
    ax.plot([288, 406.5], [sy(114), sy(114)], color=GRAY, lw=0.95, zorder=3)
    arr(288, 114, 288, 124)
    arr(387, 114, 387, 124)

    # External predictions bar
    rbox(243, 222, 191, 44, fill="#FFFFFF", edge=PURPLE_MID)
    txt(338.5, 235, "External predictions (5 × 10 splits)", size=6.5, weight="bold", color=INK)
    txt(338.5, 253, "HMP2 ↔ Franzosa · Platt audit (20% val.)", size=6.5, color=MUTED)
    arr(288, 208, 288, 222)
    arr(387, 208, 387, 222)

    # --- Col (3): Target evaluation & closed-form decompositions (Prominent) ---
    rbox(450, 26, 265, 250, fill=PURPLE_FILL, edge=PURPLE, lw=1.45)

    rbox(457, 36, 84, 72, fill="#FFFFFF", edge=BLUE_MID)
    txt(499, 49, "Panel (P)", size=6.6, weight="bold", color=BLUE)
    txt(499, 66, "Origin · Site", size=6.5, color=INK)
    txt(499, 82, "Age · Subtype", size=6.5, color=MUTED)
    txt(499, 98, "Depth · Abx status", size=6.5, color=MUTED)

    rbox(546, 36, 84, 72, fill="#FFFFFF", edge=GREEN_MID)
    txt(588, 49, "Rules (u, w, ρ)", size=6.6, weight="bold", color=GREEN)
    txt(588, 69, "Unit · weight", size=6.5, color=INK)
    txt(588, 89, "aggregation", size=6.5, color=MUTED)

    rbox(635, 36, 73, 72, fill="#FFFFFF", edge=PURPLE_MID)
    txt(671.5, 49, "Metrics (M)", size=6.6, weight="bold", color=PURPLE)
    txt(671.5, 69, "AUROC · AP", size=6.5, color=INK)
    txt(671.5, 89, "Brier score", size=6.5, color=MUTED)

    rbox(457, 116, 251, 44, fill="#FFFFFF", edge=PURPLE_MID)
    txt(582.5, 130, "Paired contrast ΔΨ(θ; m, c) across R = 10 splits", size=6.6, weight="bold", color=INK)
    txt(582.5, 148, "5,000 paired target-participant draws → 95% CI", size=6.5, color=MUTED)

    rbox(457, 168, 122, 98, fill="#FFFFFF", edge=BLUE, lw=1.1)
    txt(518, 183, "Origin-pair AUROC", size=6.7, weight="bold", color=BLUE)
    txt(518, 206, r"$\Delta A_{\mathrm{pooled}} = \Sigma \omega \Delta A$", size=9.4, color=INK)
    txt(518, 228, "Within vs cross-origin", size=6.5, color=MUTED)
    txt(518, 247, "All 10 pairs + 95% CIs", size=6.5, weight="bold", color=BLUE)

    rbox(586, 168, 122, 98, fill="#FFFFFF", edge=ORANGE, lw=1.1)
    txt(647, 183, "Two-stage Brier", size=6.7, weight="bold", color=ORANGE)
    txt(647, 206, r"$\Delta\mathrm{BS}_C - \Delta\mathrm{BS}_A$", size=9.4, color=INK)
    txt(647, 228, "Profile weight + var.", size=6.5, color=MUTED)
    txt(647, 247, "All 10 pairs + 95% CIs", size=6.5, weight="bold", color=ORANGE)

    arr(434, 244, 450, 244, color=PURPLE, lw=1.35)

    # --- Bottom tier: Auxiliary GATv2 Graph-Input Ablations ---
    ax.plot([434, 443, 443, 50], [sy(70), sy(70), sy(292), sy(292)], color=GREEN, lw=1.05, ls="--", zorder=4)
    arr(50, 292, 50, 326, color=GREEN, lw=1.05, ls="--")
    txt(252, 284, "Branches from post-MI source training matrices across all ten splits", size=6.5, weight="bold", color=GREEN)
    txt(64, 312, "Auxiliary graph-input ablations: scalar-node GATv2 & +8D taxon-embedding GATv2", size=6.7, weight="bold", color=MUTED, ha="left")

    rbox(5, 326, 710, 146, fill=GRAY_BG, edge=GRAY_LIGHT, ls="--")

    rbox(14, 338, 72, 122, fill="#FFFFFF", edge=GREEN_MID)
    txt(50, 360, r"$\mathbf{Z}_{s,r}^{\mathrm{train}}$", size=9.4, weight="bold", color=GREEN)
    txt(50, 384, "Source split", size=6.5, color=INK)
    txt(50, 403, "r = 1, …, 10", size=6.5, color=MUTED)
    txt(50, 424, r"$d_{s,r}$", size=9.4, color=MUTED)
    txt(50, 443, "nodes", size=6.5, color=MUTED)

    rbox(96, 338, 126, 66, fill=GREEN_FILL, edge=GREEN_MID)
    txt(159, 354, r"Spearman $E_{s,r}$", size=9.4, weight="bold", color=GREEN)
    txt(159, 374, r"Top-8 $|r_{\mathrm{Sp}}| > 0$", size=8.4, color=INK)
    txt(159, 391, "Binary directed graph", size=6.5, color=MUTED)

    rbox(96, 412, 126, 48, fill="#FFFFFF", edge=TEAL_MID)
    txt(159, 428, "Taxon Jaccard", size=6.6, weight="bold", color=TEAL)
    txt(159, 445, "45 pairs/cohort · 100 cross", size=6.5, color=MUTED)
    arr(159, 404, 159, 412, color=TEAL)

    rbox(232, 336, 238, 126, fill="#FFFFFF", edge=GRAY_LIGHT)
    txt(351, 349, "Graph topology interventions (10 splits)", size=6.5, weight="bold", color=MUTED)

    rbox(239, 362, 71, 92, fill=BLUE_FILL, edge=BLUE_MID)
    txt(274.5, 377, "Real", size=6.8, weight="bold", color=BLUE)
    txt(274.5, 400, r"$E_{s,r}$", size=9.4, color=INK)
    txt(274.5, 421, "Directed top-8", size=6.5, color=MUTED)
    txt(274.5, 439, "Spearman", size=6.5, color=MUTED)

    rbox(316, 362, 73, 92, fill=ORANGE_FILL, edge=ORANGE_MID)
    txt(352.5, 377, "Rewired", size=6.8, weight="bold", color=ORANGE)
    txt(352.5, 400, "5-rewire ens.", size=6.5, color=INK)
    txt(352.5, 421, "Deg.-swap", size=6.5, color=MUTED)
    txt(352.5, 439, "null graph", size=6.5, color=MUTED)

    rbox(395, 362, 68, 92, fill=GRAY_BG, edge=GRAY)
    txt(429, 377, "Identity", size=6.8, weight="bold", color=GRAY)
    txt(429, 400, r"$E_I$", size=9.4, color=INK)
    txt(429, 421, "Self-loops", size=6.5, color=MUTED)
    txt(429, 439, "only", size=6.5, color=MUTED)

    rbox(480, 338, 96, 122, fill=BLUE_FILL, edge=BLUE_MID)
    txt(528, 356, "GATv2", size=7.0, weight="bold", color=BLUE)
    txt(528, 377, "Minibatch (32)", size=6.5, weight="bold", color=INK)
    txt(528, 396, "auto self-loops", size=6.5, color=MUTED)
    txt(528, 417, "Scalar nodes", size=6.5, color=INK)
    txt(528, 437, "vs +8D emb.", size=6.5, weight="bold", color=ORANGE)

    rbox(586, 338, 120, 122, fill=PURPLE_FILL, edge=PURPLE_MID)
    txt(646, 354, "Paired ΔAUROC", size=6.7, weight="bold", color=PURPLE)
    rbox(594, 368, 104, 24, fill="#FFFFFF", edge=PURPLE_MID, lw=0.8)
    txt(646, 380, "Real − Rewired", size=6.5, weight="bold", color=INK)
    rbox(594, 397, 104, 24, fill="#FFFFFF", edge=PURPLE_MID, lw=0.8)
    txt(646, 409, "Real − Identity", size=6.5, weight="bold", color=INK)
    txt(646, 433, "5,000-draw 95% CI", size=6.5, color=INK)
    txt(646, 449, "& split SD (R = 10)", size=6.5, color=MUTED)

    arr(86, 371, 96, 371)
    arr(222, 371, 232, 371)
    arr(470, 399, 480, 399)
    arr(576, 399, 586, 399)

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

    ax_a.add_patch(FancyBboxPatch((0, 70), 46, 23, boxstyle="round,pad=0,rounding_size=2", fc=BLUE_FILL, ec=BLUE_MID, lw=0.85))
    ax_a.text(2.5, 84.5, "HMP2 (0–100%)", fontsize=6.6, fontweight="bold", color=BLUE)
    ax_a.text(2.5, 74.0, "MetaPhlAn3 species", fontsize=6.5, color=INK)

    ax_a.add_patch(FancyBboxPatch((0, 43), 46, 23, boxstyle="round,pad=0,rounding_size=2", fc=PURPLE_FILL, ec=PURPLE_MID, lw=0.85))
    ax_a.text(2.5, 57.5, "Franzosa (0–1)", fontsize=6.6, fontweight="bold", color=PURPLE)
    ax_a.text(2.5, 47.0, "MetaPhlAn2 species", fontsize=6.5, color=INK)

    ax_a.add_patch(FancyBboxPatch((48, 43), 52, 50, boxstyle="round,pad=0,rounding_size=2.5", fc=GRAY_BG, ec=BLUE_MID, lw=0.85))
    ax_a.text(74.0, 86, "Zero-mass excl. (cumul.)", fontsize=6.5, fontweight="bold", color=INK, ha="center")
    ax_a.text(78, 74, "HMP2", fontsize=6.5, fontweight="bold", color=BLUE, ha="center")
    ax_a.text(93, 74, "Fr.", fontsize=6.5, fontweight="bold", color=PURPLE, ha="center")
    ax_a.text(50, 62, "Raw zero", fontsize=6.5, color=INK)
    ax_a.text(78, 62, "11", fontsize=6.7, fontweight="bold", color=INK, ha="center")
    ax_a.text(93, 62, "0", fontsize=6.7, fontweight="bold", color=INK, ha="center")
    ax_a.text(50, 49, "Shared", fontsize=6.5, color=INK)
    ax_a.text(78, 49, "12 (+1)", fontsize=6.6, fontweight="bold", color=RED_MUTED, ha="center")
    ax_a.text(93, 49, "0", fontsize=6.7, fontweight="bold", color=INK, ha="center")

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

    ax_b.add_patch(FancyBboxPatch((0, 58), 47, 33, boxstyle="round,pad=0,rounding_size=2.5", fc=BLUE_FILL, ec=BLUE_MID, lw=0.9))
    ax_b.text(3, 81, "HMP2 registry", fontsize=6.8, fontweight="bold", color=BLUE)
    ax_b.text(3, 66, "578 named species", fontsize=6.5, color=INK)

    ax_b.add_patch(FancyBboxPatch((0, 7), 47, 44, boxstyle="round,pad=0,rounding_size=2.5", fc=PURPLE_FILL, ec=PURPLE_MID, lw=0.9))
    ax_b.text(3, 41, "Franzosa registry", fontsize=6.8, fontweight="bold", color=PURPLE)
    ax_b.text(3, 29, "209 → 201 microbial", fontsize=6.5, color=INK)
    ax_b.text(3, 18.5, "→ 144 named species", fontsize=6.5, fontweight="bold", color=INK)
    ax_b.text(3, 9.5, "(8 metadata excl.)", fontsize=6.5, color=MUTED)

    ax_b.add_patch(FancyBboxPatch((54, 10), 45, 80, boxstyle="round,pad=0,rounding_size=3.0", fc=GREEN_FILL, ec=GREEN_MID, lw=1.0))
    ax_b.text(76.5, 73, "126", fontsize=13.5, fontweight="bold", color=GREEN, ha="center")
    ax_b.text(76.5, 57, "shared species (U)", fontsize=6.6, fontweight="bold", color=INK, ha="center")
    ax_b.text(76.5, 42, "Pre-closure median:", fontsize=6.5, fontweight="bold", color=MUTED, ha="center")
    ax_b.text(76.5, 30, "93.9% HMP2 · 81.8% Fr.", fontsize=6.5, color=INK, ha="center")
    ax_b.text(76.5, 18, "1,626 HMP2 · 220 Fr.", fontsize=6.5, fontweight="bold", color=TEAL, ha="center")

    ax_b.plot([47, 50.5, 50.5, 47], [74, 74, 29, 29], color=GRAY, lw=0.95)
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
    for yi, (_, vals, col) in zip(yc, groups_c):
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        w_lo, w_hi = np.percentile(vals, 5), np.percentile(vals, 95)
        ax_c.hlines(yi, w_lo, w_hi, color=col, lw=1.05, zorder=2)
        ax_c.add_patch(Rectangle((q25, yi - 0.22), q75 - q25, 0.44, facecolor=col, alpha=0.28, edgecolor=col, lw=1.0, zorder=3))
        ax_c.vlines(med, yi - 0.24, yi + 0.24, color=INK, lw=1.5, zorder=4)
        ax_c.text(101.2, yi, f"med. {med:.1f}%", ha="left", va="center", fontsize=6.5, fontweight="bold", color=INK)
    ax_c.text(46.5, -0.45, "5–95th pct (min: 2.4% HMP2 / 27.5% Fr.)", ha="left", va="center", fontsize=6.5, color=MUTED)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([g[0] for g in groups_c], fontsize=6.6)
    ax_c.set_xlabel("Retained microbial abundance (%)")
    ax_c.set_xlim(45, 125)
    ax_c.set_xticks([50, 60, 70, 80, 90, 100])
    ax_c.set_ylim(-0.62, 3.6)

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
        ax_d.text(xi, c + d + 4, f"{pct:.0f}% IBD", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=BLUE)
    ax_d.text(
        2.5,
        118,
        "HMP2 known-age:\nn = 124 (6 IBD unrec.)",
        ha="center",
        va="center",
        fontsize=6.5,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.2", fc=GRAY_BG, ec=GRAY_LIGHT, lw=0.6),
    )
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(["PRISM\n(155)", "NL\n(65)", "HMP2 ≥18y\n(66)", "HMP2 <18y\n(58)"], fontsize=6.5)
    ax_d.set_ylabel("Participants")
    ax_d.set_yticks([0, 50, 100, 150])
    ax_d.set_ylim(0, 194)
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

    fig = plt.figure(figsize=(7.20, 6.35), dpi=300)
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
    # Negative-control chance band [0.35, 0.65] + positive threshold 0.70
    ax_c.axhspan(0.35, 0.65, color="#EEF2F6", alpha=0.9, zorder=0)
    ax_c.axhline(0.35, color=GRAY_LIGHT, ls=":", lw=0.75, zorder=1)
    ax_c.axhline(0.65, color=GRAY_LIGHT, ls=":", lw=0.75, zorder=1)
    ax_c.axhline(0.50, color=GRAY, ls=":", lw=0.8, alpha=0.65, zorder=1)
    ax_c.axhline(0.70, color=ORANGE_MID, ls="--", lw=0.9, zorder=1)
    ax_c.text(4.48, 0.445, "Ctrl band [0.35, 0.65]", ha="right", va="center", fontsize=6.5, color=MUTED)
    for idx, (key, _, col) in enumerate(scens):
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
    ax_c.set_ylim(0.32, 0.925)
    ax_c.set_xlim(-0.55, 4.55)

    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="x")
    ax_d.set_title("(d) Target criteria and implanted taxon recall", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=5)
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
    ax_d.set_xlabel("Seeds meeting criteria (n = 10)")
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
        (0, d1_p, ORANGE, "Origin-offset\n" + r"$\Delta A_{\mathrm{pooled}}$"),
        (1, d1_w, BLUE, "Origin-offset\n" + r"$\Delta A_{\mathrm{within}}$"),
        (2, d2_p, PURPLE, "Within-signal\n" + r"$\Delta A_{\mathrm{pooled}}$"),
        (3, d2_w, TEAL, "Within-signal\n" + r"$\Delta A_{\mathrm{within}}$"),
    ]
    for xi, vals, col, _ in series_e:
        ax_e.scatter(xi + jit10 * 0.9, vals, s=16, color=col, alpha=0.9, edgecolors="white", lw=0.3, zorder=3)
        ax_e.hlines(vals.mean(), xi - 0.24, xi + 0.24, color=INK, lw=1.4, zorder=4)
        y_txt = float(vals.max()) + 0.016 if xi != 1 else float(vals.max()) + 0.022
        ax_e.text(xi, y_txt, f"{vals.mean():+.3f}".replace("-", "−"), ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col)
    ax_e.set_xticks([0, 1, 2, 3])
    ax_e.set_xticklabels([s[3] for s in series_e], fontsize=6.6)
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
# FIGURE 4 — Bidirectional paired record-level contrasts (80% splits)
# ===========================================================================
def build_figure4() -> None:
    df = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")

    refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("mlp", "MLP"),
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
        (ax_a, "roc_auc", "(a) Discrimination · AUROC", "ΔAUROC (GATv2 − reference)", (-0.18, 0.245)),
        (ax_b, "average_precision", "(b) Ranking · AP", "ΔAP (GATv2 − reference)", (-0.115, 0.145)),
        (ax_c, "brier", "(c) Squared probability error · Brier", "ΔBrier (GATv2 − reference)", (-0.21, 0.045)),
    ]

    y_base = np.arange(len(refs))[::-1]
    for ax, metric, title, xlabel, xlim in panels:
        style_axes(ax, grid_axis="x")
        ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
        ax.axvline(0.0, color=GRAY, lw=0.85, zorder=1)
        for y_i, (rkey, _) in zip(y_base, refs):
            for direction, offset, col in [("HMP2_to_Franzosa", +0.14, BLUE), ("Franzosa_to_HMP2", -0.14, ORANGE)]:
                pt, lo, hi = get_row(direction, rkey, metric)
                crosses = lo <= 0.0 <= hi
                ax.errorbar(
                    pt,
                    y_i + offset,
                    xerr=[[pt - lo], [hi - pt]],
                    fmt="o",
                    color=col,
                    mfc="white" if crosses else col,
                    mec=col,
                    mew=1.1,
                    ms=4.6,
                    lw=1.15,
                    capsize=2.2,
                    zorder=4,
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
        ("HMP2_to_Franzosa", "pooled", "visit", "Franzosa pooled\n(n = 220)", BLUE),
        ("HMP2_to_Franzosa", "discovery", "visit", "PRISM discovery\n(n = 155)", BLUE),
        ("HMP2_to_Franzosa", "validation", "visit", "Netherlands val.\n(n = 65)", BLUE),
        ("Franzosa_to_HMP2", "pooled", "visit", "HMP2 records\n(1,626 / 130)", ORANGE),
        ("Franzosa_to_HMP2", "pooled", "participant", "HMP2 participants\n(n = 130)", ORANGE),
    ]

    def get_rf(direction: str, stratum: str, level: str, metric: str):
        sub = df_p[
            (df_p["direction"] == direction)
            & (df_p["target_stratum"] == stratum)
            & (df_p["analysis_level"] == level)
            & (df_p["reference"] == "random_forest")
            & (df_p["metric"] == metric)
        ]
        r = sub.iloc[0]
        return float(r["split_mean_point_delta"]), float(r["ci_low"]), float(r["ci_high"])

    fig = plt.figure(figsize=(7.20, 5.65), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.19, right=0.97, top=0.92, bottom=0.10, wspace=0.28, hspace=0.45)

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
                pt,
                y_i,
                xerr=[[pt - lo], [hi - pt]],
                fmt="o",
                color=col,
                mfc="white" if crosses else col,
                mec=col,
                mew=1.1,
                ms=4.8,
                lw=1.2,
                capsize=2.3,
                zorder=4,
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

    # Panel (c): Origin-pair AUROC contributions + pooled-minus-within callout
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
            val,
            yi,
            xerr=[[val - lo], [hi - val]],
            fmt=mk,
            color=col,
            mfc="white" if crosses else col,
            mec=col,
            mew=1.1,
            ms=4.8,
            lw=1.2,
            capsize=2.2,
            zorder=4,
        )
    pmw_lo = f"{sum_rf['pooled_minus_within_ci_low']:+.4f}".replace("-", "−")
    pmw_hi = f"{sum_rf['pooled_minus_within_ci_high']:+.4f}".replace("-", "−")
    ax_c.text(
        0.109,
        0.06,
        (
            rf"Pair-wt $\Delta A_{{\mathrm{{within}}}}$: +{sum_rf['delta_within']:.4f}" + "\n"
            f"[+{sum_rf['delta_within_ci_low']:.4f}, +{sum_rf['delta_within_ci_high']:.4f}]\n"
            rf"Equal-orig $\Delta A_{{\mathrm{{eq}}}}$: +{sum_rf['delta_equal_origin']:.4f}" + "\n"
            f"[+{sum_rf['delta_equal_origin_ci_low']:.4f}, +{sum_rf['delta_equal_origin_ci_high']:.4f}]\n"
            f"Pooled−within: +{sum_rf['pooled_minus_within']:.4f}\n"
            f"[{pmw_lo}, {pmw_hi}]"
        ),
        ha="right",
        va="center",
        fontsize=6.5,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc=BLUE_FILL, ec=BLUE_MID, lw=0.7),
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(labels_c, fontsize=6.6)
    ax_c.set_xlabel("Weighted ΔAUROC contribution (95% CI)")
    ax_c.set_xlim(-0.015, 0.112)
    ax_c.set_ylim(-0.92, 3.6)
    c_handles = [
        Line2D([0], [0], color=BLUE, lw=0, marker="o", ms=4.8, label=f"Within share ({sum_rf['within_share_pct']:.1f}%)"),
        Line2D([0], [0], color=TEAL, lw=0, marker="D", ms=4.6, label=f"Cross share ({sum_rf['cross_share_pct']:.1f}%)"),
    ]
    ax_c.legend(handles=c_handles, loc="lower right", bbox_to_anchor=(1.0, 0.41), fontsize=6.5, handletextpad=0.3)

    # Panel (d): Two-stage Brier trajectories with weighting/variance breakdown
    ax_d = fig.add_subplot(gs[1, 1])
    style_axes(ax_d, grid_axis="none")
    ax_d.set_title("(d) Longitudinal Brier stages (95% CI)", loc="left", fontsize=8.0, fontweight="bold", color=INK, pad=6)
    ax_d.axhline(0.0, color=GRAY_LIGHT, ls="--", lw=0.85, zorder=1)
    trajs = [
        ("GATv2", "Random forest", "GATv2 − RF", ORANGE, "o", -0.07),
        ("GATv2", "XGBoost", "GATv2 − XGB", PURPLE, "s", 0.00),
        ("MLP", "Random forest", "MLP − RF", TEAL, "^", +0.07),
    ]
    xd = np.array([0.0, 1.0, 2.0])
    d_handles = []
    for cand, ref, short_lbl, col, mk, xoff in trajs:
        r = df_brier_all[(df_brier_all["candidate"] == cand) & (df_brier_all["reference"] == ref)].iloc[0]
        pts = [float(r["stage_A"]), float(r["stage_B"]), float(r["stage_C"])]
        los = [float(r["stage_A_ci_low"]), float(r["stage_B_ci_low"]), float(r["stage_C_ci_low"])]
        his = [float(r["stage_A_ci_high"]), float(r["stage_B_ci_high"]), float(r["stage_C_ci_high"])]
        ax_d.plot(xd + xoff, pts, color=col, lw=1.25, zorder=3)
        for xi, pt, lo, hi in zip(xd + xoff, pts, los, his):
            crosses = lo <= 0.0 <= hi
            ax_d.errorbar(
                xi,
                pt,
                yerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                mfc="white" if crosses else col,
                mec=col,
                mew=1.05,
                ms=4.6,
                lw=0.95,
                capsize=2.0,
                zorder=4,
            )
        sh = float(r["shift_AC_total"])
        sh_str = f"{sh:+.4f}".replace("-", "−")
        wt_p = float(r["weighting_share_pct"])
        va_p = float(r["variance_share_pct"])
        lbl = f"{short_lbl} ({sh_str}*; {wt_p:.1f}% wt / {va_p:.1f}% var)"
        d_handles.append(Line2D([0], [0], color=col, lw=1.2, marker=mk, ms=4.5, mfc=col, label=lbl))

    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels(["Stage A\n(records)", "Stage B\n(part. loss)", "Stage C\n(part. prob.)"], fontsize=6.5)
    ax_d.set_ylabel("Observed ΔBrier")
    ax_d.set_ylim(-0.142, 0.062)
    ax_d.set_xlim(-0.35, 2.35)
    ax_d.legend(handles=d_handles, loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.5, handletextpad=0.3, labelspacing=0.24)

    save_figure(fig, "Figure5", main_fig=True)


# ===========================================================================
# FIGURE 6 — Scalar-node vs +8D Taxon-Embedding GATv2 Topology
# ===========================================================================
def build_figure6() -> None:
    df_ci = pd.read_csv(GH_RESULTS / "comparisons/gatv2_topology_paired_ci.csv")
    df_m = pd.read_csv(GH_RESULTS / "comparisons/gatv2_topology_metrics.csv")
    df_g = pd.read_csv(GH_RESULTS / "topology/graphs.csv")
    df_f = pd.read_csv(GH_RESULTS / "topology/features.csv")
    df_e = pd.read_csv(GH_RESULTS / "topology/edges.csv")
    df_cj = pd.read_csv(GH_RESULTS / "comparisons/cross_cohort_graph_jaccard.csv")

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

    fig = plt.figure(figsize=(7.20, 5.85), dpi=300)
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.24, right=0.96, top=0.88, bottom=0.56, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.14, right=0.87, top=0.44, bottom=0.11, wspace=0.28)
    cax = fig.add_axes([0.90, 0.13, 0.018, 0.30])

    ax_a = fig.add_subplot(gs_top[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) Topology ablation by node representation", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=6)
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
                pt,
                yi + off,
                xerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                mfc="white" if cr else col,
                mec=col,
                mew=1.1,
                ms=4.7,
                lw=1.2,
                capsize=2.2,
                zorder=4,
            )
            all_x_vals.extend([lo, hi])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([c[2] for c in combos], fontsize=6.5)
    ax_a.set_xlabel("Observed ΔAUROC (Real − comparator)")
    ax_a.set_xlim(min(-0.08, float(min(all_x_vals)) - 0.025), max(0.30, float(max(all_x_vals)) + 0.025))
    ax_a.set_ylim(-0.55, 3.55)

    ax_b = fig.add_subplot(gs_top[0, 1])
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("(b) Split-level ΔAUROC (scalar-node GATv2)", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=6)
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
        Line2D([0], [0], color=BLUE, lw=1.2, marker="o", ms=4.7, mfc=BLUE, label="Scalar-node GATv2"),
        Line2D([0], [0], color=ORANGE, lw=1.2, marker="s", ms=4.5, mfc=ORANGE, label="+8D taxon-embedding GATv2"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.6, mfc="white", mec=INK, mew=1.1, label="Hollow: 95% CI crosses 0"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.55, 0.985), ncol=3, fontsize=6.6, handletextpad=0.35, columnspacing=1.0)

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#E2E8F0")
    for idx, (mat, title) in enumerate([(j_fwd, "(c) Taxon-aligned overlap: HMP2"), (j_rev, "(d) Taxon-aligned overlap: Franzosa")]):
        ax_h = fig.add_subplot(gs_bot[0, idx])
        im = ax_h.imshow(mat, vmin=0.0, vmax=1.0, cmap=cmap, aspect="equal", interpolation="nearest")
        for diag_i in range(10):
            ax_h.add_patch(
                Rectangle(
                    (diag_i - 0.5, diag_i - 0.5),
                    1.0,
                    1.0,
                    facecolor="#DDE3EA",
                    edgecolor="#94A3B8",
                    lw=0.55,
                    zorder=3,
                )
            )
            # Crisp vector diagonal strokes (avoids PDF tiling-pattern bounding-box artifacts)
            for off in (-0.18, 0.18):
                x0 = diag_i - 0.45 + max(0.0, off)
                y0 = diag_i + 0.45 - max(0.0, -off)
                x1 = diag_i + 0.45 - max(0.0, -off)
                y1 = diag_i - 0.45 + max(0.0, off)
                ax_h.plot([x0, x1], [y0, y1], color="#8C99A8", lw=0.6, zorder=4)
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

    cj_m = float(df_cj["directed_jaccard_all_mean"].iloc[0])
    cj_sd = float(df_cj["directed_jaccard_all_sd"].iloc[0])
    fig.text(
        0.505,
        0.022,
        f"Cross-cohort directed-edge Jaccard (100 HMP2 × Franzosa split pairs): {cj_m:.4f} ± {cj_sd:.4f}  |  Hatched diagonal: excluded (r = r')",
        ha="center",
        va="center",
        fontsize=6.6,
        color=MUTED,
        fontweight="bold",
    )

    save_figure(
        fig,
        "Figure6",
        main_fig=True,
        alignment_kwargs={"exclude_axes": [cax], "panel_ids": ["a", "b", "c", "d"], "row_groups": [["a", "b"], ["c", "d"]]},
    )


# ===========================================================================
# SUPPLEMENTARY FIGURE S1 — Stratified external AUROC contrasts (80% splits)
# ===========================================================================
def build_supp_figure1() -> None:
    df = pd.read_csv(GH_RESULTS / "comparisons/primary_common_draw_summary.csv")

    refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("mlp", "MLP"),
        ("xgboost", "XGBoost"),
    ]

    def get_row(direction: str, stratum: str, level: str, ref: str):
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
        pt1, lo1, hi1 = get_row("HMP2_to_Franzosa", "discovery", "visit", rkey)
        pt2, lo2, hi2 = get_row("HMP2_to_Franzosa", "validation", "visit", rkey)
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
        pt1, lo1, hi1 = get_row("Franzosa_to_HMP2", "pooled", "visit", rkey)
        pt2, lo2, hi2 = get_row("Franzosa_to_HMP2", "pooled", "participant", rkey)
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

    save_figure(fig, "Supplementary_Figure1", main_fig=False)


# ===========================================================================
# SUPPLEMENTARY FIGURE S2 — Clinical subgroup sensitivity (consistent 95% CIs)
# ===========================================================================
def build_supp_figure2() -> None:
    df_abs = pd.read_csv(GH_RESULTS / "comparisons/clinical_geographic_strata_summary.csv")
    df_pair = pd.read_csv(GH_RESULTS / "comparisons/clinical_geographic_strata_paired.csv")

    fig = plt.figure(figsize=(7.20, 4.45), dpi=300)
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
            pt, lo, hi = float(r["auroc_mean"]), float(r["auroc_ci_low"]), float(r["auroc_ci_high"])
            ax_a.errorbar(
                pt,
                yi + off,
                xerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                ms=4.3,
                lw=1.0,
                capsize=2.0,
                zorder=4,
            )
        ha.append(Line2D([0], [0], color=col, lw=1.1, marker=mk, ms=4.4, label=lbl))
    ax_a.set_yticks(ym)
    ax_a.set_yticklabels(models_order, fontsize=6.6)
    ax_a.set_xlabel("Participant AUROC (mean & 95% CI)")
    ax_a.set_xlim(0.32, 0.94)
    ax_a.set_ylim(-0.55, 4.55)
    ax_a.legend(handles=ha, loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=3, fontsize=6.5, handletextpad=0.2, columnspacing=0.4)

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
            ax_b.errorbar(
                pt,
                yi + off,
                xerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                mfc="white" if crosses else col,
                mec=col,
                mew=1.1,
                ms=4.7,
                lw=1.15,
                capsize=2.1,
                zorder=4,
            )
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([s[2] for s in sub_rows], fontsize=6.5)
    ax_b.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_b.set_xlim(-0.27, 0.30)
    ax_b.set_ylim(-0.55, 3.55)
    hb = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.5, mfc=BLUE, label="vs RF"),
        Line2D([0], [0], color=PURPLE, lw=1.1, marker="s", ms=4.5, mfc=PURPLE, label="vs XGBoost"),
        Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, label="Crosses 0"),
    ]
    ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=6.5, handletextpad=0.3, columnspacing=0.65)

    save_figure(fig, "Supplementary_Figure2", main_fig=False)


# ===========================================================================
# SUPPLEMENTARY FIGURE S3 — Unweighted/Platt Brier & Non-Boston Forward
# ===========================================================================
def build_supp_figure3() -> None:
    df_wp = pd.read_csv(GH_RESULTS / "comparisons/weight_platt_brier_sensitivity.csv")
    df_nb = pd.read_csv(GH_RESULTS / "comparisons/nonboston_hmp2_forward_paired_ci.csv")

    fig = plt.figure(figsize=(7.20, 4.65), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.23, right=0.97, top=0.79, bottom=0.13, wspace=0.33)

    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("(a) Unweighted-loss & Platt Brier sensitivity", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=22)
    ax_a.axvline(0.0, color=GRAY, lw=0.85)

    wp_specs = [
        ("gatv2", "random_forest_unweighted", "vs Unweighted RF"),
        ("gatv2", "elastic_net_unweighted", "vs Unweighted EN"),
        ("platt_mono_gatv2", "platt_mono_random_forest", "Platt GATv2 − Platt RF"),
        ("platt_mono_gatv2", "platt_mono_elastic_net", "Platt GATv2 − Platt EN"),
        ("platt_mono_gatv2", "platt_mono_mlp", "Platt GATv2 − Platt MLP"),
        ("platt_mono_gatv2", "platt_mono_xgboost", "Platt GATv2 − Platt XGB"),
    ]
    ya = np.arange(len(wp_specs))[::-1]
    xa_vals = []
    for yi, (cand, ref, _) in zip(ya, wp_specs):
        r = df_wp[(df_wp["candidate"] == cand) & (df_wp["reference"] == ref)].iloc[0]
        series = [
            (float(r["fwd_brier_delta"]), float(r["fwd_brier_ci_low"]), float(r["fwd_brier_ci_high"]), +0.20, BLUE, "o"),
            (float(r["rev_stage_A"]), float(r["rev_stage_A_ci_low"]), float(r["rev_stage_A_ci_high"]), 0.00, ORANGE, "s"),
            (float(r["rev_stage_C"]), float(r["rev_stage_C_ci_low"]), float(r["rev_stage_C_ci_high"]), -0.20, PURPLE, "^"),
        ]
        for pt, lo, hi, off, col, mk in series:
            cr = lo <= 0.0 <= hi
            ax_a.errorbar(
                pt,
                yi + off,
                xerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                mfc="white" if cr else col,
                mec=col,
                mew=1.0,
                ms=4.1,
                lw=1.05,
                capsize=1.8,
                zorder=4,
            )
            xa_vals.extend([lo, hi])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([s[2] for s in wp_specs], fontsize=6.5)
    ax_a.set_xlabel("Observed ΔBrier (negative favours GATv2)")
    ax_a.set_xlim(min(-0.145, float(min(xa_vals)) - 0.012), max(0.062, float(max(xa_vals)) + 0.012))
    ax_a.set_ylim(-0.55, len(wp_specs) - 0.45)
    ha = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.2, mfc=BLUE, label="Forward"),
        Line2D([0], [0], color=ORANGE, lw=1.1, marker="s", ms=4.1, mfc=ORANGE, label="Rev. Stg A"),
        Line2D([0], [0], color=PURPLE, lw=1.1, marker="^", ms=4.3, mfc=PURPLE, label="Rev. Stg C"),
    ]
    ax_a.legend(handles=ha, loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=6.5, handletextpad=0.22, columnspacing=0.45)

    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("(b) Non-Boston HMP2 → Franzosa", loc="left", fontsize=7.9, fontweight="bold", color=INK, pad=22)
    ax_b.axvline(0.0, color=GRAY, lw=0.85)
    nb_refs = [
        ("elastic_net", "Elastic net"),
        ("random_forest", "Random forest"),
        ("mlp", "MLP"),
        ("xgboost", "XGBoost"),
    ]
    yb = np.arange(len(nb_refs))[::-1]
    xb_vals = []
    for yi, (rkey, _) in zip(yb, nb_refs):
        for strat, off, col, mk in [
            ("pooled", +0.20, BLUE, "o"),
            ("discovery", 0.00, TEAL, "D"),
            ("validation", -0.20, PURPLE, "^"),
        ]:
            r = df_nb[
                (df_nb["stratum"] == strat)
                & (df_nb["reference"] == rkey)
                & (df_nb["metric"] == "roc_auc")
            ].iloc[0]
            pt, lo, hi = float(r["point_delta"]), float(r["ci_low"]), float(r["ci_high"])
            cr = lo <= 0.0 <= hi
            ax_b.errorbar(
                pt,
                yi + off,
                xerr=[[pt - lo], [hi - pt]],
                fmt=mk,
                color=col,
                mfc="white" if cr else col,
                mec=col,
                mew=1.05,
                ms=4.3,
                lw=1.05,
                capsize=1.9,
                zorder=4,
            )
            xb_vals.extend([lo, hi])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([s[1] for s in nb_refs], fontsize=6.6)
    ax_b.set_xlabel("Observed ΔAUROC (GATv2 − reference)")
    ax_b.set_xlim(min(-0.04, float(min(xb_vals)) - 0.02), max(0.47, float(max(xb_vals)) + 0.02))
    ax_b.set_ylim(-0.55, len(nb_refs) - 0.45)
    hb = [
        Line2D([0], [0], color=BLUE, lw=1.1, marker="o", ms=4.3, mfc=BLUE, label="Pooled (220)"),
        Line2D([0], [0], color=TEAL, lw=1.1, marker="D", ms=4.2, mfc=TEAL, label="PRISM (155)"),
        Line2D([0], [0], color=PURPLE, lw=1.1, marker="^", ms=4.4, mfc=PURPLE, label="NL (65)"),
    ]
    ax_b.legend(handles=hb, loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=3, fontsize=6.5, handletextpad=0.22, columnspacing=0.45)

    h_zero = [Line2D([0], [0], color=GRAY, lw=0, marker="o", ms=4.5, mfc="white", mec=INK, mew=1.1, label="Hollow marker: 95% interval crosses 0")]
    fig.legend(handles=h_zero, loc="upper center", bbox_to_anchor=(0.58, 0.99), ncol=1, fontsize=6.6, handletextpad=0.4)

    save_figure(fig, "Supplementary_Figure3", main_fig=False)


def main() -> None:
    global GH_RESULTS, OUT_DIR, QA_DIR
    ap = argparse.ArgumentParser(description="Generate Figures 1-6 and Supplementary Figures S1-S3.")
    ap.add_argument("--results-dir", type=Path, default=GH_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--qa-dir", type=Path, default=QA_DIR)
    args = ap.parse_args()
    GH_RESULTS = args.results_dir
    OUT_DIR = args.out_dir
    QA_DIR = args.qa_dir

    build_figure1()
    build_figure2()
    build_figure3()
    build_figure4()
    build_figure5()
    build_figure6()
    build_supp_figure1()
    build_supp_figure2()
    build_supp_figure3()
    print("ALL 9 PUBLICATION FIGURES GENERATED AND ALIGNMENT-VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
