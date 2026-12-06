"""Draw the CI-equipped target-specific contrasts and decompositions in Figure 5."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK = "#1E293B"
BLUE = "#2B6C94"
BLUE_MID = "#4C8CB4"
BLUE_FILL = "#EEF6FB"
TEAL = "#2A847D"
ORANGE = "#B26430"
PURPLE = "#6F5096"
GRAY = "#64748B"
GRAY_LIGHT = "#CBD5E1"


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=INK, length=3.0)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def render_figure5(root: Path, output_dir: Path) -> None:
    res_dir = root / "results"
    df_p = pd.read_csv(res_dir / "comparisons/primary_common_draw_summary.csv")
    df_auroc_comp = pd.read_csv(res_dir / "comparisons/auroc_decomposition_components_all_models.csv")
    df_auroc_sum = pd.read_csv(res_dir / "comparisons/auroc_decomposition_all_models.csv")
    df_brier_all = pd.read_csv(res_dir / "comparisons/brier_decomposition_all_models.csv")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    targets = [
        ("HMP2_to_PRISM", "pooled", "visit", "Franzosa pooled\n(n = 220)", BLUE),
        ("HMP2_to_PRISM", "discovery", "visit", "PRISM discovery\n(n = 155)", BLUE),
        ("HMP2_to_PRISM", "validation", "visit", "Netherlands val.\n(n = 65)", BLUE),
        ("PRISM_to_HMP2", "pooled", "visit", "HMP2 records\n(1,626 / 130)", ORANGE),
        ("PRISM_to_HMP2", "pooled", "participant", "HMP2 participants\n(n = 130)", ORANGE),
    ]

    def get_rf(direction: str, stratum: str, level: str, metric: str) -> tuple[float, float, float]:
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
        0.083, 0.25,
        f"Within-origin ΔA: +{sum_rf['delta_within']:.4f}\n[+{sum_rf['delta_within_ci_low']:.4f}, +{sum_rf['delta_within_ci_high']:.4f}]",
        ha="right", va="center", fontsize=6.4, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=BLUE_FILL, ec=BLUE_MID, lw=0.7),
    )
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(labels_c, fontsize=6.6)
    ax_c.set_xlabel("Weighted ΔAUROC contribution (95% CI)")
    ax_c.set_xlim(-0.015, 0.087)
    ax_c.set_ylim(-0.6, 3.6)
    c_handles = [
        Line2D([0], [0], color=BLUE, lw=0, marker="o", ms=4.8, label="Within share (53.7%)"),
        Line2D([0], [0], color=TEAL, lw=0, marker="D", ms=4.6, label="Cross share (46.3%)"),
    ]
    ax_c.legend(handles=c_handles, loc="lower right", bbox_to_anchor=(1.0, 0.36), fontsize=6.4, handletextpad=0.3)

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
    ax_d.set_ylim(-0.128, 0.062)
    ax_d.set_xlim(-0.35, 2.35)
    ax_d.legend(handles=d_handles, loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.4, handletextpad=0.35, labelspacing=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_kw = {"bbox_inches": "tight", "pad_inches": 0.04}
    for stem in ("Figure5", "Figure_5"):
        fig.savefig(output_dir / f"{stem}.pdf", **save_kw)
        fig.savefig(output_dir / f"{stem}.png", dpi=600, **save_kw)
    fig.savefig(output_dir / "Figure5.svg", **save_kw)
    fig.savefig(output_dir / "Figure5.tiff", dpi=600, **save_kw)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: current directory).")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    render_figure5(args.root.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
