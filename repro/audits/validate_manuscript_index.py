#!/usr/bin/env python3
"""Verify all 24 manuscript and supplementary displays, unified 80%-split prediction release,
10-pair decompositions, graph inputs, and known-truth synthetic controls."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

from validate_topology import validate_topology
from validate_truth_acceptance import validate_truth

EXPECTED = (
    {f"Figure{i}" for i in range(1, 7)}
    | {f"Table{i}" for i in range(1, 5)}
    | {f"SuppTable{i}" for i in range(1, 12)}
    | {"SuppFigureS1", "SuppFigureS2", "SuppFigureS3"}
)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()

    with (root / "results/display_sources.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = [r["display_id"] for r in rows]
    require(len(ids) == len(set(ids)) and set(ids) == EXPECTED, f"Display ID mismatch: {set(ids) ^ EXPECTED}")
    for r in rows:
        require(bool(r["interpretation"].strip()), f"Missing interpretation for {r['display_id']}")
        for src in r["source_object"].split(";"):
            p = (root / src).resolve()
            require(p.is_relative_to(root) and p.is_file(), f"Missing source file: {src}")

    # 1. Verify unified 80%-split 5-model prediction release (92,300 rows)
    pred = pd.read_csv(root / "results/predictions/external_predictions_5models.csv.gz", keep_default_na=False)
    require(len(pred) == 92300, f"Expected 92,300 predictions, got {len(pred)}")
    require(set(pred["model"]) == {"gatv2", "elastic_net", "random_forest", "mlp", "xgboost"}, "Unexpected model IDs")
    require(set(pred["direction"]) == {"HMP2_to_Franzosa", "Franzosa_to_HMP2"}, "Unexpected direction IDs")

    # 2. Verify record_scores_by_fit matches primary_common_draw_summary & Platt raw audit to 1e-6
    rec = pd.read_csv(root / "results/source_data/record_scores_by_fit.csv")
    pri = pd.read_csv(root / "results/comparisons/primary_common_draw_summary.csv")
    platt = pd.read_csv(root / "results/comparisons/platt_slope_and_cal_audit.csv")
    top = pd.read_csv(root / "results/comparisons/gatv2_topology_metrics.csv")
    require(len(rec) == 100 and len(pri) == 60, "Unexpected row counts in record_scores or primary summary")

    for d_cln, d_int in [("HMP2_to_Franzosa", "HMP2_to_PRISM"), ("Franzosa_to_HMP2", "PRISM_to_HMP2")]:
        means = rec[rec["direction"] == d_cln].groupby("model")[["roc_auc", "average_precision", "brier"]].mean()
        # Cross-table zero-drift check against Platt raw and Topology scalar real
        for m in ("gatv2", "elastic_net", "random_forest", "mlp", "xgboost"):
            pa = platt[(platt["direction"] == d_int) & (platt["model"] == m)]["tgt_raw_auroc"].mean()
            pb = platt[(platt["direction"] == d_int) & (platt["model"] == m)]["tgt_raw_brier"].mean()
            require(abs(means.loc[m, "roc_auc"] - pa) < 1e-6 and abs(means.loc[m, "brier"] - pb) < 1e-6, f"Platt raw drift on {d_cln}/{m}")
        ta = top[(top["direction"] == d_int) & (top["variant"] == "scalar") & (top["condition"] == "real_spearman")]["roc_auc"].mean()
        require(abs(means.loc["gatv2", "roc_auc"] - ta) < 1e-6, f"Topology scalar real drift on {d_cln}")
        for ref in ("elastic_net", "random_forest", "mlp", "xgboost"):
            for met in ("roc_auc", "average_precision", "brier"):
                row = pri[(pri["direction"] == d_cln) & (pri["target_stratum"] == "pooled") & (pri["analysis_level"] == "visit") & (pri["reference"] == ref) & (pri["metric"] == met)].iloc[0]
                require(abs((means.loc["gatv2", met] - means.loc[ref, met]) - float(row["split_mean_point_delta"])) < 1e-12, f"Pooled delta drift on {d_cln}/{ref}/{met}")

    # 3. Verify all C(5,2)=10 pairwise AUROC & Brier decompositions
    auroc10 = pd.read_csv(root / "results/comparisons/auroc_decomposition_all_models.csv")
    brier10 = pd.read_csv(root / "results/comparisons/brier_decomposition_all_models.csv")
    require(len(auroc10) == 10 and len(brier10) == 10, f"Expected 10 pairwise rows, got {len(auroc10)}, {len(brier10)}")
    require(((brier10["shift_AB_weighting"] + brier10["shift_BC_variance"] - brier10["shift_AC_total"]).abs() < 1e-12).all(), "Brier identity violation")

    # 4. Verify Table 4 script, decomposition validation, truth acceptance, and topology inputs
    t4 = subprocess.run([sys.executable, str(root / "scripts/show_target_decisions.py"), "--root", str(root)], check=True, capture_output=True, text=True)
    require(len(list(csv.DictReader(t4.stdout.splitlines()))) == 10, "Table 4 must output 10 rows")
    subprocess.run([sys.executable, str(root / "scripts/run_decomposition_validation.py"), "--verify"], check=True)
    subprocess.run([sys.executable, str(root / "scripts/decompose_predictions.py"), "--self-test"], check=True)
    validate_truth(
        root / "results/controls/per_seed_acceptance.csv",
        root / "results/controls/truth_acceptance_rules.json",
        root / "results/comparisons/known_truth_acceptance_summary.csv",
    )
    validate_topology(root)

    print(f"PASS: {len(rows)} display entries verified (Figures 1-6, Tables 1-4, SuppTables 1-11, SuppFigures S1-S3 + 10-pair decompositions + unified 80%-split 92,300-row release).")


if __name__ == "__main__":
    main()
