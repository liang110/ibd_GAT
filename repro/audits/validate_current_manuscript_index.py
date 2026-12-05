#!/usr/bin/env python3
"""Check paths and key scientific identities in the current manuscript index."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

from validate_comparisons import validate_comparisons
from validate_topology import validate_topology
from validate_truth_acceptance import validate_truth

EXPECTED = (
    {f"Figure{i}" for i in (1, 2, 3, 4, 6)}
    | {"Figure5a", "Figure5b", "Figure5c", "Figure5d"}
    | {f"Table{i}" for i in range(1, 5)}
    | {f"SuppTable{i}" for i in range(1, 16)}
    | {"SuppFigureS1", "SuppFigureS2", "SuppFigureS3"}
)


def require(test, message):
    if not test:
        raise ValueError(message)


def check_decision_table(root, objects):
    source = "results/comparisons/primary_common_draw_summary.csv"
    script = "scripts/show_target_decisions.py"
    require(objects["Table4"] == [source, script], "Table 4 must reference the common draws and display script")
    run = subprocess.run(
        [sys.executable, str(root / script), "--root", str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = list(csv.DictReader(run.stdout.splitlines()))
    expected = [
        ("Combined Franzosa", "record", "roc_auc", (0.0993, 0.0476, 0.1491), "GAT"),
        ("Combined Franzosa", "record", "brier", (-0.0279, -0.0381, -0.0173), "GAT"),
        ("PRISM discovery", "record", "roc_auc", (0.1030, 0.0487, 0.1590), "GAT"),
        ("PRISM discovery", "record", "brier", (-0.0275, -0.0382, -0.0165), "GAT"),
        ("Netherlands validation", "record", "roc_auc", (0.0702, -0.0289, 0.1736), "unresolved"),
        ("Netherlands validation", "record", "brier", (-0.0287, -0.0511, -0.0058), "GAT"),
        ("HMP2", "record", "roc_auc", (-0.0835, -0.1501, -0.0182), "RF"),
        ("HMP2", "record", "brier", (-0.0061, -0.0320, 0.0174), "unresolved"),
        ("HMP2", "participant", "roc_auc", (-0.0915, -0.1644, -0.0182), "RF"),
        ("HMP2", "participant", "brier", (0.0086, -0.0119, 0.0272), "unresolved"),
    ]
    require(len(rows) == len(expected), "Missing or extra Table 4 comparisons")
    for row, (target, unit, metric, triple, choice) in zip(rows, expected):
        key = row["target"], row["scoring_unit"], row["metric"]
        numbers = tuple(
            round(float(row[k]), 4)
            for k in ("observed_gat_minus_rf", "conditional_95_low", "conditional_95_high")
        )
        require(
            key == (target, unit, metric) and numbers == triple and row["supported_procedure"] == choice,
            f"Table 4 comparison no longer matches its manuscript entry for {target}/{unit}/{metric}",
        )


def check_split_isolation(root, objects):
    audit_path = "results/source_data/source_split_isolation_audit.csv"
    require(audit_path in objects["SuppTable2"], "SuppTable2 must reference source_split_isolation_audit.csv")
    audit = pd.read_csv(root / audit_path)
    ea = pd.read_csv(root / "results/topology/edge_ablation_metrics.csv")
    real_ea = ea[ea["condition"] == "real_spearman"].sort_values(["direction", "split"]).reset_index(drop=True)
    audit_sorted = audit.sort_values(["direction", "split"]).reset_index(drop=True)
    require(len(audit_sorted) == 20 and audit_sorted["participant_overlap"].eq(0).all(), "SuppTable2 must verify zero overlap across 20 splits")
    require(
        (audit_sorted["n_train_records"] == real_ea["n_train"]).all()
        and (audit_sorted["n_features"] == real_ea["n_features"]).all()
        and (audit_sorted["directed_edges"] == real_ea["edge_count"]).all(),
        "SuppTable2 split counts disagree with edge_ablation_metrics.csv",
    )


def check_record_scores(root, objects, primary, xgboost):
    filename = "results/source_data/record_scores_by_fit.csv"
    for display in ["Table3", "SuppTable9", "SuppFigureS2"]:
        require(filename in objects[display], f"{display} must reference the recorded fit scores")
    scores = pd.read_csv(root / filename)
    models = {"no_prior_gat", "random_forest", "elastic_net", "capacity_matched_no_message_passing", "xgboost"}
    require(
        len(scores) == 100
        and set(scores.model) == models
        and not scores.duplicated(["direction", "model", "split"]).any(),
        "Wrong record-score file",
    )
    combined = pd.concat([primary, xgboost])
    metrics = ["roc_auc", "average_precision", "brier"]
    require(scores[metrics].apply(lambda col: col.between(0, 1).all()).all(), "Invalid recorded scores")
    for direction, n_records, n_participants in [("HMP2_to_PRISM", 220, 220), ("PRISM_to_HMP2", 1626, 130)]:
        subset = scores[scores.direction == direction]
        require(
            subset.n_target_records.eq(n_records).all()
            and subset.n_target_participants.eq(n_participants).all()
            and all(set(g.split) == set(range(1, 11)) for _, g in subset.groupby("model")),
            "Missing source fits or wrong panel",
        )
        selector = (
            (combined.direction == direction)
            & (combined.target_stratum == "pooled")
            & (combined.analysis_level == "visit")
        )
        common = combined[selector].set_index(["reference", "metric"], verify_integrity=True)
        absolute = subset.groupby("model")[metrics].mean()
        for name in models - {"no_prior_gat"}:
            for metric in metrics:
                difference = absolute.loc["no_prior_gat", metric] - absolute.loc[name, metric]
                require(
                    abs(difference - common.loc[(name, metric), "split_mean_point_delta"]) < 1e-12,
                    f"Incorrect pooled record score for {direction} / {name} / {metric}",
                )


def check_selector_controls(data):
    sums = {
        "null_control": 30,
        "batch_only": 27,
        "signal_only": 20,
        "signal_reversing_batch": 6,
        "signal_topology_shift": 20,
    }
    require(len(data) == 50 and set(data.scenario) == set(sums), "SuppFigureS1 scenario coverage mismatch")
    require(
        data.candidate_variables.eq(40).all()
        and data.selected_variables.eq(20).all()
        and data.designated_batch_variables.eq(6).all(),
        "SuppFigureS1 candidate set or selector budget mismatch",
    )
    for scenario, rows in data.groupby("scenario"):
        require(
            set(rows.seed) == set(range(20260815, 20260825)) and len(rows) == 10,
            f"SuppFigureS1 seed coverage mismatch for {scenario}",
        )
        planted = 6 if scenario.startswith("signal_") else 0
        require(rows.implanted_disease_variables.eq(planted).all(), f"SuppFigureS1 disease truth mismatch: {scenario}")
        if planted:
            require(
                rows.recovered_disease_variables.eq(6).all()
                and rows.disease_recall.eq(1).all()
                and rows.expected_disease_hits_uniform_selection.eq(3).all(),
                "SuppFigureS1 positive truth mismatch",
            )
        else:
            require(
                rows[["recovered_disease_variables", "disease_recall", "expected_disease_hits_uniform_selection"]]
                .isna()
                .all()
                .all(),
                "SuppFigureS1 no-signal disease quantities must be undefined",
            )
        require(
            rows.selected_batch_variables.isin(range(7)).all()
            and rows.selected_batch_variables.sum() == sums[scenario]
            and (rows.selected_batch_variables / 6 - rows.batch_candidate_fraction).abs().lt(1e-12).all(),
            f"SuppFigureS1 batch selection mismatch: {scenario}",
        )


def check_brier_and_sensitivity(absolute, primary, sensitivity):
    reverse = primary.query(
        "direction == 'PRISM_to_HMP2' and target_stratum == 'pooled'"
        " and candidate == 'no_prior_gat' and reference == 'random_forest'"
    )
    brier = reverse.query("metric == 'brier'").set_index("analysis_level", verify_integrity=True)
    reported = {"visit": (-0.0061, -0.0059, -0.0320, 0.0174), "participant": (0.0086, 0.0085, -0.0119, 0.0272)}
    require(set(brier.index) == set(reported), "SuppTable11 Brier analysis levels mismatch")
    for key, expected in reported.items():
        s11 = absolute[(absolute.target == "HMP2") & (absolute.scoring_unit == ("record" if key == "visit" else key))]
        means = s11.set_index("model", verify_integrity=True).brier_mean
        row = brier.loc[key]
        cols = ["split_mean_point_delta", "common_draw_bootstrap_mean", "ci_low", "ci_high"]
        require(
            tuple(round(float(row[c]), 4) for c in cols) == expected
            and row.n_bootstrap == 5000
            and row.n_source_splits == 10
            and row.n_target_participants == 130,
            "SuppTable11 paired Brier mismatch",
        )
        require(
            abs(means["Graph attention"] - means["Random forest"] - row.split_mean_point_delta) < 1e-12,
            "SuppTable11 observed Brier contrast and absolute scores disagree",
        )
    panels = {"all_eligible": (1626, 1584, 1199), "published_1595": (1595, 1553, 1169)}
    scores = ("record", "person_profile_mean", "person_collection_mean")
    metrics = ("roc_auc", "average_precision", "brier")
    s5 = sensitivity.set_index(["panel", "scoring", "metric"], verify_integrity=True)
    require(
        set(s5.index) == {(p, s, m) for p in panels for s in scores for m in metrics},
        "SuppTable5 must cover 2 panels, 3 scoring rules and all 3 metrics",
    )
    require(
        s5.people.eq(130).all()
        and s5.ibd_people.eq(103).all()
        and s5.fits.eq(10).all()
        and s5.draws.eq(5000).all(),
        "SuppTable5 participants, source fits or draw count mismatch",
    )
    require(
        (s5.gat - s5.rf - s5.observed_delta).abs().lt(1e-12).all()
        and s5.gat.between(0, 1).all()
        and s5.rf.between(0, 1).all()
        and (s5.ci_lower <= s5.draw_mean).all()
        and (s5.draw_mean <= s5.ci_upper).all(),
        "SuppTable5 absolute scores, contrasts or intervals disagree",
    )
    for panel, counts in panels.items():
        subset = s5.loc[panel]
        require(
            subset[["profiles", "collections", "ibd_profiles"]].eq(counts).all().all(),
            f"SuppTable5 record/collection counts incorrect for {panel}",
        )
    for rule, analysis_level in [("record", "visit"), ("person_profile_mean", "participant")]:
        for metric in metrics:
            source = reverse[(reverse.analysis_level == analysis_level) & (reverse.metric == metric)]
            require(
                len(source) == 1
                and abs(s5.loc[("all_eligible", rule, metric), "observed_delta"] - source.iloc[0].split_mean_point_delta)
                < 1e-12,
                "SuppTable5 anchor and primary observed scores differ",
            )
    require(s5.xs("roc_auc", level="metric").ci_upper.lt(0).all(), "SuppTable5 AUROC interval changed sign")
    r = s5.xs("brier", level="metric")
    require(r.ci_lower.lt(0).all() and r.ci_upper.gt(0).all(), "SuppTable5 Brier intervals must include zero")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    index = args.registry or root / "results/display_sources.csv"
    with index.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [r["display_id"] for r in rows]
    require(len(ids) == len(set(ids)) and set(ids) == EXPECTED, "display IDs missing, duplicated, or obsolete")
    for row in rows:
        require(bool(row["interpretation"]), f"missing interpretation for {row['display_id']}")
        for src in row["source_object"].split(";"):
            candidate = (root / src).resolve()
            require(candidate.is_relative_to(root) and candidate.is_file(), f"missing or unsafe source: {src}")

    objects = {r["display_id"]: r["source_object"].split(";") for r in rows}

    # Supplementary Table 7 (direct origin-to-origin paired AUROC contrasts)
    s7 = next(r for r in rows if r["display_id"] == "SuppTable7")
    require(s7["source_object"] == "results/comparisons/prism_direct_transfer_paired.csv", "Table S7 source mismatch")
    direct = pd.read_csv(root / s7["source_object"])
    require(set(direct.direction) == {"PRISM_discovery_to_validation", "PRISM_validation_to_discovery"}, "wrong direct-transfer directions")
    require(set(direct.reference) == {"elastic_net", "random_forest", "no_message_mlp"}, "wrong reference models")
    require(len(direct) == 6 and (direct.n_bootstrap == 5000).all() and (direct.n_source_splits == 10).all(), "incorrect transfer dimensions")
    require(set(direct.interval) == {"shared_target_draw_fixed_source_models"}, "wrong bootstrap estimand")
    expected_s7 = {
        ("PRISM_discovery_to_validation", "elastic_net"): ("-0.2166", "-0.3093", "-0.1163"),
        ("PRISM_discovery_to_validation", "random_forest"): ("-0.2742", "-0.3806", "-0.1590"),
        ("PRISM_discovery_to_validation", "no_message_mlp"): ("-0.1977", "-0.2889", "-0.0962"),
        ("PRISM_validation_to_discovery", "elastic_net"): ("-0.1519", "-0.2072", "-0.0909"),
        ("PRISM_validation_to_discovery", "random_forest"): ("-0.1869", "-0.2284", "-0.1405"),
        ("PRISM_validation_to_discovery", "no_message_mlp"): ("-0.1550", "-0.1975", "-0.1087"),
    }
    for key, expected in expected_s7.items():
        selected = direct[(direct.direction == key[0]) & (direct.reference == key[1])]
        require(len(selected) == 1, f"Table S7 missing or duplicated {key}")
        row = selected.iloc[0]
        actual = tuple(f"{row[c]:.4f}" for c in ("point_mean_delta_auroc", "ci_low", "ci_high"))
        require(actual == expected, f"Table S7 manuscript numbers mismatch for {key}: {actual}")

    # Supplementary Table 8 (60 paired contrasts across 5 targets x 4 baselines x 3 metrics)
    primary = pd.read_csv(root / "results/comparisons/primary_common_draw_summary.csv")
    xgboost = pd.read_csv(root / "results/comparisons/xgboost_paired_common_draw.csv")
    require(
        objects["SuppTable8"]
        == ["results/comparisons/primary_common_draw_summary.csv", "results/comparisons/xgboost_paired_common_draw.csv"],
        "SuppTable8 must reference primary and XGBoost common-draw summaries",
    )
    metrics = {"roc_auc", "average_precision", "brier"}
    for label, data in [("primary", primary), ("xgboost", xgboost)]:
        for direction in ("HMP2_to_PRISM", "PRISM_to_HMP2"):
            pooled = data[(data.direction == direction) & (data.target_stratum == "pooled") & (data.analysis_level == "visit")]
            require(set(pooled.metric) == metrics, f"Figure 4 {label} metrics missing for {direction}")
            require(len(pooled) == (9 if label == "primary" else 3), f"Figure 4 {label} reference coverage mismatch for {direction}")
        for stratum in ("discovery", "validation"):
            selection = data[(data.direction == "HMP2_to_PRISM") & (data.target_stratum == stratum) & (data.analysis_level == "visit") & (data.metric == "roc_auc")]
            require(len(selection) == (3 if label == "primary" else 1), f"SuppFigureS3a {label} coverage mismatch for {stratum}")
        for level in ("visit", "participant"):
            selection = data[(data.direction == "PRISM_to_HMP2") & (data.target_stratum == "pooled") & (data.analysis_level == level) & (data.metric == "roc_auc")]
            require(len(selection) == (3 if label == "primary" else 1), f"SuppFigureS3b {label} coverage mismatch for {level}")

    row = primary[
        (primary.direction == "HMP2_to_PRISM")
        & (primary.target_stratum == "pooled")
        & (primary.analysis_level == "visit")
        & (primary.reference == "random_forest")
        & (primary.metric == "roc_auc")
    ]
    require(len(row) == 1 and abs(row.iloc[0].common_draw_bootstrap_mean - 0.0991) < 0.00006, "primary pooled GATv2-RF contrast mismatch")

    f3 = pd.read_csv(root / "results/source_data/Figure3_repeated_leakage.csv")
    require(len(f3) == 10 and abs(f3.random_split_subject_overlap.mean() - 43) < 1e-9, "Figure 3 seed or overlap mismatch")

    validate_comparisons(root / "results/comparisons")
    validate_truth(
        root / "results/controls/per_seed_acceptance.csv",
        root / "results/controls/truth_acceptance_rules.json",
        root / "results/comparisons/known_truth_acceptance_summary.csv",
    )
    check_decision_table(root, objects)
    check_split_isolation(root, objects)

    # Supplementary Table 15 (taxon-aligned directed Spearman graph stability)
    topology_sources = {"results/topology/" + name for name in ("edges.csv", "graphs.csv", "features.csv")}
    require(all(topology_sources.issubset(objects[key]) for key in ("Figure6", "SuppTable15")), "Missing topology sources")
    validate_topology(root)
    check_record_scores(root, objects, primary, xgboost)

    # Supplementary Tables 12 and 13 (closed-form AUROC and Brier decompositions)
    for display, filename in [
        ("SuppTable12", "pooled_auroc_components.csv"),
        ("SuppTable13", "participant_brier_components.csv"),
    ]:
        require(
            objects[display]
            == [
                "results/source_data/" + filename,
                "results/comparisons/primary_common_draw_summary.csv",
                "scripts/decompose_fixed_predictions.py",
                "scripts/decompose_predictions.py",
            ],
            f"{display} source mapping mismatch",
        )
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/decompose_fixed_predictions.py"),
            "--check",
            "--table-dir",
            str(root / "results/source_data"),
            "--summary",
            str(root / "results/comparisons/primary_common_draw_summary.csv"),
        ],
        check=True,
    )
    subprocess.run([sys.executable, str(root / "scripts/decompose_predictions.py"), "--self-test"], check=True)

    # Supplementary Table 4 (full-batch edge interventions + 8D identity-aware variant)
    paired_s4 = "results/topology/identity_aware_contrasts.csv"
    require(paired_s4 in objects["SuppTable4"], "Missing stored taxon-embedding fit contrasts for Table S4")
    require("results/comparisons/topology_intervention_paired.csv" in objects["SuppTable4"], "Missing paired CI summary for Table S4")
    pairs = pd.read_csv(root / paired_s4)
    require(
        len(pairs) == 20
        and not pairs.duplicated(["direction", "split"]).any()
        and set(pairs.direction) == {"HMP2_to_PRISM", "PRISM_to_HMP2"}
        and all(set(group.split) == set(range(1, 11)) for _, group in pairs.groupby("direction"))
        and (pairs.real_auroc - pairs.rewired_auroc - pairs.real_minus_rewired).abs().lt(1e-12).all(),
        "Incorrect Table S4 identity-aware paired source fits",
    )

    # Figure 5 panels, SuppFigureS3, SuppTable11 (stratified scores) and SuppTable5 (HMP2 sensitivity)
    s11_sources = ["results/source_data/figure5_model_comparison.csv", "results/source_data/figure5_gat_rf_by_fit.csv"]
    common_draws = "results/comparisons/primary_common_draw_summary.csv"
    plot = "scripts/plot_target_decisions.py"
    for panel, source in [
        ("a", common_draws),
        ("b", common_draws),
        ("c", "results/source_data/pooled_auroc_components.csv"),
        ("d", "results/source_data/participant_brier_components.csv"),
    ]:
        require(objects["Figure5" + panel] == [source, plot], f"Figure 5{panel} must reference its current source and rendering script")
    require(objects["SuppFigureS3"] == [s11_sources[0]], "SuppFigureS3 must reference stratified four-model AUROC comparisons")
    require(objects["SuppTable11"] == s11_sources + [common_draws], "SuppTable11 requires stratified AUROC sources and primary summary")
    selector_source = "results/source_data/supplementary_figure1_selector.csv"
    sensitivity_source = "results/source_data/hmp2_collection_sensitivity.csv"
    require(objects["SuppFigureS1"] == [selector_source], "SuppFigureS1 must reference the 40-variable selector experiment")
    require(objects["SuppTable5"] == [sensitivity_source], "SuppTable5 must reference the collection sensitivity analysis")
    check_selector_controls(pd.read_csv(root / selector_source))
    check_brier_and_sensitivity(pd.read_csv(root / s11_sources[0]), primary, pd.read_csv(root / sensitivity_source))
    subprocess.run([sys.executable, str(root / "scripts/figure5_model_comparison.py"), "--root", str(root), "--check"], check=True)

    summary = pd.read_csv(root / s11_sources[0]).query("model == 'Random forest'")
    fits = pd.read_csv(root / s11_sources[1])
    keys = ["source", "target", "scoring_unit"]
    require(len(fits) == 40 and not fits.duplicated(keys + ["source_fit"]).any(), "Invalid source-fit table dimensions")
    require(((fits.gat_auroc - fits.rf_auroc - fits.gat_minus_rf_observed).abs() < 1e-12).all(), "Incorrect fit differences")
    for row in summary.itertuples():
        group = fits[(fits.source == row.source) & (fits.target == row.target) & (fits.scoring_unit == row.scoring_unit)]
        require(set(group.source_fit) == set(range(1, 11)), "Matched fits 1 through 10 required")
        require(abs(group.gat_minus_rf_observed.mean() - row.gat_minus_model_observed) < 1e-12, "Fit and summary contrasts disagree")

    print(f"PASS: {len(rows)} display entries verified (Tables 1-4, Figures 1-6, SuppTables 1-15, SuppFigures S1-S3).")


if __name__ == "__main__":
    main()
