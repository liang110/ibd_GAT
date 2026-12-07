"""Unit tests for general-purpose AUROC and longitudinal Brier decompositions."""

from __future__ import annotations

import gzip
import subprocess
import sys
from pathlib import Path

import pytest

from ibd_microbiome_framework.evaluation.decomposition import (
    bootstrap_longitudinal_brier_decomposition,
    bootstrap_pooled_auroc_decomposition,
    decompose_longitudinal_brier,
    decompose_pooled_auroc,
    pair_auroc,
)

ROOT = Path(__file__).resolve().parents[1]


def test_multi_origin_auroc_decomposition_is_exact():
    rows = [
        {"split": "1", "sample_id": "s1", "origin": "A", "outcome": 1, "model": "m1", "probability": 0.90},
        {"split": "1", "sample_id": "s1", "origin": "A", "outcome": 1, "model": "m2", "probability": 0.60},
        {"split": "1", "sample_id": "s2", "origin": "A", "outcome": 0, "model": "m1", "probability": 0.20},
        {"split": "1", "sample_id": "s2", "origin": "A", "outcome": 0, "model": "m2", "probability": 0.40},
        {"split": "1", "sample_id": "s3", "origin": "B", "outcome": 1, "model": "m1", "probability": 0.70},
        {"split": "1", "sample_id": "s3", "origin": "B", "outcome": 1, "model": "m2", "probability": 0.80},
        {"split": "1", "sample_id": "s4", "origin": "B", "outcome": 0, "model": "m1", "probability": 0.30},
        {"split": "1", "sample_id": "s4", "origin": "B", "outcome": 0, "model": "m2", "probability": 0.50},
        {"split": "1", "sample_id": "s5", "origin": "C", "outcome": 1, "model": "m1", "probability": 0.85},
        {"split": "1", "sample_id": "s5", "origin": "C", "outcome": 1, "model": "m2", "probability": 0.55},
        {"split": "1", "sample_id": "s6", "origin": "C", "outcome": 0, "model": "m1", "probability": 0.10},
        {"split": "1", "sample_id": "s6", "origin": "C", "outcome": 0, "model": "m2", "probability": 0.65},
    ]
    res = decompose_pooled_auroc(rows, candidate="m1", reference="m2")
    direct = pair_auroc([0.90, 0.70, 0.85], [0.20, 0.30, 0.10]) - pair_auroc([0.60, 0.80, 0.55], [0.40, 0.50, 0.65])
    assert len(res["components"]) == 9
    assert res["total_pairs"] == 9
    assert res["within_pairs"] == 3
    assert res["cross_pairs"] == 6
    assert res["delta_pooled"] == pytest.approx(direct, abs=1e-12)
    assert res["within_contribution"] + res["cross_contribution"] == pytest.approx(res["delta_pooled"], abs=1e-12)


def test_longitudinal_brier_shift_and_variance_identity():
    rows = [
        {"split": "1", "sample_id": "r1", "participant_id": "p1", "outcome": 1, "model": "m1", "probability": 0.80},
        {"split": "1", "sample_id": "r1", "participant_id": "p1", "outcome": 1, "model": "m2", "probability": 0.40},
        {"split": "1", "sample_id": "r2", "participant_id": "p1", "outcome": 1, "model": "m1", "probability": 0.80},
        {"split": "1", "sample_id": "r2", "participant_id": "p1", "outcome": 1, "model": "m2", "probability": 0.90},
        {"split": "1", "sample_id": "r3", "participant_id": "p2", "outcome": 0, "model": "m1", "probability": 0.30},
        {"split": "1", "sample_id": "r3", "participant_id": "p2", "outcome": 0, "model": "m2", "probability": 0.20},
    ]
    stages = decompose_longitudinal_brier(rows, candidate="m1", reference="m2")
    assert len(stages) == 3
    assert stages[0].change_from_previous is None
    assert (stages[2].delta_brier - stages[0].delta_brier) == pytest.approx(
        stages[1].change_from_previous + stages[2].change_from_previous, abs=1e-12
    )
    assert stages[2].candidate_within_var == pytest.approx(0.0, abs=1e-12)
    assert stages[2].reference_within_var == pytest.approx(0.03125, abs=1e-12)


def test_bootstrap_decompositions_and_gzip_cli(tmp_path):
    rows = []
    for idx in range(1, 9):
        orig = "A" if idx <= 4 else "B"
        y = 1 if idx % 2 == 1 else 0
        pid = f"p{idx:02d}"
        for v in (1, 2):
            sid = f"s{idx:02d}_{v}"
            p1 = 0.82 if y == 1 else 0.18
            p2 = (0.60 if v == 1 else 0.72) if y == 1 else (0.35 if v == 1 else 0.48)
            rows.append({"split": "1", "sample_id": sid, "participant_id": pid, "origin": orig, "outcome": y, "model": "m1", "probability": p1})
            rows.append({"split": "1", "sample_id": sid, "participant_id": pid, "origin": orig, "outcome": y, "model": "m2", "probability": p2})

    ba = bootstrap_pooled_auroc_decomposition(rows, candidate="m1", reference="m2", n_bootstrap=200, seed=42)
    assert ba["delta_pooled_ci"][0] <= ba["delta_pooled"] <= ba["delta_pooled_ci"][1]
    assert ba["delta_within_ci"][0] <= ba["delta_within"] <= ba["delta_within_ci"][1]

    bb = bootstrap_longitudinal_brier_decomposition(rows, candidate="m1", reference="m2", n_bootstrap=200, seed=42)
    assert bb["shift_AC_total"] == pytest.approx(bb["shift_AB_weighting"] + bb["shift_BC_variance"], abs=1e-12)
    assert bb["shift_BC_ci"][0] <= bb["shift_BC_variance"] <= bb["shift_BC_ci"][1]

    gz_file = tmp_path / "toy_preds.csv.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8", newline="") as fh:
        fh.write("split,sample_id,participant_id,origin,outcome,model,probability\n")
        for r in rows:
            fh.write(f"{r['split']},{r['sample_id']},{r['participant_id']},{r['origin']},{r['outcome']},{r['model']},{r['probability']}\n")

    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(gz_file),
        "--candidate",
        "m1",
        "--reference",
        "m2",
        "--mode",
        "both",
        "--bootstrap-draws",
        "100",
    ]
    run = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "pooled_minus_within=" in run.stdout
    assert "total_AC=" in run.stdout


def test_decompose_predictions_cli_on_toy_example():
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(ROOT / "examples/external_predictions/predictions.csv"),
        "--target-manifest",
        str(ROOT / "examples/external_predictions/targets.csv"),
        "--candidate",
        "procedure_a",
        "--reference",
        "procedure_b",
        "--mode",
        "both",
    ]
    run = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "AUROC decomposition (procedure_a - procedure_b):" in run.stdout
    assert "Brier decomposition (procedure_a - procedure_b):" in run.stdout


def test_decompose_cli_rejects_missing_manifest_record(tmp_path):
    preds = (ROOT / "examples/external_predictions/predictions.csv").read_text(encoding="utf-8").splitlines()
    filtered = [line for line in preds if ",r12," not in line]
    p_file = tmp_path / "preds_missing.csv"
    p_file.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(p_file),
        "--target-manifest",
        str(ROOT / "examples/external_predictions/targets.csv"),
        "--candidate",
        "procedure_a",
        "--reference",
        "procedure_b",
        "--mode",
        "both",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode != 0
    assert "differs from target manifest" in run.stderr


def test_decompose_cli_rejects_manifest_label_conflict(tmp_path):
    preds = (ROOT / "examples/external_predictions/predictions.csv").read_text(encoding="utf-8")
    corrupted = preds.replace("toy_source_to_target,1,procedure_a,r01,p01,1,", "toy_source_to_target,1,procedure_a,r01,p01,0,")
    p_file = tmp_path / "preds_bad_outcome.csv"
    p_file.write_text(corrupted, encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(p_file),
        "--target-manifest",
        str(ROOT / "examples/external_predictions/targets.csv"),
        "--candidate",
        "procedure_a",
        "--reference",
        "procedure_b",
        "--mode",
        "both",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode != 0
    assert "Outcome mismatch" in run.stderr


def test_decompose_cli_rejects_multiple_directions_without_filter(tmp_path):
    preds = (ROOT / "examples/external_predictions/predictions.csv").read_text(encoding="utf-8").splitlines()
    second_dir = [preds[0]] + preds[1:] + [line.replace("toy_source_to_target", "other_dir") for line in preds[1:]]
    p_file = tmp_path / "preds_multidir.csv"
    p_file.write_text("\n".join(second_dir) + "\n", encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(p_file),
        "--candidate",
        "procedure_a",
        "--reference",
        "procedure_b",
        "--mode",
        "brier",
    ]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode != 0
    assert "Multiple directions found" in run.stderr


def test_api_rejects_multiple_directions():
    rows = [
        {"direction": "dir_a", "split": "1", "sample_id": "s1", "origin": "A", "participant_id": "p1", "outcome": 1, "model": "m1", "probability": 0.9},
        {"direction": "dir_a", "split": "1", "sample_id": "s1", "origin": "A", "participant_id": "p1", "outcome": 1, "model": "m2", "probability": 0.6},
        {"direction": "dir_b", "split": "1", "sample_id": "s2", "origin": "A", "participant_id": "p2", "outcome": 0, "model": "m1", "probability": 0.2},
        {"direction": "dir_b", "split": "1", "sample_id": "s2", "origin": "A", "participant_id": "p2", "outcome": 0, "model": "m2", "probability": 0.4},
    ]
    with pytest.raises(ValueError, match="Multiple transfer directions"):
        decompose_pooled_auroc(rows, candidate="m1", reference="m2")
    with pytest.raises(ValueError, match="Multiple transfer directions"):
        decompose_longitudinal_brier(rows, candidate="m1", reference="m2")


def test_bootstrap_auroc_preserves_two_class_draws_under_sparse_stratum():
    # Origin B has only 1 control and 3 cases, so ~37% of bootstrap draws omit Origin B's control,
    # while Origin A has 10 cases and 10 controls. Panel-level two-class draws must never be dropped.
    rows = []
    for i in range(20):
        y = 1 if i < 10 else 0
        sid = f"A_{i:02d}"
        rows.append({"split": "1", "sample_id": sid, "origin": "A", "outcome": y, "model": "m1", "probability": 0.85 if y else 0.20})
        rows.append({"split": "1", "sample_id": sid, "origin": "A", "outcome": y, "model": "m2", "probability": 0.65 if y else 0.40})
    for j in range(4):
        y = 1 if j < 3 else 0
        sid = f"B_{j:02d}"
        rows.append({"split": "1", "sample_id": sid, "origin": "B", "outcome": y, "model": "m1", "probability": 0.80 if y else 0.25})
        rows.append({"split": "1", "sample_id": sid, "origin": "B", "outcome": y, "model": "m2", "probability": 0.60 if y else 0.45})
    res = bootstrap_pooled_auroc_decomposition(rows, candidate="m1", reference="m2", n_bootstrap=200, seed=123)
    assert res["n_bootstrap"] == 200
    assert res["n_valid_within_draws"] == 200
    assert res["delta_pooled_ci"][0] <= res["delta_pooled"] <= res["delta_pooled_ci"][1]


def test_direction_aliases_and_known_truth_validation_runner():
    cmd_val = [sys.executable, str(ROOT / "scripts/run_decomposition_validation.py"), "--verify"]
    run_val = subprocess.run(cmd_val, check=True, capture_output=True, text=True)
    assert "PASS: verified exact 10-seed agreement" in run_val.stdout

    cmd_alias = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(ROOT / "results/predictions/external_predictions_5models.csv.gz"),
        "--direction",
        "HMP2_to_Franzosa",
        "--candidate",
        "gatv2",
        "--reference",
        "random_forest",
        "--mode",
        "auroc",
    ]
    run_alias = subprocess.run(cmd_alias, check=True, capture_output=True, text=True)
    assert "delta_pooled=+0.099325" in run_alias.stdout
