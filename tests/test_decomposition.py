"""Unit tests for general-purpose AUROC and longitudinal Brier decompositions."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ibd_microbiome_framework.evaluation.decomposition import (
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


def test_decompose_predictions_cli_on_toy_example():
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(ROOT / "examples/fixed_predictions/predictions.csv"),
        "--target-manifest",
        str(ROOT / "examples/fixed_predictions/targets.csv"),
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
    preds = (ROOT / "examples/fixed_predictions/predictions.csv").read_text(encoding="utf-8").splitlines()
    # Drop r12 from every split and both models so both models miss a manifest record
    filtered = [line for line in preds if ",r12," not in line]
    p_file = tmp_path / "preds_missing.csv"
    p_file.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(p_file),
        "--target-manifest",
        str(ROOT / "examples/fixed_predictions/targets.csv"),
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
    preds = (ROOT / "examples/fixed_predictions/predictions.csv").read_text(encoding="utf-8")
    corrupted = preds.replace("toy_source_to_target,1,procedure_a,r01,p01,1,", "toy_source_to_target,1,procedure_a,r01,p01,0,")
    p_file = tmp_path / "preds_bad_outcome.csv"
    p_file.write_text(corrupted, encoding="utf-8")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/decompose_predictions.py"),
        "--predictions",
        str(p_file),
        "--target-manifest",
        str(ROOT / "examples/fixed_predictions/targets.csv"),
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
    preds = (ROOT / "examples/fixed_predictions/predictions.csv").read_text(encoding="utf-8").splitlines()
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
