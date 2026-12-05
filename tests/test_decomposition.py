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
