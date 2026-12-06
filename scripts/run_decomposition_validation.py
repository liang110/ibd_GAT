#!/usr/bin/env python
"""Deterministic known-truth synthetic validation for closed-form AUROC and Brier decompositions.

Reproduces results/source_data/Figure3_decomposition_validation.csv across fixed PRNG seeds
20260815..20260824 for three synthetic target-panel scenarios:
  - D1 (Origin-confounded AUROC): 200 subjects across two skewed origins sharing base latent
    z_i = 0.65 * y_i + eps_i, eps_i ~ N(0, 1); candidate adds +1.8 / -1.8 origin logit offset
    only, yielding exact within-origin delta_AUROC == 0.0 while inflating pooled delta_AUROC.
  - D2 (Genuine within-origin gain): candidate adds +1.0 * y_i + N(0, 0.35^2) separation with
    zero origin offset, yielding positive delta_AUROC both pooled and within-origin.
  - D3 (Two-stage longitudinal Brier sign reversal): 100 participants (75 cases x 2 visits =
    150 records; 25 controls x 14 visits = 350 records; 500 records total) where candidate
    minus reference Brier flips from positive at Stage A (+0.087, favouring reference) to
    negative at Stage B (-0.007) and Stage C (-0.018, favouring candidate), with exact
    two-stage variance identity residual < 1e-15.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ibd_microbiome_framework.evaluation.decomposition import (  # noqa: E402
    decompose_longitudinal_brier,
    decompose_pooled_auroc,
)

DEFAULT_SEEDS = tuple(range(20260815, 20260825))


def run_suite(seeds: tuple[int, ...] = DEFAULT_SEEDS) -> pd.DataFrame:
    synth_rows: list[dict[str, object]] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # D1 & D2: 200 target subjects across 2 skewed origins
        # Origin_A: 80 cases, 20 controls; Origin_B: 20 cases, 80 controls
        origins_syn = np.array(["Origin_A"] * 100 + ["Origin_B"] * 100)
        y_syn = np.array([1] * 80 + [0] * 20 + [1] * 20 + [0] * 80, dtype=int)
        sids_syn = [f"S_{i:03d}" for i in range(200)]
        base_latent = 0.65 * y_syn + rng.normal(0.0, 1.0, size=200)
        p_ref = 1.0 / (1.0 + np.exp(-base_latent))
        p_conf = 1.0 / (1.0 + np.exp(-(base_latent + np.where(origins_syn == "Origin_A", 1.8, -1.8))))
        p_gen = 1.0 / (1.0 + np.exp(-(base_latent + 1.0 * y_syn + rng.normal(0.0, 0.35, size=200))))

        rows_d1: list[dict[str, object]] = []
        rows_d2: list[dict[str, object]] = []
        for sid, orig, yv, pr, pc, pg in zip(sids_syn, origins_syn, y_syn, p_ref, p_conf, p_gen):
            rows_d1.extend(
                [
                    {"split": "1", "sample_id": sid, "origin": orig, "outcome": int(yv), "model": "cand", "probability": float(pc)},
                    {"split": "1", "sample_id": sid, "origin": orig, "outcome": int(yv), "model": "ref", "probability": float(pr)},
                ]
            )
            rows_d2.extend(
                [
                    {"split": "1", "sample_id": sid, "origin": orig, "outcome": int(yv), "model": "cand", "probability": float(pg)},
                    {"split": "1", "sample_id": sid, "origin": orig, "outcome": int(yv), "model": "ref", "probability": float(pr)},
                ]
            )

        dec_d1 = decompose_pooled_auroc(rows_d1, candidate="cand", reference="ref")
        dec_d2 = decompose_pooled_auroc(rows_d2, candidate="cand", reference="ref")

        # D3: 100 participants (75 cases x 2 visits = 150 records; 25 controls x 14 visits = 350 records; 500 records)
        rows_d3: list[dict[str, object]] = []
        rec_idx = 0
        for q in range(100):
            yq = 1 if q < 75 else 0
            nq = 2 if yq == 1 else 14
            pid = f"P_{q:03d}"
            mu_cand = np.clip((0.86 if yq == 1 else 0.44) + rng.normal(0.0, 0.03), 0.08, 0.94)
            mu_ref = np.clip((0.68 if yq == 1 else 0.26) + rng.normal(0.0, 0.03), 0.08, 0.92)
            for _ in range(nq):
                rec_idx += 1
                sid = f"R_{rec_idx:04d}"
                pc_v = float(np.clip(mu_cand + rng.normal(0.0, 0.16), 0.01, 0.99))
                pr_v = float(np.clip(mu_ref + rng.normal(0.0, 0.01), 0.01, 0.99))
                rows_d3.extend(
                    [
                        {"split": "1", "sample_id": sid, "participant_id": pid, "outcome": yq, "model": "cand", "probability": pc_v},
                        {"split": "1", "sample_id": sid, "participant_id": pid, "outcome": yq, "model": "ref", "probability": pr_v},
                    ]
                )

        dec_d3 = decompose_longitudinal_brier(rows_d3, candidate="cand", reference="ref")
        sa, sb, sc = dec_d3[0].delta_brier, dec_d3[1].delta_brier, dec_d3[2].delta_brier
        sh_ab = float(dec_d3[1].change_from_previous)
        sh_bc = float(dec_d3[2].change_from_previous)
        exact_var_diff = dec_d3[2].reference_within_var - dec_d3[2].candidate_within_var
        err_id = max(abs((sc - sa) - (sh_ab + sh_bc)), abs(sh_bc - exact_var_diff))

        synth_rows.append(
            {
                "seed": seed,
                "d1_confounded_pooled": dec_d1["delta_pooled"],
                "d1_confounded_within": dec_d1["delta_within"],
                "d1_confounded_cross_contrib": dec_d1["cross_contribution"],
                "d1_passed": bool(dec_d1["delta_pooled"] > 0.10 and abs(dec_d1["delta_within"]) < 1e-12),
                "d2_genuine_pooled": dec_d2["delta_pooled"],
                "d2_genuine_within": dec_d2["delta_within"],
                "d2_passed": bool(dec_d2["delta_pooled"] > 0.10 and dec_d2["delta_within"] > 0.10),
                "d3_stage_A": sa,
                "d3_stage_B": sb,
                "d3_stage_C": sc,
                "d3_shift_AB_weighting": sh_ab,
                "d3_shift_BC_variance": sh_bc,
                "d3_exact_var_diff": exact_var_diff,
                "d3_identity_error": err_id,
                "d3_passed": bool(sa > 0.02 and sc < -0.01 and sh_ab < 0.0 and sh_bc < 0.0 and err_id < 1e-14),
            }
        )
    return pd.DataFrame(synth_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV path to write generated 10-seed summary.",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        nargs="?",
        const=ROOT / "results/source_data/Figure3_decomposition_validation.csv",
        help="Verify numerical agreement with released Figure3_decomposition_validation.csv.",
    )
    args = parser.parse_args()

    df = run_suite()
    if not (df["d1_passed"].all() and df["d2_passed"].all() and df["d3_passed"].all()):
        raise SystemExit("Synthetic decomposition controls failed acceptance criteria.")

    if args.verify is not None:
        ref = pd.read_csv(args.verify)
        if list(df.columns) != list(ref.columns) or len(df) != len(ref):
            raise SystemExit("Column or row mismatch against reference CSV.")
        for col in df.columns:
            if df[col].dtype == bool:
                if not (df[col] == ref[col]).all():
                    raise SystemExit(f"Boolean mismatch in column {col}.")
            else:
                max_diff = float(np.max(np.abs(df[col].to_numpy(dtype=float) - ref[col].to_numpy(dtype=float))))
                if max_diff > 1e-12:
                    raise SystemExit(f"Numerical mismatch in column {col}: max_diff={max_diff:.3e}")
        print(f"PASS: verified exact 10-seed agreement with {args.verify} (D1=10/10, D2=10/10, D3=10/10).")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
