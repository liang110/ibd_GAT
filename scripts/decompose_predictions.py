"""General-purpose CLI for closed-form AUROC and longitudinal Brier decomposition."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ibd_microbiome_framework.evaluation.decomposition import (  # noqa: E402
    bootstrap_longitudinal_brier_decomposition,
    bootstrap_pooled_auroc_decomposition,
    decompose_longitudinal_brier,
    decompose_pooled_auroc,
    pair_auroc,
)


DIRECTION_ALIASES = {
    "HMP2_to_PRISM": "HMP2_to_Franzosa",
    "PRISM_to_HMP2": "Franzosa_to_HMP2",
}


def _canonical_direction(direction: str | None) -> str | None:
    if direction is None:
        return None
    return DIRECTION_ALIASES.get(direction, direction)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_rows(
    predictions_path: Path,
    target_manifest_path: Path | None,
    direction: str | None,
    candidate: str,
    reference: str,
) -> tuple[list[dict[str, str]], list[str] | None]:
    rows = _read_csv(predictions_path)
    if direction is not None:
        rows = [r for r in rows if r.get("direction") == direction]
    else:
        pred_dirs = {str(r.get("direction", "")).strip() for r in rows if str(r.get("direction", "")).strip()}
        if len(pred_dirs) > 1:
            raise ValueError(
                f"Multiple directions found in predictions ({sorted(pred_dirs)}); "
                "pass --direction to evaluate a single target panel."
            )
    if target_manifest_path is None:
        return rows, None

    manifest_rows = _read_csv(target_manifest_path)
    if direction is not None:
        manifest_rows = [r for r in manifest_rows if r.get("direction") == direction]
    else:
        man_dirs = {str(r.get("direction", "")).strip() for r in manifest_rows if str(r.get("direction", "")).strip()}
        if len(man_dirs) > 1:
            raise ValueError(
                f"Multiple directions found in target manifest ({sorted(man_dirs)}); "
                "pass --direction to select a single target panel."
            )
    if not manifest_rows:
        raise ValueError("Target manifest contains no rows for the requested direction.")

    lookup: dict[tuple[str, str], dict[str, str]] = {}
    participant_outcomes: dict[str, int] = {}
    expected_samples: list[str] = []
    for r in manifest_rows:
        d_val = str(r.get("direction", "")).strip()
        sid = str(r["sample_id"]).strip()
        pid = str(r["participant_id"]).strip()
        outcome = int(r["outcome"])
        if not sid or not pid or outcome not in (0, 1):
            raise ValueError(f"Invalid manifest entry for sample={sid}.")
        key = (d_val, sid)
        if key in lookup:
            raise ValueError(f"Duplicate sample_id in target manifest: {key}.")
        if participant_outcomes.setdefault(pid, outcome) != outcome:
            raise ValueError(f"Inconsistent manifest outcome for participant {pid}.")
        lookup[key] = r
        expected_samples.append(sid)

    models = {candidate, reference}
    merged: list[dict[str, str]] = []
    for row in rows:
        if str(row.get("model", "")) not in models:
            continue
        key = (str(row.get("direction", "")).strip(), str(row["sample_id"]).strip())
        if key not in lookup:
            raise ValueError(f"Sample {key} missing from target manifest.")
        man = lookup[key]
        if str(row.get("participant_id", "")).strip() != str(man["participant_id"]).strip():
            raise ValueError(
                f"Participant mismatch for sample {key[1]}: "
                f"prediction={row.get('participant_id')} vs manifest={man['participant_id']}."
            )
        if int(row["outcome"]) != int(man["outcome"]):
            raise ValueError(
                f"Outcome mismatch for sample {key[1]}: "
                f"prediction={row['outcome']} vs manifest={man['outcome']}."
            )
        enriched = dict(row)
        enriched["origin"] = str(man.get("origin", enriched.get("origin", ""))).strip()
        merged.append(enriched)
    return merged, expected_samples


def _self_test() -> None:
    synth_auroc = [
        {"split": "1", "sample_id": "s1", "origin": "A", "outcome": 1, "model": "m1", "probability": 0.9},
        {"split": "1", "sample_id": "s1", "origin": "A", "outcome": 1, "model": "m2", "probability": 0.6},
        {"split": "1", "sample_id": "s2", "origin": "A", "outcome": 0, "model": "m1", "probability": 0.2},
        {"split": "1", "sample_id": "s2", "origin": "A", "outcome": 0, "model": "m2", "probability": 0.4},
        {"split": "1", "sample_id": "s3", "origin": "B", "outcome": 1, "model": "m1", "probability": 0.7},
        {"split": "1", "sample_id": "s3", "origin": "B", "outcome": 1, "model": "m2", "probability": 0.8},
        {"split": "1", "sample_id": "s4", "origin": "B", "outcome": 0, "model": "m1", "probability": 0.3},
        {"split": "1", "sample_id": "s4", "origin": "B", "outcome": 0, "model": "m2", "probability": 0.5},
        {"split": "1", "sample_id": "s5", "origin": "C", "outcome": 1, "model": "m1", "probability": 0.85},
        {"split": "1", "sample_id": "s5", "origin": "C", "outcome": 1, "model": "m2", "probability": 0.55},
        {"split": "1", "sample_id": "s6", "origin": "C", "outcome": 0, "model": "m1", "probability": 0.1},
        {"split": "1", "sample_id": "s6", "origin": "C", "outcome": 0, "model": "m2", "probability": 0.65},
    ]
    res_a = decompose_pooled_auroc(synth_auroc, candidate="m1", reference="m2")
    direct = pair_auroc([0.9, 0.7, 0.85], [0.2, 0.3, 0.1]) - pair_auroc([0.6, 0.8, 0.55], [0.4, 0.5, 0.65])
    if abs(res_a["delta_pooled"] - direct) > 1e-12 or len(res_a["components"]) != 9:
        raise AssertionError("Self-test AUROC decomposition mismatch.")

    synth_brier = [
        {"split": "1", "sample_id": "r1", "participant_id": "p1", "outcome": 1, "model": "m1", "probability": 0.8},
        {"split": "1", "sample_id": "r1", "participant_id": "p1", "outcome": 1, "model": "m2", "probability": 0.4},
        {"split": "1", "sample_id": "r2", "participant_id": "p1", "outcome": 1, "model": "m1", "probability": 0.8},
        {"split": "1", "sample_id": "r2", "participant_id": "p1", "outcome": 1, "model": "m2", "probability": 0.9},
        {"split": "1", "sample_id": "r3", "participant_id": "p2", "outcome": 0, "model": "m1", "probability": 0.3},
        {"split": "1", "sample_id": "r3", "participant_id": "p2", "outcome": 0, "model": "m2", "probability": 0.2},
    ]
    res_b = decompose_longitudinal_brier(synth_brier, candidate="m1", reference="m2")
    shift_sum = res_b[1].change_from_previous + res_b[2].change_from_previous
    if abs((res_b[2].delta_brier - res_b[0].delta_brier) - shift_sum) > 1e-12:
        raise AssertionError("Self-test longitudinal Brier shift mismatch.")
    print("PASS: general AUROC (3-origin) and longitudinal Brier + variance identities verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Verify exact mathematical identities.")
    parser.add_argument("--predictions", type=Path, help="Long-format paired predictions CSV or CSV.GZ.")
    parser.add_argument("--target-manifest", type=Path, help="Optional target manifest CSV supplying origin.")
    parser.add_argument("--direction", help="Optional direction filter.")
    parser.add_argument("--candidate", default="procedure_a")
    parser.add_argument("--reference", default="procedure_b")
    parser.add_argument("--mode", choices=("auroc", "brier", "both"), default="both")
    parser.add_argument("--bootstrap-draws", type=int, default=0, help="Paired target-participant bootstrap draws for 95% CIs.")
    parser.add_argument("--seed", type=int, default=20261112, help="Bootstrap RNG seed.")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.predictions:
        parser.error("--predictions is required unless --self-test is passed.")

    resolved_dir = _canonical_direction(args.direction)
    rows, expected_samples = _load_rows(
        args.predictions, args.target_manifest, resolved_dir, args.candidate, args.reference
    )
    seed_tag = f"{resolved_dir}|pooled|visit" if resolved_dir and args.seed == 20261112 else None

    if args.mode in ("auroc", "both"):
        if args.bootstrap_draws > 0:
            res = bootstrap_pooled_auroc_decomposition(
                rows,
                candidate=args.candidate,
                reference=args.reference,
                n_bootstrap=args.bootstrap_draws,
                seed=args.seed,
                seed_tag=seed_tag,
                expected_samples=expected_samples,
            )
            p_lo, p_hi = res["delta_pooled_ci"]
            w_lo, w_hi = res["delta_within_ci"]
            s_lo, s_hi = res["pooled_minus_within_ci"]
            eq_lo, eq_hi = res["delta_equal_origin_ci"]
            eqs_lo, eqs_hi = res["pooled_minus_equal_origin_ci"]
            wc_lo, wc_hi = res["within_contribution_ci"]
            cc_lo, cc_hi = res["cross_contribution_ci"]
            print(
                f"AUROC decomposition ({args.candidate} - {args.reference}): "
                f"delta_pooled={res['delta_pooled']:+.6f} [{p_lo:+.6f}, {p_hi:+.6f}], "
                f"delta_within={res['delta_within']:+.6f} [{w_lo:+.6f}, {w_hi:+.6f}], "
                f"delta_equal_origin={res['delta_equal_origin']:+.6f} [{eq_lo:+.6f}, {eq_hi:+.6f}], "
                f"pooled_minus_within={res['pooled_minus_within']:+.6f} [{s_lo:+.6f}, {s_hi:+.6f}], "
                f"pooled_minus_equal_origin={res['pooled_minus_equal_origin']:+.6f} [{eqs_lo:+.6f}, {eqs_hi:+.6f}], "
                f"within_contrib={res['within_contribution']:+.6f} [{wc_lo:+.6f}, {wc_hi:+.6f}], "
                f"cross_contrib={res['cross_contribution']:+.6f} [{cc_lo:+.6f}, {cc_hi:+.6f}]"
            )
            for comp in res["components"]:
                ci_c = res["component_cis"][(comp.case_origin, comp.control_origin)]
                d_lo, d_hi = ci_c["delta_auroc_ci"]
                wd_lo, wd_hi = ci_c["weighted_delta_ci"]
                print(
                    f"  pair {comp.case_origin}/{comp.control_origin} "
                    f"(pairs={comp.case_control_pairs}, weight={comp.pair_weight:.4f}): "
                    f"delta_auroc={comp.delta_auroc:+.6f} [{d_lo:+.6f}, {d_hi:+.6f}], "
                    f"weighted_contrib={comp.weighted_delta:+.6f} [{wd_lo:+.6f}, {wd_hi:+.6f}]"
                )
        else:
            res = decompose_pooled_auroc(
                rows,
                candidate=args.candidate,
                reference=args.reference,
                expected_samples=expected_samples,
            )
            print(
                f"AUROC decomposition ({args.candidate} - {args.reference}): "
                f"delta_pooled={res['delta_pooled']:+.6f}, delta_within={res['delta_within']:+.6f}, "
                f"delta_equal_origin={res['delta_equal_origin']:+.6f}, "
                f"within_contrib={res['within_contribution']:+.6f}, cross_contrib={res['cross_contribution']:+.6f}"
            )
            for comp in res["components"]:
                print(
                    f"  pair {comp.case_origin}/{comp.control_origin} "
                    f"(pairs={comp.case_control_pairs}, weight={comp.pair_weight:.4f}): "
                    f"delta_auroc={comp.delta_auroc:+.6f}, weighted_contrib={comp.weighted_delta:+.6f}"
                )
    if args.mode in ("brier", "both"):
        if args.bootstrap_draws > 0:
            bres = bootstrap_longitudinal_brier_decomposition(
                rows,
                candidate=args.candidate,
                reference=args.reference,
                n_bootstrap=args.bootstrap_draws,
                seed=args.seed,
                seed_tag=seed_tag,
                expected_samples=expected_samples,
            )
            st = bres["stages"]
            a_lo, a_hi = bres["stage_A_ci"]
            b_lo, b_hi = bres["stage_B_ci"]
            c_lo, c_hi = bres["stage_C_ci"]
            ab_lo, ab_hi = bres["shift_AB_ci"]
            bc_lo, bc_hi = bres["shift_BC_ci"]
            ac_lo, ac_hi = bres["shift_AC_ci"]
            print(
                f"Brier decomposition ({args.candidate} - {args.reference}): "
                f"stage_A={st[0].delta_brier:+.6f} [{a_lo:+.6f}, {a_hi:+.6f}], "
                f"stage_B={st[1].delta_brier:+.6f} [{b_lo:+.6f}, {b_hi:+.6f}] "
                f"(shift_AB={bres['shift_AB_weighting']:+.6f} [{ab_lo:+.6f}, {ab_hi:+.6f}]), "
                f"stage_C={st[2].delta_brier:+.6f} [{c_lo:+.6f}, {c_hi:+.6f}] "
                f"(shift_BC={bres['shift_BC_variance']:+.6f} [{bc_lo:+.6f}, {bc_hi:+.6f}], "
                f"total_AC={bres['shift_AC_total']:+.6f} [{ac_lo:+.6f}, {ac_hi:+.6f}])"
            )
        else:
            stages = decompose_longitudinal_brier(
                rows,
                candidate=args.candidate,
                reference=args.reference,
                expected_samples=expected_samples,
            )
            print(
                f"Brier decomposition ({args.candidate} - {args.reference}): "
                f"stage_A={stages[0].delta_brier:+.6f}, stage_B={stages[1].delta_brier:+.6f} "
                f"(shift={stages[1].change_from_previous:+.6f}), stage_C={stages[2].delta_brier:+.6f} "
                f"(shift={stages[2].change_from_previous:+.6f})"
            )


if __name__ == "__main__":
    main()
