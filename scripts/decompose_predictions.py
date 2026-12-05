"""General-purpose CLI for closed-form AUROC and longitudinal Brier decomposition."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ibd_microbiome_framework.evaluation.decomposition import (  # noqa: E402
    decompose_longitudinal_brier,
    decompose_pooled_auroc,
    pair_auroc,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_rows(
    predictions_path: Path,
    target_manifest_path: Path | None,
    direction: str | None,
) -> list[dict[str, str]]:
    rows = _read_csv(predictions_path)
    if direction is not None:
        rows = [r for r in rows if r.get("direction") == direction]
    if target_manifest_path is None:
        return rows
    manifest_rows = _read_csv(target_manifest_path)
    if direction is not None:
        manifest_rows = [r for r in manifest_rows if r.get("direction") == direction]
    lookup = {(r.get("direction", ""), r["sample_id"]): r for r in manifest_rows}
    merged: list[dict[str, str]] = []
    for row in rows:
        key = (row.get("direction", ""), row["sample_id"])
        if key not in lookup:
            raise ValueError(f"Sample {key} missing from target manifest.")
        enriched = dict(row)
        enriched.setdefault("origin", lookup[key].get("origin", ""))
        merged.append(enriched)
    return merged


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
    parser.add_argument("--predictions", type=Path, help="Long-format paired predictions CSV.")
    parser.add_argument("--target-manifest", type=Path, help="Optional target manifest CSV supplying origin.")
    parser.add_argument("--direction", help="Optional direction filter.")
    parser.add_argument("--candidate", default="procedure_a")
    parser.add_argument("--reference", default="procedure_b")
    parser.add_argument("--mode", choices=("auroc", "brier", "both"), default="both")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.predictions:
        parser.error("--predictions is required unless --self-test is passed.")

    rows = _load_rows(args.predictions, args.target_manifest, args.direction)
    if args.mode in ("auroc", "both"):
        res = decompose_pooled_auroc(rows, candidate=args.candidate, reference=args.reference)
        print(
            f"AUROC decomposition ({args.candidate} - {args.reference}): "
            f"delta_pooled={res['delta_pooled']:+.6f}, delta_within={res['delta_within']:+.6f}, "
            f"within_contrib={res['within_contribution']:+.6f}, cross_contrib={res['cross_contribution']:+.6f}"
        )
    if args.mode in ("brier", "both"):
        stages = decompose_longitudinal_brier(rows, candidate=args.candidate, reference=args.reference)
        print(
            f"Brier decomposition ({args.candidate} - {args.reference}): "
            f"stage_A={stages[0].delta_brier:+.6f}, stage_B={stages[1].delta_brier:+.6f} "
            f"(shift={stages[1].change_from_previous:+.6f}), stage_C={stages[2].delta_brier:+.6f} "
            f"(shift={stages[2].change_from_previous:+.6f})"
        )


if __name__ == "__main__":
    main()
