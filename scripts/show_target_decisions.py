"""Print the ten target-specific GATv2 versus random forest comparisons in Table 4."""

import argparse
import csv
import math
import sys
from pathlib import Path

SUMMARY = Path("results/comparisons/primary_common_draw_summary.csv")
TARGETS = (
    ("Combined Franzosa", "HMP2_to_Franzosa", "pooled", "visit", 220, 220),
    ("PRISM discovery", "HMP2_to_Franzosa", "discovery", "visit", 155, 155),
    ("Netherlands validation", "HMP2_to_Franzosa", "validation", "visit", 65, 65),
    ("HMP2", "Franzosa_to_HMP2", "pooled", "visit", 1626, 130),
    ("HMP2", "Franzosa_to_HMP2", "pooled", "participant", 130, 130),
)


def assemble(root: Path):
    with (root / SUMMARY).open(encoding="utf-8-sig", newline="") as handle:
        contrasts = [
            r for r in csv.DictReader(handle)
            if r["candidate"] == "gatv2" and r["reference"] == "random_forest"
        ]
    rows = []
    for target, direction, stratum, level, units, people in TARGETS:
        for metric in ("roc_auc", "brier"):
            key = (direction, stratum, level, metric)
            matches = [
                r for r in contrasts
                if (r["direction"], r["target_stratum"], r["analysis_level"], r["metric"]) == key
            ]
            if len(matches) != 1:
                raise ValueError(f"{key}: expected one paired contrast, found {len(matches)}")
            row = matches[0]
            if (int(row["n_source_splits"]), int(row["n_bootstrap"]), int(row["n_target_participants"])) != (10, 5000, people):
                raise ValueError(f"{key}: split count, bootstrap draws or participant count mismatch")
            estimate, lo, hi = (float(row[f]) for f in ("split_mean_point_delta", "ci_low", "ci_high"))
            if not all(math.isfinite(x) and -1 <= x <= 1 for x in (estimate, lo, hi)) or lo > hi:
                raise ValueError(f"{key}: invalid contrast or interval")
            excludes_zero = lo > 0 or hi < 0
            choice = "95% CI crosses 0"
            if excludes_zero:
                choice = "GATv2" if (lo > 0) == (metric == "roc_auc") else "RF"
            rows.append(dict(
                target=target,
                scoring_unit="record" if level == "visit" else "participant",
                scored_units=units,
                participants=people,
                metric=metric,
                observed_gatv2_minus_rf=row["split_mean_point_delta"],
                ci_95_low=row["ci_low"],
                ci_95_high=row["ci_high"],
                supported_procedure=choice,
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    rows = assemble(args.root)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
