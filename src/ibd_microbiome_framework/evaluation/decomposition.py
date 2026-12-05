"""General-purpose closed-form AUROC and longitudinal Brier decompositions.

Implements the two exact attribution identities described in the manuscript
(Eqs. 11a-14b) for arbitrary paired external predictions, arbitrary numbers of
target recruitment origins, and arbitrary model names or fit counts.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Iterable, Mapping, Sequence


def pair_auroc(case_scores: Sequence[float], control_scores: Sequence[float]) -> float:
    """Exact tie-adjusted case-control concordance (Wilcoxon-Mann-Whitney)."""
    if not case_scores or not control_scores:
        raise ValueError("Both case_scores and control_scores must be non-empty.")
    controls = sorted(control_scores)
    doubled = sum(bisect_left(controls, c) + bisect_right(controls, c) for c in case_scores)
    return doubled / (2.0 * len(case_scores) * len(controls))


@dataclass(frozen=True)
class AurocPairComponent:
    case_origin: str
    control_origin: str
    n_cases: int
    n_controls: int
    case_control_pairs: int
    pair_weight: float
    n_fits: int
    candidate_auroc: float
    reference_auroc: float
    delta_auroc: float
    weighted_delta: float
    is_within_origin: bool


@dataclass(frozen=True)
class BrierStageSummary:
    stage: str
    n_records: int
    n_participants: int
    n_fits: int
    candidate_brier: float
    reference_brier: float
    delta_brier: float
    change_from_previous: float | None
    candidate_within_var: float | None = None
    reference_within_var: float | None = None


def _resolve_col(row: Mapping[str, object], candidates: Sequence[str]) -> str:
    for name in candidates:
        if name in row:
            return name
    raise KeyError(f"None of columns {list(candidates)} found in input row.")


def _check_single_direction(directions: set[str]) -> None:
    if len(directions) > 1:
        raise ValueError(
            f"Multiple transfer directions present ({sorted(directions)}); "
            "filter to a single direction before decomposing."
        )


def decompose_pooled_auroc(
    rows: Iterable[Mapping[str, object]],
    *,
    candidate: str,
    reference: str,
    origins: Sequence[str] | None = None,
    expected_samples: Sequence[str] | None = None,
    fit_col: str | None = None,
    sample_col: str = "sample_id",
    origin_col: str | None = None,
    outcome_col: str = "outcome",
    model_col: str = "model",
    prob_col: str = "probability",
) -> dict[str, object]:
    """Partition pooled candidate-minus-reference AUROC across recruitment origins.

    Satisfies the exact additive identity:
        delta_pooled == sum(c.weighted_delta for c in components)
    alongside the purely within-origin weighted mean delta_within.
    """
    models = (candidate, reference)
    meta: dict[str, tuple[str, int]] = {}
    fits: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    directions: set[str] = set()
    resolved_fit = fit_col
    resolved_origin = origin_col

    for row in rows:
        if resolved_fit is None:
            resolved_fit = _resolve_col(row, ("split", "fit_id"))
        if resolved_origin is None:
            resolved_origin = _resolve_col(row, ("origin", "target_origin"))
        model = str(row[model_col])
        if model not in models:
            continue
        if "direction" in row and str(row["direction"]).strip():
            directions.add(str(row["direction"]).strip())
        fit = str(row[resolved_fit])
        sid = str(row[sample_col])
        orig = str(row[resolved_origin]).strip()
        if not orig:
            raise ValueError(f"Empty recruitment origin for sample={sid}.")
        y = int(row[outcome_col])
        p = float(row[prob_col])
        if y not in (0, 1) or not (0.0 <= p <= 1.0):
            raise ValueError(f"Invalid label or probability for sample={sid}, fit={fit}.")
        if meta.setdefault(sid, (orig, y)) != (orig, y):
            raise ValueError(f"Inconsistent origin or outcome across models for sample={sid}.")
        scores = fits[fit].setdefault(sid, {})
        if model in scores:
            raise ValueError(f"Duplicate prediction for fit={fit}, sample={sid}, model={model}.")
        scores[model] = p

    _check_single_direction(directions)
    if not fits:
        raise ValueError("No matching candidate/reference predictions found.")
    expected_set = set(expected_samples) if expected_samples is not None else set(meta.keys())
    if set(meta.keys()) != expected_set:
        missing = sorted(expected_set - set(meta.keys()))
        extra = sorted(set(meta.keys()) - expected_set)
        raise ValueError(f"Prediction panel differs from target manifest: missing={missing[:5]}, extra={extra[:5]}.")
    for fit, panel in fits.items():
        if set(panel.keys()) != expected_set or any(set(s) != set(models) for s in panel.values()):
            raise ValueError(f"Incomplete paired prediction panel for fit={fit}.")

    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for sid, (orig, y) in meta.items():
        groups[(orig, y)].append(sid)

    origin_list = list(origins) if origins is not None else sorted({o for o, _ in meta.values()})
    n_cases_total = sum(len(groups[(o, 1)]) for o in origin_list)
    n_ctrls_total = sum(len(groups[(o, 0)]) for o in origin_list)
    n_pairs_total = n_cases_total * n_ctrls_total
    if n_pairs_total == 0:
        raise ValueError("Target panel must contain at least one case and one control.")

    components: list[AurocPairComponent] = []
    for g in origin_list:
        for g_ctrl in origin_list:
            cases, ctrls = groups[(g, 1)], groups[(g_ctrl, 0)]
            if not cases or not ctrls:
                continue
            cand_mean = fmean(
                pair_auroc([panel[s][candidate] for s in cases], [panel[s][candidate] for s in ctrls])
                for panel in fits.values()
            )
            ref_mean = fmean(
                pair_auroc([panel[s][reference] for s in cases], [panel[s][reference] for s in ctrls])
                for panel in fits.values()
            )
            pairs = len(cases) * len(ctrls)
            weight = pairs / n_pairs_total
            delta = cand_mean - ref_mean
            components.append(
                AurocPairComponent(
                    case_origin=g,
                    control_origin=g_ctrl,
                    n_cases=len(cases),
                    n_controls=len(ctrls),
                    case_control_pairs=pairs,
                    pair_weight=weight,
                    n_fits=len(fits),
                    candidate_auroc=cand_mean,
                    reference_auroc=ref_mean,
                    delta_auroc=delta,
                    weighted_delta=weight * delta,
                    is_within_origin=(g == g_ctrl),
                )
            )

    delta_pooled = sum(c.weighted_delta for c in components)
    within = [c for c in components if c.is_within_origin]
    cross = [c for c in components if not c.is_within_origin]
    within_pairs = sum(c.case_control_pairs for c in within)
    within_contrib = sum(c.weighted_delta for c in within)
    cross_contrib = sum(c.weighted_delta for c in cross)
    delta_within = (
        sum(c.case_control_pairs * c.delta_auroc for c in within) / within_pairs
        if within_pairs > 0
        else float("nan")
    )
    return {
        "components": components,
        "total_pairs": n_pairs_total,
        "within_pairs": within_pairs,
        "cross_pairs": n_pairs_total - within_pairs,
        "delta_pooled": delta_pooled,
        "within_contribution": within_contrib,
        "cross_contribution": cross_contrib,
        "delta_within": delta_within,
    }


def decompose_longitudinal_brier(
    rows: Iterable[Mapping[str, object]],
    *,
    candidate: str,
    reference: str,
    expected_samples: Sequence[str] | None = None,
    fit_col: str | None = None,
    sample_col: str = "sample_id",
    participant_col: str = "participant_id",
    outcome_col: str = "outcome",
    model_col: str = "model",
    prob_col: str = "probability",
) -> list[BrierStageSummary]:
    """Two-stage longitudinal Brier decomposition across scoring stages A, B and C.

    Stage A (record_weighted_loss): equal weight per record.
    Stage B (participant_equal_record_loss): equal weight per participant over record losses.
    Stage C (participant_mean_probability): equal weight per participant over mean probabilities.

    Satisfies exact variance and shift identities for constant participant labels:
        mean_r(BS_B - BS_C) == mean_{r,q}(Var_j(p_{q,j}))
        delta_C - delta_A == (delta_B - delta_A) + (delta_C - delta_B).
    """
    models = (candidate, reference)
    meta: dict[str, tuple[str, int]] = {}
    fits: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    directions: set[str] = set()
    resolved_fit = fit_col

    for row in rows:
        if resolved_fit is None:
            resolved_fit = _resolve_col(row, ("split", "fit_id"))
        model = str(row[model_col])
        if model not in models:
            continue
        if "direction" in row and str(row["direction"]).strip():
            directions.add(str(row["direction"]).strip())
        fit = str(row[resolved_fit])
        sid = str(row[sample_col])
        pid = str(row[participant_col]).strip()
        y = int(row[outcome_col])
        p = float(row[prob_col])
        if not pid or y not in (0, 1) or not (0.0 <= p <= 1.0):
            raise ValueError(f"Invalid participant, label or probability for sample={sid}, fit={fit}.")
        if meta.setdefault(sid, (pid, y)) != (pid, y):
            raise ValueError(f"Inconsistent participant or outcome for sample={sid}.")
        scores = fits[fit].setdefault(sid, {})
        if model in scores:
            raise ValueError(f"Duplicate prediction for fit={fit}, sample={sid}, model={model}.")
        scores[model] = p

    _check_single_direction(directions)
    if not fits:
        raise ValueError("No matching candidate/reference predictions found.")
    expected_set = set(expected_samples) if expected_samples is not None else set(meta.keys())
    if set(meta.keys()) != expected_set:
        missing = sorted(expected_set - set(meta.keys()))
        extra = sorted(set(meta.keys()) - expected_set)
        raise ValueError(f"Prediction panel differs from target manifest: missing={missing[:5]}, extra={extra[:5]}.")
    for fit, panel in fits.items():
        if set(panel.keys()) != expected_set or any(set(s) != set(models) for s in panel.values()):
            raise ValueError(f"Incomplete paired prediction panel for fit={fit}.")

    members: dict[str, tuple[int, list[str]]] = {}
    for sid, (pid, y) in meta.items():
        if pid not in members:
            members[pid] = (y, [sid])
        else:
            if members[pid][0] != y:
                raise ValueError(f"Participant {pid} has inconsistent diagnosis labels.")
            members[pid][1].append(sid)

    stage_names = (
        "record_weighted_loss",
        "participant_equal_record_loss",
        "participant_mean_probability",
    )
    by_stage: dict[tuple[str, str], list[float]] = defaultdict(list)
    within_vars: dict[str, list[float]] = defaultdict(list)

    for panel in fits.values():
        for model in models:
            bs_a = fmean((panel[s][model] - y) ** 2 for s, (_, y) in meta.items())
            bs_b = fmean(
                fmean((panel[s][model] - y) ** 2 for s in sids)
                for y, sids in members.values()
            )
            bs_c = fmean(
                (fmean(panel[s][model] for s in sids) - y) ** 2
                for y, sids in members.values()
            )
            v_mean = fmean(
                fmean((panel[s][model] - fmean(panel[u][model] for u in sids)) ** 2 for s in sids)
                for _, sids in members.values()
            )
            if abs((bs_b - bs_c) - v_mean) > 1e-12:
                raise AssertionError("Within-participant variance identity failed.")
            by_stage[(stage_names[0], model)].append(bs_a)
            by_stage[(stage_names[1], model)].append(bs_b)
            by_stage[(stage_names[2], model)].append(bs_c)
            within_vars[model].append(v_mean)

    out: list[BrierStageSummary] = []
    prev_delta: float | None = None
    for idx, stage in enumerate(stage_names):
        cand_b = fmean(by_stage[(stage, candidate)])
        ref_b = fmean(by_stage[(stage, reference)])
        delta = cand_b - ref_b
        out.append(
            BrierStageSummary(
                stage=stage,
                n_records=len(meta),
                n_participants=len(members),
                n_fits=len(fits),
                candidate_brier=cand_b,
                reference_brier=ref_b,
                delta_brier=delta,
                change_from_previous=None if prev_delta is None else delta - prev_delta,
                candidate_within_var=fmean(within_vars[candidate]) if idx == 2 else None,
                reference_within_var=fmean(within_vars[reference]) if idx == 2 else None,
            )
        )
        prev_delta = delta
    return out
