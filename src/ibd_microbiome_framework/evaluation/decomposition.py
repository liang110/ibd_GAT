"""General-purpose closed-form AUROC and longitudinal Brier decompositions.

Implements the two exact attribution identities described in the manuscript
(Eqs. 11a-14b) for arbitrary paired external predictions, arbitrary numbers of
target recruitment origins, and arbitrary model names or fit counts, together
with paired target-participant cluster bootstrap confidence intervals.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from statistics import fmean
from typing import Iterable, Mapping, Sequence

import numpy as np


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


def _stable_seed_offset(seed_tag: str) -> int:
    return int.from_bytes(hashlib.sha256(seed_tag.encode("utf-8")).digest()[:4], "big")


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
    delta_equal_origin = fmean(c.delta_auroc for c in within) if within else float("nan")
    return {
        "components": components,
        "total_pairs": n_pairs_total,
        "within_pairs": within_pairs,
        "cross_pairs": n_pairs_total - within_pairs,
        "delta_pooled": delta_pooled,
        "within_contribution": within_contrib,
        "cross_contribution": cross_contrib,
        "delta_within": delta_within,
        "delta_equal_origin": delta_equal_origin,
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
    """Two-stage longitudinal Brier decomposition across scoring stages A, B and C."""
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


def bootstrap_pooled_auroc_decomposition(
    rows: Iterable[Mapping[str, object]],
    *,
    candidate: str,
    reference: str,
    n_bootstrap: int = 5000,
    seed: int = 20261112,
    seed_tag: str | None = None,
    origins: Sequence[str] | None = None,
    expected_samples: Sequence[str] | None = None,
    fit_col: str | None = None,
    sample_col: str = "sample_id",
    participant_col: str = "participant_id",
    origin_col: str | None = None,
    outcome_col: str = "outcome",
    model_col: str = "model",
    prob_col: str = "probability",
) -> dict[str, object]:
    """Paired target-participant cluster bootstrap 95% CIs for AUROC decomposition."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    row_list = list(rows)
    point = decompose_pooled_auroc(
        row_list,
        candidate=candidate,
        reference=reference,
        origins=origins,
        expected_samples=expected_samples,
        fit_col=fit_col,
        sample_col=sample_col,
        origin_col=origin_col,
        outcome_col=outcome_col,
        model_col=model_col,
        prob_col=prob_col,
    )
    resolved_fit = fit_col or _resolve_col(row_list[0], ("split", "fit_id"))
    resolved_origin = origin_col or _resolve_col(row_list[0], ("origin", "target_origin"))
    has_pid = participant_col in row_list[0]

    meta_map: dict[str, tuple[str, str, int]] = {}
    fits: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in row_list:
        m = str(row[model_col])
        if m not in (candidate, reference):
            continue
        sid = str(row[sample_col])
        pid = str(row[participant_col]).strip() if has_pid and str(row[participant_col]).strip() else sid
        orig = str(row[resolved_origin]).strip()
        y = int(row[outcome_col])
        meta_map.setdefault(sid, (pid, orig, y))
        fits[str(row[resolved_fit])].setdefault(sid, {})[m] = float(row[prob_col])

    ordered_sids = sorted(meta_map.keys())
    pids = np.asarray([meta_map[s][0] for s in ordered_sids], dtype=object)
    origs = np.asarray([meta_map[s][1] for s in ordered_sids], dtype=object)
    ys = np.asarray([meta_map[s][2] for s in ordered_sids], dtype=np.int8)

    unique_pids: list[str] = []
    seen_pids: set[str] = set()
    for p in pids:
        if str(p) not in seen_pids:
            seen_pids.add(str(p))
            unique_pids.append(str(p))
    pid_to_cluster = {p: idx for idx, p in enumerate(unique_pids)}
    row_cluster = np.asarray([pid_to_cluster[str(p)] for p in pids], dtype=int)

    active_pairs = [(c.case_origin, c.control_origin) for c in point["components"]]
    active_origins = sorted({o for pair in active_pairs for o in pair})
    idx_by_group = {
        (o, cl): np.flatnonzero((origs == o) & (ys == cl))
        for o in active_origins
        for cl in (0, 1)
    }

    eff_seed = seed + (_stable_seed_offset(seed_tag) if seed_tag else 0)
    rng = np.random.default_rng(eff_seed)
    draws: list[np.ndarray] = []
    attempts = 0
    max_attempts = max(n_bootstrap * 40, n_bootstrap + 200)
    while len(draws) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        sampled = rng.integers(0, len(unique_pids), size=len(unique_pids))
        counts = np.bincount(sampled, minlength=len(unique_pids)).astype(float)
        w = counts[row_cluster]
        if np.unique(ys[w > 0]).size < 2:
            continue
        draws.append(w)
    if len(draws) != n_bootstrap:
        raise RuntimeError(f"Only {len(draws)}/{n_bootstrap} valid bootstrap draws obtained for AUROC decomposition.")
    w_mat = np.stack(draws, axis=0)

    fit_keys = sorted(fits.keys())
    d_pair_draws: dict[tuple[str, str], np.ndarray] = {}
    d_pair_draws_zero: dict[tuple[str, str], np.ndarray] = {}
    n_pair_draws: dict[tuple[str, str], np.ndarray] = {}
    for g, gc in active_pairs:
        ic = idx_by_group[(g, 1)]
        i0 = idx_by_group[(gc, 0)]
        wc = w_mat[:, ic]
        w0 = w_mat[:, i0]
        den = wc.sum(axis=1) * w0.sum(axis=1)
        safe_den = np.where(den > 0.0, den, 1.0)
        n_pair_draws[(g, gc)] = den
        split_deltas = []
        for fk in fit_keys:
            panel = fits[fk]
            pc_case = np.asarray([panel[ordered_sids[i]][candidate] for i in ic], dtype=float)
            pc_ctrl = np.asarray([panel[ordered_sids[i]][candidate] for i in i0], dtype=float)
            pr_case = np.asarray([panel[ordered_sids[i]][reference] for i in ic], dtype=float)
            pr_ctrl = np.asarray([panel[ordered_sids[i]][reference] for i in i0], dtype=float)
            phi_c = np.where(pc_case[:, None] > pc_ctrl[None, :], 1.0, np.where(pc_case[:, None] == pc_ctrl[None, :], 0.5, 0.0))
            phi_r = np.where(pr_case[:, None] > pr_ctrl[None, :], 1.0, np.where(pr_case[:, None] == pr_ctrl[None, :], 0.5, 0.0))
            auc_c = np.einsum("bi,ij,bj->b", wc, phi_c, w0, optimize=True) / safe_den
            auc_r = np.einsum("bi,ij,bj->b", wc, phi_r, w0, optimize=True) / safe_den
            split_deltas.append(auc_c - auc_r)
        mean_d = np.mean(np.stack(split_deltas, axis=0), axis=0)
        d_pair_draws_zero[(g, gc)] = np.where(den > 0.0, mean_d, 0.0)
        d_pair_draws[(g, gc)] = np.where(den > 0.0, mean_d, np.nan)

    tot_pairs_dr = sum(n_pair_draws.values())
    w_delta_draws = {
        k: np.where(n_pair_draws[k] > 0.0, (n_pair_draws[k] / tot_pairs_dr) * d_pair_draws_zero[k], 0.0)
        for k in active_pairs
    }
    d_pooled_dr = sum(w_delta_draws.values())
    within_keys = [k for k in active_pairs if k[0] == k[1]]
    cross_keys = [k for k in active_pairs if k[0] != k[1]]
    within_contrib_dr = sum(w_delta_draws[k] for k in within_keys) if within_keys else np.zeros(n_bootstrap)
    cross_contrib_dr = sum(w_delta_draws[k] for k in cross_keys) if cross_keys else np.zeros(n_bootstrap)
    if within_keys:
        within_pairs_dr = sum(n_pair_draws[k] for k in within_keys)
        within_num_dr = sum(n_pair_draws[k] * d_pair_draws_zero[k] for k in within_keys)
        safe_within_den = np.where(within_pairs_dr > 0.0, within_pairs_dr, 1.0)
        d_within_dr = np.where(within_pairs_dr > 0.0, within_num_dr / safe_within_den, np.nan)
        d_shift_dr = d_pooled_dr - d_within_dr
        n_active_orig = sum((n_pair_draws[k] > 0.0).astype(float) for k in within_keys)
        eq_num_dr = sum(np.where(n_pair_draws[k] > 0.0, d_pair_draws_zero[k], 0.0) for k in within_keys)
        d_eq_dr = np.where(n_active_orig > 0.0, eq_num_dr / np.where(n_active_orig > 0.0, n_active_orig, 1.0), np.nan)
        d_eq_shift_dr = d_pooled_dr - d_eq_dr
    else:
        d_within_dr = np.full(n_bootstrap, np.nan)
        d_shift_dr = np.full(n_bootstrap, np.nan)
        d_eq_dr = np.full(n_bootstrap, np.nan)
        d_eq_shift_dr = np.full(n_bootstrap, np.nan)

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return float("nan"), float("nan")
        return float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))

    return {
        **point,
        "n_bootstrap": n_bootstrap,
        "n_valid_within_draws": int(np.sum(~np.isnan(d_within_dr))) if within_keys else 0,
        "delta_pooled_ci": _ci(d_pooled_dr),
        "delta_within_ci": _ci(d_within_dr) if within_keys else (float("nan"), float("nan")),
        "pooled_minus_within": point["delta_pooled"] - point["delta_within"],
        "pooled_minus_within_ci": _ci(d_shift_dr) if within_keys else (float("nan"), float("nan")),
        "delta_equal_origin_ci": _ci(d_eq_dr) if within_keys else (float("nan"), float("nan")),
        "pooled_minus_equal_origin": point["delta_pooled"] - point["delta_equal_origin"],
        "pooled_minus_equal_origin_ci": _ci(d_eq_shift_dr) if within_keys else (float("nan"), float("nan")),
        "within_contribution_ci": _ci(within_contrib_dr),
        "cross_contribution_ci": _ci(cross_contrib_dr),
        "component_cis": {
            k: {
                "delta_auroc_ci": _ci(d_pair_draws[k]),
                "weighted_delta_ci": _ci(w_delta_draws[k]),
            }
            for k in active_pairs
        },
    }


def bootstrap_longitudinal_brier_decomposition(
    rows: Iterable[Mapping[str, object]],
    *,
    candidate: str,
    reference: str,
    n_bootstrap: int = 5000,
    seed: int = 20261112,
    seed_tag: str | None = None,
    expected_samples: Sequence[str] | None = None,
    fit_col: str | None = None,
    sample_col: str = "sample_id",
    participant_col: str = "participant_id",
    outcome_col: str = "outcome",
    model_col: str = "model",
    prob_col: str = "probability",
) -> dict[str, object]:
    """Paired target-participant cluster bootstrap 95% CIs for two-stage Brier decomposition."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    row_list = list(rows)
    stages = decompose_longitudinal_brier(
        row_list,
        candidate=candidate,
        reference=reference,
        expected_samples=expected_samples,
        fit_col=fit_col,
        sample_col=sample_col,
        participant_col=participant_col,
        outcome_col=outcome_col,
        model_col=model_col,
        prob_col=prob_col,
    )
    resolved_fit = fit_col or _resolve_col(row_list[0], ("split", "fit_id"))
    meta_map: dict[str, tuple[str, int]] = {}
    fits: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in row_list:
        m = str(row[model_col])
        if m not in (candidate, reference):
            continue
        sid = str(row[sample_col])
        pid = str(row[participant_col]).strip()
        y = int(row[outcome_col])
        meta_map.setdefault(sid, (pid, y))
        fits[str(row[resolved_fit])].setdefault(sid, {})[m] = float(row[prob_col])

    ordered_sids = sorted(meta_map.keys())
    pids = [meta_map[s][0] for s in ordered_sids]
    ys = np.asarray([meta_map[s][1] for s in ordered_sids], dtype=float)

    unique_pids: list[str] = []
    seen_pids: set[str] = set()
    for p in pids:
        if p not in seen_pids:
            seen_pids.add(p)
            unique_pids.append(p)
    pid_to_idx = {p: idx for idx, p in enumerate(unique_pids)}
    row_pid_idx = np.asarray([pid_to_idx[p] for p in pids], dtype=int)
    n_q = np.bincount(row_pid_idx, minlength=len(unique_pids)).astype(float)
    y_q = np.asarray([ys[row_pid_idx == i][0] for i in range(len(unique_pids))], dtype=float)

    eff_seed = seed + (_stable_seed_offset(seed_tag) if seed_tag else 0)
    rng = np.random.default_rng(eff_seed)
    counts_list: list[np.ndarray] = []
    attempts = 0
    max_attempts = max(n_bootstrap * 40, n_bootstrap + 200)
    while len(counts_list) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        sampled = rng.integers(0, len(unique_pids), size=len(unique_pids))
        c = np.bincount(sampled, minlength=len(unique_pids)).astype(float)
        if np.unique(y_q[c > 0]).size < 2:
            continue
        counts_list.append(c)
    if len(counts_list) != n_bootstrap:
        raise RuntimeError(f"Only {len(counts_list)}/{n_bootstrap} valid bootstrap draws obtained for Brier decomposition.")
    m_q = np.stack(counts_list, axis=0)
    tot_rec = m_q @ n_q

    fit_keys = sorted(fits.keys())
    stage_draws: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for fk in fit_keys:
        panel = fits[fk]
        for model in (candidate, reference):
            p_vec = np.asarray([panel[s][model] for s in ordered_sids], dtype=float)
            sq_err = (p_vec - ys) ** 2
            sum_sq_q = np.bincount(row_pid_idx, weights=sq_err, minlength=len(unique_pids))
            loss_mean_q = sum_sq_q / n_q
            p_mean_q = np.bincount(row_pid_idx, weights=p_vec, minlength=len(unique_pids)) / n_q
            loss_pmean_q = (p_mean_q - y_q) ** 2
            stage_draws[(model, "A")].append((m_q @ sum_sq_q) / tot_rec)
            stage_draws[(model, "B")].append((m_q @ loss_mean_q) / len(unique_pids))
            stage_draws[(model, "C")].append((m_q @ loss_pmean_q) / len(unique_pids))

    da = np.mean(np.stack(stage_draws[(candidate, "A")], axis=0), axis=0) - np.mean(np.stack(stage_draws[(reference, "A")], axis=0), axis=0)
    db = np.mean(np.stack(stage_draws[(candidate, "B")], axis=0), axis=0) - np.mean(np.stack(stage_draws[(reference, "B")], axis=0), axis=0)
    dc = np.mean(np.stack(stage_draws[(candidate, "C")], axis=0), axis=0) - np.mean(np.stack(stage_draws[(reference, "C")], axis=0), axis=0)
    sh_ab = db - da
    sh_bc = dc - db
    sh_ac = dc - da

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    return {
        "stages": stages,
        "n_bootstrap": n_bootstrap,
        "stage_A_ci": _ci(da),
        "stage_B_ci": _ci(db),
        "stage_C_ci": _ci(dc),
        "shift_AB_weighting": stages[1].change_from_previous,
        "shift_AB_ci": _ci(sh_ab),
        "shift_BC_variance": stages[2].change_from_previous,
        "shift_BC_ci": _ci(sh_bc),
        "shift_AC_total": stages[2].delta_brier - stages[0].delta_brier,
        "shift_AC_ci": _ci(sh_ac),
    }
