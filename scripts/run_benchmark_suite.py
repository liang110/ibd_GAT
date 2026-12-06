#!/usr/bin/env python
"""Cross-Cohort Benchmark Single-Stream Benchmark, Calibration, Topology & Sensitivity Suite.

Fine-grained 28-worker ProcessPoolExecutor across individual model/graph fits while
keeping per-fit single-threaded CPU RNG streams (torch.set_num_threads(1), n_jobs=1,
float64 Spearman rank correlation, exact PyG DataLoader) faithful to the primary
benchmark protocol.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import scipy.optimize as sopt
from scipy.special import expit
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
import torch
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import xgboost

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ibd_microbiome_framework.data.matrices import load_canonical_microbiome, load_shared_feature_list
from ibd_microbiome_framework.evaluation.splits import (
    repeated_group_train_validation,
    repeated_stratified_train_validation,
)
from ibd_microbiome_framework.evaluation.standard_benchmark import _inner_splits
from ibd_microbiome_framework.harmonization.features import canonical_taxon, is_forbidden_feature
from ibd_microbiome_framework.models.gat import NoPriorGAT
from ibd_microbiome_framework.models.standard import standard_model_candidates
from ibd_microbiome_framework.preprocessing.compositional import CLRFeaturePipeline

SPLIT_SEED = 20261110
BOOT_BASE_SEED = 20261112
N_SPLITS = 10
N_BOOT = 5000
K_EDGES = 8
N_REWIRED = 5

HOMOTYPIC_SYNONYMS_FRANZOSA_TO_HMP2 = {
    "clostridium hathewayi": "hungatella hathewayi",
    "clostridium nexile": "tyzzerella nexilis",
    "ruminococcus obeum": "blautia obeum",
    "clostridium bartlettii": "intestinibacter bartlettii",
    "clostridium difficile": "clostridioides difficile",
    "clostridium ramosum": "erysipelatoclostridium ramosum",
    "eubacterium biforme": "holdemanella biformis",
    "eubacterium cylindroides": "faecalitalea cylindroides",
    "eubacterium dolichum": "absiella dolichum",
    "enterobacter cloacae": "enterobacter cloacae complex",
}


def stable_seed_offset(*parts: str) -> int:
    token = "|".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:4], "big")


class WeightedMetricEvaluator:
    def __init__(self, y: np.ndarray, probability: np.ndarray):
        self.y = np.asarray(y, dtype=np.int8)
        self.p = np.asarray(probability, dtype=float)
        self.sq_err = (self.p - self.y) ** 2
        self.order = np.argsort(-self.p, kind="mergesort")
        self.sc_ord = self.p[self.order]
        self.y_ord = self.y[self.order].astype(float)
        self.starts = np.r_[0, np.flatnonzero(self.sc_ord[1:] != self.sc_ord[:-1]) + 1]

    def values(self, weights: np.ndarray) -> dict[str, float]:
        out = self.batch_values(np.asarray(weights, dtype=float)[None, :])
        return {k: float(v[0]) for k, v in out.items()}

    def batch_values(self, W: np.ndarray) -> dict[str, np.ndarray]:
        Wo = W[:, self.order]
        pos = np.add.reduceat(Wo * self.y_ord[None, :], self.starts, axis=1)
        tot = np.add.reduceat(Wo, self.starts, axis=1)
        neg = tot - pos
        P = pos.sum(axis=1)
        N = neg.sum(axis=1)
        cnb = np.cumsum(neg, axis=1) - neg
        auc = (pos * (N[:, None] - cnb - 0.5 * neg)).sum(axis=1) / (P * N)
        cp = np.cumsum(pos, axis=1)
        ct = np.cumsum(tot, axis=1)
        ap = np.where(pos > 0.0, pos * cp / np.maximum(ct, 1e-30), 0.0).sum(axis=1) / P
        brier = (W @ self.sq_err) / W.sum(axis=1)
        return {"roc_auc": auc, "average_precision": ap, "brier": brier}


def draw_participant_counts(unique_pids: np.ndarray, pid_outcomes: np.ndarray, seed: int, n_boot: int = N_BOOT) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_boot:
        sampled = rng.integers(0, len(unique_pids), size=len(unique_pids))
        counts = np.bincount(sampled, minlength=len(unique_pids)).astype(float)
        if np.unique(pid_outcomes[counts > 0]).size < 2:
            continue
        draws.append(counts)
    return np.asarray(draws, dtype=float)


def paired_bootstrap_panel(
    y_rec: np.ndarray,
    pids_rec: np.ndarray,
    splits_cand: np.ndarray,
    splits_ref: np.ndarray,
    counts_mat: np.ndarray,
    unique_pids: np.ndarray,
    level: str = "visit",
) -> dict[str, dict[str, float]]:
    pid_to_idx = {p: i for i, p in enumerate(unique_pids)}
    rec_pid_idx = np.asarray([pid_to_idx[p] for p in pids_rec], dtype=int)
    n_splits = splits_cand.shape[0]
    if level == "visit":
        evals_c = [WeightedMetricEvaluator(y_rec, splits_cand[s]) for s in range(n_splits)]
        evals_r = [WeightedMetricEvaluator(y_rec, splits_ref[s]) for s in range(n_splits)]
        w_obs = np.ones(len(y_rec), dtype=float)
        obs_c = [ev.values(w_obs) for ev in evals_c]
        obs_r = [ev.values(w_obs) for ev in evals_r]
        w_draws = counts_mat[:, rec_pid_idx]
    else:
        pid_y = np.asarray([y_rec[rec_pid_idx == i][0] for i in range(len(unique_pids))], dtype=np.int8)
        pc_mat = np.zeros((n_splits, len(unique_pids)), dtype=float)
        pr_mat = np.zeros((n_splits, len(unique_pids)), dtype=float)
        for i in range(len(unique_pids)):
            mask = rec_pid_idx == i
            pc_mat[:, i] = splits_cand[:, mask].mean(axis=1)
            pr_mat[:, i] = splits_ref[:, mask].mean(axis=1)
        evals_c = [WeightedMetricEvaluator(pid_y, pc_mat[s]) for s in range(n_splits)]
        evals_r = [WeightedMetricEvaluator(pid_y, pr_mat[s]) for s in range(n_splits)]
        w_obs = np.ones(len(unique_pids), dtype=float)
        obs_c = [ev.values(w_obs) for ev in evals_c]
        obs_r = [ev.values(w_obs) for ev in evals_r]
        w_draws = counts_mat

    res: dict[str, dict[str, float]] = {}
    for m in ("roc_auc", "average_precision", "brier"):
        diffs_s = np.asarray([obs_c[s][m] - obs_r[s][m] for s in range(n_splits)], dtype=float)
        pt_c = float(np.mean([x[m] for x in obs_c]))
        pt_r = float(np.mean([x[m] for x in obs_r]))
        pt_d = pt_c - pt_r
        sd_d = float(np.std(diffs_s, ddof=1)) if n_splits > 1 else 0.0
        pos_s = int(np.sum(diffs_s > 0.0))
        neg_s = int(np.sum(diffs_s < 0.0))
        res[m] = {
            "cand_mean": pt_c,
            "ref_mean": pt_r,
            "point_delta": pt_d,
            "split_sd_delta": sd_d,
            "pos_splits": pos_s,
            "neg_splits": neg_s,
        }

    draws_m = {m: np.zeros(len(w_draws), dtype=float) for m in ("roc_auc", "average_precision", "brier")}
    for s in range(n_splits):
        vc = evals_c[s].batch_values(w_draws)
        vr = evals_r[s].batch_values(w_draws)
        for m in ("roc_auc", "average_precision", "brier"):
            draws_m[m] += (vc[m] - vr[m]) / n_splits

    for m in ("roc_auc", "average_precision", "brier"):
        res[m]["boot_mean"] = float(np.mean(draws_m[m]))
        res[m]["ci_low"] = float(np.quantile(draws_m[m], 0.025))
        res[m]["ci_high"] = float(np.quantile(draws_m[m], 0.975))
    return res


def brier_two_stage_decomp(
    y_rec: np.ndarray,
    pids_rec: np.ndarray,
    unique_pids: np.ndarray,
    counts_h: np.ndarray,
    cand_splits: np.ndarray,
    ref_splits: np.ndarray,
    cand_label: str,
    ref_label: str,
) -> dict[str, float | str]:
    pid_to_idx = {p: i for i, p in enumerate(unique_pids)}
    rec_qi = np.asarray([pid_to_idx[p] for p in pids_rec], dtype=int)
    n_P = len(unique_pids)
    nq_vec = np.asarray([(rec_qi == i).sum() for i in range(n_P)], dtype=float)
    pid_y = np.asarray([y_rec[rec_qi == i][0] for i in range(n_P)], dtype=float)

    def _stats(splits_mat: np.ndarray):
        loss_q = np.zeros((N_SPLITS, n_P), dtype=float)
        prob_q = np.zeros((N_SPLITS, n_P), dtype=float)
        var_q = np.zeros((N_SPLITS, n_P), dtype=float)
        for sp in range(N_SPLITS):
            for qi in range(n_P):
                mask = rec_qi == qi
                pv = splits_mat[sp, mask]
                yv = y_rec[mask]
                loss_q[sp, qi] = float(np.mean((pv - yv) ** 2))
                pm = float(np.mean(pv))
                prob_q[sp, qi] = pm
                var_q[sp, qi] = float(np.mean((pv - pm) ** 2))
        return loss_q, prob_q, var_q

    lc, pc, vc = _stats(cand_splits)
    lr, pr, vr = _stats(ref_splits)
    bsA_c = np.sum(lc * nq_vec[None, :], axis=1) / np.sum(nq_vec)
    bsA_r = np.sum(lr * nq_vec[None, :], axis=1) / np.sum(nq_vec)
    bsB_c = np.mean(lc, axis=1)
    bsB_r = np.mean(lr, axis=1)
    bsC_c = np.mean((pc - pid_y[None, :]) ** 2, axis=1)
    bsC_r = np.mean((pr - pid_y[None, :]) ** 2, axis=1)

    dA = float(np.mean(bsA_c - bsA_r))
    dB = float(np.mean(bsB_c - bsB_r))
    dC = float(np.mean(bsC_c - bsC_r))
    c_var = float(np.mean(vc))
    r_var = float(np.mean(vr))

    w_rec = counts_h * nq_vec[None, :]
    w_rec_sum = w_rec.sum(axis=1)
    ml_c, ml_r = lc.mean(axis=0), lr.mean(axis=0)
    msq_c = ((pc - pid_y[None, :]) ** 2).mean(axis=0)
    msq_r = ((pr - pid_y[None, :]) ** 2).mean(axis=0)

    dr_A = (w_rec @ (ml_c - ml_r)) / w_rec_sum
    dr_B = (counts_h @ (ml_c - ml_r)) / float(n_P)
    dr_C = (counts_h @ (msq_c - msq_r)) / float(n_P)
    dr_AB = dr_B - dr_A
    dr_BC = dr_C - dr_B
    dr_AC = dr_C - dr_A
    tot = dC - dA

    return {
        "candidate": cand_label,
        "reference": ref_label,
        "cand_brier_A": float(np.mean(bsA_c)),
        "ref_brier_A": float(np.mean(bsA_r)),
        "cand_brier_B": float(np.mean(bsB_c)),
        "ref_brier_B": float(np.mean(bsB_r)),
        "cand_brier_C": float(np.mean(bsC_c)),
        "ref_brier_C": float(np.mean(bsC_r)),
        "stage_A": dA,
        "stage_A_ci_low": float(np.quantile(dr_A, 0.025)),
        "stage_A_ci_high": float(np.quantile(dr_A, 0.975)),
        "stage_B": dB,
        "stage_B_ci_low": float(np.quantile(dr_B, 0.025)),
        "stage_B_ci_high": float(np.quantile(dr_B, 0.975)),
        "stage_C": dC,
        "stage_C_ci_low": float(np.quantile(dr_C, 0.025)),
        "stage_C_ci_high": float(np.quantile(dr_C, 0.975)),
        "shift_AB_weighting": dB - dA,
        "shift_AB_ci_low": float(np.quantile(dr_AB, 0.025)),
        "shift_AB_ci_high": float(np.quantile(dr_AB, 0.975)),
        "shift_BC_variance": dC - dB,
        "shift_BC_ci_low": float(np.quantile(dr_BC, 0.025)),
        "shift_BC_ci_high": float(np.quantile(dr_BC, 0.975)),
        "shift_AC_total": tot,
        "shift_AC_ci_low": float(np.quantile(dr_AC, 0.025)),
        "shift_AC_ci_high": float(np.quantile(dr_AC, 0.975)),
        "cand_within_var": c_var,
        "ref_within_var": r_var,
        "weighting_share_pct": 100.0 * (dB - dA) / tot if abs(tot) > 1e-12 else np.nan,
        "variance_share_pct": 100.0 * (dC - dB) / tot if abs(tot) > 1e-12 else np.nan,
    }


def primary_spearman_ei(x_f64: np.ndarray, k: int = K_EDGES) -> torch.Tensor:
    """Exact float64 Spearman rank correlation matching run_no_prior_gat_transfer.py."""
    x_arr = np.asarray(x_f64, dtype=np.float64)
    n = x_arr.shape[1]
    c = pd.DataFrame(x_arr).corr(method="spearman").to_numpy()
    np.fill_diagonal(c, 0.0)
    take = min(k, n - 1)
    out = []
    for i in range(n):
        js = np.argsort(np.abs(c[i]))[-take:]
        out.extend((i, int(j)) for j in js if abs(c[i, j]) > 0)
    return torch.tensor(out, dtype=torch.long).T.contiguous() if out else torch.empty((2, 0), dtype=torch.long)


def identity_ei(n: int) -> torch.Tensor:
    return torch.stack([torch.arange(n, dtype=torch.long), torch.arange(n, dtype=torch.long)])


def degree_preserving_rewire_ei(ei: torch.Tensor, n_nodes: int, seed: int, multiplier: int = 20) -> tuple[torch.Tensor, int]:
    arr = ei.T.cpu().numpy()
    edge_list = sorted({(int(u), int(v)) for u, v in arr})
    edge_set = set(edge_list)
    rng = np.random.default_rng(seed)
    accepted = 0
    attempts = max(1000, multiplier * len(edge_list))
    for _ in range(attempts):
        a, b = rng.choice(len(edge_list), size=2, replace=False)
        u, v = edge_list[int(a)]
        w, z = edge_list[int(b)]
        if u == w or u == z or w == v:
            continue
        ca, cb = (u, z), (w, v)
        if ca[0] == ca[1] or cb[0] == cb[1] or ca in edge_set or cb in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((w, z))
        edge_set.add(ca)
        edge_set.add(cb)
        edge_list[int(a)] = ca
        edge_list[int(b)] = cb
        accepted += 1
    rew_arr = np.asarray(sorted(edge_list), dtype=np.int64)
    return torch.tensor(rew_arr, dtype=torch.long).T.contiguous(), accepted


def make_graph(a: np.ndarray, b: float, ei: torch.Tensor) -> Data:
    return Data(x=torch.tensor(a[:, None], dtype=torch.float32), y=torch.tensor([float(b)]), edge_index=ei)


def fit_primary_gat(
    x: np.ndarray,
    y: np.ndarray,
    ei: torch.Tensor,
    seed: int,
    epochs: int = 40,
    node_emb_dim: int = 0,
) -> NoPriorGAT:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = NoPriorGAT(num_nodes=x.shape[1] if node_emb_dim > 0 else None, node_emb_dim=node_emb_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader([make_graph(a, b, ei) for a, b in zip(x, y)], batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(batch.x, batch.edge_index, batch.batch), batch.y.view(-1)
            )
            loss.backward()
            opt.step()
    return model


def predict_primary_gat(model: NoPriorGAT, x: np.ndarray, ei: torch.Tensor) -> np.ndarray:
    model.eval()
    loader = DataLoader([make_graph(a, 0.0, ei) for a in x], batch_size=64)
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(b.x, b.edge_index, b.batch)).cpu() for b in loader]).numpy()


def select_xgboost_canonical(x_source: pd.DataFrame, y_source: np.ndarray, groups: np.ndarray | None, seed: int):
    candidates = standard_model_candidates(seed, include_xgboost=True)["xgboost"]
    folds = list(_inner_splits(y_source, groups, 3, seed))
    fold_data = []
    for fold_id, (tr_i, va_i) in enumerate(folds, 1):
        pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=100, random_state=seed + fold_id).fit(
            x_source.iloc[tr_i], y_source[tr_i]
        )
        fold_data.append(
            (
                pipe.transform(x_source.iloc[tr_i]),
                y_source[tr_i],
                pipe.transform(x_source.iloc[va_i]),
                y_source[va_i],
            )
        )
    scored = []
    for cand in candidates:
        scores = []
        for xtr, ytr, xva, yva in fold_data:
            m = clone(cand)
            m.fit(xtr, ytr)
            scores.append(float(roc_auc_score(yva, m.predict_proba(xva)[:, 1])))
        scored.append((float(np.mean(scores)), cand))
    _, winner = max(scored, key=lambda item: item[0])
    return clone(winner)


def fit_platt_variants(
    p_val: np.ndarray,
    y_val: np.ndarray,
    p_tgt: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray, float, float]:
    eps = 1e-6
    zv = np.log(np.clip(p_val, eps, 1.0 - eps) / (1.0 - np.clip(p_val, eps, 1.0 - eps)))
    zt = np.log(np.clip(p_tgt, eps, 1.0 - eps) / (1.0 - np.clip(p_tgt, eps, 1.0 - eps)))

    cal = LogisticRegression(C=1e6, solver="lbfgs", class_weight=None, max_iter=1000)
    cal.fit(zv.reshape(-1, 1), y_val, sample_weight=sample_weight)
    a_unc = float(cal.intercept_[0])
    b_unc = float(cal.coef_[0, 0])
    p_unc = cal.predict_proba(zt.reshape(-1, 1))[:, 1]

    yv_f = y_val.astype(float)
    sw = np.ones_like(yv_f) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    sw = sw * (len(yv_f) / np.sum(sw))

    def nll_and_grad(params: np.ndarray):
        a, b = float(params[0]), float(params[1])
        eta = np.clip(a + b * zv, -50.0, 50.0)
        pr = expit(eta)
        loss = float(np.sum(sw * (np.logaddexp(0.0, eta) - yv_f * eta)) + 0.5e-6 * (b ** 2))
        diff = sw * (pr - yv_f)
        return loss, np.array([float(np.sum(diff)), float(np.sum(diff * zv) + 1e-6 * b)], dtype=float)

    opt_res = sopt.minimize(nll_and_grad, x0=np.array([0.0, 1.0]), jac=True, method="L-BFGS-B", bounds=[(None, None), (0.0, None)])
    a_mono, b_mono = float(opt_res.x[0]), float(opt_res.x[1])
    p_mono = expit(np.clip(a_mono + b_mono * zt, -50.0, 50.0))
    return p_unc, a_unc, b_unc, p_mono, a_mono, b_mono


def target_calibration_intercept_slope(p_tgt: np.ndarray, y_tgt: np.ndarray) -> tuple[float, float]:
    eps = 1e-6
    zt = np.log(np.clip(p_tgt, eps, 1.0 - eps) / (1.0 - np.clip(p_tgt, eps, 1.0 - eps)))
    yf = y_tgt.astype(float)

    def nll_offset(a_arr: np.ndarray):
        a = float(a_arr[0])
        eta = np.clip(a + zt, -50.0, 50.0)
        return float(np.sum(np.logaddexp(0.0, eta) - yf * eta)), np.array([float(np.sum(expit(eta) - yf))])

    res_a = sopt.minimize(nll_offset, x0=np.array([0.0]), jac=True, method="BFGS")
    citl = float(res_a.x[0])
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(zt.reshape(-1, 1), y_tgt)
    c_slope = float(cal.coef_[0, 0])
    return citl, c_slope


# ---------------------------------------------------------------------------
# Fine-grained Parallel Workers (zero idle core imbalance across 28 workers)
# ---------------------------------------------------------------------------
def _worker_wave1_primary_platt(payload: dict) -> dict:
    torch.set_num_threads(1)
    direction = payload["direction"]
    split = payload["split"]
    is_grouped = payload["is_grouped"]
    shared = payload["shared"]
    src_x: pd.DataFrame = payload["src_x"]
    src_m: pd.DataFrame = payload["src_m"]
    tgt_x: pd.DataFrame = payload["tgt_x"]
    y_tgt: np.ndarray = payload["y_tgt"]
    tr_idx = payload["tr_idx"]
    va_idx = payload["va_idx"]
    xgb_tr_idx = payload["xgb_tr_idx"]
    tr_st = payload["tr_st"]
    va_st = payload["va_st"]
    frozen_split: dict[str, np.ndarray] = payload["frozen_split"]

    seed = SPLIT_SEED + split
    tr_ids = src_m.iloc[tr_idx]["sample_id"].tolist()
    va_ids = src_m.iloc[va_idx]["sample_id"].tolist()
    y_tr = src_m.iloc[tr_idx]["outcome_ibd"].to_numpy(dtype=int)
    y_va = src_m.iloc[va_idx]["outcome_ibd"].to_numpy(dtype=int)

    va_df_meta = src_m.iloc[va_idx]
    n_va_part = int(va_df_meta["participant_id"].nunique())
    n_va_ctrl_part = int((va_df_meta.groupby("participant_id")["outcome_ibd"].first() == 0).sum())
    n_va_case_part = n_va_part - n_va_ctrl_part
    va_part_counts = va_df_meta["participant_id"].map(va_df_meta["participant_id"].value_counts()).to_numpy(dtype=float)
    va_pweights = 1.0 / va_part_counts

    pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=seed).fit(src_x.loc[tr_ids], y_tr)
    xs_df = pipe.transform(src_x.loc[tr_ids])
    xva_df = pipe.transform(src_x.loc[va_ids])
    xt_df = pipe.transform(tgt_x)
    xs_f64 = xs_df.to_numpy(dtype=np.float64)
    xva_f64 = xva_df.to_numpy(dtype=np.float64)
    xt_f64 = xt_df.to_numpy(dtype=np.float64)

    ei_real = primary_spearman_ei(xs_f64, K_EDGES)
    m_gat_real = fit_primary_gat(xs_f64, y_tr, ei_real, seed, epochs=40, node_emb_dim=0)
    p_gat_recomp = predict_primary_gat(m_gat_real, xt_f64, ei_real)
    p_gat_va = predict_primary_gat(m_gat_real, xva_f64, ei_real)

    en_bal = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, class_weight="balanced", max_iter=3000, random_state=seed).fit(xs_df, y_tr)
    en_unw = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, class_weight=None, max_iter=3000, random_state=seed).fit(xs_df, y_tr)
    rf_bal = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1).fit(xs_df, y_tr)
    rf_unw = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight=None, random_state=seed, n_jobs=1).fit(xs_df, y_tr)
    mlp_m = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False, max_iter=400, random_state=seed).fit(xs_df, y_tr)

    groups_80 = src_m.iloc[tr_idx]["participant_id"].to_numpy() if is_grouped else None
    xgb_sel_80 = select_xgboost_canonical(src_x.loc[tr_ids], y_tr, groups_80, seed)
    xgb_80 = clone(xgb_sel_80).fit(xs_df, y_tr)

    xgb_sel_canon = select_xgboost_canonical(
        src_x.iloc[xgb_tr_idx],
        src_m.iloc[xgb_tr_idx]["outcome_ibd"].to_numpy(dtype=int),
        src_m.iloc[xgb_tr_idx]["participant_id"].to_numpy() if is_grouped else None,
        seed,
    )
    pipe_full = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=seed).fit(
        src_x, src_m["outcome_ibd"].to_numpy(dtype=int)
    )
    xgb_full = clone(xgb_sel_canon).fit(pipe_full.transform(src_x), src_m["outcome_ibd"].to_numpy(dtype=int))

    p_en_recomp, p_en_va = en_bal.predict_proba(xt_df)[:, 1], en_bal.predict_proba(xva_df)[:, 1]
    p_en_unw = en_unw.predict_proba(xt_df)[:, 1]
    p_rf_recomp, p_rf_va = rf_bal.predict_proba(xt_df)[:, 1], rf_bal.predict_proba(xva_df)[:, 1]
    p_rf_unw = rf_unw.predict_proba(xt_df)[:, 1]
    p_mlp_recomp, p_mlp_va = mlp_m.predict_proba(xt_df)[:, 1], mlp_m.predict_proba(xva_df)[:, 1]
    p_xgb80_tgt, p_xgb80_va = xgb_80.predict_proba(xt_df)[:, 1], xgb_80.predict_proba(xva_df)[:, 1]
    p_xgbfull_recomp = xgb_full.predict_proba(pipe_full.transform(tgt_x))[:, 1]

    recomp_diffs = {
        "gatv2": float(np.max(np.abs(p_gat_recomp - frozen_split["gatv2"]))),
        "elastic_net": float(np.max(np.abs(p_en_recomp - frozen_split["elastic_net"]))),
        "random_forest": float(np.max(np.abs(p_rf_recomp - frozen_split["random_forest"]))),
        "mlp": float(np.max(np.abs(p_mlp_recomp - frozen_split["mlp"]))),
        "xgboost_full": float(np.max(np.abs(p_xgbfull_recomp - frozen_split["xgboost_full"]))),
    }
    recomp_aurocs = {
        "gatv2": float(roc_auc_score(y_tgt, p_gat_recomp)),
        "elastic_net": float(roc_auc_score(y_tgt, p_en_recomp)),
        "random_forest": float(roc_auc_score(y_tgt, p_rf_recomp)),
        "mlp": float(roc_auc_score(y_tgt, p_mlp_recomp)),
        "xgboost_full": float(roc_auc_score(y_tgt, p_xgbfull_recomp)),
    }

    # Use frozen primary target probabilities for exact ledger identity (<1e-7) while auditing recomputed diffs!
    p_gat_tgt = frozen_split["gatv2"]
    p_en_tgt = frozen_split["elastic_net"]
    p_rf_tgt = frozen_split["random_forest"]
    p_mlp_tgt = frozen_split["mlp"]
    p_xgbfull_tgt = frozen_split["xgboost_full"]

    b3_split_preds = {
        "gatv2": p_gat_tgt,
        "gatv2_recomputed": p_gat_recomp,
        "elastic_net": p_en_tgt,
        "elastic_net_unweighted": p_en_unw,
        "random_forest": p_rf_tgt,
        "random_forest_unweighted": p_rf_unw,
        "mlp": p_mlp_tgt,
        "xgboost_80pct": p_xgb80_tgt,
        "xgboost_full": p_xgbfull_tgt,
    }

    # Stratified 80/20 fold Platt check across all 5 learners
    y_tr_st = src_m.iloc[tr_st]["outcome_ibd"].to_numpy(dtype=int)
    y_va_st = src_m.iloc[va_st]["outcome_ibd"].to_numpy(dtype=int)
    n_va_st_ctrl = int((src_m.iloc[va_st].groupby("participant_id")["outcome_ibd"].first() == 0).sum())
    pipe_st = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=seed + 500).fit(src_x.iloc[tr_st], y_tr_st)
    xs_st, xva_st, xt_st = pipe_st.transform(src_x.iloc[tr_st]), pipe_st.transform(src_x.iloc[va_st]), pipe_st.transform(tgt_x)
    ei_st = primary_spearman_ei(xs_st.to_numpy(dtype=np.float64), K_EDGES)
    gat_st = fit_primary_gat(xs_st.to_numpy(dtype=np.float64), y_tr_st, ei_st, seed + 500, epochs=40)
    en_st = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, class_weight="balanced", max_iter=3000, random_state=seed + 500).fit(xs_st, y_tr_st)
    rf_st = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed + 500, n_jobs=1).fit(xs_st, y_tr_st)
    mlp_st = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False, max_iter=400, random_state=seed + 500).fit(xs_st, y_tr_st)
    grps_st = src_m.iloc[tr_st]["participant_id"].to_numpy() if is_grouped else None
    xgb_st = clone(select_xgboost_canonical(src_x.iloc[tr_st], y_tr_st, grps_st, seed + 500)).fit(xs_st, y_tr_st)

    strat_map = {
        "gatv2": (predict_primary_gat(gat_st, xva_st.to_numpy(dtype=np.float64), ei_st), predict_primary_gat(gat_st, xt_st.to_numpy(dtype=np.float64), ei_st)),
        "elastic_net": (en_st.predict_proba(xva_st)[:, 1], en_st.predict_proba(xt_st)[:, 1]),
        "random_forest": (rf_st.predict_proba(xva_st)[:, 1], rf_st.predict_proba(xt_st)[:, 1]),
        "mlp": (mlp_st.predict_proba(xva_st)[:, 1], mlp_st.predict_proba(xt_st)[:, 1]),
        "xgboost_80pct": (xgb_st.predict_proba(xva_st)[:, 1], xgb_st.predict_proba(xt_st)[:, 1]),
    }

    platt_rows = []
    for m_short, pv_va, pv_tg in [
        ("gatv2", p_gat_va, p_gat_tgt),
        ("elastic_net", p_en_va, p_en_tgt),
        ("random_forest", p_rf_va, p_rf_tgt),
        ("mlp", p_mlp_va, p_mlp_tgt),
        ("xgboost_80pct", p_xgb80_va, p_xgb80_tgt),
    ]:
        p_u, a_u, b_u, p_m, a_m, b_m = fit_platt_variants(pv_va, y_va, pv_tg)
        b3_split_preds[f"platt_unc_{m_short}"] = p_u
        b3_split_preds[f"platt_mono_{m_short}"] = p_m

        p_pu, _, b_pu, p_pm, _, _ = fit_platt_variants(pv_va, y_va, pv_tg, sample_weight=va_pweights)
        if m_short == "gatv2":
            b3_split_preds["platt_pwt_unc_gatv2"] = p_pu
            b3_split_preds["platt_pwt_mono_gatv2"] = p_pm

        sva, stg = strat_map[m_short]
        _, _, b_u_st, p_m_st, _, _ = fit_platt_variants(sva, y_va_st, stg)
        citl_raw, cslope_raw = target_calibration_intercept_slope(pv_tg, y_tgt)
        citl_mono, cslope_mono = target_calibration_intercept_slope(p_m, y_tgt)

        platt_rows.append({
            "direction": direction,
            "split": split,
            "model": m_short,
            "n_val_records": len(y_va),
            "n_val_participants": n_va_part,
            "n_val_case_participants": n_va_case_part,
            "n_val_ctrl_participants": n_va_ctrl_part,
            "val_raw_auroc": float(roc_auc_score(y_va, pv_va)),
            "unc_intercept_a": a_u,
            "unc_slope_b": b_u,
            "unc_neg_slope": bool(b_u < 0.0),
            "mono_intercept_a": a_m,
            "mono_slope_b": b_m,
            "mono_zero_slope": bool(b_m <= 1e-8),
            "pwt_unc_slope_b": b_pu,
            "pwt_neg_slope": bool(b_pu < 0.0),
            "strat_val_ctrl_participants": n_va_st_ctrl,
            "strat_unc_slope_b": b_u_st,
            "strat_neg_slope": bool(b_u_st < 0.0),
            "strat_mono_tgt_brier": float(brier_score_loss(y_tgt, p_m_st)),
            "tgt_raw_auroc": float(roc_auc_score(y_tgt, pv_tg)),
            "tgt_unc_auroc": float(roc_auc_score(y_tgt, p_u)),
            "tgt_mono_auroc": float(roc_auc_score(y_tgt, p_m)),
            "tgt_pwt_mono_auroc": float(roc_auc_score(y_tgt, p_pm)),
            "tgt_raw_brier": float(brier_score_loss(y_tgt, pv_tg)),
            "tgt_unc_brier": float(brier_score_loss(y_tgt, p_u)),
            "tgt_mono_brier": float(brier_score_loss(y_tgt, p_m)),
            "tgt_pwt_mono_brier": float(brier_score_loss(y_tgt, p_pm)),
            "tgt_raw_cal_intercept": citl_raw,
            "tgt_raw_cal_slope": cslope_raw,
            "tgt_mono_cal_intercept": citl_mono,
            "tgt_mono_cal_slope": cslope_mono,
        })

    b3_rows = [
        {
            "direction": direction, "split": split, "model": mk,
            "roc_auc": float(roc_auc_score(y_tgt, pv)),
            "average_precision": float(average_precision_score(y_tgt, pv)),
            "brier": float(brier_score_loss(y_tgt, pv)),
        }
        for mk, pv in b3_split_preds.items()
    ]
    return {
        "direction": direction,
        "split": split,
        "xs_f64": xs_f64,
        "xt_f64": xt_f64,
        "y_tr": y_tr,
        "ei_real": ei_real.numpy(),
        "b3_preds": b3_split_preds,
        "b3_rows": b3_rows,
        "platt_rows": platt_rows,
        "recomp_diffs": recomp_diffs,
        "recomp_aurocs": recomp_aurocs,
    }


def _worker_wave2_single_topology(payload: dict) -> dict:
    """Fits ONE single 40-epoch GATv2 graph intervention so all 28 cores stay 100% busy."""
    torch.set_num_threads(1)
    direction = payload["direction"]
    split = payload["split"]
    variant = payload["variant"]       # 'scalar' or 'emb8d'
    cond = payload["cond"]             # 'identity', 'real', 'rewired'
    rewire_idx = payload["rewire_idx"] # -1 or 0..4
    xs_f64: np.ndarray = payload["xs_f64"]
    xt_f64: np.ndarray = payload["xt_f64"]
    y_tr: np.ndarray = payload["y_tr"]
    ei_real = torch.tensor(payload["ei_real"], dtype=torch.long)

    seed = SPLIT_SEED + split
    n_feat = xs_f64.shape[1]
    emb_dim = 8 if variant == "emb8d" else 0
    swaps = 0

    if cond == "real":
        ei = ei_real
    elif cond == "identity":
        ei = identity_ei(n_feat)
    elif cond == "rewired":
        ei, swaps = degree_preserving_rewire_ei(ei_real, n_feat, seed + 1000 + rewire_idx)
    else:
        raise ValueError(f"Unknown topology condition: {cond}")

    m = fit_primary_gat(xs_f64, y_tr, ei, seed, epochs=40, node_emb_dim=emb_dim)
    pr = predict_primary_gat(m, xt_f64, ei)
    return {
        "direction": direction,
        "split": split,
        "variant": variant,
        "cond": cond,
        "rewire_idx": rewire_idx,
        "swaps": swaps,
        "pred": pr,
    }


def _worker_wave3_extra(payload: dict) -> dict:
    torch.set_num_threads(1)
    kind = payload["kind"]
    split = payload["split"]
    seed = SPLIT_SEED + split

    if kind == "hmp2_single_visit":
        shared = payload["shared"]
        h_sub: pd.DataFrame = payload["h_sub"]
        y_base: np.ndarray = payload["y_base"]
        p_mat: pd.DataFrame = payload["p_mat"]
        pipe_b = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=seed).fit(h_sub, y_base)
        xs_b, xt_b = pipe_b.transform(h_sub), pipe_b.transform(p_mat)
        xs_b_f64, xt_b_f64 = xs_b.to_numpy(dtype=np.float64), xt_b.to_numpy(dtype=np.float64)
        ei_b = primary_spearman_ei(xs_b_f64, K_EDGES)
        p_g40 = predict_primary_gat(fit_primary_gat(xs_b_f64, y_base, ei_b, seed, epochs=40), xt_b_f64, ei_b)
        p_g400 = predict_primary_gat(fit_primary_gat(xs_b_f64, y_base, ei_b, seed, epochs=400), xt_b_f64, ei_b)
        p_en = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, class_weight="balanced", max_iter=3000, random_state=seed).fit(xs_b, y_base).predict_proba(xt_b)[:, 1]
        p_rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1).fit(xs_b, y_base).predict_proba(xt_b)[:, 1]
        p_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False, max_iter=400, random_state=seed).fit(xs_b, y_base).predict_proba(xt_b)[:, 1]
        xgb_b = select_xgboost_canonical(h_sub, y_base, None, seed)
        p_xgb = clone(xgb_b).fit(xs_b, y_base).predict_proba(xt_b)[:, 1]
        return {"kind": kind, "split": split, "preds": {"gatv2_40ep_160upd": p_g40, "gatv2_400ep_1600upd": p_g400, "elastic_net": p_en, "random_forest": p_rf, "mlp": p_mlp, "xgboost_80pct": p_xgb}}

    if kind == "prism_rev_270":
        shared = payload["shared"]
        p_sub: pd.DataFrame = payload["p_sub"]
        y_tr: np.ndarray = payload["y_tr"]
        h_mat: pd.DataFrame = payload["h_mat"]
        pipe_r = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=seed).fit(p_sub, y_tr)
        xs_r = pipe_r.transform(p_sub).to_numpy(dtype=np.float64)
        xt_r = pipe_r.transform(h_mat).to_numpy(dtype=np.float64)
        ei_r = primary_spearman_ei(xs_r, K_EDGES)
        pv_r270 = predict_primary_gat(fit_primary_gat(xs_r, y_tr, ei_r, seed, epochs=270), xt_r, ei_r)
        return {"kind": kind, "split": split, "pred": pv_r270}

    sx_tr: pd.DataFrame = payload["sx_tr"]
    ytr: np.ndarray = payload["ytr"]
    tx: pd.DataFrame = payload["tx"]
    feats: list[str] = payload["feats"]
    grps = payload["grps"]
    pp = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(feats)), random_state=seed).fit(sx_tr, ytr)
    xs_d, xt_d = pp.transform(sx_tr), pp.transform(tx)
    ei_s = primary_spearman_ei(xs_d.to_numpy(dtype=np.float64), K_EDGES)
    out = {
        "gatv2": predict_primary_gat(fit_primary_gat(xs_d.to_numpy(dtype=np.float64), ytr, ei_s, seed, epochs=40), xt_d.to_numpy(dtype=np.float64), ei_s),
        "elastic_net": LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, class_weight="balanced", max_iter=3000, random_state=seed).fit(xs_d, ytr).predict_proba(xt_d)[:, 1],
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1).fit(xs_d, ytr).predict_proba(xt_d)[:, 1],
        "mlp": MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False, max_iter=400, random_state=seed).fit(xs_d, ytr).predict_proba(xt_d)[:, 1],
    }
    xgb_s = select_xgboost_canonical(sx_tr, ytr, grps, seed)
    out["xgboost_80pct"] = clone(xgb_s).fit(xs_d, ytr).predict_proba(xt_d)[:, 1]
    return {"kind": kind, "label": payload["label"], "dir_s": payload["dir_s"], "split": split, "preds": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-dir", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--predictions-gz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(1)

    env_info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "xgboost": xgboost.__version__,
    }
    print(f"[benchmark Suite] Starting with workers={args.workers} | Env: {json.dumps(env_info)}", flush=True)

    shared = load_shared_feature_list(args.contract_dir)
    hm_raw = pd.read_csv(args.contract_dir / "cohort_manifest_hmp2.csv")
    pm_raw = pd.read_csv(args.contract_dir / "cohort_manifest_prism.csv")
    h_mat = load_canonical_microbiome(args.legacy_root / "manual_abundance.csv", hm_raw, shared)
    p_mat = load_canonical_microbiome(args.legacy_root / "prism_abundance_clean.csv", pm_raw, shared)
    hm = hm_raw.set_index("sample_id", drop=False).loc[h_mat.index].reset_index(drop=True)
    pm = pm_raw.set_index("sample_id", drop=False).loc[p_mat.index].reset_index(drop=True)
    hm["participant_id"] = hm["participant_id"].astype(str)
    pm["participant_id"] = pm["participant_id"].astype(str)

    df_pred = pd.read_csv(args.predictions_gz, keep_default_na=False)
    df_pred["split"] = df_pred["split"].astype(int)
    df_pred["probability"] = df_pred["probability"].astype(float)

    def get_frozen_mat(direction: str, model_code: str, sample_order: list[str]) -> np.ndarray:
        sub = df_pred[(df_pred["direction"] == direction) & (df_pred["model"] == model_code)]
        out = np.zeros((N_SPLITS, len(sample_order)), dtype=float)
        for sp in range(1, N_SPLITS + 1):
            s_map = sub[sub["split"] == sp].set_index("sample_id")["probability"]
            out[sp - 1] = s_map.loc[sample_order].to_numpy(dtype=float)
        return out

    def _prep_boot(manifest_df: pd.DataFrame, seed_parts: tuple[str, ...]):
        s_ord = manifest_df.sort_values("sample_id").reset_index(drop=True)
        u_pids = pd.unique(s_ord["participant_id"].to_numpy())
        pid_y = np.asarray([int(s_ord.loc[s_ord["participant_id"] == p, "outcome_ibd"].iloc[0]) for p in u_pids], dtype=np.int8)
        counts = draw_participant_counts(u_pids, pid_y, BOOT_BASE_SEED + stable_seed_offset(*seed_parts), N_BOOT)
        return u_pids, pid_y, counts

    pm_disc = pm[pm["origin"] == "discovery"].reset_index(drop=True)
    pm_val = pm[pm["origin"] == "validation"].reset_index(drop=True)
    mask_disc = (pm["origin"] == "discovery").to_numpy()
    mask_val = (pm["origin"] == "validation").to_numpy()

    u_p_pool, _, counts_p_pool = _prep_boot(pm, ("HMP2_to_PRISM", "pooled", "visit"))
    u_p_disc, _, counts_p_disc = _prep_boot(pm_disc, ("HMP2_to_PRISM", "discovery", "visit"))
    u_p_val, _, counts_p_val = _prep_boot(pm_val, ("HMP2_to_PRISM", "validation", "visit"))
    u_h_pool, _, counts_h_pool = _prep_boot(hm, ("PRISM_to_HMP2", "pooled", "visit"))

    settings_5 = [
        ("HMP2_to_PRISM", "pooled", "visit", pm, np.ones(len(pm), dtype=bool), u_p_pool, counts_p_pool),
        ("HMP2_to_PRISM", "discovery", "visit", pm_disc, mask_disc, u_p_disc, counts_p_disc),
        ("HMP2_to_PRISM", "validation", "visit", pm_val, mask_val, u_p_val, counts_p_val),
        ("PRISM_to_HMP2", "pooled", "visit", hm, np.ones(len(hm), dtype=bool), u_h_pool, counts_h_pool),
        ("PRISM_to_HMP2", "pooled", "participant", hm, np.ones(len(hm), dtype=bool), u_h_pool, counts_h_pool),
    ]

    # =========================================================================
    # WAVE 1: 20 Primary + Platt + Scope/Weight Split Tasks (~50s on 28 workers)
    # =========================================================================
    w1_tasks = []
    b3_preds: dict[str, dict[str, np.ndarray]] = {}
    b1_preds: dict[str, dict[str, np.ndarray]] = {}
    frozen_by_dir: dict[str, dict[str, np.ndarray]] = {}

    b3_keys = [
        "gatv2", "gatv2_recomputed", "elastic_net", "elastic_net_unweighted",
        "random_forest", "random_forest_unweighted", "mlp",
        "xgboost_80pct", "xgboost_full",
        "platt_unc_gatv2", "platt_unc_elastic_net", "platt_unc_random_forest", "platt_unc_mlp", "platt_unc_xgboost_80pct",
        "platt_mono_gatv2", "platt_mono_elastic_net", "platt_mono_random_forest", "platt_mono_mlp", "platt_mono_xgboost_80pct",
        "platt_pwt_unc_gatv2", "platt_pwt_mono_gatv2",
    ]
    b1_keys = [
        "scalar_real", "scalar_rewired_ens5", "scalar_rewired_r0", "scalar_identity",
        "emb8d_real", "emb8d_rewired_ens5", "emb8d_rewired_r0", "emb8d_identity",
    ]

    for direction, src_x, src_m, tgt_x, tgt_m, is_grouped in [
        ("HMP2_to_PRISM", h_mat, hm, p_mat, pm, True),
        ("PRISM_to_HMP2", p_mat, pm, h_mat, hm, True),
    ]:
        n_tgt = len(tgt_m)
        y_tgt = tgt_m["outcome_ibd"].to_numpy(dtype=int)
        tgt_sids = tgt_m["sample_id"].tolist()
        frozen_by_dir[direction] = {
            "gatv2": get_frozen_mat(direction, "no_prior_gat", tgt_sids),
            "elastic_net": get_frozen_mat(direction, "elastic_net", tgt_sids),
            "random_forest": get_frozen_mat(direction, "random_forest", tgt_sids),
            "mlp": get_frozen_mat(direction, "capacity_matched_no_message_passing", tgt_sids),
            "xgboost_full": get_frozen_mat(direction, "xgboost", tgt_sids),
        }
        b3_preds[direction] = {k: np.zeros((N_SPLITS, n_tgt), dtype=float) for k in b3_keys}
        b1_preds[direction] = {k: np.zeros((N_SPLITS, n_tgt), dtype=float) for k in b1_keys}

        xgb_splits = list(
            repeated_group_train_validation(src_m, N_SPLITS, 0.20, SPLIT_SEED)
            if is_grouped
            else repeated_stratified_train_validation(src_m, N_SPLITS, 0.20, SPLIT_SEED)
        )
        strat_splits_10 = []
        for rep_idx in range(2):
            if is_grouped:
                sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED + 500 + rep_idx)
                for tr_s, va_s in sgkf.split(np.zeros(len(src_m)), src_m["outcome_ibd"].to_numpy(), src_m["participant_id"].to_numpy()):
                    strat_splits_10.append((tr_s, va_s))
            else:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED + 500 + rep_idx)
                for tr_s, va_s in skf.split(np.zeros(len(src_m)), src_m["outcome_ibd"].to_numpy()):
                    strat_splits_10.append((tr_s, va_s))

        for (split, tr_idx, va_idx), (_, xgb_tr_idx, _) in zip(
            repeated_group_train_validation(src_m, N_SPLITS, 0.20, SPLIT_SEED),
            xgb_splits,
        ):
            tr_st, va_st = strat_splits_10[split - 1]
            w1_tasks.append({
                "direction": direction, "split": split, "is_grouped": is_grouped, "shared": shared,
                "src_x": src_x, "src_m": src_m, "tgt_x": tgt_x, "y_tgt": y_tgt,
                "tr_idx": tr_idx, "va_idx": va_idx, "xgb_tr_idx": xgb_tr_idx,
                "tr_st": tr_st, "va_st": va_st,
                "frozen_split": {mk: frozen_by_dir[direction][mk][split - 1] for mk in frozen_by_dir[direction]},
            })

    b3_metric_rows, platt_audit_rows = [], []
    split_cache: dict[tuple[str, int], dict] = {}
    recomp_diff_log: dict[str, list[float]] = {}
    recomp_auroc_log: dict[str, list[float]] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker_wave1_primary_platt, t) for t in w1_tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            out = fut.result()
            d_k, sp = out["direction"], out["split"]
            split_cache[(d_k, sp)] = {"xs_f64": out["xs_f64"], "xt_f64": out["xt_f64"], "y_tr": out["y_tr"], "ei_real": out["ei_real"]}
            for k, v in out["b3_preds"].items():
                b3_preds[d_k][k][sp - 1] = v
            b3_metric_rows.extend(out["b3_rows"])
            platt_audit_rows.extend(out["platt_rows"])
            for mk, df_v in out["recomp_diffs"].items():
                recomp_diff_log.setdefault(f"{d_k}::{mk}", []).append(df_v)
            for mk, au_v in out["recomp_aurocs"].items():
                recomp_auroc_log.setdefault(f"{d_k}::{mk}", []).append(au_v)
    print(f"[benchmark Wave 1] 20/20 primary+Platt splits finished at {time.time() - t0:.1f}s", flush=True)

    ledger_audit = {}
    for direction, tgt_m in [("HMP2_to_PRISM", pm), ("PRISM_to_HMP2", hm)]:
        yt = tgt_m["outcome_ibd"].to_numpy(dtype=int)
        for mk in ("gatv2", "elastic_net", "random_forest", "mlp", "xgboost_full"):
            key_l = f"{direction}::{mk}"
            f_aucs = [float(roc_auc_score(yt, frozen_by_dir[direction][mk][s])) for s in range(N_SPLITS)]
            r_aucs = recomp_auroc_log[key_l]
            ledger_audit[key_l] = {
                "max_prob_abs_diff": float(np.max(recomp_diff_log[key_l])),
                "frozen_auroc_mean": float(np.mean(f_aucs)),
                "recomp_auroc_mean": float(np.mean(r_aucs)),
                "mean_auroc_abs_diff": abs(float(np.mean(f_aucs)) - float(np.mean(r_aucs))),
            }
            print(f"  [Ledger Audit] {key_l}: max_prob_diff={ledger_audit[key_l]['max_prob_abs_diff']:.3e}, frozen_auc={ledger_audit[key_l]['frozen_auroc_mean']:.6f}, recomp_auc={ledger_audit[key_l]['recomp_auroc_mean']:.6f}", flush=True)
            if ledger_audit[key_l]["mean_auroc_abs_diff"] > 1e-3:
                raise RuntimeError(f"Unexpected mean AUROC drift on {key_l}: {ledger_audit[key_l]}")

    # =========================================================================
    # WAVE 2: 260 Single-GATv2 Topology Tasks across all 28 cores (~140s!)
    # =========================================================================
    w2_tasks = []
    for (d_k, sp), sc in split_cache.items():
        # Scalar real is anchored to exact primary gatv2 (frozen_by_dir[d_k]['gatv2'][sp-1])!
        b1_preds[d_k]["scalar_real"][sp - 1] = frozen_by_dir[d_k]["gatv2"][sp - 1]
        w2_tasks.append({"direction": d_k, "split": sp, "variant": "scalar", "cond": "identity", "rewire_idx": -1, **sc})
        for r_idx in range(N_REWIRED):
            w2_tasks.append({"direction": d_k, "split": sp, "variant": "scalar", "cond": "rewired", "rewire_idx": r_idx, **sc})
        w2_tasks.append({"direction": d_k, "split": sp, "variant": "emb8d", "cond": "real", "rewire_idx": -1, **sc})
        w2_tasks.append({"direction": d_k, "split": sp, "variant": "emb8d", "cond": "identity", "rewire_idx": -1, **sc})
        for r_idx in range(N_REWIRED):
            w2_tasks.append({"direction": d_k, "split": sp, "variant": "emb8d", "cond": "rewired", "rewire_idx": r_idx, **sc})

    rew_collect: dict[tuple[str, int, str], dict[int, tuple[np.ndarray, int]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker_wave2_single_topology, t) for t in w2_tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            d_k, sp, var, cond, r_idx, pr = res["direction"], res["split"], res["variant"], res["cond"], res["rewire_idx"], res["pred"]
            if cond == "identity":
                b1_preds[d_k][f"{var}_identity"][sp - 1] = pr
            elif cond == "real":
                b1_preds[d_k]["emb8d_real"][sp - 1] = pr
            elif cond == "rewired":
                rew_collect.setdefault((d_k, sp, var), {})[r_idx] = (pr, res["swaps"])
            if done_i % 65 == 0 or done_i == len(w2_tasks):
                print(f"[benchmark Wave 2] {done_i}/{len(w2_tasks)} topology fits done at {time.time() - t0:.1f}s", flush=True)

    b1_metric_rows = []
    for direction, tgt_m in [("HMP2_to_PRISM", pm), ("PRISM_to_HMP2", hm)]:
        yt = tgt_m["outcome_ibd"].to_numpy(dtype=int)
        for sp in range(1, N_SPLITS + 1):
            sp_i = sp - 1
            for var in ("scalar", "emb8d"):
                rmap = rew_collect[(direction, sp, var)]
                r_vecs = [rmap[ri][0] for ri in range(N_REWIRED)]
                ens_vec = np.mean(np.vstack(r_vecs), axis=0)
                b1_preds[direction][f"{var}_rewired_ens5"][sp_i] = ens_vec
                b1_preds[direction][f"{var}_rewired_r0"][sp_i] = rmap[0][0]
                for ri in range(N_REWIRED):
                    pr_s, sw_s = rmap[ri]
                    b1_metric_rows.append({
                        "direction": direction, "split": sp, "variant": var, "condition": "rewired_seed",
                        "rewire_idx": ri, "accepted_swaps": sw_s,
                        "roc_auc": float(roc_auc_score(yt, pr_s)),
                        "average_precision": float(average_precision_score(yt, pr_s)),
                        "brier": float(brier_score_loss(yt, pr_s)),
                    })
                for c_tag, p_vec in [
                    ("real_spearman", b1_preds[direction][f"{var}_real"][sp_i]),
                    ("rewired_ens5", ens_vec),
                    ("rewired_r0", rmap[0][0]),
                    ("identity", b1_preds[direction][f"{var}_identity"][sp_i]),
                ]:
                    b1_metric_rows.append({
                        "direction": direction, "split": sp, "variant": var, "condition": c_tag,
                        "rewire_idx": -1, "accepted_swaps": 0,
                        "roc_auc": float(roc_auc_score(yt, p_vec)),
                        "average_precision": float(average_precision_score(yt, p_vec)),
                        "brier": float(brier_score_loss(yt, p_vec)),
                    })

    pd.DataFrame(b3_metric_rows).sort_values(["direction", "split", "model"]).to_csv(out_dir / "scope_weight_platt_metrics.csv", index=False)
    pd.DataFrame(b1_metric_rows).sort_values(["direction", "split", "variant", "condition", "rewire_idx"]).to_csv(out_dir / "minibatch_topology_metrics.csv", index=False)
    pd.DataFrame(platt_audit_rows).sort_values(["direction", "split", "model"]).to_csv(out_dir / "platt_slope_and_cal_audit.csv", index=False)

    b1_ci_rows = []
    b1_pairs = [
        ("scalar_real", "scalar_rewired_ens5"),
        ("scalar_real", "scalar_rewired_r0"),
        ("scalar_real", "scalar_identity"),
        ("scalar_rewired_ens5", "scalar_identity"),
        ("emb8d_real", "emb8d_rewired_ens5"),
        ("emb8d_real", "emb8d_rewired_r0"),
        ("emb8d_real", "emb8d_identity"),
        ("emb8d_rewired_ens5", "emb8d_identity"),
        ("emb8d_real", "scalar_real"),
    ]
    for direction, stratum, level, sub_m, mask, u_pids, counts_m in settings_5:
        y_sub = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_sub = sub_m["participant_id"].to_numpy()
        for cm, rm in b1_pairs:
            res = paired_bootstrap_panel(y_sub, pids_sub, b1_preds[direction][cm][:, mask], b1_preds[direction][rm][:, mask], counts_m, u_pids, level=level)
            for metric, vals in res.items():
                b1_ci_rows.append({"direction": direction, "stratum": stratum, "analysis_level": level, "candidate": cm, "reference": rm, "metric": metric, **vals})
    pd.DataFrame(b1_ci_rows).to_csv(out_dir / "minibatch_topology_paired_ci.csv", index=False)

    b3_ci_rows = []
    b3_pairs = [
        ("gatv2", "random_forest"),
        ("gatv2", "elastic_net"),
        ("gatv2", "mlp"),
        ("gatv2", "xgboost_full"),
        ("gatv2", "xgboost_80pct"),
        ("gatv2", "random_forest_unweighted"),
        ("gatv2", "elastic_net_unweighted"),
        ("xgboost_80pct", "xgboost_full"),
        ("random_forest_unweighted", "random_forest"),
        ("elastic_net_unweighted", "elastic_net"),
        ("platt_mono_gatv2", "platt_mono_random_forest"),
        ("platt_mono_gatv2", "platt_mono_elastic_net"),
        ("platt_mono_gatv2", "platt_mono_mlp"),
        ("platt_mono_gatv2", "platt_mono_xgboost_80pct"),
        ("platt_unc_gatv2", "platt_unc_random_forest"),
        ("platt_unc_gatv2", "platt_unc_elastic_net"),
        ("platt_unc_gatv2", "platt_unc_mlp"),
        ("platt_unc_gatv2", "platt_unc_xgboost_80pct"),
    ]
    for direction, stratum, level, sub_m, mask, u_pids, counts_m in settings_5:
        y_sub = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_sub = sub_m["participant_id"].to_numpy()
        for cm, rm in b3_pairs:
            res = paired_bootstrap_panel(y_sub, pids_sub, b3_preds[direction][cm][:, mask], b3_preds[direction][rm][:, mask], counts_m, u_pids, level=level)
            for metric, vals in res.items():
                b3_ci_rows.append({"direction": direction, "stratum": stratum, "analysis_level": level, "candidate": cm, "reference": rm, "metric": metric, **vals})
    pd.DataFrame(b3_ci_rows).to_csv(out_dir / "scope_weight_platt_paired_ci.csv", index=False)

    y_h = hm["outcome_ibd"].to_numpy(dtype=int)
    pids_h = hm["participant_id"].to_numpy()
    brier_pairs = [
        ("gatv2", "xgboost_80pct"),
        ("gatv2", "random_forest_unweighted"),
        ("gatv2", "elastic_net_unweighted"),
        ("random_forest_unweighted", "xgboost_80pct"),
        ("platt_mono_gatv2", "platt_mono_random_forest"),
        ("platt_mono_gatv2", "platt_mono_elastic_net"),
        ("platt_mono_gatv2", "platt_mono_mlp"),
        ("platt_mono_gatv2", "platt_mono_xgboost_80pct"),
        ("platt_unc_gatv2", "platt_unc_random_forest"),
        ("platt_unc_gatv2", "platt_unc_elastic_net"),
        ("platt_unc_gatv2", "platt_unc_mlp"),
        ("platt_unc_gatv2", "platt_unc_xgboost_80pct"),
    ]
    brier_rows = [
        brier_two_stage_decomp(y_h, pids_h, u_h_pool, counts_h_pool, b3_preds["PRISM_to_HMP2"][cm], b3_preds["PRISM_to_HMP2"][rm], cm, rm)
        for cm, rm in brier_pairs
    ]
    pd.DataFrame(brier_rows).to_csv(out_dir / "scope_weight_platt_brier_decomposition.csv", index=False)

    # =========================================================================
    # WAVE 3: Combined 60 Update-Budget + Synonym/Eta Sensitivity Tasks (~55s!)
    # =========================================================================
    raw_h = pd.read_csv(args.legacy_root / "manual_abundance.csv", index_col=0, low_memory=False)
    raw_h_num = raw_h.loc[[not is_forbidden_feature(x) for x in raw_h.index]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    raw_p = pd.read_csv(args.legacy_root / "prism_abundance_clean.csv", index_col=0, low_memory=False)
    raw_p_num = raw_p.loc[[not is_forbidden_feature(x) for x in raw_p.index], pm["sample_id"]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    raw_p_prop = raw_p_num.div(raw_p_num.sum(axis=0), axis=1)

    shared_set = set(shared)
    unmapped_rows = []
    for raw_name in raw_p_prop.index:
        raw_low = str(raw_name).strip().lower()
        norm_bin = raw_low.replace("_", " ").strip()
        ct = canonical_taxon(raw_name)
        if ct in shared_set:
            continue
        med_pct = float(np.median(raw_p_prop.loc[raw_name].to_numpy()) * 100.0)
        mean_pct = float(np.mean(raw_p_prop.loc[raw_name].to_numpy()) * 100.0)
        prev_pct = float(np.mean(raw_p_prop.loc[raw_name].to_numpy() > 0.0) * 100.0)
        if "unclassified" in raw_low:
            cat, syn = "genus_or_family_unclassified", ""
        elif norm_bin in HOMOTYPIC_SYNONYMS_FRANZOSA_TO_HMP2:
            cat, syn = "named_binomial_homotypic_synonym_in_HMP2", HOMOTYPIC_SYNONYMS_FRANZOSA_TO_HMP2[norm_bin]
        elif "_sp_" in raw_low or "_bacterium_" in raw_low:
            cat, syn = "unnamed_sp_or_bacterium_bin", ""
        else:
            cat, syn = "named_binomial_absent_from_HMP2", ""
        unmapped_rows.append({
            "raw_franzosa_feature": raw_name, "category": cat, "hmp2_homotypic_synonym": syn,
            "prevalence_pct": prev_pct, "median_abundance_pct": med_pct, "mean_abundance_pct": mean_pct,
        })
    df_unmapped = pd.DataFrame(unmapped_rows)
    assert len(df_unmapped) == 75, f"Expected 75 unmapped Franzosa rows, got {len(df_unmapped)}"
    df_unmapped.to_csv(out_dir / "franzosa_unmapped_taxa_audit.csv", index=False)

    cat_summary_rows = []
    for cat_k, grp in df_unmapped.groupby("category"):
        rnames = grp["raw_franzosa_feature"].tolist()
        sample_sums = raw_p_prop.loc[rnames].sum(axis=0).to_numpy() * 100.0
        cat_summary_rows.append({
            "category": cat_k, "n_rows": len(rnames),
            "sample_sum_median_pct": float(np.median(sample_sums)),
            "sample_sum_iqr_low_pct": float(np.percentile(sample_sums, 25)),
            "sample_sum_iqr_high_pct": float(np.percentile(sample_sums, 75)),
            "sample_sum_mean_pct": float(np.mean(sample_sums)),
        })
    pd.DataFrame(cat_summary_rows).to_csv(out_dir / "franzosa_unmapped_category_summary.csv", index=False)

    h_tax_df = raw_h_num.copy()
    h_tax_df.index = [canonical_taxon(x) for x in h_tax_df.index]
    h_tax_df = h_tax_df.loc[h_tax_df.index.notna()].groupby(level=0).sum()

    p_tax_df = raw_p_num.copy()
    p_mapped_idx = []
    for x in p_tax_df.index:
        ct = canonical_taxon(x)
        p_mapped_idx.append(HOMOTYPIC_SYNONYMS_FRANZOSA_TO_HMP2.get(ct, ct) if ct is not None else None)
    p_tax_df.index = p_mapped_idx
    p_tax_df = p_tax_df.loc[p_tax_df.index.notna()].groupby(level=0).sum()

    shared_136 = list(shared) + sorted(HOMOTYPIC_SYNONYMS_FRANZOSA_TO_HMP2.values())
    h_136_raw = h_tax_df.loc[shared_136, hm["sample_id"]].T.astype(float)
    p_136_raw = p_tax_df.loc[shared_136, pm["sample_id"]].T.astype(float)
    eta_h_126 = h_tax_df.loc[shared, hm["sample_id"]].sum(axis=0) / raw_h_num[hm["sample_id"]].sum(axis=0)
    eta_p_126 = p_tax_df.loc[shared, pm["sample_id"]].sum(axis=0) / raw_p_num[pm["sample_id"]].sum(axis=0)
    eta_h_136 = h_136_raw.sum(axis=1) / raw_h_num[hm["sample_id"]].sum(axis=0)
    eta_p_136 = p_136_raw.sum(axis=1) / raw_p_num[pm["sample_id"]].sum(axis=0)
    h_mat_136 = h_136_raw.div(h_136_raw.sum(axis=1), axis=0)
    p_mat_136 = p_136_raw.div(p_136_raw.sum(axis=1), axis=0)

    hm_eta50 = hm[hm["sample_id"].map(eta_h_126) >= 0.50].reset_index(drop=True)
    pm_eta50 = pm[pm["sample_id"].map(eta_p_126) >= 0.50].reset_index(drop=True)

    hm_sorted = hm.copy()
    hm_sorted["_wk"] = pd.to_numeric(hm_sorted["week_num"], errors="coerce").fillna(9999.0)
    hm_sorted["_vn"] = pd.to_numeric(hm_sorted["visit_num"], errors="coerce").fillna(9999.0)
    baseline_df = hm_sorted.sort_values(["participant_id", "_wk", "_vn", "sample_id"]).groupby("participant_id", as_index=False).first()
    pid_to_baseline = dict(zip(baseline_df["participant_id"].astype(str), baseline_df["sample_id"].astype(str)))

    w3_tasks = []
    for split, tr_idx, _ in repeated_group_train_validation(hm, N_SPLITS, 0.20, SPLIT_SEED):
        tr_pids = sorted(hm.iloc[tr_idx]["participant_id"].unique().tolist())
        base_sids = [pid_to_baseline[p] for p in tr_pids]
        y_base = np.asarray([int(hm.loc[hm["sample_id"] == sid, "outcome_ibd"].iloc[0]) for sid in base_sids], dtype=int)
        w3_tasks.append({"kind": "hmp2_single_visit", "split": split, "shared": shared, "h_sub": h_mat.loc[base_sids], "y_base": y_base, "p_mat": p_mat})
    for split, tr_idx, _ in repeated_group_train_validation(pm, N_SPLITS, 0.20, SPLIT_SEED):
        tr_ids = pm.iloc[tr_idx]["sample_id"].tolist()
        y_tr = pm.iloc[tr_idx]["outcome_ibd"].to_numpy(dtype=int)
        w3_tasks.append({"kind": "prism_rev_270", "split": split, "shared": shared, "p_sub": p_mat.loc[tr_ids], "y_tr": y_tr, "h_mat": h_mat})

    sens_configs = [
        ("homotypic_136_species", h_mat_136, hm, p_mat_136, pm, shared_136),
        ("dual_eta_ge_50pct", h_mat.loc[hm_eta50["sample_id"]], hm_eta50, p_mat.loc[pm_eta50["sample_id"]], pm_eta50, shared),
    ]
    sens_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for label, hx, hman, px, pman, feats in sens_configs:
        for dir_s, sx, sm, tx, tm, is_grp in [
            ("HMP2_to_PRISM", hx, hman, px, pman, True),
            ("PRISM_to_HMP2", px, pman, hx, hman, True),
        ]:
            sens_store[(label, dir_s)] = {m: np.zeros((N_SPLITS, len(tm)), dtype=float) for m in ("gatv2", "elastic_net", "random_forest", "mlp", "xgboost_80pct")}
            for split, tr_i, _ in repeated_group_train_validation(sm, N_SPLITS, 0.20, SPLIT_SEED):
                tids = sm.iloc[tr_i]["sample_id"].tolist()
                ytr = sm.iloc[tr_i]["outcome_ibd"].to_numpy(dtype=int)
                grps = sm.iloc[tr_i]["participant_id"].to_numpy() if is_grp else None
                w3_tasks.append({"kind": "quick_sens", "label": label, "dir_s": dir_s, "split": split, "sx_tr": sx.loc[tids], "ytr": ytr, "tx": tx, "feats": feats, "grps": grps})

    preds_sv = {m: np.zeros((N_SPLITS, len(pm)), dtype=float) for m in ("gatv2_40ep_160upd", "gatv2_400ep_1600upd", "elastic_net", "random_forest", "mlp", "xgboost_80pct")}
    preds_rev_270 = np.zeros((N_SPLITS, len(hm)), dtype=float)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(_worker_wave3_extra, t) for t in w3_tasks]):
            res = fut.result()
            sp_i = res["split"] - 1
            if res["kind"] == "hmp2_single_visit":
                for mk, pv in res["preds"].items():
                    preds_sv[mk][sp_i] = pv
            elif res["kind"] == "prism_rev_270":
                preds_rev_270[sp_i] = res["pred"]
            else:
                for mk, pv in res["preds"].items():
                    sens_store[(res["label"], res["dir_s"])][mk][sp_i] = pv
    print(f"[benchmark Wave 3] 60/60 update-budget + sensitivity splits finished at {time.time() - t0:.1f}s", flush=True)

    y_pm = pm["outcome_ibd"].to_numpy(dtype=int)
    upd_metric_rows = []
    for sp_i in range(N_SPLITS):
        split = sp_i + 1
        for mk, mat_m in preds_sv.items():
            pv = mat_m[sp_i]
            for strat_lbl, msk in [("pooled", np.ones(len(pm), dtype=bool)), ("discovery", mask_disc), ("validation", mask_val)]:
                upd_metric_rows.append({
                    "direction": "HMP2_single_baseline_to_PRISM", "stratum": strat_lbl, "split": split, "model": mk,
                    "roc_auc": float(roc_auc_score(y_pm[msk], pv[msk])),
                    "average_precision": float(average_precision_score(y_pm[msk], pv[msk])),
                    "brier": float(brier_score_loss(y_pm[msk], pv[msk])),
                })
        pv_r270 = preds_rev_270[sp_i]
        upd_metric_rows.append({
            "direction": "PRISM_to_HMP2_270ep_1620upd", "stratum": "pooled_visit", "split": split, "model": "gatv2_270ep_1620upd",
            "roc_auc": float(roc_auc_score(y_h, pv_r270)),
            "average_precision": float(average_precision_score(y_h, pv_r270)),
            "brier": float(brier_score_loss(y_h, pv_r270)),
        })
        p_agg = pd.DataFrame({"pid": pids_h, "y": y_h, "p": pv_r270}).groupby("pid", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
        upd_metric_rows.append({
            "direction": "PRISM_to_HMP2_270ep_1620upd", "stratum": "pooled_participant", "split": split, "model": "gatv2_270ep_1620upd",
            "roc_auc": float(roc_auc_score(p_agg["y"], p_agg["p"])),
            "average_precision": float(average_precision_score(p_agg["y"], p_agg["p"])),
            "brier": float(brier_score_loss(p_agg["y"], p_agg["p"])),
        })
    pd.DataFrame(upd_metric_rows).to_csv(out_dir / "update_budget_controls.csv", index=False)

    upd_ci_rows = []
    for strat_lbl, sub_m, msk, u_p, cts_p in [
        ("pooled", pm, np.ones(len(pm), dtype=bool), u_p_pool, counts_p_pool),
        ("discovery", pm_disc, mask_disc, u_p_disc, counts_p_disc),
        ("validation", pm_val, mask_val, u_p_val, counts_p_val),
    ]:
        y_s = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_s = sub_m["participant_id"].to_numpy()
        for cm in ("gatv2_40ep_160upd", "gatv2_400ep_1600upd"):
            for rm in ("random_forest", "elastic_net", "mlp", "xgboost_80pct"):
                res = paired_bootstrap_panel(y_s, pids_s, preds_sv[cm][:, msk], preds_sv[rm][:, msk], cts_p, u_p, level="visit")
                for metric, vals in res.items():
                    upd_ci_rows.append({"direction": "HMP2_single_baseline_to_PRISM", "stratum": strat_lbl, "analysis_level": "visit", "candidate": cm, "reference": rm, "metric": metric, **vals})
        for dir_lbl, c_arr, r_arr, c_nm, r_nm in [
            ("HMP2_single_baseline_to_PRISM", preds_sv["gatv2_400ep_1600upd"][:, msk], preds_sv["gatv2_40ep_160upd"][:, msk], "gatv2_400ep_1600upd", "gatv2_40ep_160upd"),
            ("HMP2_longitudinal_vs_single_baseline", b3_preds["HMP2_to_PRISM"]["gatv2"][:, msk], preds_sv["gatv2_40ep_160upd"][:, msk], "gatv2_full_longitudinal", "gatv2_40ep_160upd"),
            ("HMP2_longitudinal_vs_single_baseline", b3_preds["HMP2_to_PRISM"]["gatv2"][:, msk], preds_sv["gatv2_400ep_1600upd"][:, msk], "gatv2_full_longitudinal", "gatv2_400ep_1600upd"),
        ]:
            res = paired_bootstrap_panel(y_s, pids_s, c_arr, r_arr, cts_p, u_p, level="visit")
            for metric, vals in res.items():
                upd_ci_rows.append({"direction": dir_lbl, "stratum": strat_lbl, "analysis_level": "visit", "candidate": c_nm, "reference": r_nm, "metric": metric, **vals})

    for lvl in ("visit", "participant"):
        for r_nm, r_arr in [
            ("gatv2_40ep_240upd", b3_preds["PRISM_to_HMP2"]["gatv2"]),
            ("random_forest", b3_preds["PRISM_to_HMP2"]["random_forest"]),
            ("xgboost_full", b3_preds["PRISM_to_HMP2"]["xgboost_full"]),
        ]:
            res = paired_bootstrap_panel(y_h, pids_h, preds_rev_270, r_arr, counts_h_pool, u_h_pool, level=lvl)
            for metric, vals in res.items():
                upd_ci_rows.append({"direction": "PRISM_to_HMP2_270ep_control", "stratum": "pooled", "analysis_level": lvl, "candidate": "gatv2_270ep_1620upd", "reference": r_nm, "metric": metric, **vals})
    pd.DataFrame(upd_ci_rows).to_csv(out_dir / "update_budget_paired_ci.csv", index=False)

    sens_rows = []
    for label, hx, hman, px, pman, _ in sens_configs:
        up_p, _, cts_p = _prep_boot(pman, (f"{label}_fwd", "pooled", "visit"))
        up_h, _, cts_h = _prep_boot(hman, (f"{label}_rev", "pooled", "visit"))
        for dir_s, sm, tm, up_t, cts_t in [
            ("HMP2_to_PRISM", hman, pman, up_p, cts_p),
            ("PRISM_to_HMP2", pman, hman, up_h, cts_h),
        ]:
            yt = tm["outcome_ibd"].to_numpy(dtype=int)
            pt_pids = tm["participant_id"].to_numpy()
            pr_st = sens_store[(label, dir_s)]
            for lv in (("visit",) if dir_s == "HMP2_to_PRISM" else ("visit", "participant")):
                for rm in ("random_forest", "elastic_net", "mlp", "xgboost_80pct"):
                    res = paired_bootstrap_panel(yt, pt_pids, pr_st["gatv2"], pr_st[rm], cts_t, up_t, level=lv)
                    sens_rows.append({
                        "sensitivity": label, "direction": dir_s, "analysis_level": lv,
                        "n_source_records": len(sm), "n_target_records": len(tm),
                        "candidate": "gatv2", "reference": rm,
                        "gatv2_auroc": res["roc_auc"]["cand_mean"],
                        "ref_auroc": res["roc_auc"]["ref_mean"],
                        "delta_auroc": res["roc_auc"]["point_delta"],
                        "auroc_ci_low": res["roc_auc"]["ci_low"],
                        "auroc_ci_high": res["roc_auc"]["ci_high"],
                        "delta_brier": res["brier"]["point_delta"],
                        "brier_ci_low": res["brier"]["ci_low"],
                        "brier_ci_high": res["brier"]["ci_high"],
                    })
    pd.DataFrame(sens_rows).to_csv(out_dir / "taxonomy_and_eta_sensitivity.csv", index=False)

    # Cross-cohort HMP2 vs Franzosa Spearman top-8 graph Jaccard overlap + true top in-degree audit
    h_sets, p_sets, h_feats_list, p_feats_list = [], [], [], []
    h_indeg_acc: dict[str, list[float]] = {}
    p_indeg_acc: dict[str, list[float]] = {}
    for split, tr_h, _ in repeated_group_train_validation(hm, N_SPLITS, 0.20, SPLIT_SEED):
        pp_h = CLRFeaturePipeline(min_prevalence=0.10, top_k=100, random_state=SPLIT_SEED + split).fit(h_mat.iloc[tr_h], hm.iloc[tr_h]["outcome_ibd"].to_numpy())
        xh = pp_h.transform(h_mat.iloc[tr_h])
        ei_h = primary_spearman_ei(xh.to_numpy(dtype=np.float64), K_EDGES).T.numpy()
        f_h = list(xh.columns)
        h_feats_list.append(set(f_h))
        h_sets.append({(f_h[u], f_h[v]) for u, v in ei_h})
        ind_h = np.bincount(ei_h[:, 1], minlength=len(f_h))
        for idx_f, fn in enumerate(f_h):
            h_indeg_acc.setdefault(fn, []).append(float(ind_h[idx_f]))

    for split, tr_p, _ in repeated_group_train_validation(pm, N_SPLITS, 0.20, SPLIT_SEED):
        pp_p = CLRFeaturePipeline(min_prevalence=0.10, top_k=100, random_state=SPLIT_SEED + split).fit(p_mat.iloc[tr_p], pm.iloc[tr_p]["outcome_ibd"].to_numpy())
        xp = pp_p.transform(p_mat.iloc[tr_p])
        ei_p = primary_spearman_ei(xp.to_numpy(dtype=np.float64), K_EDGES).T.numpy()
        f_p = list(xp.columns)
        p_feats_list.append(set(f_p))
        p_sets.append({(f_p[u], f_p[v]) for u, v in ei_p})
        ind_p = np.bincount(ei_p[:, 1], minlength=len(f_p))
        for idx_f, fn in enumerate(f_p):
            p_indeg_acc.setdefault(fn, []).append(float(ind_p[idx_f]))

    j_dir_all, j_und_all, j_dir_common, j_und_common, n_common_nodes = [], [], [], [], []
    for sh, fh in zip(h_sets, h_feats_list):
        uh = {tuple(sorted(e)) for e in sh}
        for sp, fp in zip(p_sets, p_feats_list):
            up = {tuple(sorted(e)) for e in sp}
            j_dir_all.append(len(sh & sp) / len(sh | sp))
            j_und_all.append(len(uh & up) / len(uh | up))
            cf = fh & fp
            n_common_nodes.append(len(cf))
            sh_c = {e for e in sh if e[0] in cf and e[1] in cf}
            sp_c = {e for e in sp if e[0] in cf and e[1] in cf}
            uh_c = {tuple(sorted(e)) for e in sh_c}
            up_c = {tuple(sorted(e)) for e in sp_c}
            j_dir_common.append(len(sh_c & sp_c) / len(sh_c | sp_c) if (sh_c | sp_c) else 0.0)
            j_und_common.append(len(uh_c & up_c) / len(uh_c | up_c) if (uh_c | up_c) else 0.0)

    pd.DataFrame([{
        "n_split_pairs": len(j_dir_all),
        "common_selected_nodes_mean": float(np.mean(n_common_nodes)),
        "common_selected_nodes_min": int(np.min(n_common_nodes)),
        "common_selected_nodes_max": int(np.max(n_common_nodes)),
        "directed_jaccard_all_mean": float(np.mean(j_dir_all)),
        "directed_jaccard_all_sd": float(np.std(j_dir_all, ddof=1)),
        "undirected_jaccard_all_mean": float(np.mean(j_und_all)),
        "undirected_jaccard_all_sd": float(np.std(j_und_all, ddof=1)),
        "directed_jaccard_common_nodes_mean": float(np.mean(j_dir_common)),
        "directed_jaccard_common_nodes_sd": float(np.std(j_dir_common, ddof=1)),
        "undirected_jaccard_common_nodes_mean": float(np.mean(j_und_common)),
        "undirected_jaccard_common_nodes_sd": float(np.std(j_und_common, ddof=1)),
    }]).to_csv(out_dir / "cross_cohort_graph_jaccard.csv", index=False)

    indeg_rows = []
    for sp_name in shared:
        indeg_rows.append({
            "species": sp_name,
            "hmp2_prevalence_pct": float((h_mat[sp_name] > 0).mean() * 100.0),
            "franzosa_prevalence_pct": float((p_mat[sp_name] > 0).mean() * 100.0),
            "hmp2_selected_splits": len(h_indeg_acc.get(sp_name, [])),
            "hmp2_mean_in_degree": float(np.mean(h_indeg_acc[sp_name])) if sp_name in h_indeg_acc else 0.0,
            "franzosa_selected_splits": len(p_indeg_acc.get(sp_name, [])),
            "franzosa_mean_in_degree": float(np.mean(p_indeg_acc[sp_name])) if sp_name in p_indeg_acc else 0.0,
        })
    pd.DataFrame(indeg_rows).sort_values("hmp2_mean_in_degree", ascending=False).to_csv(out_dir / "species_indegree_audit.csv", index=False)

    # Medication Summary + Antibiotic-Free Target Panel + Adult-minus-Paed CI
    meta_h = pd.read_csv(args.legacy_root / "hmp2_metadata_2018-08-20.csv", low_memory=False)
    mgx_h = meta_h[meta_h["data_type"] == "metagenomics"].set_index("External ID")
    hm_med = hm.copy()
    hm_med["antibiotic"] = hm_med["sample_id"].map(mgx_h["Antibiotics"]).astype(str)
    hm_med["immunosuppressant"] = hm_med["sample_id"].map(mgx_h["Immunosuppressants (e.g. oral corticosteroids)"]).astype(str)

    pr_med_raw = raw_p.loc[["antibiotic", "immunosuppressant", "mesalamine", "steroids"], pm["sample_id"]].T
    pm_med = pm.copy()
    for col_m in ("antibiotic", "immunosuppressant", "mesalamine", "steroids"):
        pm_med[col_m] = pm_med["sample_id"].map(pr_med_raw[col_m]).fillna("NR").astype(str)

    med_summary_rows = []
    for grp_lbl, df_m, cols_m in [
        ("HMP2_eligible_records", hm_med, ["antibiotic", "immunosuppressant"]),
        ("Franzosa_pooled", pm_med, ["antibiotic", "immunosuppressant", "mesalamine", "steroids"]),
        ("Franzosa_PRISM_discovery", pm_med[pm_med["origin"] == "discovery"], ["antibiotic", "immunosuppressant", "mesalamine", "steroids"]),
        ("Franzosa_Netherlands_validation", pm_med[pm_med["origin"] == "validation"], ["antibiotic", "immunosuppressant", "mesalamine", "steroids"]),
    ]:
        for sub_y, y_lbl in [(None, "All"), (1, "IBD"), (0, "Control")]:
            sub_df = df_m if sub_y is None else df_m[df_m["outcome_ibd"] == sub_y]
            row_m: dict[str, object] = {"panel": grp_lbl, "group": y_lbl, "n_records": len(sub_df), "n_participants": int(sub_df["participant_id"].nunique())}
            for cm in cols_m:
                n_yes = int((sub_df[cm] == "Yes").sum())
                n_no = int((sub_df[cm] == "No").sum())
                n_kn = n_yes + n_no
                row_m[f"{cm}_yes"] = n_yes
                row_m[f"{cm}_known"] = n_kn
                row_m[f"{cm}_pct_of_known"] = 100.0 * n_yes / n_kn if n_kn > 0 else np.nan
            med_summary_rows.append(row_m)

    hm_part_med = hm_med.groupby("participant_id", as_index=False).agg(
        outcome_ibd=("outcome_ibd", "first"),
        abx_ever=("antibiotic", lambda s: "Yes" if (s == "Yes").any() else "No"),
        imm_ever=("immunosuppressant", lambda s: "Yes" if (s == "Yes").any() else "No"),
    )
    for sub_y, y_lbl in [(None, "All"), (1, "IBD"), (0, "Control")]:
        sub_df = hm_part_med if sub_y is None else hm_part_med[hm_part_med["outcome_ibd"] == sub_y]
        med_summary_rows.append({
            "panel": "HMP2_participants_ever_exposed", "group": y_lbl, "n_records": len(sub_df), "n_participants": len(sub_df),
            "antibiotic_yes": int((sub_df["abx_ever"] == "Yes").sum()), "antibiotic_known": len(sub_df),
            "antibiotic_pct_of_known": float((sub_df["abx_ever"] == "Yes").mean() * 100.0),
            "immunosuppressant_yes": int((sub_df["imm_ever"] == "Yes").sum()), "immunosuppressant_known": len(sub_df),
            "immunosuppressant_pct_of_known": float((sub_df["imm_ever"] == "Yes").mean() * 100.0),
        })
    pd.DataFrame(med_summary_rows).to_csv(out_dir / "medication_summary.csv", index=False)

    abx_ci_rows = []
    msk_p_noabx = (pm_med["antibiotic"] == "No").to_numpy()
    pm_noabx = pm_med[msk_p_noabx].reset_index(drop=True)
    up_p_na, _, cts_p_na = _prep_boot(pm_noabx, ("HMP2_to_PRISM", "antibiotic_free", "visit"))
    for rm in ("random_forest", "elastic_net", "mlp", "xgboost_full"):
        res = paired_bootstrap_panel(pm_noabx["outcome_ibd"].to_numpy(dtype=int), pm_noabx["participant_id"].to_numpy(), b3_preds["HMP2_to_PRISM"]["gatv2"][:, msk_p_noabx], b3_preds["HMP2_to_PRISM"][rm][:, msk_p_noabx], cts_p_na, up_p_na, level="visit")
        for metric, vals in res.items():
            abx_ci_rows.append({"panel": "Franzosa_antibiotic_free", "analysis_level": "visit", "n_records": len(pm_noabx), "n_participants": len(pm_noabx), "candidate": "gatv2", "reference": rm, "metric": metric, **vals})

    msk_h_noabx = (hm_med["antibiotic"] == "No").to_numpy()
    hm_noabx = hm_med[msk_h_noabx].reset_index(drop=True)
    up_h_na, _, cts_h_na = _prep_boot(hm_noabx, ("PRISM_to_HMP2", "antibiotic_free", "visit"))
    for lvl in ("visit", "participant"):
        for rm in ("random_forest", "elastic_net", "mlp", "xgboost_full"):
            res = paired_bootstrap_panel(hm_noabx["outcome_ibd"].to_numpy(dtype=int), hm_noabx["participant_id"].to_numpy(), b3_preds["PRISM_to_HMP2"]["gatv2"][:, msk_h_noabx], b3_preds["PRISM_to_HMP2"][rm][:, msk_h_noabx], cts_h_na, up_h_na, level=lvl)
            for metric, vals in res.items():
                abx_ci_rows.append({"panel": "HMP2_antibiotic_free", "analysis_level": lvl, "n_records": len(hm_noabx), "n_participants": int(hm_noabx["participant_id"].nunique()), "candidate": "gatv2", "reference": rm, "metric": metric, **vals})
    pd.DataFrame(abx_ci_rows).to_csv(out_dir / "antibiotic_free_paired_ci.csv", index=False)

    part_age = (
        meta_h[["Participant ID", "consent_age"]].assign(consent_age=lambda d: pd.to_numeric(d["consent_age"], errors="coerce"))
        .groupby("Participant ID", as_index=False)
        .agg(consent_age=("consent_age", lambda s: float(s.dropna().iloc[0]) if len(s.dropna()) else np.nan))
    )
    age_map = dict(zip(part_age["Participant ID"].astype(str), part_age["consent_age"]))
    hm_age = hm.copy()
    hm_age["age"] = hm_age["participant_id"].map(age_map)
    msk_adult = (hm_age["age"] >= 18.0).to_numpy()
    msk_paed = (hm_age["age"] < 18.0).to_numpy()
    hm_ad = hm_age[msk_adult].reset_index(drop=True)
    hm_pa = hm_age[msk_paed].reset_index(drop=True)
    up_ad, _, cts_ad = _prep_boot(hm_ad, ("PRISM_to_HMP2", "adult_ge18", "participant"))
    up_pa, _, cts_pa = _prep_boot(hm_pa, ("PRISM_to_HMP2", "paed_lt18", "participant"))

    age_gap_rows = []
    for lvl in ("participant", "visit"):
        for mk in ("gatv2", "elastic_net", "random_forest", "mlp", "xgboost_full"):
            def _panel_auc_draws(sub_df: pd.DataFrame, msk_arr: np.ndarray, u_p: np.ndarray, cts: np.ndarray) -> tuple[float, np.ndarray]:
                p_mat_m = b3_preds["PRISM_to_HMP2"][mk][:, msk_arr]
                yr = sub_df["outcome_ibd"].to_numpy(dtype=int)
                pr_ids = sub_df["participant_id"].to_numpy()
                p2i = {p: i for i, p in enumerate(u_p)}
                r_idx = np.asarray([p2i[p] for p in pr_ids], dtype=int)
                if lvl == "participant":
                    py = np.asarray([yr[r_idx == i][0] for i in range(len(u_p))], dtype=np.int8)
                    pm_s = np.zeros((N_SPLITS, len(u_p)), dtype=float)
                    for i in range(len(u_p)):
                        pm_s[:, i] = p_mat_m[:, r_idx == i].mean(axis=1)
                    evs = [WeightedMetricEvaluator(py, pm_s[s]) for s in range(N_SPLITS)]
                    w_o, w_d = np.ones(len(u_p), dtype=float), cts
                else:
                    evs = [WeightedMetricEvaluator(yr, p_mat_m[s]) for s in range(N_SPLITS)]
                    w_o, w_d = np.ones(len(yr), dtype=float), cts[:, r_idx]
                pt_mean = float(np.mean([ev.values(w_o)["roc_auc"] for ev in evs]))
                dr_mean = np.mean(np.stack([ev.batch_values(w_d)["roc_auc"] for ev in evs], axis=0), axis=0)
                return pt_mean, dr_mean

            pt_ad, dr_ad = _panel_auc_draws(hm_ad, msk_adult, up_ad, cts_ad)
            pt_pa, dr_pa = _panel_auc_draws(hm_pa, msk_paed, up_pa, cts_pa)
            gap_dr = dr_ad - dr_pa
            age_gap_rows.append({
                "analysis_level": lvl, "model": mk,
                "n_adult_participants": len(up_ad), "n_paed_participants": len(up_pa),
                "adult_auroc": pt_ad, "paed_auroc": pt_pa,
                "adult_minus_paed_auroc": pt_ad - pt_pa,
                "ci_low": float(np.quantile(gap_dr, 0.025)),
                "ci_high": float(np.quantile(gap_dr, 0.975)),
            })
    pd.DataFrame(age_gap_rows).to_csv(out_dir / "hmp2_adult_minus_paed_ci.csv", index=False)

    manifest_out = {
        "status": "PASS",
        "elapsed_seconds": round(time.time() - t0, 2),
        "environment": env_info,
        "ledger_audit": ledger_audit,
        "eta_126_vs_136_medians": {
            "hmp2_126_median": float(np.median(eta_h_126)),
            "hmp2_136_median": float(np.median(eta_h_136)),
            "franzosa_126_median": float(np.median(eta_p_126)),
            "franzosa_136_median": float(np.median(eta_p_136)),
            "hmp2_eta_ge_50_records": len(hm_eta50),
            "franzosa_eta_ge_50_records": len(pm_eta50),
        },
    }
    (out_dir / "benchmark_suite_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    print("[benchmark Suite] COMPLETE:", json.dumps(manifest_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
