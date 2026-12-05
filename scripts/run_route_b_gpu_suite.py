#!/usr/bin/env python
"""Route B GPU Paired Experimental Suite (v5 closure) on myhpc1 (Tesla P100).

Executes four strictly source-only, zero-target-leakage experiments under the
126-shared-species canonical contract (ibd_gat_canonical_contract_v2):
  B1. Matched Primary Minibatch GATv2 Edge-Input Ablation (batch_size=32,
      shuffle=True, 40 epochs, Adam lr=1e-3, wd=1e-3, add_self_loops=True):
      Real top-8 Spearman vs 5-seed degree-preserving Rewired null vs Identity.
  B2. Matched Primary Minibatch GATv2 + 5-Model Direct PRISM <-> Netherlands
      Transfer (10 participant-grouped 80% splits, 5,000-draw paired CIs).
  B3. Symmetric Training-Scope (80%-split XGBoost), Class-Weight (unweighted
      EN/RF), and Source-Only Platt Calibration (fitted strictly on held-out 20%
      participant-grouped source validation splits) + Two-Stage Longitudinal
      Brier Decomposition on HMP2.
  B4. Forward Non-Boston HMP2 (Cedars-Sinai, Cincinnati, Emory; zero MGH /
      MGH Pediatrics overlap) -> Franzosa (Pooled, PRISM, Netherlands) Transfer
      across all 5 models (10 splits, 5,000-draw paired CIs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path("/data/home/std_6/liang/IBD_GAT")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier

from ibd_microbiome_framework.data.matrices import (
    load_canonical_microbiome,
    load_shared_feature_list,
)
from ibd_microbiome_framework.evaluation.splits import repeated_group_train_validation
from ibd_microbiome_framework.evaluation.standard_benchmark import _inner_splits
from ibd_microbiome_framework.models.gat import NoPriorGAT
from ibd_microbiome_framework.models.standard import standard_model_candidates
from ibd_microbiome_framework.preprocessing.compositional import CLRFeaturePipeline


SPLIT_SEED = 20261110
BOOT_BASE_SEED = 20261112
N_SPLITS = 10
N_BOOT = 5000
K_EDGES = 8
N_REWIRED = 5
EPOCHS = 40
BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Canonical Bootstrap Engine (100% matched to Step 3 canonical RNG stream)
# ---------------------------------------------------------------------------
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
        """Exact 2D vectorized evaluation across B weight vectors (shape (B, n))."""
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
    splits_cand: np.ndarray,  # shape (n_splits, n_records)
    splits_ref: np.ndarray,   # shape (n_splits, n_records)
    counts_mat: np.ndarray,   # shape (n_boot, n_unique_pids)
    unique_pids: np.ndarray,
    level: str = "visit",
) -> dict[str, dict[str, float]]:
    """Compute observed 10-split mean delta and 5,000-draw conditional 95% CI."""
    pid_to_idx = {p: i for i, p in enumerate(unique_pids)}
    rec_pid_idx = np.asarray([pid_to_idx[p] for p in pids_rec], dtype=int)
    n_splits = splits_cand.shape[0]

    if level == "visit":
        evals_c = [WeightedMetricEvaluator(y_rec, splits_cand[s]) for s in range(n_splits)]
        evals_r = [WeightedMetricEvaluator(y_rec, splits_ref[s]) for s in range(n_splits)]
        w_obs = np.ones(len(y_rec), dtype=float)
        obs_c = [ev.values(w_obs) for ev in evals_c]
        obs_r = [ev.values(w_obs) for ev in evals_r]
        # Map counts_mat (n_boot, n_pids) -> record weights (n_boot, n_records)
        w_draws = counts_mat[:, rec_pid_idx]
    elif level == "participant":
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
    else:
        raise ValueError(f"Unknown level: {level}")

    res: dict[str, dict[str, float]] = {}
    for m in ("roc_auc", "average_precision", "brier"):
        pt_c = float(np.mean([x[m] for x in obs_c]))
        pt_r = float(np.mean([x[m] for x in obs_r]))
        pt_d = pt_c - pt_r
        sd_d = float(np.std([obs_c[s][m] - obs_r[s][m] for s in range(n_splits)], ddof=1))
        res[m] = {"cand_mean": pt_c, "ref_mean": pt_r, "point_delta": pt_d, "split_sd_delta": sd_d}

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


# ---------------------------------------------------------------------------
# Graph Construction & GPU Vectorized Minibatch GATv2
# ---------------------------------------------------------------------------
def canonical_edge_array(edge_index: np.ndarray) -> np.ndarray:
    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if edges.ndim == 2 and edges.shape[0] == 2 and edges.shape[1] != 2:
        edges = edges.T
    edges = np.unique(edges, axis=0)
    return edges[np.lexsort((edges[:, 1], edges[:, 0]))]


def spearman_edges(x_frame: pd.DataFrame, k: int = K_EDGES) -> np.ndarray:
    corr = x_frame.corr(method="spearman").to_numpy(dtype=float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    take = min(k, x_frame.shape[1] - 1)
    edges: list[tuple[int, int]] = []
    for src in range(x_frame.shape[1]):
        dests = np.argsort(np.abs(corr[src]), kind="mergesort")[-take:]
        edges.extend((src, int(j)) for j in dests if int(j) != src)
    return canonical_edge_array(np.asarray(edges, dtype=np.int64))


def degree_preserving_rewire(edge_index: np.ndarray, n_nodes: int, seed: int, multiplier: int = 20) -> tuple[np.ndarray, int]:
    edges = [tuple(map(int, e)) for e in canonical_edge_array(edge_index)]
    rng = np.random.default_rng(seed)
    edge_set = set(edges)
    accepted = 0
    attempts = max(1000, multiplier * len(edges))
    for _ in range(attempts):
        a, b = rng.choice(len(edges), size=2, replace=False)
        u, v = edges[int(a)]
        x, y = edges[int(b)]
        if u == x or u == y or x == v:
            continue
        ca, cb = (u, y), (x, v)
        if ca[0] == ca[1] or cb[0] == cb[1] or ca in edge_set or cb in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add(ca)
        edge_set.add(cb)
        edges[int(a)] = ca
        edges[int(b)] = cb
        accepted += 1
    res = canonical_edge_array(np.asarray(edges, dtype=np.int64))
    assert len(res) == len(edge_index) and accepted > 0
    assert np.array_equal(
        np.bincount(res[:, 0], minlength=n_nodes),
        np.bincount(edge_index[:, 0], minlength=n_nodes),
    )
    assert np.array_equal(
        np.bincount(res[:, 1], minlength=n_nodes),
        np.bincount(edge_index[:, 1], minlength=n_nodes),
    )
    return res, accepted


def identity_edges(n_nodes: int) -> np.ndarray:
    return np.column_stack([np.arange(n_nodes, dtype=np.int64), np.arange(n_nodes, dtype=np.int64)])


def _pack_template(edge_index: np.ndarray, n_batch: int, n_nodes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if len(edge_index) == 0:
        gei = torch.empty((2, 0), dtype=torch.long, device=device)
    else:
        base = torch.as_tensor(edge_index.T, dtype=torch.long, device=device)
        offsets = torch.arange(n_batch, dtype=torch.long, device=device).view(-1, 1, 1) * n_nodes
        gei = (base.view(1, 2, -1) + offsets).permute(1, 0, 2).reshape(2, -1).contiguous()
    gbatch = torch.arange(n_batch, dtype=torch.long, device=device).repeat_interleave(n_nodes)
    return gei, gbatch


def fit_minibatch_gat_gpu(
    x: np.ndarray,
    y: np.ndarray,
    edge_index: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> NoPriorGAT:
    """Exact primary minibatch GATv2 training regime on GPU."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = NoPriorGAT().to(device)
    assert getattr(model.conv1, "add_self_loops", True) is True
    assert getattr(model.conv2, "add_self_loops", True) is True

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float32), device=device)
    n_samples, n_nodes = x_t.shape

    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for nb in {min(batch_size, n_samples), n_samples % batch_size}:
        if nb > 0:
            cache[nb] = _pack_template(edge_index, nb, n_nodes, device)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 7919)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen).to(device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            nb = int(idx.numel())
            if nb not in cache:
                cache[nb] = _pack_template(edge_index, nb, n_nodes, device)
            gei, gbatch = cache[nb]
            xb = x_t[idx].reshape(-1, 1)
            yb = y_t[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(xb, gei, gbatch)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite minibatch GATv2 loss")
            loss.backward()
            opt.step()
    return model


def predict_gat_gpu(
    model: NoPriorGAT,
    x: np.ndarray,
    edge_index: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    n_samples, n_nodes = x_t.shape
    preds: list[np.ndarray] = []
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            xb_raw = x_t[start : start + batch_size]
            nb = int(xb_raw.shape[0])
            if nb not in cache:
                cache[nb] = _pack_template(edge_index, nb, n_nodes, device)
            gei, gbatch = cache[nb]
            probs = torch.sigmoid(model(xb_raw.reshape(-1, 1), gei, gbatch)).cpu().numpy()
            preds.append(probs)
    out = np.concatenate(preds)
    assert np.isfinite(out).all() and ((out >= 0.0) & (out <= 1.0)).all()
    return out


# ---------------------------------------------------------------------------
# Tabular Model & Platt Calibration Helpers
# ---------------------------------------------------------------------------
def select_xgboost_inner(x_source: pd.DataFrame, y_source: np.ndarray, groups: np.ndarray | None, seed: int):
    candidates = standard_model_candidates(seed, include_xgboost=True)["xgboost"]
    folds = list(_inner_splits(y_source, groups, 3, seed))
    fold_data = []
    for fold_id, (tr_i, va_i) in enumerate(folds, 1):
        pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=100, random_state=seed + fold_id).fit(
            x_source.iloc[tr_i], y_source[tr_i]
        )
        fold_data.append((pipe.transform(x_source.iloc[tr_i]), y_source[tr_i], pipe.transform(x_source.iloc[va_i]), y_source[va_i]))
    best_score, best_cand = -1.0, None
    for cand in candidates:
        scores = []
        for xtr, ytr, xva, yva in fold_data:
            m = clone(cand)
            m.set_params(n_jobs=7)
            m.fit(xtr, ytr)
            scores.append(float(roc_auc_score(yva, m.predict_proba(xva)[:, 1])))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score, best_cand = mean_sc, cand
    out_cand = clone(best_cand)
    out_cand.set_params(n_jobs=7)
    return out_cand


def platt_calibrate_source_only(p_val_source: np.ndarray, y_val_source: np.ndarray, p_target: np.ndarray) -> np.ndarray:
    """Fit logistic (Platt) calibration strictly on held-out 20% source validation logits."""
    eps = 1e-6
    z_val = np.log(np.clip(p_val_source, eps, 1.0 - eps) / (1.0 - np.clip(p_val_source, eps, 1.0 - eps))).reshape(-1, 1)
    z_tgt = np.log(np.clip(p_target, eps, 1.0 - eps) / (1.0 - np.clip(p_target, eps, 1.0 - eps))).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", class_weight=None, max_iter=1000)
    cal.fit(z_val, y_val_source)
    return cal.predict_proba(z_tgt)[:, 1]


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

    # Sanity check exact identity: dC - dB == r_var - c_var (Wait: BS(C) = BS(B) - Var => dBS_C - dBS_B = -(c_var - r_var)!)
    assert abs((dC - dB) - (-(c_var - r_var))) < 1e-12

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--contract-dir",
        type=Path,
        default=Path("/data/home/std_6/liang/IBD_GAT/artifacts/runs/contract_v2_reconcile_20261112/data_contract"),
    )
    parser.add_argument(
        "--legacy-root",
        type=Path,
        default=Path("/data/home/std_6/liang/ckd_microbiome_resilience"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/home/std_6/liang/IBD_GAT/artifacts/runs/route_b_v5_gpu"),
    )
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Route B] Starting on device={device} ({gpu_name}), PyTorch={torch.__version__}", flush=True)

    # Verify NoPriorGAT self-loop equivalence between empty edges and identity_edges
    torch.manual_seed(42)
    test_gat = NoPriorGAT().to(device).eval()
    tx = torch.randn(10, 1, device=device)
    tb = torch.zeros(10, dtype=torch.long, device=device)
    ei_empty = torch.empty((2, 0), dtype=torch.long, device=device)
    ei_ident = torch.as_tensor(identity_edges(10).T, dtype=torch.long, device=device)
    with torch.no_grad():
        diff_selfloop = float(torch.max(torch.abs(test_gat(tx, ei_empty, tb) - test_gat(tx, ei_ident, tb))).item())
    assert diff_selfloop < 1e-7, f"Self-loop equivalence failed: {diff_selfloop}"
    print(f"[Route B] Self-loop equivalence check PASS (max_abs_diff={diff_selfloop:.2e})", flush=True)

    # Load canonical contract & microbiome tables
    shared = load_shared_feature_list(args.contract_dir)
    hm = pd.read_csv(args.contract_dir / "cohort_manifest_hmp2.csv")
    pm = pd.read_csv(args.contract_dir / "cohort_manifest_prism.csv")
    h_mat = load_canonical_microbiome(args.legacy_root / "manual_abundance.csv", hm, shared)
    p_mat = load_canonical_microbiome(args.legacy_root / "prism_abundance_clean.csv", pm, shared)
    hm = hm.set_index("sample_id", drop=False).loc[h_mat.index].reset_index(drop=True)
    pm = pm.set_index("sample_id", drop=False).loc[p_mat.index].reset_index(drop=True)
    hm["participant_id"] = hm["participant_id"].astype(str)
    pm["participant_id"] = pm["participant_id"].astype(str)

    # Precompute canonical 5,000-draw target-participant bootstrap matrices
    def _prep_boot(manifest_df: pd.DataFrame, seed_parts: tuple[str, ...]):
        u_pids = pd.Index(manifest_df["participant_id"]).unique().to_numpy()
        pid_y = np.asarray(
            [int(manifest_df.loc[manifest_df["participant_id"] == p, "outcome_ibd"].iloc[0]) for p in u_pids],
            dtype=np.int8,
        )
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

    # Direct transfer bootstrap matrices (B2)
    u_b2_d2v, _, counts_b2_d2v = _prep_boot(pm_val, ("PRISM_discovery_to_validation", "validation", "visit"))
    u_b2_v2d, _, counts_b2_v2d = _prep_boot(pm_disc, ("PRISM_validation_to_discovery", "discovery", "visit"))

    print(f"[Route B] Data & canonical bootstrap matrices ready ({time.time() - t0:.1f}s)", flush=True)

    # =========================================================================
    # B1 + B3 Combined Loop over Primary 10 Splits (HMP2 <-> Franzosa)
    # =========================================================================
    b1_metric_rows: list[dict] = []
    b3_metric_rows: list[dict] = []

    # Prediction arrays: direction -> key -> (10, n_target)
    b1_preds: dict[str, dict[str, np.ndarray]] = {}
    b3_preds: dict[str, dict[str, np.ndarray]] = {}

    directions_primary = [
        ("HMP2_to_PRISM", h_mat, hm, p_mat, pm, 0, True),
        ("PRISM_to_HMP2", p_mat, pm, h_mat, hm, 1, False),
    ]

    for direction, src_x, src_m, tgt_x, tgt_m, dir_idx, is_grouped_src in directions_primary:
        n_tgt = len(tgt_m)
        y_tgt = tgt_m["outcome_ibd"].to_numpy(dtype=int)
        b1_preds[direction] = {
            "real_spearman": np.zeros((N_SPLITS, n_tgt), dtype=float),
            "rewired": np.zeros((N_SPLITS, n_tgt), dtype=float),
            "identity": np.zeros((N_SPLITS, n_tgt), dtype=float),
        }
        b3_keys = [
            "gatv2_minibatch",
            "elastic_net_balanced",
            "elastic_net_unweighted",
            "random_forest_balanced",
            "random_forest_unweighted",
            "mlp",
            "xgboost_80pct",
            "xgboost_full_source",
            "platt_gatv2",
            "platt_elastic_net",
            "platt_random_forest",
            "platt_mlp",
            "platt_xgboost_80pct",
        ]
        b3_preds[direction] = {k: np.zeros((N_SPLITS, n_tgt), dtype=float) for k in b3_keys}

        for split, tr_idx, va_idx in repeated_group_train_validation(src_m, N_SPLITS, 0.20, SPLIT_SEED):
            sp_i = split - 1
            split_seed = SPLIT_SEED + split
            model_seed = SPLIT_SEED + dir_idx * 100000 + split

            tr_ids = src_m.iloc[tr_idx]["sample_id"].tolist()
            va_ids = src_m.iloc[va_idx]["sample_id"].tolist()
            y_tr = src_m.iloc[tr_idx]["outcome_ibd"].to_numpy(dtype=int)
            y_va = src_m.iloc[va_idx]["outcome_ibd"].to_numpy(dtype=int)

            pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
                src_x.loc[tr_ids], y_tr
            )
            xs_df = pipe.transform(src_x.loc[tr_ids])
            xva_df = pipe.transform(src_x.loc[va_ids])
            xt_df = pipe.transform(tgt_x)
            xs_np = xs_df.to_numpy(dtype=np.float32)
            xva_np = xva_df.to_numpy(dtype=np.float32)
            xt_np = xt_df.to_numpy(dtype=np.float32)

            # --- B1: Matched Primary Minibatch GATv2 Edge-Input Ablation ---
            ei_real = spearman_edges(xs_df, K_EDGES)
            ei_ident = identity_edges(xs_np.shape[1])

            gat_real = fit_minibatch_gat_gpu(xs_np, y_tr, ei_real, model_seed, device)
            p_real_tgt = predict_gat_gpu(gat_real, xt_np, ei_real, device)
            p_real_va = predict_gat_gpu(gat_real, xva_np, ei_real, device)

            gat_id = fit_minibatch_gat_gpu(xs_np, y_tr, ei_ident, model_seed, device)
            p_id_tgt = predict_gat_gpu(gat_id, xt_np, ei_ident, device)

            rew_tgt_list = []
            for r_idx in range(N_REWIRED):
                g_seed = model_seed + 1000 + r_idx
                ei_rew, n_swaps = degree_preserving_rewire(ei_real, xs_np.shape[1], g_seed)
                gat_rew = fit_minibatch_gat_gpu(xs_np, y_tr, ei_rew, model_seed, device)
                p_rew_s = predict_gat_gpu(gat_rew, xt_np, ei_rew, device)
                rew_tgt_list.append(p_rew_s)
                b1_metric_rows.append({
                    "direction": direction,
                    "split": split,
                    "condition": "rewired_seed",
                    "graph_seed": g_seed,
                    "accepted_swaps": n_swaps,
                    "roc_auc": float(roc_auc_score(y_tgt, p_rew_s)),
                    "average_precision": float(average_precision_score(y_tgt, p_rew_s)),
                    "brier": float(brier_score_loss(y_tgt, p_rew_s)),
                })
            p_rew_mean = np.mean(np.vstack(rew_tgt_list), axis=0)

            b1_preds[direction]["real_spearman"][sp_i] = p_real_tgt
            b1_preds[direction]["rewired"][sp_i] = p_rew_mean
            b1_preds[direction]["identity"][sp_i] = p_id_tgt

            for cond_name, pr_vec in [("real_spearman", p_real_tgt), ("rewired_mean5", p_rew_mean), ("identity", p_id_tgt)]:
                b1_metric_rows.append({
                    "direction": direction,
                    "split": split,
                    "condition": cond_name,
                    "graph_seed": -1,
                    "accepted_swaps": 0,
                    "roc_auc": float(roc_auc_score(y_tgt, pr_vec)),
                    "average_precision": float(average_precision_score(y_tgt, pr_vec)),
                    "brier": float(brier_score_loss(y_tgt, pr_vec)),
                })

            # --- B3: Fairness & Source-Only Platt Calibration ---
            en_bal = LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                class_weight="balanced", max_iter=3000, random_state=split_seed,
            ).fit(xs_df, y_tr)
            en_unw = LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                class_weight=None, max_iter=3000, random_state=split_seed,
            ).fit(xs_df, y_tr)
            rf_bal = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                random_state=split_seed, n_jobs=4,
            ).fit(xs_df, y_tr)
            rf_unw = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight=None,
                random_state=split_seed, n_jobs=4,
            ).fit(xs_df, y_tr)
            mlp_m = MLPClassifier(
                hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False,
                max_iter=400, random_state=split_seed,
            ).fit(xs_df, y_tr)

            groups_tr = src_m.iloc[tr_idx]["participant_id"].to_numpy() if is_grouped_src else None
            xgb_sel = select_xgboost_inner(src_x.loc[tr_ids], y_tr, groups_tr, split_seed)
            # 80%-split XGBoost (symmetric training scope with GATv2/EN/RF/MLP!)
            xgb_80 = clone(xgb_sel).fit(xs_df, y_tr)
            # Full-source XGBoost (matching registered XGBoost baseline)
            pipe_full = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
                src_x, src_m["outcome_ibd"].to_numpy(dtype=int)
            )
            xgb_full = clone(xgb_sel).fit(pipe_full.transform(src_x), src_m["outcome_ibd"].to_numpy(dtype=int))

            p_en_bal_tgt = en_bal.predict_proba(xt_df)[:, 1]
            p_en_bal_va = en_bal.predict_proba(xva_df)[:, 1]
            p_en_unw_tgt = en_unw.predict_proba(xt_df)[:, 1]
            p_rf_bal_tgt = rf_bal.predict_proba(xt_df)[:, 1]
            p_rf_bal_va = rf_bal.predict_proba(xva_df)[:, 1]
            p_rf_unw_tgt = rf_unw.predict_proba(xt_df)[:, 1]
            p_mlp_tgt = mlp_m.predict_proba(xt_df)[:, 1]
            p_mlp_va = mlp_m.predict_proba(xva_df)[:, 1]
            p_xgb80_tgt = xgb_80.predict_proba(xt_df)[:, 1]
            p_xgb80_va = xgb_80.predict_proba(xva_df)[:, 1]
            p_xgbfull_tgt = xgb_full.predict_proba(pipe_full.transform(tgt_x))[:, 1]

            # Source-only Platt calibration strictly using 20% source validation split (va)
            p_platt_gat = platt_calibrate_source_only(p_real_va, y_va, p_real_tgt)
            p_platt_en = platt_calibrate_source_only(p_en_bal_va, y_va, p_en_bal_tgt)
            p_platt_rf = platt_calibrate_source_only(p_rf_bal_va, y_va, p_rf_bal_tgt)
            p_platt_mlp = platt_calibrate_source_only(p_mlp_va, y_va, p_mlp_tgt)
            p_platt_xgb80 = platt_calibrate_source_only(p_xgb80_va, y_va, p_xgb80_tgt)

            split_map = {
                "gatv2_minibatch": p_real_tgt,
                "elastic_net_balanced": p_en_bal_tgt,
                "elastic_net_unweighted": p_en_unw_tgt,
                "random_forest_balanced": p_rf_bal_tgt,
                "random_forest_unweighted": p_rf_unw_tgt,
                "mlp": p_mlp_tgt,
                "xgboost_80pct": p_xgb80_tgt,
                "xgboost_full_source": p_xgbfull_tgt,
                "platt_gatv2": p_platt_gat,
                "platt_elastic_net": p_platt_en,
                "platt_random_forest": p_platt_rf,
                "platt_mlp": p_platt_mlp,
                "platt_xgboost_80pct": p_platt_xgb80,
            }
            for m_key, pr_v in split_map.items():
                b3_preds[direction][m_key][sp_i] = pr_v
                b3_metric_rows.append({
                    "direction": direction,
                    "split": split,
                    "model": m_key,
                    "roc_auc": float(roc_auc_score(y_tgt, pr_v)),
                    "average_precision": float(average_precision_score(y_tgt, pr_v)),
                    "brier": float(brier_score_loss(y_tgt, pr_v)),
                })
            print(f"[Route B] B1+B3 {direction} split {split}/10 done ({time.time() - t0:.1f}s)", flush=True)

    pd.DataFrame(b1_metric_rows).to_csv(out_dir / "b1_minibatch_topology_metrics.csv", index=False)
    pd.DataFrame(b3_metric_rows).to_csv(out_dir / "b3_fairness_calibration_metrics.csv", index=False)

    # Compute B1 Paired CIs
    b1_ci_rows: list[dict] = []
    b1_settings = [
        ("HMP2_to_PRISM", "pooled", "visit", pm, np.ones(len(pm), dtype=bool), u_p_pool, counts_p_pool),
        ("HMP2_to_PRISM", "discovery", "visit", pm_disc, mask_disc, u_p_disc, counts_p_disc),
        ("HMP2_to_PRISM", "validation", "visit", pm_val, mask_val, u_p_val, counts_p_val),
        ("PRISM_to_HMP2", "pooled", "visit", hm, np.ones(len(hm), dtype=bool), u_h_pool, counts_h_pool),
        ("PRISM_to_HMP2", "pooled", "participant", hm, np.ones(len(hm), dtype=bool), u_h_pool, counts_h_pool),
    ]
    for direction, stratum, level, sub_m, mask, u_pids, counts_m in b1_settings:
        y_sub = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_sub = sub_m["participant_id"].to_numpy()
        for cand_c, ref_c in [("real_spearman", "rewired"), ("real_spearman", "identity"), ("rewired", "identity")]:
            res = paired_bootstrap_panel(
                y_sub, pids_sub,
                b1_preds[direction][cand_c][:, mask],
                b1_preds[direction][ref_c][:, mask],
                counts_m, u_pids, level=level,
            )
            for metric, vals in res.items():
                b1_ci_rows.append({
                    "direction": direction,
                    "stratum": stratum,
                    "analysis_level": level,
                    "candidate": cand_c,
                    "reference": ref_c,
                    "metric": metric,
                    **vals,
                })
    pd.DataFrame(b1_ci_rows).to_csv(out_dir / "b1_minibatch_topology_paired_ci.csv", index=False)

    # Compute B3 Paired CIs & Two-Stage Longitudinal Brier Decomposition
    b3_ci_rows: list[dict] = []
    b3_pairs = [
        ("gatv2_minibatch", "xgboost_80pct"),
        ("xgboost_80pct", "xgboost_full_source"),
        ("gatv2_minibatch", "elastic_net_unweighted"),
        ("gatv2_minibatch", "random_forest_unweighted"),
        ("elastic_net_unweighted", "elastic_net_balanced"),
        ("random_forest_unweighted", "random_forest_balanced"),
        ("platt_gatv2", "platt_random_forest"),
        ("platt_gatv2", "platt_elastic_net"),
        ("platt_gatv2", "platt_mlp"),
        ("platt_gatv2", "platt_xgboost_80pct"),
        ("platt_elastic_net", "elastic_net_balanced"),
        ("platt_random_forest", "random_forest_balanced"),
        ("platt_gatv2", "gatv2_minibatch"),
        ("platt_xgboost_80pct", "xgboost_80pct"),
    ]
    for direction, stratum, level, sub_m, mask, u_pids, counts_m in b1_settings:
        y_sub = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_sub = sub_m["participant_id"].to_numpy()
        for cand_m, ref_m in b3_pairs:
            res = paired_bootstrap_panel(
                y_sub, pids_sub,
                b3_preds[direction][cand_m][:, mask],
                b3_preds[direction][ref_m][:, mask],
                counts_m, u_pids, level=level,
            )
            for metric, vals in res.items():
                b3_ci_rows.append({
                    "direction": direction,
                    "stratum": stratum,
                    "analysis_level": level,
                    "candidate": cand_m,
                    "reference": ref_m,
                    "metric": metric,
                    **vals,
                })
    pd.DataFrame(b3_ci_rows).to_csv(out_dir / "b3_fairness_calibration_paired_ci.csv", index=False)

    b3_brier_rows: list[dict] = []
    y_h = hm["outcome_ibd"].to_numpy(dtype=int)
    pids_h = hm["participant_id"].to_numpy()
    b3_brier_pairs = [
        ("gatv2_minibatch", "xgboost_80pct"),
        ("gatv2_minibatch", "xgboost_full_source"),
        ("gatv2_minibatch", "random_forest_balanced"),
        ("gatv2_minibatch", "random_forest_unweighted"),
        ("gatv2_minibatch", "elastic_net_balanced"),
        ("gatv2_minibatch", "elastic_net_unweighted"),
        ("platt_gatv2", "platt_random_forest"),
        ("platt_gatv2", "platt_elastic_net"),
        ("platt_gatv2", "platt_mlp"),
        ("platt_gatv2", "platt_xgboost_80pct"),
        ("random_forest_unweighted", "xgboost_80pct"),
    ]
    for cand_m, ref_m in b3_brier_pairs:
        b3_brier_rows.append(
            brier_two_stage_decomp(
                y_h, pids_h, u_h_pool, counts_h_pool,
                b3_preds["PRISM_to_HMP2"][cand_m],
                b3_preds["PRISM_to_HMP2"][ref_m],
                cand_m, ref_m,
            )
        )
    pd.DataFrame(b3_brier_rows).to_csv(out_dir / "b3_fairness_brier_decomposition.csv", index=False)
    print(f"[Route B] B1 & B3 bootstrap summaries saved ({time.time() - t0:.1f}s)", flush=True)

    # =========================================================================
    # B2: Matched Primary Minibatch GATv2 + 5-Model Direct PRISM <-> Netherlands
    # =========================================================================
    b2_metric_rows: list[dict] = []
    b2_ci_rows: list[dict] = []
    for src_orig, tgt_orig, u_b2, counts_b2 in [
        ("discovery", "validation", u_b2_d2v, counts_b2_d2v),
        ("validation", "discovery", u_b2_v2d, counts_b2_v2d),
    ]:
        direction = f"PRISM_{src_orig}_to_{tgt_orig}"
        sm_b2 = pm[pm["origin"] == src_orig].reset_index(drop=True)
        tm_b2 = pm[pm["origin"] == tgt_orig].reset_index(drop=True)
        sx_b2 = p_mat.loc[sm_b2["sample_id"]]
        tx_b2 = p_mat.loc[tm_b2["sample_id"]]
        y_tgt_b2 = tm_b2["outcome_ibd"].to_numpy(dtype=int)
        pids_tgt_b2 = tm_b2["participant_id"].to_numpy()

        preds_b2 = {
            m: np.zeros((N_SPLITS, len(tm_b2)), dtype=float)
            for m in ("gatv2_minibatch", "elastic_net", "random_forest", "mlp", "xgboost_80pct", "xgboost_full_source")
        }
        for split, tr_idx, _ in repeated_group_train_validation(sm_b2, N_SPLITS, 0.20, SPLIT_SEED):
            sp_i = split - 1
            split_seed = SPLIT_SEED + split
            tr_ids = sm_b2.iloc[tr_idx]["sample_id"].tolist()
            y_tr = sm_b2.iloc[tr_idx]["outcome_ibd"].to_numpy(dtype=int)

            pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
                sx_b2.loc[tr_ids], y_tr
            )
            xs_df = pipe.transform(sx_b2.loc[tr_ids])
            xt_df = pipe.transform(tx_b2)
            ei = spearman_edges(xs_df, K_EDGES)

            gat_m = fit_minibatch_gat_gpu(xs_df.to_numpy(dtype=np.float32), y_tr, ei, split_seed, device)
            p_gat = predict_gat_gpu(gat_m, xt_df.to_numpy(dtype=np.float32), ei, device)

            p_en = LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
                class_weight="balanced", max_iter=3000, random_state=split_seed,
            ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
            p_rf = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                random_state=split_seed, n_jobs=4,
            ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
            p_mlp = MLPClassifier(
                hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False,
                max_iter=400, random_state=split_seed,
            ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]

            xgb_sel = select_xgboost_inner(sx_b2.loc[tr_ids], y_tr, None, split_seed)
            p_xgb80 = clone(xgb_sel).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
            pipe_full = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
                sx_b2, sm_b2["outcome_ibd"].to_numpy(dtype=int)
            )
            p_xgbfull = clone(xgb_sel).fit(
                pipe_full.transform(sx_b2), sm_b2["outcome_ibd"].to_numpy(dtype=int)
            ).predict_proba(pipe_full.transform(tx_b2))[:, 1]

            for m_key, pv in [
                ("gatv2_minibatch", p_gat),
                ("elastic_net", p_en),
                ("random_forest", p_rf),
                ("mlp", p_mlp),
                ("xgboost_80pct", p_xgb80),
                ("xgboost_full_source", p_xgbfull),
            ]:
                preds_b2[m_key][sp_i] = pv
                b2_metric_rows.append({
                    "direction": direction,
                    "split": split,
                    "model": m_key,
                    "n_train": len(tr_idx),
                    "n_target": len(tm_b2),
                    "roc_auc": float(roc_auc_score(y_tgt_b2, pv)),
                    "average_precision": float(average_precision_score(y_tgt_b2, pv)),
                    "brier": float(brier_score_loss(y_tgt_b2, pv)),
                })
        for ref_m in ("elastic_net", "random_forest", "mlp", "xgboost_80pct", "xgboost_full_source"):
            res = paired_bootstrap_panel(
                y_tgt_b2, pids_tgt_b2,
                preds_b2["gatv2_minibatch"], preds_b2[ref_m],
                counts_b2, u_b2, level="visit",
            )
            for metric, vals in res.items():
                b2_ci_rows.append({
                    "direction": direction,
                    "candidate": "gatv2_minibatch",
                    "reference": ref_m,
                    "metric": metric,
                    **vals,
                })
        print(f"[Route B] B2 {direction} done ({time.time() - t0:.1f}s)", flush=True)

    pd.DataFrame(b2_metric_rows).to_csv(out_dir / "b2_prism_direct_minibatch_metrics.csv", index=False)
    pd.DataFrame(b2_ci_rows).to_csv(out_dir / "b2_prism_direct_minibatch_paired_ci.csv", index=False)

    # =========================================================================
    # B4: Forward Non-Boston HMP2 (Cedars-Sinai, Cincinnati, Emory) -> Franzosa
    # =========================================================================
    meta = pd.read_csv(args.legacy_root / "hmp2_metadata_2018-08-20.csv", low_memory=False)
    pid_site: dict[str, str] = {}
    for pid, g in meta.groupby("Participant ID"):
        sites = g["site_name"].dropna().astype(str)
        pid_site[str(pid)] = sites.iloc[0] if len(sites) else "Unknown"

    hm_nonboston = hm[hm["participant_id"].map(lambda p: pid_site.get(p, "Unknown") not in ("MGH", "MGH Pediatrics", "Unknown"))].reset_index(drop=True)
    hx_nonboston = h_mat.loc[hm_nonboston["sample_id"]]
    nb_sites = sorted(hm_nonboston["participant_id"].map(pid_site).unique().tolist())
    print(
        f"[Route B] B4 Non-Boston HMP2 source: {len(hm_nonboston)} records, "
        f"{hm_nonboston['participant_id'].nunique()} participants, sites={nb_sites}",
        flush=True,
    )

    b4_metric_rows: list[dict] = []
    b4_ci_rows: list[dict] = []
    preds_b4 = {
        m: np.zeros((N_SPLITS, len(pm)), dtype=float)
        for m in ("gatv2_minibatch", "elastic_net", "random_forest", "mlp", "xgboost_80pct", "xgboost_full_source")
    }
    y_pm = pm["outcome_ibd"].to_numpy(dtype=int)

    for split, tr_idx, _ in repeated_group_train_validation(hm_nonboston, N_SPLITS, 0.20, SPLIT_SEED):
        sp_i = split - 1
        split_seed = SPLIT_SEED + split
        tr_ids = hm_nonboston.iloc[tr_idx]["sample_id"].tolist()
        y_tr = hm_nonboston.iloc[tr_idx]["outcome_ibd"].to_numpy(dtype=int)
        groups_tr = hm_nonboston.iloc[tr_idx]["participant_id"].to_numpy()

        pipe = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
            hx_nonboston.loc[tr_ids], y_tr
        )
        xs_df = pipe.transform(hx_nonboston.loc[tr_ids])
        xt_df = pipe.transform(p_mat)
        ei = spearman_edges(xs_df, K_EDGES)

        gat_m = fit_minibatch_gat_gpu(xs_df.to_numpy(dtype=np.float32), y_tr, ei, split_seed, device)
        p_gat = predict_gat_gpu(gat_m, xt_df.to_numpy(dtype=np.float32), ei, device)

        p_en = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0,
            class_weight="balanced", max_iter=3000, random_state=split_seed,
        ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
        p_rf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=split_seed, n_jobs=4,
        ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
        p_mlp = MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=False,
            max_iter=400, random_state=split_seed,
        ).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]

        xgb_sel = select_xgboost_inner(hx_nonboston.loc[tr_ids], y_tr, groups_tr, split_seed)
        p_xgb80 = clone(xgb_sel).fit(xs_df, y_tr).predict_proba(xt_df)[:, 1]
        pipe_full = CLRFeaturePipeline(min_prevalence=0.10, top_k=min(100, len(shared)), random_state=split_seed).fit(
            hx_nonboston, hm_nonboston["outcome_ibd"].to_numpy(dtype=int)
        )
        p_xgbfull = clone(xgb_sel).fit(
            pipe_full.transform(hx_nonboston), hm_nonboston["outcome_ibd"].to_numpy(dtype=int)
        ).predict_proba(pipe_full.transform(p_mat))[:, 1]

        for m_key, pv in [
            ("gatv2_minibatch", p_gat),
            ("elastic_net", p_en),
            ("random_forest", p_rf),
            ("mlp", p_mlp),
            ("xgboost_80pct", p_xgb80),
            ("xgboost_full_source", p_xgbfull),
        ]:
            preds_b4[m_key][sp_i] = pv
            for strat_lbl, msk in [("pooled", np.ones(len(pm), dtype=bool)), ("discovery", mask_disc), ("validation", mask_val)]:
                b4_metric_rows.append({
                    "direction": "NonBoston_HMP2_to_PRISM",
                    "stratum": strat_lbl,
                    "split": split,
                    "model": m_key,
                    "n_source_records": len(hm_nonboston),
                    "n_source_participants": int(hm_nonboston["participant_id"].nunique()),
                    "n_train": len(tr_idx),
                    "n_target": int(msk.sum()),
                    "roc_auc": float(roc_auc_score(y_pm[msk], pv[msk])),
                    "average_precision": float(average_precision_score(y_pm[msk], pv[msk])),
                    "brier": float(brier_score_loss(y_pm[msk], pv[msk])),
                })

    for strat_lbl, sub_m, msk, u_p, cts_p in [
        ("pooled", pm, np.ones(len(pm), dtype=bool), u_p_pool, counts_p_pool),
        ("discovery", pm_disc, mask_disc, u_p_disc, counts_p_disc),
        ("validation", pm_val, mask_val, u_p_val, counts_p_val),
    ]:
        y_s = sub_m["outcome_ibd"].to_numpy(dtype=int)
        pids_s = sub_m["participant_id"].to_numpy()
        for ref_m in ("elastic_net", "random_forest", "mlp", "xgboost_80pct", "xgboost_full_source"):
            res = paired_bootstrap_panel(
                y_s, pids_s,
                preds_b4["gatv2_minibatch"][:, msk],
                preds_b4[ref_m][:, msk],
                cts_p, u_p, level="visit",
            )
            for metric, vals in res.items():
                b4_ci_rows.append({
                    "direction": "NonBoston_HMP2_to_PRISM",
                    "stratum": strat_lbl,
                    "candidate": "gatv2_minibatch",
                    "reference": ref_m,
                    "metric": metric,
                    **vals,
                })

    pd.DataFrame(b4_metric_rows).to_csv(out_dir / "b4_nonboston_hmp2_forward_metrics.csv", index=False)
    pd.DataFrame(b4_ci_rows).to_csv(out_dir / "b4_nonboston_hmp2_forward_paired_ci.csv", index=False)

    elapsed = time.time() - t0
    summary = {
        "status": "COMPLETED",
        "device": str(device),
        "gpu_name": gpu_name,
        "pytorch_version": torch.__version__,
        "elapsed_seconds": round(elapsed, 2),
        "non_boston_hmp2": {
            "records": int(len(hm_nonboston)),
            "participants": int(hm_nonboston["participant_id"].nunique()),
            "ibd_participants": int(hm_nonboston.groupby("participant_id")["outcome_ibd"].first().sum()),
            "nonibd_participants": int((hm_nonboston.groupby("participant_id")["outcome_ibd"].first() == 0).sum()),
            "sites": nb_sites,
        },
        "outputs": [
            "b1_minibatch_topology_metrics.csv",
            "b1_minibatch_topology_paired_ci.csv",
            "b2_prism_direct_minibatch_metrics.csv",
            "b2_prism_direct_minibatch_paired_ci.csv",
            "b3_fairness_calibration_metrics.csv",
            "b3_fairness_calibration_paired_ci.csv",
            "b3_fairness_brier_decomposition.csv",
            "b4_nonboston_hmp2_forward_metrics.csv",
            "b4_nonboston_hmp2_forward_paired_ci.csv",
        ],
    }
    (out_dir / "route_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Route B] ALL 4 SUITES COMPLETED IN {elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
