"""
Evaluation protocols.

k-fold CV (warm start)
    Known links (1s) AND unknown pairs (0s) are each shuffled into k folds.
    Fold f's test set = its 1s + its 0s. The model trains with fold f's 1s
    hidden and may draw negatives only from the other folds' 0s.
    Every method sees exactly the same folds (same seed), so per-fold scores
    are PAIRED across methods -> paired significance tests (scripts/09_statistics.py).

Leave-one-disease-out (cold start)
    For each disease j, ALL of its known drugs are hidden. The model must rank
    every drug for a disease it has never seen linked to anything, using only
    similarity and gene information. Predictions for all diseases are pooled
    for the global metrics; per-disease metrics are stored in "folds" (one
    record per disease) for paired tests. Each disease's scores are cached in
    ckpt_dir/<j>.npy so a long run can be stopped and resumed.

Metrics: see metrics_ext.py (AUC, AUPR, R-Prec, F1, Precision, Recall,
Specificity, Accuracy, MCC, P@10, R@10, NDCG@10, MRR).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics_ext import all_metrics, disease_metrics


def metrics(y, s):
    """Kept for 05_sensitivity.py and 07_cross_dataset.py."""
    return {"AUC": float(roc_auc_score(y, s)), "AUPR": float(average_precision_score(y, s))}


def kfold_splits(A, k, seed):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(A.ravel() > 0)
    neg = np.flatnonzero(A.ravel() == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pf, nf = np.array_split(pos, k), np.array_split(neg, k)
    for f in range(k):
        yield f, pf[f], nf[f]


def run_kfold(method, data, k=5, repeats=1, seed=0, verbose=True):
    A = data.A
    shape = A.shape
    folds, pooled_y, pooled_s = [], [], []
    t0 = time.time()
    for r in range(repeats):
        for f, test_pos, test_neg in kfold_splits(A, k, seed + r):
            A_tr = A.copy().ravel()
            A_tr[test_pos] = 0
            A_tr = A_tr.reshape(shape)
            neg_mask = (A == 0).ravel()
            neg_mask[test_neg] = False
            neg_mask = neg_mask.reshape(shape)

            S = method.fit_predict(data, A_tr, neg_mask, seed=seed * 1000 + r * 100 + f)
            idx = np.concatenate([test_pos, test_neg])
            y = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
            s = S.ravel()[idx]
            m = all_metrics(y, s, groups=idx % shape[1])      # column = disease
            m.update(repeat=r, fold=f)
            folds.append(m)
            if r == 0:                  # keep one repeat for ROC/PR curves
                pooled_y.append(y)
                pooled_s.append(s)
            if verbose:
                print(f"    rep {r} fold {f}: AUC {m['AUC']:.4f}  AUPR {m['AUPR']:.4f}"
                      f"  F1 {m['F1']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return summarise(folds, np.concatenate(pooled_y), np.concatenate(pooled_s))


def run_lodo(method, data, diseases=None, seed=0, verbose=True, ckpt_dir=None):
    A = data.A
    diseases = list(range(A.shape[1])) if diseases is None else list(diseases)
    if ckpt_dir is not None:
        ckpt_dir = Path(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    ys, ss, gs, per = [], [], [], []
    t0 = time.time()
    for n, j in enumerate(diseases):
        f = ckpt_dir / f"{j}.npy" if ckpt_dir is not None else None
        if f is not None and f.exists():
            s = np.load(f)
        else:
            A_tr = A.copy()
            A_tr[:, j] = 0
            neg_mask = A == 0
            neg_mask[:, j] = False
            S = method.fit_predict(data, A_tr, neg_mask, seed=int(seed + j))
            s = np.asarray(S[:, j], dtype=float)
            if f is not None:
                np.save(f, s)
        y = A[:, j]
        ys.append(y)
        ss.append(s)
        gs.append(np.full(len(y), j))
        if 0 < y.sum() < len(y):
            rec = disease_metrics(y, s)
            rec["disease"] = int(j)
            per.append(rec)
        if verbose and (n + 1) % 25 == 0:
            print(f"    {n + 1}/{len(diseases)} diseases  ({time.time() - t0:.0f}s)", flush=True)
    y, s, g = np.concatenate(ys), np.concatenate(ss), np.concatenate(gs)
    res = all_metrics(y, s, groups=g)
    for key in ("AUC", "AUPR", "P@10", "R@10", "NDCG@10", "MRR"):
        res[f"mean_per_disease_{key}"] = float(np.mean([p[key] for p in per]))
    res["n_diseases"] = len(per)
    return {"summary": res, "folds": per, "y": y, "s": s}


def summarise(folds, y, s):
    keys = [k for k in folds[0] if k not in ("repeat", "fold")]
    summ = {}
    for k in keys:
        v = np.array([f[k] for f in folds], dtype=float)
        summ[k] = float(np.nanmean(v))
        summ[k + "_std"] = float(np.nanstd(v))
    summ["n_runs"] = len(folds)
    return {"summary": summ, "folds": folds, "y": y, "s": s}
