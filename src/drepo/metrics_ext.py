"""
Extra evaluation metrics, added for the faculty review (item 4).

Copy this file to  src/drepo/metrics_ext.py  (PLAN.md, step A1).

all_metrics(y, s, groups)  returns one flat dict:

  threshold-free, global
    AUC        area under the ROC curve
    AUPR       average precision (area under the precision-recall curve)
    R-Prec     precision among the top-R scored pairs, R = number of true links

  at the threshold that maximises F1 on this test set (the convention used by
  LAGCN / DRWBNCF-style drug-repositioning papers; slightly optimistic,
  which the report must say)
    F1, Precision, Recall, Specificity, Accuracy, MCC

  ranking quality per disease (only when `groups` = disease index of each test
  cell is given), averaged over diseases with at least one true link in the test set
    P@10       precision in the disease's top-10 drugs
    R@10       recall in the disease's top-10 drugs
    NDCG@10    normalised discounted cumulative gain at 10
    MRR        mean reciprocal rank of the first true drug
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)

K = 10


def threshold_metrics(y, s):
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]                       # p[i], r[i] belong to threshold t[i]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f1))
    pred = (s >= t[i]).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "F1": float(f1[i]),
        "Precision": tp / max(tp + fp, 1),
        "Recall": tp / max(tp + fn, 1),
        "Specificity": tn / max(tn + fp, 1),
        "Accuracy": (tp + tn) / len(y),
        "MCC": float(matthews_corrcoef(y, pred)),
    }


def r_precision(y, s):
    n = int(y.sum())
    top = np.argsort(-s, kind="stable")[:n]
    return float(y[top].sum() / n)


def ranking_metrics(y, s, groups, k=K):
    out = {f"P@{k}": [], f"R@{k}": [], f"NDCG@{k}": [], "MRR": []}
    order = np.lexsort((-s, groups))            # by disease, then score high -> low
    g, yy_all = groups[order], y[order]
    bounds = np.flatnonzero(np.diff(g)) + 1
    for yy in np.split(yy_all, bounds):
        npos = int(yy.sum())
        if npos == 0:
            continue
        top = yy[:k]
        disc = 1.0 / np.log2(np.arange(2, len(top) + 2))
        idcg = disc[:min(npos, len(top))].sum()
        out[f"P@{k}"].append(top.sum() / k)
        out[f"R@{k}"].append(top.sum() / npos)
        out[f"NDCG@{k}"].append((top * disc).sum() / idcg)
        out["MRR"].append(1.0 / (int(np.argmax(yy)) + 1))
    return {m: float(np.mean(v)) if v else float("nan") for m, v in out.items()}


def all_metrics(y, s, groups=None, k=K):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    m = {"AUC": float(roc_auc_score(y, s)),
         "AUPR": float(average_precision_score(y, s)),
         "R-Prec": r_precision(y, s)}
    m.update(threshold_metrics(y, s))
    if groups is not None:
        m.update(ranking_metrics(y, s, np.asarray(groups), k))
    return m


def disease_metrics(y, s, k=K):
    """Metrics for ONE disease column (used by leave-one-disease-out)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    m = {"AUC": float(roc_auc_score(y, s)),
         "AUPR": float(average_precision_score(y, s))}
    m.update(ranking_metrics(y, s, np.zeros(len(y), dtype=int), k))
    return m
