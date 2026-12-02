"""
Statistical comparison of MV-HGAT with every baseline (faculty review items 1-4).

    python scripts/09_statistics.py

Unit of pairing
    cv5 / cv10 : one (repeat, fold). All methods were scored on the SAME folds.
    lodo       : one disease. All methods were scored on the SAME diseases.
    ablation   : one (repeat, fold); "full" model vs each variant.

Tests, for every metric, MV-HGAT vs each baseline
    * Wilcoxon signed-rank test (two-sided)              -> wilcoxon_p
    * paired t-test (two-sided)                          -> ttest_p
    * Nadeau-Bengio corrected resampled t-test (CV only;
      corrects for overlapping training sets)            -> corr_t_p
    * Holm correction over the baselines of one metric   -> *_holm
    * rank-biserial effect size r (-1..1, >0 = ours better), wins/ties/losses,
      mean difference with its 95% t-interval
Across all methods: Friedman test, average ranks, Nemenyi critical difference.

Writes
    results/STATISTICS.md                         every table, ready for the report
    results/stats/<Dataset>_<proto>_summary.csv   mean, std, 95% CI per method and metric
    results/stats/<Dataset>_<proto>_pairwise.csv  all pairwise tests
    results/stats/<Dataset>_<proto>_friedman.csv  Friedman + average ranks
    results/figures/box_<Dataset>_<proto>.png     per-fold / per-disease distributions
    results/figures/cd_<Dataset>_<proto>_<metric>.png   critical-difference diagrams
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
import pandas as pd                                                # noqa: E402
from scipy import stats                                            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drepo.paths import RESULTS                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(RESULTS), help="results folder to read")
ap.add_argument("--out", default=None, help="where to write (default: same as --results)")
args = ap.parse_args()
RES = Path(args.results)
OUT = Path(args.out) if args.out else RES
(OUT / "stats").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
METHOD_ORDER = ["mvhgat", "mbirw", "drrs", "scmfdd", "nimcgcn", "lagcn"]
COLORS = dict(zip(METHOD_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                 "#008300"]))
CV_METRICS = ["AUC", "AUPR", "F1", "MCC", "Precision", "Recall", "Specificity", "Accuracy",
              "R-Prec", "P@10", "R@10", "NDCG@10", "MRR"]
LODO_METRICS = ["AUC", "AUPR", "P@10", "R@10", "NDCG@10", "MRR"]
KEY_METRICS = ["AUC", "AUPR", "F1", "MCC", "NDCG@10"]       # shown in the markdown tables
# Nemenyi q_alpha (alpha = 0.05) for k compared methods, Demsar (2006) Table 5
Q_NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
             9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "legend.frameon": False,
})


# ----------------------------------------------------------------------------- load
def load(folder, ours, proto):
    """-> (labels, {metric: DataFrame rows=fold/disease, cols=method key}) or None."""
    if not folder.exists():
        return None
    keys = [k for k in METHOD_ORDER if (folder / f"{k}.json").exists()]
    keys += sorted(f.stem for f in folder.glob("*.json") if f.stem not in keys)
    labels, recs = {}, {}
    for k in keys:
        j = json.loads((folder / f"{k}.json").read_text())
        if j.get("folds"):
            labels[k] = j.get("label", k)
            recs[k] = pd.DataFrame(j["folds"])
    if ours not in recs or len(recs) < 2:
        return None
    id_cols = ["disease"] if proto == "lodo" else ["repeat", "fold"]
    tables = {}
    for m in (LODO_METRICS if proto == "lodo" else CV_METRICS):
        cols = {k: df.set_index(id_cols)[m] for k, df in recs.items() if m in df.columns}
        if ours in cols and len(cols) >= 2:
            tables[m] = pd.DataFrame(cols).dropna()
    return labels, tables


# ----------------------------------------------------------------------------- tests
def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def corrected_ttest(d, k):
    """Nadeau & Bengio (2003): variance inflated by n_test/n_train = 1/(k-1)."""
    n, var = len(d), np.var(d, ddof=1)
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt((1.0 / n + 1.0 / (k - 1)) * var)
    return float(2 * stats.t.sf(abs(t), df=n - 1))


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        run = max(run, (len(p) - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def pairwise(tables, ours, labels, proto):
    k = int(proto.split("cv")[1]) if "cv" in proto else None     # cv5 -> 5, ablation_cv5 -> 5
    rows = []
    for m, df in tables.items():
        block = []
        for b in [c for c in df.columns if c != ours]:
            a, c = df[ours].to_numpy(), df[b].to_numpy()
            d = a - c
            if np.allclose(d, 0):
                w_p = 1.0
            else:
                w_p = float(stats.wilcoxon(a, c, zero_method="wilcox").pvalue)
            row = {"metric": m, "baseline": labels[b], "n": len(d),
                   "mean_ours": a.mean(), "mean_baseline": c.mean(), "mean_diff": d.mean(),
                   "diff_ci95": ci95(d), "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                   "losses": int((d < 0).sum()), "effect_r": rank_biserial(d),
                   "wilcoxon_p": w_p,
                   "ttest_p": float(stats.ttest_rel(a, c).pvalue) if d.std() > 0 else 1.0}
            if k:
                row["corr_t_p"] = corrected_ttest(d, k)
            block.append(row)
        for col in ["wilcoxon_p", "ttest_p"] + (["corr_t_p"] if k else []):
            for r, a in zip(block, holm([r[col] for r in block])):
                r[col + "_holm"] = a
        for r in block:
            p = r["wilcoxon_p_holm"]
            r["verdict"] = ("no significant difference" if p >= ALPHA else
                            "MV-HGAT significantly better" if r["mean_diff"] > 0 else
                            "baseline significantly better")
        rows += block
    return pd.DataFrame(rows)


def friedman(tables, labels):
    rows = []
    for m, df in tables.items():
        if df.shape[1] < 3:
            continue
        chi2, p = stats.friedmanchisquare(*[df[c] for c in df.columns])
        ranks = df.rank(axis=1, ascending=False).mean()
        kk, n = df.shape[1], df.shape[0]
        cd = Q_NEMENYI.get(kk, np.nan) * np.sqrt(kk * (kk + 1) / (6.0 * n))
        row = {"metric": m, "n": n, "k": kk, "chi2": chi2, "p": p, "CD": cd}
        row.update({f"rank {labels[c]}": ranks[c] for c in df.columns})
        rows.append(row)
    return pd.DataFrame(rows)


def summary(tables, labels):
    rows = []
    for m, df in tables.items():
        for c in df.columns:
            x = df[c].to_numpy()
            rows.append({"metric": m, "method": labels[c], "mean": x.mean(),
                         "std": x.std(ddof=1), "ci95": ci95(x),
                         "lo": x.mean() - ci95(x), "hi": x.mean() + ci95(x), "n": len(x)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def boxplot(tables, labels, title, path):
    ms = [m for m in ("AUC", "AUPR", "F1", "NDCG@10") if m in tables]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 3.6))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        df = tables[m]
        bp = ax.boxplot([df[c] for c in df.columns], patch_artist=True, widths=0.6,
                        medianprops={"color": INK, "linewidth": 1.2},
                        flierprops={"markersize": 2, "markeredgecolor": INK2})
        for patch, c in zip(bp["boxes"], df.columns):
            patch.set_facecolor(COLORS.get(c, "#9b9a97"))
            patch.set_alpha(0.85)
            patch.set_edgecolor(INK2)
        ax.set_xticks(range(1, df.shape[1] + 1))
        ax.set_xticklabels([labels[c].replace(" (ours)", "*") for c in df.columns],
                           rotation=45, ha="right")
        ax.set_title(m, fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cd_diagram(ranks, cd, title, path):
    """Demsar-style critical-difference diagram. Thick bars join methods whose
    average ranks differ by less than CD (= not significantly different)."""
    names = sorted(ranks, key=ranks.get)
    k = len(names)
    r_sorted = [ranks[n] for n in names]
    groups, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and r_sorted[j + 1] - r_sorted[i] < cd:
            j += 1
        if j > i and j > last_end:
            groups.append((i, j))
            last_end = j
    half = (k + 1) // 2
    y0 = -0.35 - 0.12 * len(groups)                 # first label row, below the bars
    fig, ax = plt.subplots(figsize=(7.2, 1.3 + 0.3 * half + 0.1 * len(groups)))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(y0 - 0.45 * half, 1.6)
    ax.axis("off")
    ax.plot([1, k], [0, 0], color=INK, lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [0, 0.12], color=INK, lw=1)
        ax.text(r, 0.25, str(r), ha="center", va="bottom", fontsize=9)
    ax.plot([1, 1 + cd], [1.1, 1.1], color=INK, lw=2)
    ax.text(1 + cd / 2, 1.2, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)
    for g, (i, j) in enumerate(groups):
        y = -0.15 - 0.12 * g
        ax.plot([r_sorted[i] - 0.03, r_sorted[j] + 0.03], [y, y], color=INK, lw=3)
    for i, n in enumerate(names):
        left = i < half
        y = y0 - (i if left else k - 1 - i) * 0.45
        x_txt = 0.6 if left else k + 0.4
        ax.plot([ranks[n], ranks[n], x_txt], [0, y, y], color=INK2, lw=0.8, zorder=0)
        ax.text(x_txt + (-0.05 if left else 0.05), y, f"{n} ({ranks[n]:.2f})",
                ha="right" if left else "left", va="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- markdown
def f4(x):
    return "n/a" if pd.isna(x) else f"{x:.4f}"


def fp(p):
    return "n/a" if pd.isna(p) else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


def md_summary(summ):
    piv = {}
    for _, r in summ.iterrows():
        piv.setdefault(r["method"], {})[r["metric"]] = (
            f"{r['mean']:.4f} ± {r['std']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]")
    metrics = list(dict.fromkeys(summ["metric"]))
    out = ["| Method | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for meth, d in piv.items():
        out.append(f"| {meth} | " + " | ".join(d.get(m, "n/a") for m in metrics) + " |")
    return "\n".join(out)


def md_pairwise(pw, has_corr):
    head = ("| Metric | Baseline | Mean diff [95% CI] | W/T/L | Wilcoxon p (Holm) | "
            "paired t p (Holm) | " + ("corrected t p (Holm) | " if has_corr else "") +
            "effect r | Verdict |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for _, r in pw[pw["metric"].isin(KEY_METRICS)].iterrows():
        out.append(
            f"| {r['metric']} | {r['baseline']} | {r['mean_diff']:+.4f} ± {f4(r['diff_ci95'])} | "
            f"{r['wins']}/{r['ties']}/{r['losses']} | {fp(r['wilcoxon_p_holm'])} | "
            f"{fp(r['ttest_p_holm'])} | " +
            (f"{fp(r['corr_t_p_holm'])} | " if has_corr else "") +
            f"{r['effect_r']:+.2f} | {r['verdict']} |")
    return "\n".join(out)


def md_friedman(fr):
    if fr.empty:
        return "_Friedman test needs at least 3 methods._"
    rank_cols = [c for c in fr.columns if c.startswith("rank ")]
    head = "| Metric | N | chi² | p | CD | " + " | ".join(c[5:] for c in rank_cols) + " |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for _, r in fr.iterrows():
        out.append(f"| {r['metric']} | {r['n']} | {r['chi2']:.2f} | {fp(r['p'])} | "
                   f"{r['CD']:.3f} | " + " | ".join(f"{r[c]:.2f}" for c in rank_cols) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- main
md = ["# Statistical comparison\n",
      "Generated by `scripts/09_statistics.py`. CV: one paired observation per "
      "(repeat, fold); LODO: one per disease. Summary cells: mean ± SD [95% CI]. "
      "p-values are two-sided and Holm-corrected over the baselines of each metric. "
      "W/T/L = folds (or diseases) where MV-HGAT wins / ties / loses. effect r = "
      "rank-biserial correlation (> 0 favours MV-HGAT). The corrected t-test is "
      "Nadeau & Bengio (2003). Verdicts use the Holm-corrected Wilcoxon p at alpha = 0.05.\n"]
jobs = []
for ds in ("Fdataset", "Cdataset"):
    for proto in ("cv5", "cv10", "lodo"):
        jobs.append((ds, proto, "mvhgat"))
    jobs.append((ds, "ablation_cv5", "full"))

for ds, proto, ours in jobs:
    got = load(RES / ds / proto, ours, "lodo" if proto == "lodo" else "cv")
    if got is None:
        print(f"skip {ds}/{proto}: no per-fold results")
        continue
    labels, tables = got
    if not tables:
        print(f"skip {ds}/{proto}: no shared metrics")
        continue
    summ, pw, fr = summary(tables, labels), pairwise(tables, ours, labels, proto), \
        friedman(tables, labels)
    tag = f"{ds}_{proto}"
    summ.to_csv(OUT / "stats" / f"{tag}_summary.csv", index=False)
    pw.to_csv(OUT / "stats" / f"{tag}_pairwise.csv", index=False)
    fr.to_csv(OUT / "stats" / f"{tag}_friedman.csv", index=False)
    n = next(iter(tables.values())).shape[0]
    unit = "diseases" if proto == "lodo" else "folds"
    boxplot(tables, labels, f"{ds} - {proto} ({n} {unit})", OUT / "figures" / f"box_{tag}.png")
    for _, r in fr.iterrows():
        if r["metric"] in ("AUC", "AUPR"):
            ranks = {labels[c[5:]] if c[5:] in labels else c[5:]: r[c]
                     for c in fr.columns if c.startswith("rank ")}
            cd_diagram(ranks, r["CD"], f"{ds} - {proto} - {r['metric']} (Nemenyi, alpha=0.05)",
                       OUT / "figures" / f"cd_{tag}_{r['metric']}.png")
    md += [f"\n## {ds} - {proto}  ({n} paired {unit})\n",
           "### Mean ± SD [95% CI]\n", md_summary(summ), "",
           f"### {labels[ours]} vs each " + ("variant" if ours == "full" else "baseline") + "\n",
           md_pairwise(pw, "corr_t_p" in pw.columns), "",
           "### Friedman test and average ranks (1 = best)\n", md_friedman(fr), ""]
    print(f"done {ds}/{proto}: {len(tables)} metrics, n = {n}")

(OUT / "STATISTICS.md").write_text("\n".join(md), encoding="utf-8")
print(f"wrote {OUT / 'STATISTICS.md'}")
