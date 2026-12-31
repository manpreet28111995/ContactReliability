"""Paired comparisons of the proposed selection with each baseline on identical bundles.

Usage: python stats_tests.py <results_dir>
For every deadline and target, differences (baseline minus Proposed) in delivery and in contacts are
averaged per satellite; a 95% cluster bootstrap interval and a two-sided Wilcoxon signed-rank test over
satellites are reported, with Holm adjustment across all baselines, deadlines and targets per metric.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

FIXED = ["Earliest-1", "Earliest-3", "Earliest-5", "Elevation-3", "Elevation-5", "All passes"]
TARGETED = ["Station rate", "Elevation logistic", "Raw GBM", "Calibrated"]


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_table(bundles, n_boot=2000, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    ours = bundles[bundles.strategy == "Proposed"]
    for (d, eps), ref in ours.groupby(["D", "eps"]):
        ref = ref.set_index(["sat", "t0"])
        for name in TARGETED + FIXED:
            sel = (bundles.strategy == name) & (bundles.D == d)
            sel &= (bundles.eps == eps) if name in TARGETED else bundles.eps.isna()
            other = bundles[sel].set_index(["sat", "t0"])
            common = ref.index.intersection(other.index)
            if len(common) == 0:
                continue
            for metric in ("delivered", "contacts"):
                diff = other.loc[common, metric] - ref.loc[common, metric]
                by_sat = diff.groupby(level="sat").agg(["sum", "count"])
                s, n = by_sat["sum"].to_numpy(), by_sat["count"].to_numpy()
                pick = rng.integers(0, len(s), (n_boot, len(s)))
                boot = s[pick].sum(1) / n[pick].sum(1)
                means = s / n
                p = 1.0 if np.allclose(means, 0) else float(wilcoxon(means, zero_method="wilcox").pvalue)
                rows.append(dict(D=d, eps=eps, baseline=name, metric=metric, diff=float(diff.mean()),
                                 lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)),
                                 p=p, n_satellites=len(s), n_bundles=len(common)))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for metric, g in out.groupby("metric"):
        out.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    return out


if __name__ == "__main__":
    folder = sys.argv[1]
    table = paired_table(pd.read_csv(f"{folder}/bundles_mean.csv.gz"))
    table.to_csv(f"{folder}/paired_tests.csv", index=False)
    print(len(table), "comparisons written")
