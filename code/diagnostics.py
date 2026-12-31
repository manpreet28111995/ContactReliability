"""Exploratory diagnostics of the promise gap. None of these results feeds back into the method.

Usage: python diagnostics.py config.json   (run after run_experiments.py, from the project root)
Writes diag_ceiling.csv, diag_cluster_by_day.csv, diag_sigma_oracle.csv, diag_routing_oracle.csv
and diag_satellite_day.csv to cfg["out"].
"""
import json, os, sys
from math import comb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtn_data as D
import dtn_model as M
import run_experiments as E

SIZES = (1, 2, 4, 8)
MIN_BLOCK = 8


def ceiling(cfg):
    """Split the violations of bundles declared feasible into unavoidable and selection-related parts."""
    b = pd.read_csv(os.path.join(cfg["out"], "bundles_mean.csv.gz"))
    key = ["sat", "t0", "D"]
    best = b[b.strategy == "Oracle"][key + ["delivered"]].rename(columns={"delivered": "deliverable"})
    b = b[b.eps.notna()].merge(best, on=key, how="left")
    rows = []
    for (name, d, eps), g in b.groupby(["strategy", "D", "eps"]):
        f = g[g.feasible == 1]
        miss = 1.0 - f.delivered
        rows.append(dict(strategy=name, D=d, eps=eps, n=len(g), deliverable=g.deliverable.mean(),
                         delivered=g.delivered.mean(), captured=g.delivered.sum() / g.deliverable.sum(),
                         promised=g.promised.mean(), n_feasible=len(f), violation=miss.mean(),
                         violation_no_success=(1.0 - f.deliverable).mean(),
                         violation_selection=(f.deliverable - f.delivered).mean()))
    return pd.DataFrame(rows)


def all_fail_exact(y, groups, k):
    """Exact probability that k passes drawn without replacement from a block all fail, averaged over blocks."""
    vals = []
    for g in groups:
        fails = int((y[g] == 0).sum())
        vals.append(comb(fails, k) / comb(len(g), k))
    return float(np.mean(vals))


def cluster_by_day(cfg):
    """Model-free clustering of failures on each day, against independence at the same single-pass rate."""
    s = E.Setup(cfg, 0)
    lab = s.df[s.df.y.notna()].reset_index(drop=True)
    day = (lab.t_start // 24).astype(int).to_numpy() + 1
    blk = M.block_ids(lab, cfg["block_h"])
    y = lab.y.to_numpy()
    rows = []
    for d in range(1, 5):
        groups = [np.flatnonzero((blk == b) & (day == d)) for b in np.unique(blk[day == d])]
        groups = [g for g in groups if len(g) >= MIN_BLOCK]
        single = all_fail_exact(y, groups, 1)
        for k in SIZES:
            rows.append(dict(day=d, k=k, blocks=len(groups), observed=all_fail_exact(y, groups, k),
                             independent_same_rate=single ** k))
    return pd.DataFrame(rows)


def predicted_all_fail(p, q, groups, k, draws=200, seed=3):
    rng = np.random.default_rng(seed)
    vals = []
    for g in groups:
        acc = 0.0
        for _ in range(draws):
            m = rng.choice(g, k, replace=False)
            acc += float(M.WEIGHTS @ np.prod(1 - q[m], axis=0))
        vals.append(acc / draws)
    return float(np.mean(vals))


def oracle_sigma(cfg):
    """Oracle diagnostic: refit sigma on the test day itself and see what the model family could explain."""
    rows, routes = [], []
    for seed in cfg["seeds"]:
        s = E.Setup(cfg, seed).fit()
        preds = E.predictors(s)
        p = preds["Calibrated"](s.Xte)
        blk = M.block_ids(s.test, cfg["block_h"])
        groups = [np.flatnonzero(blk == b) for b in np.unique(blk)]
        groups = [g for g in groups if len(g) >= MIN_BLOCK]
        s_test = M.fit_sigma(p, s.yte, blk)
        for label, sig in (("calibration day", s.sigma), ("test day (oracle)", s_test),
                           ("fixed 0", 0.0), ("fixed 2", 2.0), ("fixed 4", 4.0), ("fixed 8", 8.0)):
            q = M.node_probs(p, sig)
            for k in SIZES:
                rows.append(dict(seed=seed, fit=label, sigma=sig, k=k,
                                 predicted=predicted_all_fail(p, q, groups, k),
                                 observed=all_fail_exact(s.yte, groups, k),
                                 loglik=M.block_loglik(p, s.yte, blk, sig)))
        for label, sig in (("calibration day", s.sigma), ("test day (oracle)", s_test)):
            s.sigma = sig
            b = E.route_all(s, preds, ["Proposed"], cfg["epsilons"], cfg["deadlines_h"])
            b["seed"], b["fit"] = seed, label
            routes.append(b[b.strategy == "Proposed"])
        print("seed", seed, "sigma calibration", None if not rows else rows[-1]["seed"], "test", round(s_test, 3))
    r = pd.concat(routes, ignore_index=True)
    r["feasible"] = r.feasible.astype(float)
    r = r.groupby(["fit", "sat", "t0", "D", "eps"], as_index=False)[
        ["delivered", "contacts", "promised", "feasible"]].mean()
    out = []
    for (fit, d, eps), g in r.groupby(["fit", "D", "eps"]):
        f = g[g.feasible >= 0.5]
        out.append(dict(fit=fit, D=d, eps=eps, n=len(g), delivered=g.delivered.mean(), contacts=g.contacts.mean(),
                        promised=g.promised.mean(), n_feasible=len(f), violation=(1 - f.delivered).mean()))
    return pd.DataFrame(rows), pd.DataFrame(out)


def satellite_day(cfg):
    s = E.Setup(cfg, 0)
    lab = s.df[s.df.y.notna()]
    day = (lab.t_start // 24).astype(int) + 1
    tab = lab.assign(day=day).groupby(["norad_cat_id", "day"]).y.agg(["mean", "size"]).reset_index()
    return tab


def main(cfg):
    out = cfg["out"]
    cfg = dict(cfg)
    cfg["params"] = json.load(open(os.path.join(out, "config_used.json")))["params"]
    ceiling(cfg).to_csv(os.path.join(out, "diag_ceiling.csv"), index=False)
    cluster_by_day(cfg).to_csv(os.path.join(out, "diag_cluster_by_day.csv"), index=False)
    a, b = oracle_sigma(cfg)
    a.to_csv(os.path.join(out, "diag_sigma_oracle.csv"), index=False)
    b.to_csv(os.path.join(out, "diag_routing_oracle.csv"), index=False)
    satellite_day(cfg).to_csv(os.path.join(out, "diag_satellite_day.csv"), index=False)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
