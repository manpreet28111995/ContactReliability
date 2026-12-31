
"""Run every experiment of the paper from the raw pass records.

Usage: python run_experiments.py config.json
All random draws are seeded; all tables are written to cfg["out"].
"""
import json, os, sys, time, glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtn_data as D
import dtn_model as M
import dtn_route as R

GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": msl, "max_iter": it}
        for lr in (0.03, 0.1) for leaves in (15, 31) for msl in (50, 200) for it in (200, 400)]
HIST_COLS = [i for i, n in enumerate(D.FEATURE_NAMES) if n in D.hist_names()]
ELEV = [D.FEATURE_NAMES.index("max_altitude")]
STRATEGY_FIXED = ["Earliest-1", "Earliest-3", "Earliest-5", "Elevation-3", "Elevation-5", "All passes", "Oracle"]
STRATEGY_PROB = ["Station rate", "Elevation logistic", "Raw GBM", "Calibrated", "Proposed"]


class Setup:
    """Data, split and fitted models for one configuration and seed."""

    def __init__(self, cfg, seed, params=None, held_out=None, drop_history=False):
        self.cfg, self.seed = cfg, seed
        self.df = D.load(sorted(p for g in cfg["data"] for p in glob.glob(g)), cfg["label"])
        self.df = self.df[self.df.t_start < cfg["test_end_h"]].reset_index(drop=True)
        self.hist = D.History(self.df)
        lab = self.df[self.df.y.notna()]
        self.train = lab[lab.t_end < cfg["train_end_h"]]
        self.cal = lab[(lab.t_start >= cfg["train_end_h"]) & (lab.t_end < cfg["cal_end_h"])]
        self.test = lab[lab.t_start >= cfg["cal_end_h"]]
        self.held = set() if held_out is None else held_out
        if self.held:
            self.train = self.train[~self.train.ground_station.isin(self.held)]
            self.cal = self.cal[~self.cal.ground_station.isin(self.held)]
        self.p0 = float(self.train.y.mean())
        self.codes = D.category_codes(self.train)
        rng = np.random.default_rng(1000 + seed)
        self.drop_history = drop_history
        self.Xtr, self.ytr = self.matrix(self.train, rng), self.train.y.to_numpy()
        self.Xca, self.yca = self.matrix(self.cal, rng), self.cal.y.to_numpy()
        self.Xte, self.yte = self.matrix(self.test, rng), self.test.y.to_numpy()
        self.params = params or cfg.get("params")

    def matrix(self, df, rng):
        """Features with the history cut-off drawn a random planning lead before each pass."""
        lead = rng.uniform(0.0, self.cfg["max_deadline_h"], len(df))
        return self.features(df, df.t_start.to_numpy() - lead)

    def features(self, df, plan_time):
        X = D.features(df, self.hist, plan_time - self.cfg["lag_h"], self.p0, self.codes)
        if getattr(self, "drop_history", False):
            X[:, HIST_COLS] = 0.0        # constant columns carry no information
        return X

    def fit(self):
        s = self.seed
        self.hgb = M.fit_hgb(self.Xtr, self.ytr, self.params, s)
        self.iso = M.fit_isotonic(self.hgb(self.Xca), self.yca)
        pc = self.iso(self.hgb(self.Xca))
        self.sigma = M.fit_sigma(pc, self.yca, M.block_ids(self.cal, self.cfg["block_h"]))
        return self


def tune(cfg):
    """Choose boosting settings on the last training day only."""
    s = Setup(cfg, 0)
    cut = cfg["train_end_h"] - 24.0
    a = s.train.t_end.to_numpy() < cut
    rows = []
    for params in GRID:
        f = M.fit_hgb(s.Xtr[a], s.ytr[a], params, 0)
        rows.append(dict(params, **M.scores(s.ytr[~a], f(s.Xtr[~a]))))
    tab = pd.DataFrame(rows).sort_values("log_loss")
    best = {k: (float if k == "learning_rate" else int)(tab.iloc[0][k]) for k in GRID[0]}
    return best, tab


def predictors(s):
    st_rate = D.FEATURE_NAMES.index("st_rate")
    elog = M.fit_logistic(s.Xtr, s.ytr, ELEV)
    out = {
        "Constant rate": lambda X: np.full(len(X), s.p0),
        "Station rate": lambda X: M.clip(X[:, st_rate]),
        "Elevation logistic": lambda X: M.clip(elog(X)),
        "Logistic regression": lambda X, f=M.fit_logistic(s.Xtr, s.ytr): M.clip(f(X)),
        "Random forest": lambda X, f=M.fit_forest(s.Xtr, s.ytr, s.seed): M.clip(f(X)),
        "Raw GBM": lambda X: M.clip(s.hgb(X)),
        "Calibrated": lambda X: s.iso(s.hgb(X)),
    }
    return out


def prediction_table(s, preds):
    rows = []
    for name, f in preds.items():
        p = f(s.Xte)
        rows.append(dict(model=name, seed=s.seed, subset="all", n=len(s.yte), **M.scores(s.yte, p)))
    return rows


def route_all(s, preds, strategies, epsilons, deadlines):
    """Replay every bundle of the test period. One row per bundle, strategy, deadline and target."""
    cfg = s.cfg
    test = s.test
    rows = []
    t0s = np.arange(cfg["cal_end_h"], cfg["test_end_h"] - max(deadlines) + 1e-9, cfg["bundle_every_h"])
    by_sat = {k: g.sort_values("t_start") for k, g in test.groupby("norad_cat_id")}
    for sat, g in by_sat.items():
        ts, te = g.t_start.to_numpy(), g.t_end.to_numpy()
        for t0 in t0s:
            sel = (ts >= t0) & (te <= t0 + max(deadlines))
            if not sel.any():
                for d in deadlines:
                    rows.append(dict(sat=sat, t0=t0, D=d, strategy="none", n_candidates=0))
                continue
            c = g[sel]
            X = s.features(c, np.full(len(c), t0))
            P = {k: preds[k](X) for k in strategies if k in preds}
            Pcal = preds["Calibrated"](X)
            q = M.node_probs(Pcal, s.sigma)
            blk = M.block_ids(c, cfg["block_h"])
            end, y, elev = c.t_end.to_numpy(), c.y.to_numpy().astype(int), c.max_altitude.to_numpy()
            for d in deadlines:
                idx = np.flatnonzero(end <= t0 + d)
                if len(idx) == 0:
                    rows.append(dict(sat=sat, t0=t0, D=d, strategy="none", n_candidates=0))
                    continue
                e, yy, el = end[idx], y[idx], elev[idx]

                def add(name, eps, chosen, promised, feasible):
                    deliv, k, delay = R.outcome(chosen, yy, e, t0)
                    rows.append(dict(sat=sat, t0=t0, D=d, eps=eps, strategy=name, n_candidates=len(idx),
                                     delivered=deliv, contacts=k, delay_h=delay, promised=promised,
                                     feasible=feasible, blocks=len(np.unique(blk[idx][chosen]))))

                fixed = {"Earliest-1": R.select_earliest(e, 1), "Earliest-3": R.select_earliest(e, 3),
                         "Earliest-5": R.select_earliest(e, 5), "Elevation-3": R.select_elevation(el, e, 3),
                         "Elevation-5": R.select_elevation(el, e, 5), "All passes": np.arange(len(idx))}
                good = np.flatnonzero(yy == 1)
                fixed["Oracle"] = np.array([good[np.argmin(e[good])]]) if len(good) else R.select_earliest(e, 1)
                for name, chosen in fixed.items():
                    if name in strategies:
                        add(name, np.nan, chosen, np.nan, np.nan)
                for eps in epsilons:
                    for name in strategies:
                        if name == "Proposed":
                            add(name, eps, *R.select_shared_factor(q[idx], blk[idx], e, eps))
                        elif name in P:
                            add(name, eps, *R.select_independent(P[name][idx], e, eps))
    return pd.DataFrame(rows)


def cluster_ci(values, clusters, n_boot, seed):
    """Percentile bootstrap of a ratio of sums, resampling whole (satellite, day) clusters."""
    _, inv = np.unique(clusters, return_inverse=True)
    ok = ~np.isnan(values)
    s = np.bincount(inv[ok], weights=values[ok], minlength=inv.max() + 1)
    n = np.bincount(inv[ok], minlength=inv.max() + 1)
    pick = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    stat = s[pick].sum(1) / np.maximum(n[pick].sum(1), 1)
    return float(np.quantile(stat, 0.025)), float(np.quantile(stat, 0.975))


def summarise(b, cfg):
    b = b[b.strategy != "none"].copy()
    b["cluster"] = b.sat.astype(str) + "_" + (b.t0 // 24).astype(int).astype(str)
    b["gap"] = b.promised - b.delivered
    b["violation"] = np.where(b.feasible == True, 1.0 - b.delivered, np.nan)
    rows = []
    for (name, d, eps), g in b.groupby(["strategy", "D", "eps"], dropna=False):
        row = dict(strategy=name, D=d, eps=eps, n=len(g), delivery=g.delivered.mean(), contacts=g.contacts.mean(),
                   delay_h=g.delay_h.mean(), promised=g.promised.mean(), gap=g.gap.mean(),
                   feasible=g.feasible.astype(float).mean(), violation=g.violation.mean(), blocks=g.blocks.mean())
        for col in ("delivered", "gap", "violation", "contacts"):
            vals = g[col].to_numpy(dtype=float)
            if not np.all(np.isnan(vals)):
                row[col + "_lo"], row[col + "_hi"] = cluster_ci(vals, g.cluster.to_numpy(), cfg["n_boot"], 7)
        rows.append(row)
    return pd.DataFrame(rows)


def joint_check(s, preds, sizes=(1, 2, 3, 4, 6, 8), draws=20, seed=3):
    """Observed versus predicted probability that k passes of one block all fail (test period)."""
    rng = np.random.default_rng(seed)
    p = preds["Calibrated"](s.Xte)
    q = M.node_probs(p, s.sigma)
    blk = M.block_ids(s.test, s.cfg["block_h"])
    groups = [np.flatnonzero(blk == b) for b in np.unique(blk)]
    rows = []
    for k in sizes:
        obs, ind, sha = [], [], []
        for g in groups:
            if len(g) < max(sizes):
                continue
            o = i = h = 0.0
            for _ in range(draws):
                m = rng.choice(g, k, replace=False)
                o += float((s.yte[m] == 0).all())
                i += float(np.prod(1 - p[m]))
                h += float(M.WEIGHTS @ np.prod(1 - q[m], axis=0))
            obs.append(o / draws), ind.append(i / draws), sha.append(h / draws)
        rows.append(dict(k=k, blocks=len(obs), observed=np.mean(obs), independent=np.mean(ind), shared=np.mean(sha)))
    return pd.DataFrame(rows)


def main(cfg):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    log_fh = open(os.path.join(out, "run.log"), "w")
    t_start = time.time()

    def log(msg):
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line), log_fh.write(line + "\n"), log_fh.flush()

    best, grid = tune(cfg)
    grid.to_csv(os.path.join(out, "tuning.csv"), index=False)
    cfg["params"] = best
    log(f"tuned {best}")

    pred_rows, bundles, sigmas = [], [], []
    for seed in cfg["seeds"]:
        s = Setup(cfg, seed).fit()
        preds = predictors(s)
        pred_rows += prediction_table(s, preds)
        sigmas.append(dict(seed=seed, sigma=s.sigma))
        b = route_all(s, preds, STRATEGY_FIXED + STRATEGY_PROB, cfg["epsilons"], cfg["deadlines_h"])
        b["seed"] = seed
        bundles.append(b)
        if seed == cfg["seeds"][0]:
            joint_check(s, preds).to_csv(os.path.join(out, "joint_failure.csv"), index=False)
            pd.DataFrame({"y": s.yte, **{k: f(s.Xte) for k, f in preds.items()}}).to_csv(
                os.path.join(out, "test_predictions.csv.gz"), index=False)
            counts = dict(rows=len(s.df), labelled=int(s.df.y.notna().sum()), train=len(s.train), cal=len(s.cal),
                          test=len(s.test), stations=int(s.df.ground_station.nunique()), p0=s.p0,
                          test_rate=float(s.yte.mean()), status=s.df.status.value_counts().to_dict())
            json.dump(counts, open(os.path.join(out, "data_counts.json"), "w"), indent=1)
            log(f"data {counts}")
        log(f"seed {seed}: sigma {s.sigma:.3f}, bundles {len(b)}")
    pd.DataFrame(pred_rows).to_csv(os.path.join(out, "prediction.csv"), index=False)
    pd.DataFrame(sigmas).to_csv(os.path.join(out, "sigma.csv"), index=False)
    bundles = pd.concat(bundles, ignore_index=True)
    bundles.to_csv(os.path.join(out, "bundles.csv.gz"), index=False)
    # the deterministic replay is averaged over seeds before bootstrapping
    keys = ["sat", "t0", "D", "eps", "strategy"]
    mean = bundles[bundles.strategy != "none"].copy()
    mean["feasible"] = mean.feasible.astype(float)
    mean = mean.groupby(keys, dropna=False, as_index=False)[
        ["delivered", "contacts", "delay_h", "promised", "feasible", "blocks"]].mean()
    mean["feasible"] = np.where(mean.feasible.isna(), np.nan, mean.feasible >= 0.5)
    summarise(mean, cfg).to_csv(os.path.join(out, "routing_summary.csv"), index=False)
    mean.to_csv(os.path.join(out, "bundles_mean.csv.gz"), index=False)
    log("main experiment done")

    # ablations and robustness (first three seeds)
    rows, preds_abl = [], []
    variants = {"base": {}, "no history": {"drop_history": True}}
    variants.update({f"block {w} h": {"cfg": {"block_h": w}} for w in cfg["block_grid_h"]})
    variants.update({f"lag {v} h": {"cfg": {"lag_h": v}} for v in cfg["lag_grid_h"]})
    variants["waterfall label"] = {"cfg": {"label": "waterfall_status"}}
    for name, v in variants.items():
        for seed in cfg["seeds"][:3]:
            s = Setup({**cfg, **v.get("cfg", {})}, seed, drop_history=v.get("drop_history", False)).fit()
            preds = {"Calibrated": lambda X, s=s: s.iso(s.hgb(X))}
            preds_abl.append(dict(variant=name, seed=seed, sigma=s.sigma, n_test=len(s.yte),
                                  **M.scores(s.yte, preds["Calibrated"](s.Xte))))
            b = route_all(s, preds, ["Calibrated", "Proposed"], cfg["epsilons"], cfg["deadlines_h"])
            b = summarise(b, {**cfg, "n_boot": 200})
            b["variant"], b["seed"] = name, seed
            rows.append(b)
        log(f"ablation '{name}' done")
    pd.concat(rows).to_csv(os.path.join(out, "ablation_routing.csv"), index=False)
    pd.DataFrame(preds_abl).to_csv(os.path.join(out, "ablation_prediction.csv"), index=False)

    # stations never seen in training or calibration
    rows = []
    stations = np.sort(D.load(sorted(p for g in cfg["data"] for p in glob.glob(g))).ground_station.unique())
    for seed in cfg["seeds"]:
        held = set(np.random.default_rng(500 + seed).choice(stations, int(0.2 * len(stations)), replace=False))
        s = Setup(cfg, seed, held_out=held).fit()
        preds = predictors(s)
        mask = s.test.ground_station.isin(held).to_numpy()
        for name, f in preds.items():
            p = f(s.Xte)
            for subset, m in (("held-out stations", mask), ("seen stations", ~mask)):
                rows.append(dict(model=name, seed=seed, subset=subset, n=int(m.sum()), **M.scores(s.yte[m], p[m])))
    pd.DataFrame(rows).to_csv(os.path.join(out, "heldout_stations.csv"), index=False)
    log("held-out stations done")

    # selection run time against the number of candidate passes
    s = Setup(cfg, 0).fit()
    p = s.iso(s.hgb(s.Xte))
    q = M.node_probs(p, s.sigma)
    blk, end = M.block_ids(s.test, cfg["block_h"]), s.test.t_end.to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for n in (50, 100, 200, 500, 1000, 2000, 5000):
        for rep in range(30):
            i = rng.choice(len(p), n, replace=True)
            a = time.perf_counter()
            R.select_independent(p[i], end[i], 0.01)
            b_ = time.perf_counter()
            R.select_shared_factor(q[i], blk[i], end[i], 0.01)
            c = time.perf_counter()
            rows.append(dict(n=n, rep=rep, independent_ms=1e3 * (b_ - a), shared_ms=1e3 * (c - b_)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "runtime.csv"), index=False)
    log("runtime done")
    json.dump(cfg, open(os.path.join(out, "config_used.json"), "w"), indent=1)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
