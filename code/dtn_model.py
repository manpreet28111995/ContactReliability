
"""Contact success predictors, isotonic calibration and the shared-factor dependence model."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dtn_data as D

EPS = 0.01  # probabilities are kept inside [EPS, 1 - EPS]
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def clip(p):
    return np.clip(p, EPS, 1.0 - EPS)


def fit_hgb(X, y, params, seed):
    cat = [D.FEATURE_NAMES.index(c) for c in D.CATEG]
    Xc = X.copy()
    Xc[:, cat] = np.where(Xc[:, cat] < 0, np.nan, Xc[:, cat])
    model = HistGradientBoostingClassifier(categorical_features=cat, early_stopping=False, random_state=seed,
                                           max_features=0.8, **params).fit(Xc, y)

    def predict(Z):
        Zc = Z.copy()
        Zc[:, cat] = np.where(Zc[:, cat] < 0, np.nan, Zc[:, cat])
        return model.predict_proba(Zc)[:, 1]
    return predict


def fit_logistic(X, y, idx=None):
    idx = list(range(X.shape[1])) if idx is None else idx
    m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                      LogisticRegression(max_iter=5000)).fit(X[:, idx], y)
    return lambda Z: m.predict_proba(Z[:, idx])[:, 1]


def fit_forest(X, y, seed):
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=seed).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_isotonic(p_cal, y_cal):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_cal, y_cal)
    return lambda p: clip(iso.predict(p))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[k == b].mean() - p[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any()))


def scores(y, p):
    p = clip(p)
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p),
            "auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5}


def node_probs(p, sigma):
    """Conditional success probabilities at the quadrature nodes, preserving each marginal p.

    q_k(c) = expit(a_c + sigma * z_k) with a_c solving sum_k w_k q_k(c) = p_c. Returns an (n, Q) array.
    """
    p = np.asarray(p, dtype=float)
    if sigma <= 0:
        return np.repeat(p[:, None], len(NODES), axis=1)
    a_grid = np.linspace(-40, 40, 4001)
    marg = expit(a_grid[:, None] + sigma * NODES[None, :]) @ WEIGHTS
    a = np.interp(p, marg, a_grid)
    return expit(a[:, None] + sigma * NODES[None, :])


def block_loglik(p, y, block, sigma):
    """Log likelihood of observed outcomes when contacts of one block share a latent factor."""
    q = np.clip(node_probs(p, sigma), 1e-9, 1 - 1e-9)
    ll = y[:, None] * np.log(q) + (1 - y[:, None]) * np.log1p(-q)
    _, inv = np.unique(block, return_inverse=True)
    tot = np.zeros((inv.max() + 1, len(NODES)))
    np.add.at(tot, inv, ll)
    return float(logsumexp(tot, b=WEIGHTS[None, :], axis=1).sum())


def fit_sigma(p, y, block, upper=8.0):
    res = minimize_scalar(lambda s: -block_loglik(p, y, block, s), bounds=(0.0, upper), method="bounded",
                          options={"xatol": 1e-3})
    if block_loglik(p, y, block, 0.0) >= -res.fun:
        return 0.0
    return float(res.x)


def block_ids(df, width_h):
    """Integer id of the (satellite, time window) block of every contact."""
    mid = 0.5 * (df.t_start.to_numpy() + df.t_end.to_numpy())
    return df.norad_cat_id.to_numpy().astype(np.int64) * 100000 + np.floor(mid / width_h).astype(np.int64)
