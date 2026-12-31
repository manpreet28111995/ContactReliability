
"""Contact selection for one bundle: choose few passes before the deadline that meet a delivery target.

Every selector returns (chosen indices in order of choice, promised delivery probability or NaN, feasible flag).
"""
import numpy as np
from dtn_model import WEIGHTS

K_MAX = 20  # hard limit on contacts reserved for one bundle
TOL = 1e-4  # relative tolerance on the failure target (rounding and quadrature error)


def promised_independent(p):
    return 1.0 - float(np.prod(1.0 - p))


def select_independent(p, end, eps, k_max=K_MAX):
    """Highest probability first. Optimal for independent contacts (the log-failure objective is modular)."""
    order = np.lexsort((end, -p))[:k_max]
    fail = np.cumprod(1.0 - p[order])
    hit = np.nonzero(fail <= eps * (1.0 + TOL))[0]
    k = hit[0] + 1 if len(hit) else len(order)
    return order[:k], 1.0 - float(fail[k - 1]), bool(len(hit))


def joint_failure(q, block, chosen):
    """P(all chosen contacts fail): product over blocks of the node-averaged conditional failure products."""
    fail = 1.0
    for b in np.unique(block[chosen]):
        members = chosen[block[chosen] == b]
        fail *= float(WEIGHTS @ np.prod(1.0 - q[members], axis=0))
    return fail


def select_shared_factor(q, block, end, eps, k_max=K_MAX):
    """Greedy maximisation of F(S) = -log P(all contacts in S fail), a monotone submodular function."""
    n = len(end)
    ub, inv = np.unique(block, return_inverse=True)
    state = np.ones((len(ub), q.shape[1]))          # conditional failure product per block and node
    logfail = np.zeros(len(ub))                     # log of the block failure probability
    free = np.ones(n, dtype=bool)
    target, total, chosen = np.log(eps * (1.0 + TOL)), 0.0, []
    fail_c = 1.0 - q
    while len(chosen) < min(k_max, n):
        new = np.log(np.maximum((state[inv] * fail_c) @ WEIGHTS, 1e-300))
        gain = np.where(free, logfail[inv] - new, -np.inf)
        best = np.flatnonzero(gain >= gain.max() - 1e-12)
        c = best[np.argmin(end[best])]
        b = inv[c]
        state[b] *= fail_c[c]
        total += new[c] - logfail[b]
        logfail[b] = new[c]
        free[c] = False
        chosen.append(c)
        if total <= target:
            break
    return np.array(chosen), 1.0 - float(np.exp(total)), bool(total <= target)


def select_earliest(end, k):
    return np.argsort(end, kind="stable")[:k]


def select_elevation(elev, end, k):
    return np.lexsort((end, -elev))[:k]


def outcome(chosen, y, end, t0):
    """(delivered, contacts used, delay in hours to the first successful chosen contact)."""
    ok = chosen[y[chosen] == 1]
    return (1.0 if len(ok) else 0.0), len(chosen), (float(end[ok].min() - t0) if len(ok) else np.nan)
