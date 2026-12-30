"""Rules added by Amendment 1: high-probability gate, task-level CRC, and published rules
that target the failure rate among accepted runs."""
import numpy as np
from scipy.stats import beta as beta_law, binom
from core import weighted_thresholds

DELTA = 0.10                                   # confidence parameter
BETAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # targets for P(fail | accept)


def usual_k(n, alpha):
    return int(np.floor(alpha * (n + 1) + 1e-9))


def hp_k(n, alpha, delta=DELTA):
    """Largest k with P(Beta(k, n+1-k) > alpha) = P(Bin(n, alpha) <= k-1) <= delta; 0 if none."""
    return int(np.sum(binom.cdf(np.arange(n), n, alpha) <= delta))


def kth_failed(s, y, k):
    """k-th smallest failed score; accept nothing if k = 0, everything if fewer than k failed."""
    if k == 0:
        return -np.inf
    f = np.sort(s[y == 1])
    return np.inf if len(f) < k else f[k - 1]


def task_crc_threshold(s, y, task, alpha):
    """CRC with tasks as units and loss = share of the task's runs that are accepted and failed."""
    _, inv, m = np.unique(task, return_inverse=True, return_counts=True)
    return weighted_thresholds(s, y, 1.0 / m[inv], np.ones(1), alpha)[0]


def task_hp_threshold(s, y, task, alpha, delta=DELTA):
    """High-probability gate on tasks. Task score: smallest failed score, or none."""
    ids, inv = np.unique(task, return_inverse=True)
    u = np.full(len(ids), np.inf)
    np.minimum.at(u, inv[y == 1], s[y == 1])
    k = hp_k(len(ids), alpha, delta)
    return -np.inf if k == 0 else np.sort(u)[k - 1]


def score_sdr(s_cal, y_cal, s_test, beta):
    """SCoRE for selective risk, binary risk, gamma = beta: Benjamini-Hochberg on conformal p-values."""
    f = np.sort(s_cal[y_cal == 1])
    p = (1 + np.searchsorted(f, s_test, side="right")) / (len(s_cal) + 1)
    o = np.sort(p)
    m = len(p)
    ok = np.flatnonzero(o <= beta * np.arange(1, m + 1) / m + 1e-12)
    return p <= o[ok[-1]] if len(ok) else np.zeros(m, bool)


def fit_grid(s_fit):
    return np.quantile(s_fit, np.arange(1, 21) / 20)


def _counts(s, y, grid):
    a = np.searchsorted(np.sort(s), grid, side="right")
    f = np.searchsorted(np.sort(s[y == 1]), grid, side="right")
    return a, f


def clopper_pearson(s, y, grid, beta, delta=DELTA):
    """Largest grid threshold t whose upper bound for P(fail | S <= t) is at most beta."""
    a, f = _counts(s, y, grid)
    ub = np.where(f < a, beta_law.ppf(1 - delta / len(grid), f + 1, np.maximum(a - f, 1)), 1.0)
    ok = np.flatnonzero(ub <= beta)
    return grid[ok[-1]] if len(ok) else -np.inf


def scrc_i(s, y, grid, beta, delta=DELTA):
    """Feasibility condition of SCRC-I applied to the acceptance threshold alone."""
    n = len(s)
    a, f = _counts(s, y, grid)
    low = np.maximum(a / n - np.sqrt(np.log(4 / delta) / (2 * n)), 0)
    ok = np.flatnonzero((f / n + np.sqrt(np.log(4 * len(grid) / delta) / (2 * n)) <= beta * low) & (low > 0))
    return grid[ok[-1]] if len(ok) else -np.inf


def tie_share(s, y):
    """Share of failed runs tied with another failed run."""
    f = s[y == 1]
    if len(f) == 0:
        return 0.0
    _, inv, c = np.unique(f, return_inverse=True, return_counts=True)
    return float(np.mean(c[inv] > 1))


def fdp(acc, y):
    return float(np.sum(acc & (y == 1)) / max(acc.sum(), 1))
