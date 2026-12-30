"""Study A: synthetic three-step runs (design record, section 6) and the two sweeps."""
import numpy as np
from core import ALPHA, SCORES, Scorer, crc_threshold, evaluate, rng_for

STEPS = ["R", "T", "F"]
SLOPE = 2.0
EVEN = (0.15, 0.15, 0.15)
SETTINGS = {"primary": (0.6, 0.3, EVEN), "weak": (0.3, 0.3, EVEN), "strong": (0.9, 0.3, EVEN),
            "indep": (0.6, 0.0, EVEN), "corr": (0.6, 0.6, EVEN),
            "finalheavy": (0.6, 0.3, (0.05, 0.05, 0.30))}
KINDS = ["observable", "partly", "hidden", "degraded"]
WHERE = {"upstream": np.array([1.0, 1.0, 0.0]), "final": np.array([0.0, 0.0, 1.0])}
N_FIT, N_CAL, N_DEP, N_FRESH, N_TEST = 1000, 500, 1000, 100, 1000
SWEEP_ALPHA = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
SWEEP_N = [50, 100, 200, 500, 1000, 2000]
SWEEP_SCORES = ["random", "final", "noisyor", "pooled"]

_z, _w = np.polynomial.hermite_e.hermegauss(80)
_w = _w / _w.sum()


def intercept(q):
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (_w / (1 + np.exp(-(mid + SLOPE * _z)))).sum() < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cells(setting):
    c = [("none", "none", 0.0)]
    for d in ([1.0, 0.5, 1.5] if setting == "primary" else [1.0]):
        c += [(k, w, d) for k in KINDS for w in WHERE]
    return c


def generate(rng, n, setting, cell=("none", "none", 0.0)):
    rho, r, q = SETTINGS[setting]
    kind, where, delta = cell
    move = delta * WHERE.get(where, np.zeros(3))
    sig = (1 - r) * np.eye(3) + r
    rj = np.full(3, rho)
    if kind == "degraded":
        rj = rho * (1 - move / 2)
    d = rng.standard_normal((n, 3)) @ np.linalg.cholesky(sig).T
    e = rng.standard_normal((n, 3))
    if kind == "partly":
        d = d + move
    x = rj * d + np.sqrt(1 - rj ** 2) * e
    if kind == "hidden":
        d = d + move
    if kind == "observable":                              # move X, redraw D from its law given X
        x = x + move
        sx = rho ** 2 * sig + (1 - rho ** 2) * np.eye(3)
        b = rho * sig @ np.linalg.inv(sx)
        v = sig - rho * b @ sig
        d = x @ b.T + rng.standard_normal((n, 3)) @ np.linalg.cholesky((v + v.T) / 2).T
    a = np.array([intercept(t) for t in q])
    y = (rng.random((n, 3)) < 1 / (1 + np.exp(-(a + SLOPE * d)))).astype(int)
    return {"x": {s: x[:, [j]] for j, s in enumerate(STEPS)},
            "y": {s: y[:, j] for j, s in enumerate(STEPS)},
            "run": y.max(1), "last": y[:, 2]}


def one_rep(args):
    block, si, rep = args
    setting = list(SETTINGS)[si]
    rng = rng_for(block, si, rep, 0)
    fit = generate(rng, N_FIT, setting)
    cal = generate(rng, N_CAL, setting)
    sc = Scorer(fit["x"], fit["y"], fit["run"])
    cal["s"] = sc.score(cal["x"], rng)
    res = []
    for ci, cell in enumerate(cells(setting)):
        g = rng_for(block, si, rep, ci + 1)
        dep = generate(g, N_DEP, setting, cell)["x"]
        fresh = generate(g, N_FRESH, setting, cell)
        test = generate(g, N_TEST, setting, cell)
        fresh["s"], test["s"] = sc.score(fresh["x"], g), sc.score(test["x"], g)
        res.append(evaluate(sc, cal, fit["x"], dep, fresh, test))
    k = int(np.floor(ALPHA * (N_CAL + 1) + 1e-9))
    m = cal["run"].sum()
    pi = res[0][1][0]
    exact = (pi * min(k, m + 1) + (1 - pi) * min(k, m)) / (N_CAL + 1)
    return [np.stack([r[i] for r in res]) for i in range(3)] + [exact, np.stack([r[4] for r in res])]


def one_sweep(args):
    block, rep = args
    rng = rng_for(block, 0, rep, 0)
    fit = generate(rng, N_FIT, "primary")
    sc = Scorer(fit["x"], fit["y"], fit["run"])
    cal = generate(rng, max(SWEEP_N), "primary")
    s_cal = sc.score(cal["x"], rng)
    tests = []
    for ci, cell in enumerate([("none", "none", 0.0), ("partly", "upstream", 1.0)]):
        g = rng_for(block, 0, rep, ci + 1)
        t = generate(g, N_TEST, "primary", cell)
        tests.append((sc.score(t["x"], g), t["run"]))

    def rates(n, alpha, t):
        s, y = tests[t]
        o = np.empty((len(SWEEP_SCORES), 2))
        for i, m in enumerate(SWEEP_SCORES):
            a = s[m] < crc_threshold(s_cal[m][:n], cal["run"][:n], alpha)
            o[i] = [np.mean(a & (y == 1)), a.mean()]
        return o

    def exact(n, alpha):
        k = int(np.floor(alpha * (n + 1) + 1e-9))
        m, pi = cal["run"][:n].sum(), tests[0][1].mean()
        return (pi * min(k, m + 1) + (1 - pi) * min(k, m)) / (n + 1)

    by_alpha = np.stack([[rates(N_CAL, a, t) for a in SWEEP_ALPHA] for t in (0, 1)])
    by_n = np.stack([rates(n, ALPHA, 0) for n in SWEEP_N])
    return (by_alpha, by_n, np.array([exact(N_CAL, a) for a in SWEEP_ALPHA]),
            np.array([exact(n, ALPHA) for n in SWEEP_N]), np.array([t[1].mean() for t in tests]))
