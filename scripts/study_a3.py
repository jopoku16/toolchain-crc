"""Study A, exploratory part (design record, Amendment 2): operating points against the best possible gates,
and two deployments with identical signals. Primary setting only."""
import numpy as np
from core import ALPHA, Logistic, crc_threshold, rng_for, weighted_thresholds
from study_a import KINDS, N_CAL, N_DEP, N_FIT, N_FRESH, SETTINGS, SLOPE, WHERE, generate, intercept
from study_a2 import fitted

REF = 20_000
CELLS = [("none", "none", 0.0)] + [(k, w, 1.0) for w in WHERE for k in KINDS]
GATES = ["random", "final", "retrieval", "noisyor", "max", "pooled", "weighted", "recal"]
AGRID = np.arange(0, 401) / 400
RHO, R, Q = SETTINGS["primary"]
SIG = (1 - R) * np.eye(3) + R
SX = RHO ** 2 * SIG + (1 - RHO ** 2) * np.eye(3)       # covariance of the signals, no shift
A0 = np.array([intercept(q) for q in Q])
_z, _w = np.polynomial.hermite_e.hermegauss(10)
_w = _w / _w.sum()


def law(cell):
    """Deployment law: mean and covariance of X, and D given X as mean m0 + B x, covariance V."""
    kind, where, delta = cell
    move = delta * WHERE.get(where, np.zeros(3))
    rj = RHO * (1 - move / 2) if kind == "degraded" else np.full(3, RHO)
    c = SIG * rj[None, :]                               # Cov(D, X)
    sx = rj[:, None] * SIG * rj[None, :] + np.diag(1 - rj ** 2)
    b = c @ np.linalg.inv(sx)
    v = SIG - b @ c.T
    mx = {"observable": move, "partly": rj * move}.get(kind, np.zeros(3))
    m0 = {"partly": move - b @ mx, "hidden": move}.get(kind, np.zeros(3))
    return mx, sx, m0, b, v


def fail_prob(mean, v):
    """P(some step fails) when D ~ N(mean, v), by a 10^3 product rule; one row of mean per run."""
    g = np.stack(np.meshgrid(_z, _z, _z, indexing="ij"), -1).reshape(-1, 3) @ np.linalg.cholesky(v + 1e-12 * np.eye(3)).T
    w = np.einsum("i,j,k->ijk", _w, _w, _w).ravel()
    f = [np.exp(SLOPE * g[:, j]) for j in range(3)]
    out = np.empty(len(mean))
    for i in range(0, len(mean), 2000):
        e, t = np.exp(A0 + SLOPE * mean[i:i + 2000]), 1.0
        for j in range(3):
            t = t * (1 + e[:, j, None] * f[j])
        out[i:i + 2000] = 1 - (1 / t) @ w
    return out


def best_curves(ci):
    """H(a): least joint rate at acceptance a for a gate that sees all signals, and for one that sees X_F only."""
    mx, sx, m0, b, v = law(CELLS[ci])
    x = mx + rng_for(13, 1, ci).standard_normal((40_000, 3)) @ np.linalg.cholesky(sx).T
    full = fail_prob(m0 + x @ b.T, v)
    xf = np.linspace(-5, 5, 801) * np.sqrt(sx[2, 2]) + mx[2]               # D given X_F
    bf = sx[:, 2] / sx[2, 2]
    vf = v + b @ (sx - np.outer(bf, sx[2])) @ b.T
    eta = fail_prob(m0 + (mx + np.outer(xf - mx[2], bf)) @ b.T, vf)
    last = np.interp(x[:, 2], xf, eta)

    def curve(e):
        c = np.concatenate([[0.0], np.cumsum(np.sort(e))]) / len(e)
        return np.interp(AGRID, np.arange(len(e) + 1) / len(e), c)
    return np.array([full.mean(), last.mean()]), np.stack([curve(full), curve(last)])


def weights(clf, a, b, x):
    return np.exp(clf.linear(x) + np.log(a / b))


def one_point(args):
    """Joint rate and acceptance of every gate on 20,000 deployment runs; volume and ranking parts."""
    ci, rep = args
    rng = rng_for(13, 0, ci, rep)
    fit, sc = fitted(rng, "primary")
    cal = generate(rng, N_CAL, "primary")
    dep = generate(rng, N_DEP, "primary", CELLS[ci])["x"]
    fresh, ref = generate(rng, N_FRESH, "primary", CELLS[ci]), generate(rng, REF, "primary", CELLS[ci])
    s, r, y = sc.score(cal["x"], rng), sc.score(ref["x"], rng), ref["run"]
    lam = {m: crc_threshold(s[m], cal["run"], ALPHA) for m in GATES[:6]}
    a, b = sc.stack(fit["x"]), sc.stack(dep)
    clf = Logistic(np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
    acc = [r[m] < lam[m] for m in GATES[:6]]
    acc.append(r["noisyor"] < weighted_thresholds(s["noisyor"], cal["run"], weights(clf, len(a), len(b), sc.stack(cal["x"])),
                                                 weights(clf, len(a), len(b), sc.stack(ref["x"])), ALPHA))
    acc.append(r["noisyor"] < crc_threshold(sc.score(fresh["x"], rng)["noisyor"], fresh["run"], ALPHA))
    out = np.array([[np.mean(q & (y == 1)), q.mean()] for q in acc])
    top = np.argsort(r["noisyor"], kind="stable")[: acc[1].sum()]          # noisy-or ranking at the final-only volume
    return out, y[top].sum() / REF


ARMS = ["observable", "partly"]
RATIO = ["none", "estimated", "true", "fresh labels"]
TWIN_TEST = 5000


def one_twin(args):
    """One draw of the signals, two laws of the failures given the signals."""
    wi, rep = args
    move = WHERE[list(WHERE)[wi]]
    rng = rng_for(14, wi, rep, 0)
    fit, sc = fitted(rng, "primary")
    cal = generate(rng, N_CAL, "primary")
    mu, L = RHO * move, np.linalg.cholesky(SX).T
    _, _, _, b, v = law(CELLS[0])
    lv = np.linalg.cholesky(v).T
    x = mu + rng.standard_normal((N_DEP + N_FRESH + TWIN_TEST, 3)) @ L
    base = x @ b.T + rng.standard_normal(x.shape) @ lv                     # D given X under the calibration law
    extra = move - mu @ b.T                                                # change of E(D | X) in the partly visible arm
    u = rng.random(x.shape)
    y = np.stack([(u < 1 / (1 + np.exp(-(A0 + SLOPE * (base + e))))).any(1).astype(int) for e in (0.0, extra)])
    asx = lambda q: {s: q[:, [j]] for j, s in enumerate("RTF")}
    dep, fr, te = np.split(x, [N_DEP, N_DEP + N_FRESH])
    yf, yt = y[:, N_DEP:N_DEP + N_FRESH], y[:, N_DEP + N_FRESH:]
    a, xc = sc.stack(fit["x"]), sc.stack(cal["x"])
    clf = Logistic(np.vstack([a, dep]), np.r_[np.zeros(len(a)), np.ones(len(dep))])
    si = np.linalg.solve(SX, mu)
    true = lambda q: np.exp(q @ si - mu @ si / 2)
    s, t, f = sc.score(cal["x"], rng), sc.score(asx(te), rng), sc.score(asx(fr), rng)
    out = np.empty((2, len(RATIO), len(ARMS), 2))                          # score x rule x arm x (joint, accept)
    for i, m in enumerate(("final", "noisyor")):
        acc = [t[m] < crc_threshold(s[m], cal["run"], ALPHA),
               t[m] < weighted_thresholds(s[m], cal["run"], weights(clf, len(a), len(dep), xc), weights(clf, len(a), len(dep), te), ALPHA),
               t[m] < weighted_thresholds(s[m], cal["run"], true(xc), true(te), ALPHA)]
        for q in range(2):
            for j, g in enumerate(acc + [t[m] < crc_threshold(f[m], yf[q], ALPHA)]):
                out[i, j, q] = [np.mean(g & (yt[q] == 1)), g.mean()]
    return out, yt.mean(1)
