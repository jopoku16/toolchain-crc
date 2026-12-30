"""Checks of the implementation. Uses the debugging seed block 99. The timing line for the second
part of study A runs its first repetition and prints no result."""
import time
import numpy as np
from core import Logistic, crc_threshold, rng_for, weighted_thresholds
import study_a
import study_b
import rules


def brute(s, y, w, wt, alpha, x):
    """Accept decision from the definition: is there a feasible lambda above x?"""
    cand = np.r_[np.sort(s), np.inf]
    ok = [l for l in cand if (w[(y == 1) & (s < l)].sum() + wt) / (w.sum() + wt) <= alpha + 1e-12]
    return bool(ok) and x < max(ok)


def main():
    g = rng_for(99, 1)
    for _ in range(400):
        n = g.integers(5, 60)
        s = np.round(g.random(n), 1 if g.random() < .5 else 8)          # half the cases have ties
        y = (g.random(n) < .4).astype(int)
        al = g.choice([.02, .1, .3])
        x = np.round(g.random(), 2)
        w, wt = np.exp(g.normal(size=n)), np.exp(g.normal(size=5))
        lam = weighted_thresholds(s, y, w, wt, al)
        for j in range(5):
            assert (x < lam[j]) == brute(s, y, w, wt[j], al, x)
        assert (x < crc_threshold(s, y, al)) == brute(s, y, np.ones(n), 1.0, al, x)
    print("threshold rules match the definition by brute force: 400 cases")

    # task-level CRC against its definition; unequal numbers of runs, half the cases with ties
    for _ in range(300):
        G = int(g.integers(4, 25))
        t = np.repeat(np.arange(G), g.integers(1, 6, size=G))
        s = np.round(g.random(len(t)), 1 if g.random() < .5 else 8)
        y, al = (g.random(len(t)) < .4).astype(int), g.choice([.1, .2, .4])
        lam = rules.task_crc_threshold(s, y, t, al)
        loss = lambda l: (1 + sum(np.mean((y[t == q] == 1) & (s[t == q] < l)) for q in range(G))) / (G + 1)
        for x in np.round(g.random(5), 2):
            cand = [l for l in np.r_[np.sort(s), np.inf] if loss(l) <= al + 1e-9]
            assert (x < lam) == (bool(cand) and x < max(cand))
    # binary SCoRE for selective risk: e-values (5.1) with e-BH against Benjamini-Hochberg on p-values
    def evalues(sc, yc, st, b):
        n, m, M, out = len(sc), len(st), np.unique(np.r_[sc, st]), []
        for j in range(m):
            num = np.array([1.0 * (st[j] <= u) + yc[sc <= u].sum() for u in M])          # risk value 1
            den = np.array([1 + (np.delete(st, j) <= u).sum() for u in M])
            ok = np.flatnonzero(num / den * m / (n + 1) <= b + 1e-12)
            if len(ok) == 0 or st[j] > M[ok[-1]]:
                out.append(0.0)
            else:
                out.append((n + 1) / num[ok[-1]])
        e = np.array(out)
        top = np.sort(e)[::-1]
        hit = np.flatnonzero(top >= m / (b * np.arange(1, m + 1)) - 1e-9)
        return e >= top[hit[-1]] if len(hit) else np.zeros(m, bool)
    n_any = 0
    for _ in range(600):
        n, m = int(g.integers(5, 60)), int(g.integers(1, 15))
        r = 1 if g.random() < .5 else 8
        sc, st = np.round(g.random(n), r), np.round(g.random(m) ** 2, r)
        yc, b = (g.random(n) < sc).astype(int), g.choice([.05, .1, .2, .3])
        p = rules.score_sdr(sc, yc, st, b)
        assert np.array_equal(p, evalues(sc, yc, st, b))
        n_any += p.any()
        one = rules.score_sdr(sc, yc, st[:1], b)
        assert one[0] == (st[0] < crc_threshold(sc, yc, b))                               # batch of one: the gate
    print("task-level CRC: 300 cases; SCoRE e-values = BH on p-values: 600 cases,", n_any, "with acceptances; batch of one = gate")

    # exact joint rate E[min(k,M)]/(n+1) for a small n where k > M often
    n, al, hit, ex = 20, .3, 0, 0
    R = 200000
    s, y = g.random((R, n + 1)), g.random((R, n + 1)) < .3
    for i in range(R):
        lam = crc_threshold(s[i, :n], y[i, :n].astype(int), al)
        hit += y[i, n] and s[i, n] < lam
        ex += min(int(al * (n + 1)), y[i].sum())
    print(f"exact formula {ex/R/(n+1):.4f} simulated {hit/R:.4f} (SE {np.sqrt(hit/R*(1-hit/R)/R):.4f})")

    # generator: base rates, covariate shift keeps P(Y|X), hidden shift keeps law of X
    c = lambda k, w="upstream": (k, w, 1.0)
    a = study_a.generate(rng_for(99, 2), 400000, "primary")
    o = study_a.generate(rng_for(99, 3), 400000, "primary", c("observable"))
    h = study_a.generate(rng_for(99, 4), 400000, "primary", c("hidden"))
    f = study_a.generate(rng_for(99, 5), 400000, "primary", c("degraded"))
    print("step rates none", [round(v.mean(), 3) for v in a["y"].values()], "degraded", [round(v.mean(), 3) for v in f["y"].values()])
    X = lambda t: np.column_stack(list(t["x"].values()))
    bx = lambda t: np.all(np.abs(X(t) - [.8, .8, 0]) < .35, axis=1)
    print("P(fail | X in box): none %.3f observable %.3f hidden %.3f" % tuple(t["run"][bx(t)].mean() for t in (a, o, h)))
    print("mean X hidden", X(h).mean(0).round(3), "observable", X(o).mean(0).round(3))
    print("cov X observable - none", np.abs(np.cov(X(o).T) - np.cov(X(a).T)).max().round(3))
    from sklearn.linear_model import LogisticRegression
    xs, yy = X(a)[:1000], a["run"][:1000]
    z = (xs - xs.mean(0)) / xs.std(0)
    ref = LogisticRegression(C=1.0, tol=1e-10).fit(z, yy)
    print("logistic vs scikit-learn C=1, max coefficient gap", np.abs(ref.coef_[0] - Logistic(xs, yy).b[1:]).max())
    t = time.time(); study_a.one_rep((99, 0, 0)); print("study A primary rep seconds", round(time.time() - t, 2))
    t = time.time(); study_a.one_sweep((99, 0)); print("sweep rep seconds", round(time.time() - t, 2))
    import study_a2, study_c
    t = time.time(); study_a2.one_rules((0, 0)); print("study A second part, first repetition, seconds", round(time.time() - t, 2))
    t = time.time(); study_c.load(); print("agent logs load seconds", round(time.time() - t, 1), {k: v[1].shape for k, v in study_c.load().items()})
    t = time.time(); d = study_b.load(); print("load seconds", round(time.time() - t, 1), len(d["qs"]), "questions", len(d["p_art"]), "passages", d["n_art"], "articles")
    t = time.time(); r = study_b.one_split((99, 0, "squad")); print("study B split seconds", round(time.time() - t, 1))
    print("study B base and step failure rates (debug split)", r[1][:, [0, 4, 5]].round(3).tolist())


if __name__ == "__main__":
    main()
