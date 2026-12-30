"""Numbers for the statements of Amendment 6: runs clustered in tasks, unlabelled runs under label shift, breakdown share.
Everything is a closed form, a numerical integral or an enumeration, except two stored acceptances of study A.
The statements are theoretical or exploratory (design record, Amendment 6).
No random numbers are drawn."""
import csv
import itertools
import math
import os
from fractions import Fraction as F
from statistics import NormalDist
import numpy as np
import study_a

ALPHA, M_RUNS, TASKS = F(1, 10), 4, {"airline": 17, "retail": 38}     # target, runs for each task, calibration tasks in study C
RATE, AUC, RISE, ERR = .26, .55, .10, .25                             # illustration of the bound for unlabelled runs
TOL = F(15, 100)                                                      # tolerance in the breakdown share


# ---------- runs clustered in tasks
def k_pooled(G, m, a):
    return math.floor(a * (m * G + 1))


def k_task(G, m, a):
    return math.floor(m * (a * (G + 1) - 1)) + 1 if a * (G + 1) >= 1 else 0


def good_runs(order, k):
    """Number of good runs when the failed run of rank r+1 belongs to task order[r]; failed scores are distinct."""
    return sum(sum(t != s for s in order[:r]) <= k - 1 for r, t in enumerate(order))


def enumerate_ends(T, m):
    """Every arrangement of failed runs over T tasks of m runs: both ends of the window are reached and never passed."""
    n = 0
    for M in range(1, T * m + 1):
        runs = [o for o in itertools.product(range(T), repeat=M) if max(o.count(t) for t in range(T)) <= m]
        for k in range(1, m * (T - 1) + 1):
            c = [good_runs(o, k) for o in runs]
            assert min(c) == min(k, M) and max(c) == min(k + m - 1, M), (T, m, M, k)
            n += len(c)
    return n


# ---------- unlabelled runs under label shift: share of the outcome variance that the score explains
def r2(f1, f0, w):
    """f1, f0: values of the two laws at the support or grid points, w: weights of the points."""
    mix = RATE * f1 + (1 - RATE) * f0
    ok = mix > 0
    eta = RATE * f1[ok] / mix[ok]
    return float((w * mix)[ok] @ (eta - RATE) ** 2) / (RATE * (1 - RATE))


def binormal(sd):
    """Success scores N(0,1), failure scores N(mu, sd^2), with mu set to give the AUC."""
    mu = NormalDist().inv_cdf(AUC) * math.hypot(1, sd)
    x = np.linspace(-14 * max(1, sd), 14 * max(1, sd), 400001)
    pdf = lambda c, s: np.exp(-((x - c) / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi))
    f1, f0, w = pdf(mu, sd), pdf(0, 1), np.full(len(x), x[1] - x[0])
    assert abs(w @ f1 - 1) < 1e-9 and abs(w @ f0 - 1) < 1e-9
    return r2(f1, f0, w)


def error_floor(N, share):
    return 1 - .5 * math.sqrt((1 + RISE ** 2 * share / (RATE * (1 - RATE))) ** N - 1)


def least_n(share):
    """Smallest N at which the bound allows an error sum of ERR."""
    n = math.ceil(math.log(1 + 4 * (1 - ERR) ** 2) / math.log1p(RISE ** 2 * share / (RATE * (1 - RATE))))
    assert error_floor(n, share) <= ERR < error_floor(n - 1, share)
    return n


# ---------- breakdown share
def base_rate(setting):
    """Failure rate of study A by integration: given the common part of the difficulties the steps are independent."""
    _, r, q = study_a.SETTINGS[setting]
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    d = math.sqrt(r) * z[:, None] + math.sqrt(1 - r) * z[None, :]
    ok = np.ones(len(z))
    for v in q:
        ok *= (1 / (1 + np.exp(study_a.intercept(v) + study_a.SLOPE * d))) @ w
    return 1 - float(w @ ok)


def main(res, NUM, T):
    f3, rows = T.f3, []

    def put(key, value, text):
        NUM[key] = text
        rows.append(dict(key=key, value=float(value)))

    for name, G in TASKS.items():
        cells = M_RUNS * (G + 1)
        for gate, k in (("run", k_pooled(G, M_RUNS, ALPHA)), ("task", k_task(G, M_RUNS, ALPHA))):
            lo, hi = F(k, cells), F(k + M_RUNS - 1, cells)
            put(f"CT/{name}/{gate}/k", k, str(k))
            put(f"CT/{name}/{gate}/lo", lo, f3(float(lo)))
            put(f"CT/{name}/{gate}/hi", hi, f3(float(hi)))
            if gate == "task":
                assert ALPHA - F(1, G + 1) < lo and hi <= ALPHA
            else:
                assert (ALPHA * (M_RUNS * G + 1)).denominator > 1 and hi < ALPHA + (1 - ALPHA) * (1 - F(1, M_RUNS)) / (G + 1)
        width = (1 - F(1, M_RUNS)) / (G + 1)
        assert hi - lo == width
        put(f"CT/{name}/G", G, str(G))
        put(f"CT/{name}/width", width, f3(float(width)))
        b = math.ceil(F(k_pooled(G, M_RUNS, ALPHA), M_RUNS))              # identical runs: at most b failed tasks are accepted
        put(f"CT/{name}/same/b", b, str(b))
        put(f"CT/{name}/same/J", F(b, G + 1), f3(b / (G + 1)))
        iid = sum(math.comb(G + 1, j) * min(b, j) for j in range(G + 2)) / 2 ** (G + 1) / (G + 1)   # each task fails with probability 1/2
        put(f"CT/{name}/iid/J", iid, f3(iid))
    n = sum(enumerate_ends(*c) for c in ((3, 2), (4, 2), (3, 3)))
    put("CT/cases", n, f"{n:,}".replace(",", "{,}"))

    for label, s in (("1", 1), ("half", .5), ("2", 2), ("4", 4)):
        put(f"DT/R2/sd{label}", binormal(s), f3(binormal(s)))
    d, one = 2 * AUC - 1, np.ones(2)                                      # two-valued scores with this AUC
    put("DT/R2/clear", r2(np.array([0, 1.]), np.array([d, 1 - d]), one), f3(r2(np.array([0, 1.]), np.array([d, 1 - d]), one)))
    put("DT/R2/flag", r2(np.array([1 - d, d]), np.array([1., 0]), one), f3(r2(np.array([1 - d, d]), np.array([1., 0]), one)))
    share, N = binormal(1), M_RUNS * TASKS["retail"]
    put("DT/N", N, str(N))
    put("DT/floor", error_floor(N, share), f"{int(error_floor(N, share) * 1000) / 1000:.3f}")  # a lower bound, rounded down
    put("DT/unlabelled", least_n(share), f"{least_n(share):,}".replace(",", "{,}"))
    put("DT/labelled", least_n(1), str(least_n(1)))
    for key, v in (("rate", RATE), ("auc", AUC), ("rise", RISE), ("err", ERR), ("split", d)):
        put(f"DT/{key}", v, f"{v:.2f}")

    J, pi = F(math.floor(ALPHA * (study_a.N_CAL + 1)), study_a.N_CAL + 1), base_rate("primary")
    S = {r["method"]: r for r in csv.DictReader(open(os.path.join(res, "study_a_summary.csv"))) if (r["setting"], r["shift"]) == ("primary", "none")}
    J = float(J)
    assert abs(pi - float(S["random"]["base"])) < .002
    put("BD/tol", TOL, f"{float(TOL):.2f}")
    put("BD/base", pi, f"{pi:.4f}")
    worst = 0
    for m in ("random", "final", "noisyor"):
        A, s = (J / pi, 0.) if m == "random" else (float(S[m]["accept"]), float(S[m]["accept_se"]))
        h = min(1, (float(TOL) - J) / (A - J))
        worst = max(worst, h * s / (A - J))
        put(f"BD/{m}", h, f3(h))
    put("BD/se", worst, f"{worst:.4f}")
    T.write_csv(os.path.join(res, "amendment6_numbers.csv"), rows)
    print("statements of Amendment 6:", {k: v for k, v in NUM.items() if k[:3] in ("CT/", "DT/", "BD/")})
