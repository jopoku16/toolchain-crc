"""Shared pieces: logistic fits, the split CRC rule, the weighted rule, metrics."""
import numpy as np

RIDGE = 1.0          # the only tuning constant of the scores and of the joint-rate gates (design record, section 4)
ALPHA = 0.10
ROOT_SEED = 20261228
METHODS = ["random", "final", "retrieval", "noisyor", "max", "pooled",
           "weighted", "recal", "finallabel"]
SCORES = ["random", "final", "retrieval", "noisyor", "max", "pooled"]
COVER = np.arange(5, 101, 5)      # percentages for matched acceptance


def rng_for(*key):
    return np.random.default_rng(np.random.SeedSequence([ROOT_SEED, *[int(k) for k in key]]))


class Logistic:
    """Ridge logistic regression on standardised inputs, free intercept, Newton steps."""

    def __init__(self, x, y):
        x = np.asarray(x, float).reshape(len(y), -1)
        y = np.asarray(y, float)
        self.m = x.mean(0)
        s = x.std(0)
        self.s = np.where(s > 0, s, 1.0)
        z = np.column_stack([np.ones(len(y)), (x - self.m) / self.s])
        pen = np.full(z.shape[1], RIDGE)
        pen[0] = 0.0
        b = np.zeros(z.shape[1])
        for _ in range(60):
            p = 1 / (1 + np.exp(-(z @ b)))
            g = z.T @ (p - y) + pen * b
            h = (z * (p * (1 - p))[:, None]).T @ z + np.diag(pen + 1e-10)
            step = np.linalg.solve(h, g)
            b = b - np.clip(step, -5, 5)
            if np.max(np.abs(step)) < 1e-9:
                break
        else:
            raise RuntimeError("logistic fit did not converge")
        self.b = b

    def linear(self, x):
        x = np.asarray(x, float)
        x = x.reshape(len(x), -1)
        return self.b[0] + ((x - self.m) / self.s) @ self.b[1:]

    def prob(self, x):
        return 1 / (1 + np.exp(-self.linear(x)))


def crc_threshold(s, y, alpha):
    """Split CRC for the loss Y 1{S < lambda}: k-th smallest failed score."""
    n = len(s)
    k = int(np.floor(alpha * (n + 1) + 1e-9))
    if k == 0:
        return -np.inf
    f = np.sort(s[y == 1])
    return np.inf if len(f) < k else f[k - 1]


def weighted_thresholds(s, y, w, w_test, alpha):
    """Weighted CRC; one threshold for each test run."""
    f = y == 1
    o = np.argsort(s[f], kind="stable")
    sf = s[f][o]
    c = np.concatenate([[0.0], np.cumsum(w[f][o])])       # loss mass if lambda = sf[j]
    budget = alpha * (w.sum() + w_test) - w_test
    j = np.searchsorted(c, budget, side="right")          # number of feasible steps
    lam = np.concatenate([[-np.inf], sf, [np.inf]])
    return lam[j]


def auc(s, y):
    y = np.asarray(y).astype(bool)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2.0
    return (mid[inv][y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class Scorer:
    """Scores fitted on labelled fit runs. x: dict step -> signals; y: dict step -> labels.
    Steps are ordered, the first is retrieval and the last is the final answer."""

    def __init__(self, x, y, run):
        self.steps = list(x)
        self.step = {j: Logistic(x[j], y[j]) for j in self.steps}
        self.final = Logistic(x[self.steps[-1]], run)
        self.retr = Logistic(x[self.steps[0]], run)
        self.pool = Logistic(self.stack(x), run)

    def stack(self, x):
        return np.column_stack([x[j] for j in self.steps])

    def score(self, x, rng):
        p = np.column_stack([self.step[j].prob(x[j]) for j in self.steps])
        return {"random": rng.random(len(p)),
                "final": self.final.prob(x[self.steps[-1]]),
                "retrieval": self.retr.prob(x[self.steps[0]]),
                "noisyor": 1 - np.prod(1 - p, axis=1),
                "max": p.max(1),
                "pooled": self.pool.prob(self.stack(x)),
                "finallabel": p[:, -1]}


def evaluate(scorer, cal, fit_x, dep, fresh, test, alpha=ALPHA):
    """cal, fresh, test: dicts with x, s (scores), run, last (final-step label).
    dep: unlabelled deployment signals. Returns per-method arrays, extras, curves
    and the accept decisions."""
    out = np.full((len(METHODS), 4), np.nan)              # joint, accept, auc, any accepted
    acc_all = np.zeros((len(METHODS), len(test["run"])), bool)
    yt = test["run"]

    def put(name, accept, s):
        acc_all[METHODS.index(name)] = accept
        out[METHODS.index(name)] = [np.mean(accept & (yt == 1)), np.mean(accept),
                                    auc(s, yt), accept.any()]

    for m in SCORES:
        put(m, test["s"][m] < crc_threshold(cal["s"][m], cal["run"], alpha), test["s"][m])
    m = "finallabel"
    put(m, test["s"][m] < crc_threshold(cal["s"][m], cal["last"], alpha), test["s"][m])
    s = "noisyor"
    put("recal", test["s"][s] < crc_threshold(fresh["s"][s], fresh["run"], alpha), test["s"][s])

    # weighted variant: ratio from fit split against unlabelled deployment batch
    a, b = scorer.stack(fit_x), scorer.stack(dep)
    clf = Logistic(np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])
    adj = np.log(len(a) / len(b))
    w = np.exp(clf.linear(scorer.stack(cal["x"])) + adj)
    wt = np.exp(clf.linear(scorer.stack(test["x"])) + adj)
    lam = weighted_thresholds(cal["s"][s], cal["run"], w, wt, alpha)
    acc = test["s"][s] < lam
    put("weighted", acc, test["s"][s])
    n_acc = int(acc.sum())
    order = np.argsort(test["s"][s], kind="stable")
    matched = yt[order[:n_acc]].sum() / len(yt)
    same = np.zeros(len(yt), bool)                        # unweighted set of the same size
    same[order[:n_acc]] = True
    srt, f, late = test["s"][s][order], yt == 1, (yt == 1) & (test["last"] == 0)
    gate = acc_all[METHODS.index(s)]
    pair = np.array([np.mean(acc != same), np.mean(acc & ~same & f), np.mean(same & ~acc & f),
                     0 < n_acc < len(yt) and srt[n_acc - 1] == srt[n_acc],
                     *[np.mean(test["s"][m] == crc_threshold(cal["s"][m], cal["run"], alpha)) for m in ("final", s)],
                     late.mean(), np.mean(gate & late)])
    extras = [yt.mean(), w.sum() ** 2 / (w ** 2).sum(), matched, np.mean(np.isneginf(lam))]

    curve = np.empty((len(SCORES), len(COVER)))
    top = np.round(COVER / 100 * len(yt)).astype(int)
    for i, m in enumerate(SCORES):
        curve[i] = np.cumsum(yt[np.argsort(test["s"][m], kind="stable")])[top - 1] / top
    return out, np.array(extras), curve, acc_all, pair, same
