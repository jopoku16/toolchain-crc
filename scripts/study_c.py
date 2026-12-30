"""Study C: recorded language-model agent runs from tau2-bench (design record, Amendment 1, A5).

The files are read as plain JSON. Nothing in them is executed and no model is called."""
import glob
import json
import os
import re
import numpy as np
from core import Logistic, auc, crc_threshold, rng_for, weighted_thresholds
from rules import (clopper_pearson, fdp, fit_grid, hp_k, kth_failed, score_sdr, task_crc_threshold,
                   task_hp_threshold, tie_share)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "tau2")
AGENTS = {"claude-3-7-sonnet": "claude-3-7-sonnet", "gpt-4.1": "gpt-4.1-2025", "gpt-4.1-mini": "gpt-4.1-mini",
          "o4-mini": "o4-mini"}
DOMAINS = ["airline", "retail"]
SIGNALS = ["messages", "tool calls", "repeated calls", "state changes", "tokens", "tool errors", "transfer",
           "last length", "last apology", "last call changes state"]
FINAL = [7, 8, 9]
SCORES = ["random", "final", "whole"]
ALPHAS, BETAS = [0.10, 0.20], [0.10, 0.20, 0.30]
SIZES = {"retail": (38, 38, 38), "airline": (17, 17, 16)}
CROSS = {"retail": (57, 57), "airline": (25, 25)}
CHANGE = ("update_", "cancel_", "book_", "send_", "modify_", "return_", "exchange_")
SORRY = re.compile(r"sorry|apolog|unfortunately|unable|cannot|can't|not able")
RULES = ([f"{r}-{s}-{a:g}" for r in ("run", "task", "hprun", "hptask") for s in SCORES for a in ALPHAS]
         + [f"{r}-{b:g}" for r in ("score", "one", "cp") for b in BETAS])
SHIFT = [f"{m}-{a:g}" for m in ("random", "final", "whole", "weighted", "recal") for a in ALPHAS]
COST_G, COST_DRAWS = [20, 40, 80], 20
_C = {}


def signals(messages):
    """Ten signals from agent messages and tool replies. Nothing written by the user simulator is used."""
    calls, words, sorry, n_msg, tokens, errors = [], 0, 0, 0, 0, 0
    for m in messages:
        if m["role"] == "tool":
            errors += bool(m["error"])
        elif m["role"] == "assistant":
            n_msg += 1
            tokens += (m["usage"] or {}).get("completion_tokens", 0)
            calls += [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in m["tool_calls"] or []]
            if (m["content"] or "").strip():
                t = m["content"].lower().replace("\u2019", "'")
                words, sorry = len(t.split()), int(bool(SORRY.search(t)))
    change = [n.startswith(CHANGE) for n, _ in calls]
    return [np.log1p(n_msg), np.log1p(len(calls)), np.log1p(len(calls) - len(set(calls))), np.log1p(sum(change)),
            np.log1p(tokens), errors, int(any(n == "transfer_to_human_agents" for n, _ in calls)),
            np.log1p(words), sorry, int(bool(change) and change[-1])]


def load():
    """x[domain, agent]: tasks x 4 runs x 10 signals; y: tasks x 4 failure labels."""
    if _C:
        return _C
    for dom in DOMAINS:
        ids = None
        for ag, tag in AGENTS.items():
            path = [p for p in glob.glob(os.path.join(DATA, "*.json"))
                    if os.path.basename(p).startswith(tag) and f"_{dom}_" in os.path.basename(p)]
            if ag == "gpt-4.1":
                path = [p for p in path if "mini-2025-04-14_" + dom not in os.path.basename(p)]
            assert len(path) == 1, (ag, dom, path)
            sims = json.load(open(path[0], encoding="utf-8"))["simulations"]
            names = sorted({str(s["task_id"]) for s in sims}, key=int)
            assert ids is None or names == ids
            ids = names
            x, y = [[] for _ in ids], [[] for _ in ids]
            for s in sorted(sims, key=lambda s: (int(s["task_id"]), s["trial"])):
                t = ids.index(str(s["task_id"]))
                x[t].append(signals(s["messages"]))
                y[t].append(int(s["reward_info"]["reward"] < 1))        # label: the only use of the outcome
            _C[dom, ag] = np.array(x, float), np.array(y)
    return _C


def flat(v, t):
    x, y = v[0][t], v[1][t]
    return x.reshape(-1, x.shape[-1]), y.reshape(-1), np.repeat(np.arange(len(t)), y.shape[1])


class Fit:
    def __init__(self, x, y):
        self.f, self.w = Logistic(x[:, FINAL], y), Logistic(x, y)

    def score(self, x, rng):
        # rounding makes runs with equal signals exactly tied on every machine
        return {"random": rng.random(len(x)), "final": np.round(self.f.prob(x[:, FINAL]), 12),
                "whole": np.round(self.w.prob(x), 12)}


def crc_rules(s, y, task):
    """The four thresholds for each alpha: run CRC, task CRC, high-probability run, high-probability task."""
    o = np.empty((4, len(ALPHAS)))
    for j, a in enumerate(ALPHAS):
        o[:, j] = [crc_threshold(s, y, a), task_crc_threshold(s, y, task, a), kth_failed(s, y, hp_k(len(y), a)),
                   task_hp_threshold(s, y, task, a)]
    return o


def counts(acc, y, task, ids, n_task):
    """Accepted failures and accepted runs by task."""
    o = np.zeros((2, n_task), np.int16)
    np.add.at(o[0], ids[task], acc & (y == 1))
    np.add.at(o[1], ids[task], acc)
    return o


def one_split(args):
    di, ai, rep = args
    dom, ag = DOMAINS[di], list(AGENTS)[ai]
    v = load()[dom, ag]
    n_task, rng = len(v[1]), rng_for(8, di, ai, rep)
    a, b, c = SIZES[dom]
    p = rng.permutation(n_task)
    tf, tc, tt = p[:a], p[a:a + b], p[a + b:a + b + c]
    (xf, yf, _), (xc, yc, gc), (xt, yt, gt) = flat(v, tf), flat(v, tc), flat(v, tt)
    m = Fit(xf, yf)
    sc, st = m.score(xc, rng), m.score(xt, rng)
    acc = {}
    for s in SCORES:
        lam = crc_rules(sc[s], yc, gc)
        for r, row in zip(("run", "task", "hprun", "hptask"), lam):
            for al, l in zip(ALPHAS, row):
                acc[f"{r}-{s}-{al:g}"] = st[s] < l
    grid = fit_grid(m.score(xf, rng)["whole"])
    c1 = np.arange(b) * 4 + rng.integers(4, size=b)                 # one random run for each task
    t1 = np.arange(c) * 4 + rng.integers(4, size=c)
    prop = np.empty((2, len(BETAS)))
    for j, be in enumerate(BETAS):
        acc[f"score-{be:g}"] = score_sdr(sc["whole"], yc, st["whole"], be)
        acc[f"cp-{be:g}"] = st["whole"] <= clopper_pearson(sc["whole"], yc, grid, be)
        o = np.zeros(len(yt), bool)
        o[t1] = score_sdr(sc["whole"][c1], yc[c1], st["whole"][t1], be)
        acc[f"one-{be:g}"] = o
        prop[:, j] = fdp(acc[f"score-{be:g}"], yt), fdp(o, yt)
    cl = np.stack([counts(acc[r], yt, gt, tt, n_task) for r in RULES])
    seen = np.zeros((2, n_task), np.int16)
    seen[0, tt] = 4
    seen[1, tt] = v[1][tt].sum(1)
    aucs = [auc(st[s], yt) for s in SCORES]
    single = [auc(xt[:, j], yt) for j in range(len(SIGNALS))]
    ties = [tie_share(sc[s], yc) for s in SCORES]
    # split by run instead of by task, same sizes
    x, y, _ = flat(v, np.arange(n_task))
    p = rng.permutation(len(y))
    i, j, k = p[:4 * a], p[4 * a:4 * (a + b)], p[4 * (a + b):4 * (a + b + c)]
    m = Fit(x[i], y[i])
    sc, st = m.score(x[j], rng), m.score(x[k], rng)
    byrun = []
    for s in SCORES:
        byrun.append([auc(st[s], y[k])])
        for al in ALPHAS:
            q = st[s] < crc_threshold(sc[s], y[j], al)
            byrun[-1] += [np.mean(q & (y[k] == 1)), q.mean()]
    return cl, seen, np.array(aucs + single), prop, np.array(ties), np.array(byrun)


def one_cost(args):
    """Realised rates in a fixed population of tasks when calibration tasks are drawn from it."""
    di, ai, rep = args
    v = load()[DOMAINS[di], list(AGENTS)[ai]]
    n_task, rng = len(v[1]), rng_for(9, di, ai, rep)
    p = rng.permutation(n_task)
    (xf, yf, _), (xp, yp, _) = flat(v, p[: n_task // 2]), flat(v, p[n_task // 2:])
    m = Fit(xf, yf)
    sp, grid, n_pop = m.score(xp, rng)["whole"], fit_grid(m.score(xf, rng)["whole"]), n_task - n_task // 2
    out = np.empty((len(COST_G), COST_DRAWS, 4 * len(ALPHAS) + 1, 2))
    for i, G in enumerate(COST_G):
        for d in range(COST_DRAWS):
            t = rng.integers(n_pop, size=G)
            r = (t[:, None] * 4 + np.arange(4)).ravel()
            s, y = sp[r], yp[r]
            acc = [sp < l for l in crc_rules(s, y, np.repeat(np.arange(G), 4)).ravel()]
            acc.append(sp <= clopper_pearson(s, y, grid, 0.20))
            out[i, d] = [[np.mean(a & (yp == 1)), a.mean()] for a in acc]
    return out


def shift_rules(m, fit, cal, batch, recal, test, n_task, rng):
    """fit, cal: source runs; batch: unlabelled target signals; recal, test: target runs (x, y, task, ids)."""
    sc, st, sr = m.score(cal[0], rng), m.score(test[0], rng), m.score(recal[0], rng)
    clf = Logistic(np.vstack([fit[0], batch]), np.r_[np.zeros(len(fit[0])), np.ones(len(batch))])
    adj = np.log(len(fit[0]) / len(batch))
    w, wt = np.exp(clf.linear(cal[0]) + adj), np.exp(clf.linear(test[0]) + adj)
    acc = []
    for s in SCORES:
        acc += [st[s] < task_crc_threshold(sc[s], cal[1], cal[2], a) for a in ALPHAS]
    acc += [st["whole"] < weighted_thresholds(sc["whole"], cal[1], w, wt, a) for a in ALPHAS]
    acc += [st["whole"] < task_crc_threshold(sr["whole"], recal[1], recal[2], a) for a in ALPHAS]
    cl = np.stack([counts(q, test[1], test[2], test[3], n_task) for q in acc])
    seen = np.zeros((2, n_task), np.int16)
    np.add.at(seen[0], test[3][test[2]], 1)
    np.add.at(seen[1], test[3][test[2]], test[1])
    return cl, seen, np.array([auc(st[s], test[1]) for s in SCORES] + [w.sum() ** 2 / (w ** 2).sum()])


PAIRS = [(i, j) for i in range(4) for j in range(4) if i != j]


def one_agents(args):
    pi, rep = args
    a, b = (list(AGENTS)[i] for i in PAIRS[pi])
    d, rng = load(), rng_for(10, 0, pi, rep)
    p = rng.permutation(114)
    tf, tc, tt = p[:38], p[38:76], p[76:]
    A, B = d["retail", a], d["retail", b]
    fit = flat(A, tf)
    return shift_rules(Fit(fit[0], fit[1]), fit, flat(A, tc), flat(B, tf)[0], flat(B, tc), (*flat(B, tt), tt), 114, rng)


def one_domains(args):
    si, ai, rep = args
    src, tgt = DOMAINS[si], DOMAINS[1 - si]
    d, rng, ag = load(), rng_for(11, si, ai, rep), list(AGENTS)[ai]
    A, B = d[src, ag], d[tgt, ag]
    p, q = rng.permutation(len(A[1])), rng.permutation(len(B[1]))
    (a, b), (r, _) = CROSS[src], CROSS[tgt]
    fit, rec = flat(A, p[:a]), flat(B, q[:r])
    return shift_rules(Fit(fit[0], fit[1]), fit, flat(A, p[a:a + b]), rec[0], rec, (*flat(B, q[r:]), q[r:]), len(q), rng)


# Exploratory: signals standardised within each agent or domain (design record, Amendment 3)
SCALING = ["raw", "no tokens", "scaled tokens", "all scaled"]
TOKENS = SIGNALS.index("tokens")


def scaled(v, ref_tasks, variant):
    """Signals of one agent and domain, standardised by its runs on ref_tasks. No label is read."""
    x = v[0].copy()
    if variant == "no tokens":
        x[..., TOKENS] = 0.0
    elif variant != "raw":
        cols = [TOKENS] if variant == "scaled tokens" else list(range(x.shape[-1]))
        ref = v[0][ref_tasks].reshape(-1, x.shape[-1])
        sd = ref.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        x[..., cols] = (x[..., cols] - ref.mean(0)[cols]) / sd[cols]
    return x, v[1]


def scaled_agents(args):
    """one_agents with rescaled signals, same seeds and splits."""
    pi, vi, rep = args
    a, b = (list(AGENTS)[i] for i in PAIRS[pi])
    d, rng = load(), rng_for(10, 0, pi, rep)
    p = rng.permutation(114)
    tf, tc, tt = p[:38], p[38:76], p[76:]
    A, B = scaled(d["retail", a], tf, SCALING[vi]), scaled(d["retail", b], tf, SCALING[vi])
    fit = flat(A, tf)
    return shift_rules(Fit(fit[0], fit[1]), fit, flat(A, tc), flat(B, tf)[0], flat(B, tc), (*flat(B, tt), tt), 114, rng)


def scaled_domains(args):
    """one_domains with rescaled signals, same seeds and splits. The recalibration tasks set the target's scale."""
    si, ai, vi, rep = args
    src, tgt = DOMAINS[si], DOMAINS[1 - si]
    d, rng, ag = load(), rng_for(11, si, ai, rep), list(AGENTS)[ai]
    p, q = rng.permutation(len(d[src, ag][1])), rng.permutation(len(d[tgt, ag][1]))
    (a, b), (r, _) = CROSS[src], CROSS[tgt]
    A, B = scaled(d[src, ag], p[:a], SCALING[vi]), scaled(d[tgt, ag], q[:r], SCALING[vi])
    fit, rec = flat(A, p[:a]), flat(B, q[:r])
    return shift_rules(Fit(fit[0], fit[1]), fit, flat(A, p[a:a + b]), rec[0], rec, (*flat(B, q[r:]), q[r:]), len(q), rng)
