"""Study B: scripted TF-IDF retrieval and sentence selection on question answering text
(design record, section 7 and Amendment 1, A4). Corpora: SQuAD 1.1 and Natural Questions (MRQA format)."""
import gzip
import json
import os
import re
import string
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from core import ALPHA, Scorer, crc_threshold, evaluate, rng_for
from rules import (BETAS, clopper_pearson, fdp, fit_grid, hp_k, kth_failed, score_sdr, scrc_i, tie_share)

HERE = os.path.dirname(os.path.abspath(__file__))
SQUAD = os.path.join(HERE, "..", "data", "squad", "dev-v1.1.json")
NQ = os.path.join(HERE, "..", "data", "nq", "NaturalQuestionsShort.dev.jsonl.gz")
CONDITIONS = ["none", "stale", "dropped", "topic", "growth"]
CONDS = {"squad": CONDITIONS, "nq": ["none", "stale", "dropped", "growth"]}
BUDGET = [25, 50, 100, 200, 400]
ERRORS = [0.05, 0.10, 0.20]
GRID = np.arange(1, 61) / 200
EXT = (["hp-final", "hp-noisyor", "refuse", "matched"] + [f"{r}-{b:g}" for r in ("score", "cp", "scrc") for b in BETAS]
       + [f"err-{t}-{e:g}-{m}" for t in ("missed", "false", "both") for e in ERRORS for m in ("final", "noisyor")]
       + [f"budget-{m}" for m in BUDGET])
N_FIT, N_CAL, N_DEP, N_FRESH, N_TEST = 1500, 500, 1000, 100, 1000
SRC, TGT = N_FIT + N_CAL, N_DEP + N_FRESH + N_TEST
WORD = re.compile(r"[a-z0-9]+")
_D = {}


def norm(t):
    t = "".join(ch for ch in t.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split())


def read_corpus(corpus):
    """List of clusters; SQuAD: articles, Natural Questions: passages (no titles are given)."""
    if corpus == "squad":
        return json.load(open(SQUAD, encoding="utf-8"))["data"]
    out, index = [], {}
    with gzip.open(NQ, "rt", encoding="utf-8") as f:
        next(f)                                                     # header line
        for line in f:
            r = json.loads(line)
            c = " ".join(re.sub(r"<[^<> ]*>", " ", r["context"]).split())
            if c not in index:
                index[c] = len(out)
                out.append({"paragraphs": [{"context": c, "qas": []}]})
            out[index[c]]["paragraphs"][0]["qas"] += [
                {"question": q["question"], "answers": [{"text": a} for a in q["answers"]]} for q in r["qas"]]
    return out


def load(corpus="squad"):
    if corpus in _D:
        return _D[corpus]
    raw = read_corpus(corpus)
    passages, index, p_art, qs, q_p, q_art, ans = [], {}, [], [], [], [], []
    for a, art in enumerate(raw):
        for par in art["paragraphs"]:
            c = par["context"]
            if c not in index:
                index[c] = len(passages)
                passages.append(c)
                p_art.append(a)
            for q in par["qas"]:
                qs.append(WORD.findall(q["question"].lower()))
                q_p.append(index[c])
                q_art.append(a)
                ans.append({norm(t["text"]) for t in q["answers"]} - {""})
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", sublinear_tf=True).fit(passages)
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    sents = []
    for p in passages:
        parts = [s for s in re.split(r"(?<=[.!?])\s+", p) if WORD.search(s.lower())]
        sents.append([(frozenset(WORD.findall(s.lower())), " " + norm(s) + " ") for s in parts])
    _D[corpus] = dict(P=vec.transform(passages), vec=vec, idf=idf, idf_new=max(idf.values()), sents=sents,
                      p_art=np.array(p_art), qs=qs, q_p=np.array(q_p), q_art=np.array(q_art), ans=ans,
                      n_art=len(raw))
    return _D[corpus]


def run_pipeline(d, q_ids, tokens, passages):
    """Run both steps for questions q_ids with the given index; return signals and audited labels."""
    sim = np.asarray((d["vec"].transform([" ".join(t) for t in tokens]) @ d["P"][passages].T).todense())
    top2 = np.argpartition(-sim, 1, axis=1)[:, :2]
    v = np.take_along_axis(sim, top2, 1)
    o = np.argsort(-v, axis=1, kind="stable")
    v = np.take_along_axis(v, o, 1)
    best = passages[np.take_along_axis(top2, o, 1)[:, 0]]
    xr, xf, yr, yf = np.empty((len(q_ids), 3)), np.empty((len(q_ids), 3)), [], []
    for i, (q, t, p) in enumerate(zip(q_ids, tokens, best)):
        mass = {w: d["idf"].get(w, d["idf_new"]) for w in sorted(set(t))}  # sorted: set order varies between processes
        tot = sum(mass.values()) or 1.0
        ss = d["sents"][p]
        words = frozenset().union(*[s[0] for s in ss])
        share = np.array([sum(m for w, m in mass.items() if w in s[0]) for s in ss]) / tot
        j = int(np.argmax(share))
        rest = np.delete(share, j)
        xr[i] = [v[i, 0], v[i, 0] - v[i, 1], sum(m for w, m in mass.items() if w in words) / tot]
        xf[i] = [share[j], share[j] - (rest.max() if len(rest) else 0.0), np.log1p(len(ss))]
        # audited labels: the only place where the gold passage and gold answers are read
        yr.append(int(p != d["q_p"][q]))
        yf.append(int(not any(" " + a + " " in ss[j][1] for a in d["ans"][q])))
    yr, yf = np.array(yr), np.array(yf)
    return {"x": {"R": xr, "F": xf}, "y": {"R": yr, "F": yf}, "run": np.maximum(yr, yf), "last": yf}


def cut(r, a, b):
    return {"x": {s: v[a:b] for s, v in r["x"].items()}, "y": {s: v[a:b] for s, v in r["y"].items()},
            "run": r["run"][a:b], "last": r["last"][a:b]}


def drop_words(rng, t):
    if len(t) <= 3:
        return t
    keep = rng.random(len(t)) >= 0.3
    if keep.sum() < 3:
        keep[:] = False
        keep[rng.choice(len(t), 3, replace=False)] = True
    return [w for w, k in zip(t, keep) if k]


def half(rng, d, need_src, need_tgt):
    while True:
        src = rng.permutation(d["n_art"])[: d["n_art"] // 2]
        in_src = np.isin(d["q_art"], src)
        if in_src.sum() >= need_src and (~in_src).sum() >= need_tgt:
            return src, in_src


def extension(d, g, cond, idx_tgt, used, sc, fit, cal, test):
    """Rules of Amendment 1 on the same split. Returns accept decisions (rules x test runs) and extras."""
    acc = np.zeros((len(EXT), len(test["run"])), bool)
    done = np.zeros(len(EXT), bool)

    def put(name, a):
        acc[EXT.index(name)] = a
        done[EXT.index(name)] = True

    s, yc, st = cal["s"]["noisyor"], cal["run"], test["s"]["noisyor"]
    for m in ("final", "noisyor"):
        put(f"hp-{m}", test["s"][m] < kth_failed(cal["s"][m], yc, hp_k(len(yc), ALPHA)))
    base = st < crc_threshold(s, yc, ALPHA)
    r = np.zeros(len(st), bool)
    r[g.permutation(len(st))[: base.sum()]] = True
    put("refuse", r)
    grid, prop = fit_grid(sc.score(fit["x"], g)["noisyor"]), []
    for b in BETAS:
        put(f"score-{b:g}", score_sdr(s, yc, st, b))
        prop.append(fdp(acc[EXT.index(f"score-{b:g}")], test["run"]))
        put(f"cp-{b:g}", st <= clopper_pearson(s, yc, grid, b))
        put(f"scrc-{b:g}", st <= scrc_i(s, yc, grid, b))
    if cond == "none":
        for e in ERRORS:
            u = g.random(len(yc)) < e
            for t, y in (("missed", np.where(u, 0, yc)), ("false", np.where(u, 1, yc)), ("both", np.where(u, 1 - yc, yc))):
                for m in ("final", "noisyor"):
                    put(f"err-{t}-{e:g}-{m}", test["s"][m] < crc_threshold(cal["s"][m], y, ALPHA))
    if cond in ("stale", "dropped"):
        q3 = g.choice(np.setdiff1d(np.arange(len(d["qs"])), used), max(BUDGET), replace=False)
        t3 = [d["qs"][q] for q in q3]
        if cond == "dropped":
            t3 = [drop_words(g, t) for t in t3]
        c = run_pipeline(d, q3, t3, idx_tgt)
        s3 = sc.score(c["x"], g)["noisyor"]
        for m in BUDGET:
            put(f"budget-{m}", st < crc_threshold(s3[:m], c["run"][:m], ALPHA))
    y1 = test["run"] == 1
    curve = np.array([[np.mean(a & y1), a.mean()] for a in (st < crc_threshold(s, yc, al) for al in GRID)])
    ties = [tie_share(cal["s"][m], yc) for m in ("final", "noisyor")]
    return acc, done, np.array(prop), curve, np.array(ties)


def one_split(args):
    block, rep, corpus = args
    d = load(corpus)
    full = np.arange(len(d["p_art"]))
    out = []
    for ci, cond in enumerate(CONDS[corpus]):
        rng = rng_for(block, 0, rep, ci)
        idx_src, idx_tgt = full, full
        if cond == "topic":
            _, in_src = half(rng, d, 2000, 2200)
            q1 = rng.choice(np.flatnonzero(in_src), SRC, replace=False)
            q2 = rng.choice(np.flatnonzero(~in_src), TGT, replace=False)
        elif cond == "growth":
            src, in_src = half(rng, d, 4200, 0)
            q = rng.choice(np.flatnonzero(in_src), SRC + TGT, replace=False)
            q1, q2 = q[:SRC], q[SRC:]
            idx_src = np.flatnonzero(np.isin(d["p_art"], src))
        else:
            q = rng.choice(len(d["qs"]), SRC + TGT, replace=False)
            q1, q2 = q[:SRC], q[SRC:]
            if cond == "stale":
                idx_tgt = np.sort(rng.choice(len(full), int(round(0.7 * len(full))), replace=False))
        t2 = [d["qs"][q] for q in q2]
        if cond == "dropped":
            t2 = [drop_words(rng, t) for t in t2]
        a = run_pipeline(d, q1, [d["qs"][q] for q in q1], idx_src)
        b = run_pipeline(d, q2, t2, idx_tgt)
        fit, cal = cut(a, 0, N_FIT), cut(a, N_FIT, SRC)
        dep, fresh, test = cut(b, 0, N_DEP), cut(b, N_DEP, N_DEP + N_FRESH), cut(b, N_DEP + N_FRESH, TGT)
        sc = Scorer(fit["x"], fit["y"], fit["run"])
        for part in (cal, fresh, test):
            part["s"] = sc.score(part["x"], rng)
        r = evaluate(sc, cal, fit["x"], dep["x"], fresh, test)
        g = rng_for(6, ["squad", "nq"].index(corpus), rep, ci)
        ext = extension(d, g, cond, idx_tgt, np.r_[q1, q2], sc, fit, cal, test)
        ext[0][EXT.index("matched")], ext[1][EXT.index("matched")] = r[5], True
        art = d["q_art"][q2[N_DEP + N_FRESH:]]
        acc = np.vstack([r[3], ext[0]])
        n1 = np.bincount(art, minlength=d["n_art"])
        cl = np.stack([[np.bincount(art, weights=v, minlength=d["n_art"]) for v in ((v & (test["run"] == 1)), v)]
                       for v in acc]).astype(np.int16)              # rules x (fail and accept, accept) x clusters
        fail = np.bincount(art, weights=test["run"], minlength=d["n_art"]).astype(np.int16)
        steps = [b["y"]["R"].mean(), b["y"]["F"].mean()]
        out.append((r[0], np.r_[r[1], steps], r[2], cl, np.stack([n1, fail]).astype(np.int16),
                    np.r_[ext[2], ext[4]], ext[3], ext[1], r[4]))
    return [np.stack([o[i] for o in out]) for i in range(9)]
