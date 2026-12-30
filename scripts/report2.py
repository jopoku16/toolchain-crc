"""Tables, numbers and figures for the experiments of Amendment 1."""
import os
import numpy as np
from scipy.stats import binom
import study_a2 as a2
import study_b
import study_c
from core import ALPHA, COVER, METHODS, SCORES
from rules import BETAS, DELTA, hp_k, usual_k

CELL = ["Primary", "Weak signals", "Strong signals", "Independent steps", "Correlated steps", "Final step dominates",
        "Primary, partly visible upstream shift", "Primary, hidden upstream shift"]
CKEY = ["primary", "weak", "strong", "indep", "corr", "finalheavy", "partly", "hidden"]
RNAME = {"score": "SCoRE", "cp": "Clopper--Pearson", "scrc": "SCRC-I, adapted"}
CORP = {"squad": "SQuAD", "nq": "Natural Questions"}
MAIN = ["none", "stale", "dropped", "topic", "growth"]


def ratio(f, a, c=None):
    """Sum f / sum a over clusters with its linearised standard error."""
    f, a = np.asarray(f, float), np.asarray(a, float)
    if a.sum() == 0:
        return np.nan, np.nan
    r, c = f.sum() / a.sum(), int(np.sum(a > 0)) if c is None else c
    return r, np.sqrt(c / (c - 1) * np.sum((f - r * a) ** 2)) / a.sum()


def main(res, NUM, T):
    raw, tab = os.path.join(res, "raw"), os.path.join(res, "tables")
    f3, se, write_csv, tex = T.f3, T.se, T.write_csv, T.tex
    Z = lambda n: np.load(os.path.join(raw, n + ".npz"))
    csv = lambda n, r: write_csv(os.path.join(res, n + ".csv"), r)
    bold = lambda v, hit: f"\\textbf{{{f3(v)}}}" if hit else f3(v)

    # ---------- A2: law of the realised joint rate
    z, rows = Z("a_law"), []
    for i, n in enumerate(a2.LAW_N):
        for q, (nm, k) in enumerate((("usual", usual_k(n, ALPHA)), ("hp", hp_k(n, ALPHA)))):
            v = z["out"][:, i, q]                                    # fitted scores x calibration samples
            ex = (v > ALPHA).mean(1)
            th = binom.cdf(k - 1, n, ALPHA)
            rows.append(dict(n=n, gate=nm, k=k, exceed_theory=th, exceed_simulated=ex.mean(), se=se(ex),
                             mean=v.mean(), q90=np.quantile(v, .9), q90_theory=_q(k, n, .9), q10=np.quantile(v, .1),
                             q10_theory=_q(k, n, .1)))
            NUM[f"law/{n}/{nm}/k"], NUM[f"law/{n}/{nm}/th"], NUM[f"law/{n}/{nm}/sim"] = str(k), f3(th), f3(ex.mean())
    csv("a2_conditional_law", rows)
    NUM["law/maxz"] = f"{max(abs(r['exceed_simulated'] - r['exceed_theory']) / max(r['se'], 1e-9) for r in rows):.1f}"
    NUM["law/maxq"] = f"{max(max(abs(r['q90'] - r['q90_theory']), abs(r['q10'] - r['q10_theory'])) for r in rows):.4f}"

    # ---------- study A: gates and rules
    AR = [Z(f"a_rules_{i}") for i in range(len(a2.CELLS))]
    rows_g, rows_r, curveA = [], [], []
    for ci, z in enumerate(AR):
        key, C = CKEY[ci], z["curve"].mean(0)
        curveA.append(C)
        NUM[f"R/{key}/base"], NUM[f"R/{key}/ties"] = f3(z["info"][:, 0].mean()), f3(z["info"][:, 1].mean())
        for q, nm in enumerate(("final/usual", "final/hp", "noisyor/usual", "noisyor/hp")):
            v = z["gate"][:, q]
            J, A = v.mean(0)
            ex = np.mean(v[:, 0] > ALPHA)
            rows_g.append(dict(cell=key, gate=nm, joint=J, joint_se=se(v[:, 0]), exceed=ex, accept=A, selective=J / A))
            for t, x in (("J", J), ("A", A), ("S", J / A), ("ex", ex)):
                NUM[f"G/{key}/{nm}/{t}"] = f3(x)
        for m in ("final", "noisyor"):
            q = 0 if m == "final" else 2
            d = z["gate"][:, q, 1] - z["gate"][:, q + 1, 1]
            NUM[f"G/{key}/{m}/cost"] = f3(d.mean())
        J, A, Jg = z["refuse"].mean(0)
        NUM[f"R/{key}/refuse/A"], NUM[f"R/{key}/refuse/S"] = f3(A), f3(J / A)
        rows_r.append(dict(cell=key, rule="random refusal", target=np.nan, joint=J, accept=A, selective=J / A))
        for i, r in enumerate(a2.RULES):
            for j, b in enumerate(BETAS):
                v = z["sel"][:, i, j]
                J, A = v[:, 0].mean(), v[:, 1].mean()
                S = J / A if A > 0 else np.nan
                g = v[:, 2] if r == "score" else (v[:, 2] > b).astype(float)
                G, sG = g.mean(), se(g)
                hit = G - 2 * sG > (b if r == "score" else DELTA)
                m = _match(C, S)
                rows_r.append(dict(cell=key, rule=r, target=b, joint=J, accept=A, accept_se=se(v[:, 1]), selective=S,
                                   guarantee_quantity=G, guarantee_se=sG, broken=bool(hit), none_accepted=np.mean(v[:, 1] == 0),
                                   gate_accept_same_selective=m))
                k = f"R/{key}/{r}-{b:g}"
                for t, x in (("J", J), ("A", A), ("S", S), ("G", G), ("m", m), ("none", np.mean(v[:, 1] == 0))):
                    NUM[f"{k}/{t}"] = f3(x)
                NUM[f"{k}/Gb"] = bold(G, hit)
    csv("a_gates", rows_g)
    csv("a_rules", rows_r)
    dm = [abs(r["accept"] - r["gate_accept_same_selective"]) for r in rows_r if r["rule"] != "random refusal"
          and r["accept"] > .01 and np.isfinite(r["gate_accept_same_selective"])]
    NUM["R/maxmatch"], NUM["R/medmatch"], NUM["R/nmatch"] = f3(max(dm)), f3(np.median(dm)), str(len(dm))
    z = AR[0]
    two = z["two"].mean(0)
    NUM["two/J"], NUM["two/A"], NUM["two/S"] = f"{two[0]:.4f}", f3(two[1]), f3(two[0] / two[1])
    NUM["two/none"] = f3(np.mean(z["two"][:, 1] == 0))
    rows = []
    for i, m in enumerate(a2.SIZES):
        for j, b in enumerate((.1, .2)):
            v = z["sizes"][:, i, j]
            J, A, F = v.mean(0)
            rows.append(dict(batch=m, target=b, joint=J, accept=A, selective=J / A if A else np.nan, mean_proportion=F, se=se(v[:, 2])))
            for t, x in (("J", J), ("A", A), ("S", J / A if A else np.nan), ("F", F)):
                NUM[f"size/{m}/{b:g}/{t}"] = f3(x)
    csv("a_batch_size", rows)
    rows, body = [], []
    from study_a import SWEEP_N
    for i, n in enumerate(SWEEP_N):
        line = [str(n)]
        for q, k in enumerate((usual_k(n, ALPHA), hp_k(n, ALPHA))):
            v = z["nsweep"][:, i, q]
            J, A = v.mean(0)
            ex, th = np.mean(v[:, 0] > ALPHA), binom.cdf(k - 1, n, ALPHA)
            rows.append(dict(n=n, gate=("usual", "hp")[q], k=k, joint=J, exceed=ex, exceed_theory=th, accept=A, selective=J / A))
            line += [str(k), f3(J), f3(ex), f3(th), f3(A)]
            NUM[f"hpn/{n}/{('usual', 'hp')[q]}/A"], NUM[f"hpn/{n}/{('usual', 'hp')[q]}/ex"] = f3(A), f3(ex)
        c = rows[-2]["accept"] - rows[-1]["accept"]
        NUM[f"hpn/{n}/cost"] = f3(c)
        body.append(" & ".join(line) + " \\\\")
    csv("a_high_probability_n", rows)
    tex(os.path.join(tab, "hp_n.tex"), "c" * 11, " & \\multicolumn{5}{c}{Usual gate} & \\multicolumn{5}{c}{High-probability gate} \\\\\n"
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n$n$ & $k$ & Joint & Exceeds & Theory & Accepts & $k$ & Joint & Exceeds & Theory & Accepts", body)

    # ---------- study B, both collections
    B, rows_b, rows_x = {}, [], []
    for corp in ("squad", "nq"):
        z, e = Z("b" if corp == "squad" else "b_nq"), Z(f"b_ext_{corp}")
        conds, names = study_b.CONDS[corp], METHODS + study_b.EXT
        done = np.c_[np.ones((len(conds), len(METHODS)), bool), e["done"]]
        if corp == "nq":
            for c, cond in enumerate(conds):
                T.summarise(z["out"][:, c], z["extra"][:, c, 0], f"NQ/{cond}")
                NUM[f"NQ/{cond}/retfail"], NUM[f"NQ/{cond}/finfail"] = f3(z["extra"][:, c, 4].mean()), f3(z["extra"][:, c, 5].mean())
        ck = "B" if corp == "squad" else "NQ"
        for c, cond in enumerate(conds):
            F, A, N, M = e["by_cluster"][c, :, 0], e["by_cluster"][c, :, 1], e["runs"][c, 0], e["runs"][c, 1]
            nc = int(np.sum(N > 0))
            pi, spi = ratio(M, N, nc)
            NUM[f"{ck}/{cond}/base/cse"], C = f3(spi), e["grid"][:, c].mean(0)
            for i, nm in enumerate(names):
                if not done[c, i]:
                    continue
                (J, sJ), (Ac, sA), (S, sS) = ratio(F[i], N, nc), ratio(A[i], N, nc), ratio(F[i], A[i], nc)
                tgt = float(nm.split("-")[1]) if nm.split("-")[0] in RNAME else np.nan
                m = _match(C, S) if np.isfinite(tgt) else np.nan
                r = dict(collection=corp, condition=cond, rule=nm, clusters=nc, base=pi, joint=J, joint_se=sJ, accept=Ac, accept_se=sA,
                         selective=S, selective_se=sS, gate_accept_same_selective=m, above=bool(J - 2 * sJ > ALPHA))
                if i < len(METHODS):
                    r["joint_se_splits"] = se(z["out"][:, c, i, 0])
                    NUM[f"{ck}/{cond}/{nm}/ratio"] = f"{sJ / r['joint_se_splits']:.1f}"
                if nm.startswith("score"):
                    v = e["prop"][:, c, BETAS.index(tgt)]
                    r["mean_proportion"], r["proportion_se_splits"] = v.mean(), se(v)
                    NUM[f"{ck}/{cond}/{nm}/F"] = f3(v.mean())
                rows_b.append(r)
                B[corp, cond, nm] = r
                k = f"{ck}/{cond}/{nm}"
                for t, x in (("J", J), ("A", Ac), ("S", S), ("cse", sJ), ("cseS", sS), ("m", m)):
                    NUM[f"{k}/{t}"] = f3(x)
                NUM[f"{k}/Jb"] = bold(J, r["above"])
            for a, b in (("noisyor", "final"), ("retrieval", "final"), ("noisyor", "retrieval")):
                d, sd = ratio(A[names.index(a)] - A[names.index(b)], N, nc)
                NUM[f"{ck}/{cond}/{a}-{b}"], NUM[f"{ck}/{cond}/{a}-{b}/cse"] = f"{d:+.3f}", f3(sd)
            t = e["prop"][:, c, len(BETAS):].mean(0)
            NUM[f"{ck}/{cond}/ties/final"], NUM[f"{ck}/{cond}/ties/noisyor"] = f3(t[0]), f3(t[1])
    csv("study_b_by_cluster", rows_b)
    rt = [float(NUM[f"B/{c}/{m}/ratio"]) for c in MAIN for m in SCORES]
    NUM["B/ratiomin"], NUM["B/ratiomax"] = f"{min(rt):.1f}", f"{max(rt):.1f}"
    NUM["B/csemax"] = f3(max(B["squad", c, m]["joint_se"] for c in MAIN for m in METHODS))
    for corp, ck in (("squad", "B"), ("nq", "NQ")):
        v = [r for r in rows_b if r["collection"] == corp and np.isfinite(r["gate_accept_same_selective"]) and r["accept"] > .01]
        NUM[f"{ck}/maxmatch"] = f3(max(abs(r["accept"] - r["gate_accept_same_selective"]) for r in v))
        d = [B[corp, "dropped", m]["joint"] for m in SCORES[1:]]
        NUM[f"{ck}/dropped/min"], NUM[f"{ck}/dropped/max"] = f3(min(d)), f3(max(d))
    order = ["random", "final", "retrieval", "noisyor", "max", "pooled", "weighted", "recal", "finallabel", "hp-noisyor"]
    nm = dict(T.NAME, **{"hp-noisyor": "High-probability noisy-or"})
    for corp, out in (("squad", "squad"), ("nq", "nq")):
        conds, ck = study_b.CONDS[corp], "B" if corp == "squad" else "NQ"
        body, w = [], len(conds) + 1
        for t, stat in (("AUC for run failure", "AUC"), ("Joint rate (standard error by " + ("article" if corp == "squad" else "passage") + ")", "J"),
                        ("Acceptance rate", "A"), ("Selective failure rate", "S")):
            body.append(f"\\multicolumn{{{w}}}{{l}}{{\\emph{{{t}}}}} \\\\")
            for m in order:
                if stat == "AUC" and m in ("weighted", "recal", "hp-noisyor"):
                    continue
                v = [NUM[f"{ck}/{c}/{m}/Jb"] + f" ({NUM[f'{ck}/{c}/{m}/cse'][1:]})" if stat == "J" else NUM[f"{ck}/{c}/{m}/{stat}"] for c in conds]
                body.append(nm[m] + " & " + " & ".join(v) + " \\\\")
            if stat != "S":
                body.append("\\addlinespace")
        body += ["\\midrule"] + [f"{n} & " + " & ".join(NUM[f"{ck}/{c}/{k}"] for c in conds) + " \\\\" for n, k in
                                 (("Run failure rate", "base"), ("Retrieval failure rate", "retfail"), ("Final failure rate", "finfail"))]
        tex(os.path.join(tab, out + ".tex"), "l" + "c" * len(conds), " & " + " & ".join(T.CONDB[c] for c in conds), body)
    body = []
    for e in study_b.ERRORS:
        line = [f"{e:.2f}"]
        for corp in ("squad", "nq"):
            ck = "B" if corp == "squad" else "NQ"
            for t in ("missed", "false", "both"):
                k = f"{ck}/none/err-{t}-{e:g}-noisyor"
                line += [NUM[k + "/Jb"], NUM[k + "/A"]]
        body.append(" & ".join(line) + " \\\\")
    h = " & ".join(["Joint & Acc."] * 6)
    tex(os.path.join(tab, "labelerr.tex"), "c" * 13, " & \\multicolumn{6}{c}{SQuAD} & \\multicolumn{6}{c}{Natural Questions} \\\\\n"
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n & " + " & ".join([f"\\multicolumn{{2}}{{c}}{{{t}}}" for t in ("Missed", "False alarm", "Both")] * 2)
        + " \\\\\n$e$ & " + h, body)
    body, rows = [], []
    hid = AR[CKEY.index("hidden")]["budget"]
    for i, m in enumerate(a2.BUDGET):
        v = hid[:, i]
        J, A = v.mean(0)
        rows.append(dict(data="study A hidden upstream", labels=m, joint=J, joint_se=se(v[:, 0]), joint_sd=v[:, 0].std(ddof=1), accept=A, selective=J / A,
                         exceed=np.mean(v[:, 0] > ALPHA)))
        NUM[f"bud/A/{m}/J"], NUM[f"bud/A/{m}/A"], NUM[f"bud/A/{m}/sd"], NUM[f"bud/A/{m}/ex"] = f3(J), f3(A), f3(v[:, 0].std(ddof=1)), f3(np.mean(v[:, 0] > ALPHA))
        line = [str(m), f3(J), NUM[f"bud/A/{m}/sd"], f3(A)]
        for ck, c in (("B", "stale"), ("B", "dropped"), ("NQ", "stale"), ("NQ", "dropped")):
            line += [NUM[f"{ck}/{c}/budget-{m}/Jb"], NUM[f"{ck}/{c}/budget-{m}/A"]]
        body.append(" & ".join(line) + " \\\\")
    csv("a_label_budget", rows)
    tex(os.path.join(tab, "budget.tex"), "c" * 12, " & \\multicolumn{3}{c}{Study A, hidden} & \\multicolumn{2}{c}{SQuAD, stale} & \\multicolumn{2}{c}{SQuAD, dropped} & "
        "\\multicolumn{2}{c}{NQ, stale} & \\multicolumn{2}{c}{NQ, dropped} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\n"
        "Labels & Joint & SD & Acc." + " & Joint & Acc." * 4, body)

    # ---------- comparison of rules
    def rule_table(path, cells, own=False):
        body = []
        ncol = 1 + 3 * len(cells)
        body.append("Joint-rate gate, $\\alpha=0.10$ & " + " & ".join(
            (f"{NUM[f'G/{c}/noisyor/usual/A']} & {NUM[f'G/{c}/noisyor/usual/S']} & --" if s == "A" else f"{NUM[f'{s}/{c}/noisyor/A']} & {NUM[f'{s}/{c}/noisyor/S']} & --")
            for s, c in cells) + " \\\\")
        body.append("Random refusal, same size & " + " & ".join(
            (f"{NUM[f'R/{c}/refuse/A']} & {NUM[f'R/{c}/refuse/S']} & --" if s == "A" else f"{NUM[f'{s}/{c}/refuse/A']} & {NUM[f'{s}/{c}/refuse/S']} & --")
            for s, c in cells) + " \\\\")
        for b in (.1, .2):
            body.append(f"\\addlinespace\n\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Target failure rate among accepted runs $\\beta={b:.2f}$}}}} \\\\")
            for r in a2.RULES:
                k = lambda s, c: (f"R/{c}" if s == "A" else f"{s}/{c}") + f"/{r}-{b:g}"
                body.append(RNAME[r] + " & " + " & ".join(f"{NUM[k(s, c) + '/A']} & {NUM[k(s, c) + '/S']} & {NUM[k(s, c) + '/m']}" for s, c in cells) + " \\\\")
        if own:                                                      # each rule against the quantity it controls
            body.append(f"\\midrule\n\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Each rule against its own target}}}} \\\\")
            body.append(" & ".join(["Rule and $\\beta$"] + ["Own & Limit & Empty"] * len(cells)) + " \\\\\n\\addlinespace[2pt]")
            for r in ("score", "cp"):
                for b in (.1, .2):
                    lim = f"{b if r == 'score' else DELTA:.2f}"
                    v = [f"{NUM[f'R/{c}/{r}-{b:g}/Gb']} & {lim} & {NUM[f'R/{c}/{r}-{b:g}/none']}" if s == "A" else
                         f"{NUM[f'{s}/{c}/{r}-{b:g}/F']} & {lim} & --" if r == "score" else "-- & -- & --" for s, c in cells]
                    body.append(f"{RNAME[r]}, ${b:.2f}$ & " + " & ".join(v) + " \\\\")
            assert all(NUM[f"R/{c}/scrc-{b:g}/none"] == "1.000" for s, c in cells if s == "A" for b in (.1, .2))     # caption
        lab = {("A", "primary"): "Study A, no shift", ("A", "hidden"): "Study A, hidden", ("B", "none"): "SQuAD, no shift", ("B", "dropped"): "SQuAD, dropped",
               ("A", "weak"): "Weak signals", ("A", "strong"): "Strong signals", ("A", "partly"): "Partly visible",
               ("NQ", "none"): "NQ, no shift", ("NQ", "dropped"): "NQ, dropped", ("B", "stale"): "SQuAD, stale", ("NQ", "stale"): "NQ, stale",
               ("B", "topic"): "SQuAD, topic", ("B", "growth"): "SQuAD, growth", ("NQ", "growth"): "NQ, growth"}
        tex(os.path.join(tab, path), "l" + "c" * (3 * len(cells)), " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab[c]}}}" for c in cells) + " \\\\\n"
            + "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(cells))) + "\nRule" + " & Acc. & Sel. & Gate" * len(cells), body)

    rule_table("rules.tex", [("A", "primary"), ("A", "hidden"), ("B", "none"), ("B", "dropped")], own=True)
    rule_table("app_rules1.tex", [("A", "weak"), ("A", "strong"), ("A", "partly"), ("NQ", "none")])
    rule_table("app_rules2.tex", [("B", "stale"), ("B", "topic"), ("B", "growth"), ("NQ", "stale")])
    rule_table("app_rules3.tex", [("NQ", "dropped"), ("NQ", "growth")])

    # ---------- study C
    ag, rows, rows_s, rows_c = list(study_c.AGENTS), [], [], []
    cb, gb, Cc = [], [], {}
    data = study_c.load()
    for dom in study_c.DOMAINS:
        for ai, a in enumerate(ag):
            z, y = Z(f"c_{dom}_{ai}"), data[dom, a][1]
            G, m = y.shape
            msb, msw = m * y.mean(1).var(ddof=1), ((y - y.mean(1, keepdims=True)) ** 2).sum() / (G * (m - 1))
            icc, k0 = (msb - msw) / (msb + (m - 1) * msw), f"C/{dom}/{a}"
            N, au = z["runs"][0], z["auc"].mean(0)
            NUM[f"{k0}/base"], NUM[f"{k0}/icc"] = f3(y.mean()), f3(icc)
            for i, s in enumerate(study_c.SCORES):
                NUM[f"{k0}/auc/{s}"], NUM[f"{k0}/ties/{s}"] = f3(au[i]), f3(z["ties"][:, i].mean())
                NUM[f"{k0}/byrun/auc/{s}"] = f3(z["byrun"][:, i, 0].mean())
                NUM[f"{k0}/byrun/J/{s}"], NUM[f"{k0}/byrun/A/{s}"] = f3(z["byrun"][:, i, 1].mean()), f3(z["byrun"][:, i, 2].mean())
            for i, s in enumerate(study_c.SIGNALS):
                rows_s.append(dict(domain=dom, agent=a, signal=s, auc=np.nanmean(z["auc"][:, 3 + i])))
            for i, r in enumerate(study_c.RULES):
                n = N / 4 if r.startswith("one") else N
                (J, sJ), (A, sA), (S, sS) = ratio(z["by_task"][i, 0], n, G), ratio(z["by_task"][i, 1], n, G), ratio(z["by_task"][i, 0], z["by_task"][i, 1], G)
                fam, last = r.split("-")[0], float(r.split("-")[-1])
                t = last if fam not in ("score", "one", "cp") else np.nan
                d = dict(domain=dom, agent=a, rule=r, base=y.mean(), icc=icc, joint=J, joint_se=sJ, accept=A, accept_se=sA, selective=S,
                         selective_se=sS, above=bool(np.isfinite(t) and J - 2 * sJ > t))
                if fam in ("score", "one"):
                    v = z["prop"][:, 0 if fam == "score" else 1, study_c.BETAS.index(last)]
                    d["mean_proportion"], d["proportion_se_splits"] = v.mean(), se(v)
                    NUM[f"{k0}/{r}/F"] = f3(v.mean())
                rows.append(d)
                Cc[dom, a, r] = d
                for tt, x in (("J", J), ("A", A), ("S", S), ("cse", sJ)):
                    NUM[f"{k0}/{r}/{tt}"] = f3(x)
                NUM[f"{k0}/{r}/Jb"] = bold(J, d["above"])
            for al in study_c.ALPHAS:
                d, sd = ratio(z["by_task"][study_c.RULES.index(f"task-whole-{al:g}"), 1] - z["by_task"][study_c.RULES.index(f"task-final-{al:g}"), 1], N, G)
                NUM[f"{k0}/gain-{al:g}"], NUM[f"{k0}/gain-{al:g}/cse"] = f"{d:+.3f}", f3(sd)
                rows[-1][f"gain_whole_minus_final_{al:g}"], rows[-1][f"gain_se_{al:g}"] = d, sd
            v = Z(f"c_cost_{dom}_{ai}")["out"]                       # halves x G x draws x rules x (joint, accept)
            for g_, Gc in enumerate(study_c.COST_G):
                for q, r in enumerate([f"{r}-{al:g}" for r in ("run", "task", "hprun", "hptask") for al in study_c.ALPHAS] + ["cp-0.2"]):
                    w, al = v[:, g_, :, q], float(r.split("-")[1])
                    if r == "cp-0.2":
                        x = np.where(w[..., 1] > 0, w[..., 0] / np.maximum(w[..., 1], 1e-12), 0)
                    else:
                        x = w[..., 0]
                    ex = (x > al + 1e-12).mean(1)
                    rows_c.append(dict(domain=dom, agent=a, tasks=Gc, rule=r, mean_joint=w[..., 0].mean(), accept=w[..., 1].mean(),
                                       exceed=ex.mean(), exceed_se=se(ex)))
                    NUM[f"{k0}/cost/{Gc}/{r}/ex"], NUM[f"{k0}/cost/{Gc}/{r}/J"] = f3(ex.mean()), f3(w[..., 0].mean())
                    NUM[f"{k0}/cost/{Gc}/{r}/A"] = f3(w[..., 1].mean())
    csv("study_c_summary", rows)
    csv("study_c_signals", rows_s)
    csv("study_c_clustering_cost", rows_c)
    for dom in study_c.DOMAINS:
        cb.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{{dom.capitalize()}}}}} \\\\")
        for a in ag:
            k = f"C/{dom}/{a}"
            cb.append(f"{a} & " + " & ".join(NUM[f"{k}/{t}"] for t in ("base", "icc", "auc/final", "auc/whole", "task-random-0.1/A", "task-final-0.1/A", "task-whole-0.1/A",
                                                                     "task-whole-0.1/Jb", "task-whole-0.1/S", "run-whole-0.1/Jb", "run-whole-0.1/A")) + " \\\\")
    tex(os.path.join(tab, "agents.tex"), "l" + "c" * 11, " & & & \\multicolumn{2}{c}{AUC} & \\multicolumn{3}{c}{Acceptance, task gate} & \\multicolumn{2}{c}{Task gate, whole run} & "
        "\\multicolumn{2}{c}{Run gate, whole run} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\n"
        "Agent & Base & ICC & Final & Whole & Rand. & Final & Whole & Joint & Sel. & Joint & Acc.", cb)
    for dom in study_c.DOMAINS:
        gb.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{dom.capitalize()}}}}} \\\\")
        for a in ag:
            k = f"C/{dom}/{a}"
            gb.append(f"{a} & " + " & ".join(f"{NUM[f'{k}/{r}-{b:g}/A']} & {NUM[f'{k}/{r}-{b:g}/S']}" for r, b in
                                            (("score", .2), ("score", .3), ("one", .3), ("cp", .3))) + f" & {NUM[f'{k}/score-0.3/F']} \\\\")
    tex(os.path.join(tab, "app_agent_rules.tex"), "l" + "c" * 9, " & \\multicolumn{2}{c}{SCoRE, $\\beta=0.20$} & \\multicolumn{2}{c}{SCoRE, $\\beta=0.30$} & "
        "\\multicolumn{2}{c}{One run a task, $0.30$} & \\multicolumn{2}{c}{Clopper--Pearson, $0.30$} & Mean prop. \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nAgent" + " & Acc. & Sel." * 4 + " & SCoRE $0.30$", gb)
    body = []
    for al in study_c.ALPHAS:
        body.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{$\\alpha={al:.2f}$, means over the eight agent and domain pairs}}}} \\\\")
        for Gc in study_c.COST_G:
            v = lambda r, t: np.mean([q[t] for q in rows_c if q["rule"] == f"{r}-{al:g}" and q["tasks"] == Gc])
            w = lambda r: max(q["exceed"] for q in rows_c if q["rule"] == f"{r}-{al:g}" and q["tasks"] == Gc)
            body.append(f"{Gc} & " + " & ".join([f3(v("run", "mean_joint")), f3(v("task", "mean_joint")), f3(v("run", "accept")), f3(v("task", "accept")), f3(v("hprun", "exceed")),
                                              f3(w("hprun")), f3(v("hptask", "exceed")), f3(w("hptask")), f3(v("hptask", "accept"))]) + " \\\\")
            for r in ("run", "task", "hprun", "hptask"):
                NUM[f"cost/{Gc}/{r}-{al:g}/J"], NUM[f"cost/{Gc}/{r}-{al:g}/ex"], NUM[f"cost/{Gc}/{r}-{al:g}/A"], NUM[f"cost/{Gc}/{r}-{al:g}/maxex"] = (
                    f3(v(r, "mean_joint")), f3(v(r, "exceed")), f3(v(r, "accept")), f3(w(r)))
                NUM[f"cost/{Gc}/{r}-{al:g}/nex"] = str(sum(q["exceed"] - 2 * q["exceed_se"] > DELTA for q in rows_c if q["rule"] == f"{r}-{al:g}" and q["tasks"] == Gc))
            NUM[f"cost/{Gc}/hpnominal-{al:g}"] = f3(binom.cdf(hp_k(4 * Gc, al) - 1, 4 * Gc, al))
    for Gc in study_c.COST_G:
        q = [r for r in rows_c if r["rule"] == "cp-0.2" and r["tasks"] == Gc]
        NUM[f"cost/{Gc}/cp/ex"], NUM[f"cost/{Gc}/cp/maxex"], NUM[f"cost/{Gc}/cp/A"] = f3(np.mean([r["exceed"] for r in q])), f3(max(r["exceed"] for r in q)), f3(np.mean([r["accept"] for r in q]))
    dj = [abs(Cc[d, a, "run-whole-0.1"]["joint"] - Cc[d, a, "task-whole-0.1"]["joint"]) for d in study_c.DOMAINS for a in ag]
    NUM["C/maxrunminustask"] = f3(max(dj))
    tex(os.path.join(tab, "clustercost.tex"), "c" * 10, " & \\multicolumn{2}{c}{Mean joint rate} & \\multicolumn{2}{c}{Acceptance} & \\multicolumn{2}{c}{Run-level h.p.\\ gate} & \\multicolumn{3}{c}{Task-level h.p.\\ gate} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\nTasks & Run & Task & Run & Task & Exceeds & Worst & Exceeds & Worst & Acc.", body)
    # shifts
    rows, B1, B2 = [], [], []
    jobs = [("agents", f"{p}", ag[i], ag[j], "retail", "retail") for p, (i, j) in enumerate(study_c.PAIRS)]
    jobs += [("domains", f"{s}_{i}", a, a, study_c.DOMAINS[s], study_c.DOMAINS[1 - s]) for s in (1, 0) for i, a in enumerate(ag)]
    for kind, key, src, tgt, d0, d1 in jobs:
        z = Z(f"c_{kind}_{key}")
        N, G = z["runs"][0], z["runs"].shape[1]
        pi, _ = ratio(z["runs"][1], N, G)
        p0, rec = data[d0, src][1].mean(), {}
        k0 = f"CS/{src}/{tgt}" if kind == "agents" else f"CD/{d0}/{src}"
        NUM[f"{k0}/base"], NUM[f"{k0}/base0"], NUM[f"{k0}/neff"] = f3(pi), f3(p0), f"{z['auc'][:, 3].mean():.0f}"
        for i, s in enumerate(study_c.SCORES):
            NUM[f"{k0}/auc/{s}"] = f3(z["auc"][:, i].mean())
        for i, r in enumerate(study_c.SHIFT):
            al = float(r.split("-")[1])
            (J, sJ), (A, sA), (S, _) = ratio(z["by_task"][i, 0], N, G), ratio(z["by_task"][i, 1], N, G), ratio(z["by_task"][i, 0], z["by_task"][i, 1], G)
            rec[r] = dict(shift=kind, source_agent=src, target_agent=tgt, source_domain=d0, target_domain=d1, rule=r, base_source=p0, base_target=pi,
                          auc_whole=z["auc"][:, 2].mean(), n_eff=z["auc"][:, 3].mean(), joint=J, joint_se=sJ, accept=A, selective=S, above=bool(J - 2 * sJ > al))
            for tt, x in (("J", J), ("A", A), ("S", S), ("cse", sJ)):
                NUM[f"{k0}/{r}/{tt}"] = f3(x)
            NUM[f"{k0}/{r}/Jb"] = bold(J, rec[r]["above"])
        rows += rec.values()
        line = [f"{f3(p0)} & {f3(pi)} & {f3(z['auc'][:, 2].mean())}"] + [NUM[f"{k0}/{m}-0.1/Jb"] + ("" if m != "whole" else f" ({NUM[f'{k0}/{m}-0.1/cse'][1:]})") for m in ("random", "final", "whole", "weighted", "recal")]
        line += [NUM[f"{k0}/{m}-0.1/A"] for m in ("whole", "recal")]
        (B1 if kind == "agents" else B2).append(((f"{src} $\\to$ {tgt}" if kind == "agents" else f"{src}, {d0} $\\to$ {d1}")) + " & " + " & ".join(line) + " \\\\")
    csv("study_c_shift", rows)
    tex(os.path.join(tab, "agentshift.tex"), "l" + "c" * 10, " & \\multicolumn{2}{c}{Base rate} & AUC & \\multicolumn{5}{c}{Joint rate} & \\multicolumn{2}{c}{Acceptance} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-11}\nCalibrated on $\\to$ used on & Cal. & Use & Whole & Rand. & Final & Whole & Weight. & Recal. & Whole & Recal.",
        ["\\multicolumn{11}{l}{\\emph{Change of agent, retail tasks}} \\\\"] + B1 + ["\\addlinespace\n\\multicolumn{11}{l}{\\emph{Change of domain, same agent}} \\\\"] + B2)
    for kind in ("agents", "domains"):
        for m in ("random", "final", "whole", "weighted", "recal"):
            for al in ("0.1", "0.2"):
                v = [r for r in rows if r["shift"] == kind and r["rule"] == f"{m}-{al}"]
                NUM[f"C/{kind}/{m}-{al}/n"], NUM[f"C/{kind}/{m}-{al}/above"], NUM[f"C/{kind}/{m}-{al}/max"] = str(len(v)), str(sum(r["above"] for r in v)), f3(max(r["joint"] for r in v))
                NUM[f"C/{kind}/{m}-{al}/over"] = str(sum(r["joint"] > float(al) for r in v))

    # ---------- figure: all rules on one curve
    plt = T.plt
    fig, ax = plt.subplots(1, 4, figsize=(6.6, 2.6), sharey=True, sharex=True, layout="constrained")
    pan = [("Study A, no shift", curveA[0], "R/primary"), ("Study A, hidden shift", curveA[7], "R/hidden"),
           ("SQuAD, no shift", Z("b_ext_squad")["grid"][:, 0].mean(0), "B/none"),
           ("SQuAD, dropped words", Z("b_ext_squad")["grid"][:, 2].mean(0), "B/dropped")]
    for a, (t, C, k) in zip(ax, pan):
        a.plot(C[:, 0] / np.maximum(C[:, 1], 1e-9), C[:, 1], color=T.BLUE, lw=1.7, label="Joint-rate gate, all $\\alpha$")
        for r, mk, col in (("score", "o", T.ORANGE), ("cp", "s", T.AQUA)):
            p = [(float(NUM[f"{k}/{r}-{b:g}/S"]), float(NUM[f"{k}/{r}-{b:g}/A"])) for b in BETAS if NUM[f"{k}/{r}-{b:g}/S"] != "--"]
            p = [q for q in p if q[1] > .005]
            a.plot([q[0] for q in p], [q[1] for q in p], mk, color=col, ms=5.5, mec="white", mew=.7, ls="none",
                   label={"score": "SCoRE", "cp": "Clopper–Pearson"}[r])
        a.set_title(t.replace(", ", ",\n"), fontsize=8.5)
        a.grid(color=T.GRID, lw=.6)
        T.style(a)
    ax[0].set_xlim(0)
    ax[0].set_ylim(0)
    ax[0].set_ylabel("Acceptance rate")
    for a in ax:
        a.set_xlabel("Failure share", fontsize=8.5)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    T.save(fig, os.path.join(res, "figures", "fig_rules"))


def _q(k, n, p):
    from scipy.stats import beta
    return min(beta.ppf(p, k, n + 1 - k), 1.0) if k else 0.0


def _match(C, S):
    """Acceptance of the joint-rate gate at pooled selective rate S, by interpolation over alpha."""
    s = C[:, 0] / np.maximum(C[:, 1], 1e-12)
    ok = C[:, 1] > 0
    s, a = s[ok], C[ok, 1]
    o = np.argsort(s)
    return float(np.interp(S, s[o], a[o])) if np.isfinite(S) and s.min() <= S <= s.max() else np.nan
