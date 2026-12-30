"""Tables, numbers and figures for the exploratory experiments of Amendment 2."""
import csv
import os
import numpy as np
from scipy.stats import beta, binom
import study_a
import study_a3 as a3
import study_b
from core import ALPHA, METHODS
from report2 import ratio
from rules import hp_k, usual_k


def main(res, NUM, T):
    raw, tab = os.path.join(res, "raw"), os.path.join(res, "tables")
    f3, se, tex = T.f3, T.se, T.tex
    Z = lambda n: np.load(os.path.join(raw, n + ".npz"))
    out_csv = lambda n, r: T.write_csv(os.path.join(res, n + ".csv"), r)
    sg = lambda v: f"{v:+.3f}"
    k1 = lambda v: f"{1000 * v:.1f}"
    zero = lambda v, d: f"{0.0 if abs(v) < .5 * 10 ** -d else v:.{d}f}"

    # ---------- law: upper quantile and P(J > 0.15)
    z, rows = Z("a_law")["out"], []
    from study_a2 import LAW_N
    for i, n in enumerate(LAW_N):
        for q, (nm, k) in enumerate((("usual", usual_k(n, ALPHA)), ("hp", hp_k(n, ALPHA)))):
            v = z[:, i, q]
            r = dict(n=n, gate=nm, k=k, q95_theory=beta.ppf(.95, k, n + 1 - k), q95_simulated=np.quantile(v, .95),
                     above_15_theory=binom.cdf(k - 1, n, .15), above_15_simulated=np.mean(v > .15))
            rows.append(r)
            for t, x in (("q95", r["q95_theory"]), ("q95sim", r["q95_simulated"]), ("p15", r["above_15_theory"]), ("p15sim", r["above_15_simulated"])):
                NUM[f"law/{n}/{nm}/{t}"] = f3(x) if t[0] == "q" or x >= .0005 else f"{x:.4f}"
    out_csv("a2_law_tail", rows)
    body = []
    for n in LAW_N:
        body.append(f"{n} & " + " & ".join(" & ".join(NUM[f"law/{n}/{g}/{t}"] for t in ("k", "th", "sim", "q95", "q95sim", "p15", "p15sim")) for g in ("usual", "hp")) + " \\\\")
    h = " & $k$ & \\multicolumn{2}{c}{$\\Prob(J_c>0.10)$} & \\multicolumn{2}{c}{95\\% point} & \\multicolumn{2}{c}{$\\Prob(J_c>0.15)$}"
    tex(os.path.join(tab, "law.tex"), "c" * 15, " & \\multicolumn{7}{c}{Usual gate} & \\multicolumn{7}{c}{High-probability gate} \\\\\n\\cmidrule(lr){2-8}\\cmidrule(lr){9-15}\n"
        + h + h + " \\\\\n$n$ & & Th. & Sim. & Th. & Sim. & Th. & Sim. & & Th. & Sim. & Th. & Sim. & Th. & Sim.", body)

    # ---------- per-batch against pooled selective rate of the joint-rate gate
    out = Z("a_primary")["out"][:, 0, METHODS.index("noisyor")]
    NUM["est/pooled"], NUM["est/perbatch"] = f3(out[:, 0].mean() / out[:, 1].mean()), f3(np.mean(out[:, 0] / np.maximum(out[:, 1], 1e-9)))

    # ---------- B1, B2: paired comparison at matched volume
    rows, W = [], {}
    for s in study_a.SETTINGS:
        p, x = Z(f"a_pairs_{s}")["pair"], Z(f"a_{s}")
        for c, cell in enumerate(study_a.cells(s)):
            v, d = p[:, c], p[:, c, 1] - p[:, c, 2]
            assert np.allclose(d, x["out"][:, c, METHODS.index("weighted"), 0] - x["extra"][:, c, 2])
            r = dict(study="A", setting=s, shift=cell[0], where=cell[1], delta=cell[2], n_eff=x["extra"][:, c, 1].mean(),
                     weighted=x["out"][:, c, METHODS.index("weighted"), 0].mean(), matched=x["extra"][:, c, 2].mean(),
                     disagree=v[:, 0].mean(), failures_in=v[:, 1].mean(), failures_out=v[:, 2].mean(), net=d.mean(), net_se=se(d),
                     cut_tied=v[:, 3].mean(), tied_with_threshold=v[:, 5].mean(), no_threshold=x["extra"][:, c, 3].mean(),
                     failed_with_correct_final=v[:, 6].mean() / x["extra"][:, c, 0].mean(),
                     accepted_failed_with_correct_final=v[:, 7].mean() / x["out"][:, c, METHODS.index("noisyor"), 0].mean())
            rows.append(r)
            W[s, cell[0], cell[1], cell[2]] = r
    names = METHODS + study_b.EXT
    for corp in ("squad", "nq"):
        e, x = Z(f"b_ext_{corp}"), Z("b" if corp == "squad" else "b_nq")
        ck = "B" if corp == "squad" else "NQ"
        for c, cond in enumerate(study_b.CONDS[corp]):
            v, N = e["pair"][:, c], e["runs"][c, 0]
            F = e["by_cluster"][c, :, 0]
            net, sn = ratio(F[names.index("weighted")] - F[names.index("matched")], N, int(np.sum(N > 0)))
            r = dict(study=corp, setting="", shift=cond, where="", delta=0.0, n_eff=x["extra"][:, c, 1].mean(), weighted=x["out"][:, c, METHODS.index("weighted"), 0].mean(),
                     matched=x["extra"][:, c, 2].mean(), disagree=v[:, 0].mean(), failures_in=v[:, 1].mean(), failures_out=v[:, 2].mean(), net=net, net_se=sn,
                     cut_tied=v[:, 3].mean(), tied_with_threshold=v[:, 5].mean(), no_threshold=x["extra"][:, c, 3].mean(),
                     failed_with_correct_final=v[:, 6].mean() / x["extra"][:, c, 0].mean(),
                     accepted_failed_with_correct_final=v[:, 7].mean() / x["out"][:, c, METHODS.index("noisyor"), 0].mean())
            rows.append(r)
            W[corp, cond] = r
            NUM[f"{ck}/{cond}/late"], NUM[f"{ck}/{cond}/lateacc"] = f"{100 * r['failed_with_correct_final']:.0f}", f"{100 * r['accepted_failed_with_correct_final']:.0f}"
            NUM[f"{ck}/{cond}/pair/dis"], NUM[f"{ck}/{cond}/pair/in"], NUM[f"{ck}/{cond}/pair/out"] = k1(r["disagree"]), k1(r["failures_in"]), k1(r["failures_out"])
            NUM[f"{ck}/{cond}/pair/net"], NUM[f"{ck}/{cond}/pair/se"], NUM[f"{ck}/{cond}/pair/tied"] = f"{1000 * net:+.2f}", f"{1000 * sn:.2f}", f"{100 * r['cut_tied']:.0f}"
    out_csv("matched_volume_pairs", rows)
    for s in study_a.SETTINGS:
        r = W[s, "none", "none", 0.0]
        NUM[f"A/{s}/late"], NUM[f"A/{s}/lateacc"] = f"{100 * r['failed_with_correct_final']:.0f}", f"{100 * r['accepted_failed_with_correct_final']:.0f}"
    a_rows = [r for r in rows if r["study"] == "A"]
    NUM["pair/A/maxdis"], NUM["pair/A/maxnet"] = k1(max(r["disagree"] for r in a_rows)), f"{1000 * max(abs(r['net']) for r in a_rows):.2f}"
    NUM["pair/A/tied"] = f"{100 * max(r['cut_tied'] for r in a_rows):.0f}"
    NUM["pair/squad/tied"], NUM["pair/nq/tied"] = (f"{100 * max(r['cut_tied'] for r in rows if r['study'] == q):.0f}" for q in ("squad", "nq"))
    NUM["pair/tiedrun"] = f"{1000 * max(r['tied_with_threshold'] for r in rows):.2f}"
    line = lambda lab, r: (f"{lab} & {r['n_eff']:.0f} & {f3(r['weighted'])} & {f3(r['matched'])} & {k1(r['disagree'])} & {k1(r['failures_in'])} & {k1(r['failures_out'])} & "
                           f"${zero(1000 * r['net'], 2)}$ ({1000 * r['net_se']:.2f}) & {f3(r['no_threshold'])} \\\\")
    body = [line("No shift", W["primary", "none", "none", 0.0])]
    for w in study_a.WHERE:
        body.append(f"\\addlinespace\n\\multicolumn{{9}}{{l}}{{\\emph{{Study A, shift in the {'upstream steps' if w == 'upstream' else 'final step'}}}}} \\\\")
        body += [line(T.KIND[k], W["primary", k, w, 1.0]) for k in study_a.KINDS]
    for corp, lab in (("squad", "SQuAD, standard error by article"), ("nq", "Natural Questions, standard error by passage")):
        body.append(f"\\addlinespace\n\\multicolumn{{9}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        body += [line(T.CONDB[c], W[corp, c]) for c in study_b.CONDS[corp]]
    tex(os.path.join(tab, "weighted.tex"), "lcccccccc", " & & \\multicolumn{2}{c}{Joint rate} & \\multicolumn{4}{c}{Per 1000 test runs} & \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\n"
        "Condition & $n_{\\mathrm{eff}}$ & Weighted & Matched & Disagree & Failures in & Failures out & Net (SE) & No threshold", body)

    # ---------- reversal under hidden shift, all settings and sizes
    r = list(csv.DictReader(open(os.path.join(res, "study_a_summary.csv"))))
    g = {(x["setting"], x["shift"], x["where"], x["delta"], x["method"]): x for x in r}
    for sh in ("hidden", "partly", "observable", "degraded"):
        cells = [k[:4] for k in g if k[1] == sh and k[4] == "final"]
        rev = [c for c in cells if float(g[(*c, "noisyor")]["selective"]) < float(g[(*c, "final")]["selective"]) and float(g[(*c, "noisyor")]["joint"]) > float(g[(*c, "final")]["joint"])]
        NUM[f"rev/{sh}/n"], NUM[f"rev/{sh}/k"] = str(len(cells)), str(len(rev))
        more = [c for c in cells if float(g[(*c, "noisyor")]["joint"]) > float(g[(*c, "final")]["joint"])]
        NUM[f"rev/{sh}/more"], NUM[f"rev/{sh}/moreonly"] = str(len(more)), str(len(more) - len(rev))
        NUM[f"rev/{sh}/upstream"] = str(sum(c[2] == "upstream" for c in rev))
        sure = 0
        for c in rev:
            i = [(q[0], q[1], q[2]) for q in study_a.cells(c[0])].index((c[1], c[2], float(c[3])))
            o = Z(f"a_{c[0]}")["out"][:, i]
            d = o[:, METHODS.index("noisyor"), 0] - o[:, METHODS.index("final"), 0]
            r_ = [(o[:, m, 0], o[:, m, 1], o[:, m, 0].mean() / o[:, m, 1].mean()) for m in (METHODS.index("noisyor"), METHODS.index("final"))]
            e = (r_[0][0] - r_[0][2] * r_[0][1]) / r_[0][1].mean() - (r_[1][0] - r_[1][2] * r_[1][1]) / r_[1][1].mean()
            sure += d.mean() > 2 * se(d) and r_[1][2] - r_[0][2] > 2 * se(e)       # both differences clear
        NUM[f"rev/{sh}/sure"] = str(int(sure))
        print("reversal", sh, len(rev), "of", len(cells), "clear:", sure, "cells:", rev)

    # ---------- B3: operating points and decomposition
    best, rows, P = Z("a_best"), [], {}
    for ci, cell in enumerate(a3.CELLS):
        z, pi = Z(f"a_point_{ci}"), best["base"][ci, 0]
        lab = "none" if cell[0] == "none" else f"{cell[0]}-{cell[1]}"
        NUM[f"op/{lab}/ceiling"], NUM[f"op/{lab}/base"] = f3(1 - pi + ALPHA), f3(pi)
        for i, m in enumerate(a3.GATES):
            J, A = z["out"][:, i, 0], z["out"][:, i, 1]
            B = np.maximum(0, A + pi - 1)
            H, HF = (np.interp(A, a3.AGRID, best["curve"][ci, q]) for q in (0, 1))
            d = dict(cell=lab, gate=m, accept=A.mean(), joint=J.mean(), joint_se=se(J), selective=J.mean() / A.mean(), volume=(B - ALPHA).mean(), volume_se=se(B),
                     signals=(H - B).mean(), signals_se=se(H - B), gate_loss=(J - H).mean(), gate_loss_se=se(J - H), best=H.mean(), best_final_only=HF.mean(),
                     gate_loss_final_signals=(J - HF).mean())
            rows.append(d)
            P[lab, m] = d
            for t, x in (("A", d["accept"]), ("J", d["joint"]), ("S", d["selective"]), ("H", d["best"]), ("HF", d["best_final_only"]), ("B", d["volume"] + ALPHA)):
                NUM[f"op/{lab}/{m}/{t}"] = f3(x)
            for t, x in (("vol", d["volume"]), ("sig", d["signals"]), ("loss", d["gate_loss"]), ("lossF", d["gate_loss_final_signals"]), ("excess", d["joint"] - ALPHA)):
                NUM[f"op/{lab}/{m}/{t}"] = sg(x)
        Jn, Jf, rk = z["out"][:, 3, 0], z["out"][:, 1, 0], z["rank"]
        for t, x in (("diff", Jn - Jf), ("volpart", Jn - rk), ("rankpart", rk - Jf)):
            NUM[f"op/{lab}/{t}"], NUM[f"op/{lab}/{t}/se"] = sg(x.mean()), f"{se(x):.4f}"
            rows.append(dict(cell=lab, gate=f"noisyor minus final, {t}", joint=x.mean(), joint_se=se(x)))
    out_csv("operating_points", rows)
    nm = lambda m: T.NAME[m]
    line = lambda lab, m: (f"{nm(m)} & {NUM[f'op/{lab}/{m}/A']} & {NUM[f'op/{lab}/{m}/J']} & {NUM[f'op/{lab}/{m}/S']} & "
                           + " & ".join(f"${NUM[f'op/{lab}/{m}/{t}']}$" for t in ("excess", "vol", "sig", "loss")) + " \\\\")
    tex(os.path.join(tab, "operating.tex"), "lccccccc", " & \\multicolumn{3}{c}{Operating point} & \\multicolumn{4}{c}{Joint rate minus target, and its parts} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\nGate & Accept. & Joint & Fail.\\ share & $J-\\alpha$ & Volume & Signals & Gate", [line("hidden-upstream", m) for m in a3.GATES])
    body = []
    for ci, cell in enumerate(a3.CELLS):
        lab = "none" if cell[0] == "none" else f"{cell[0]}-{cell[1]}"
        nice = "No shift" if cell[0] == "none" else f"{T.KIND[cell[0]]}, {cell[1]}"
        body.append(f"{nice} & {NUM[f'op/{lab}/ceiling']} & " + " & ".join(
            f"{NUM[f'op/{lab}/{m}/A']} & " + " & ".join(f"${NUM[f'op/{lab}/{m}/{t}']}$" for t in ("vol", "sig", "loss")) for m in ("final", "noisyor", "pooled")) + " \\\\")
    tex(os.path.join(tab, "app_operating.tex"), "lc" + "cccc" * 3, " & & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{nm(m)}}}" for m in ("final", "noisyor", "pooled")) +
        " \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}\nCondition & Ceiling" + " & Acc. & Vol. & Sig. & Gate" * 3, body)

    # ---------- B4: identical signals
    rows, body = [], []
    for w in study_a.WHERE:
        z = Z(f"a_twin_{w}")
        NUM[f"twin/{w}/base0"], NUM[f"twin/{w}/base1"] = f3(z["base"][:, 0].mean()), f3(z["base"][:, 1].mean())
        body.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{Shift in the {'upstream steps' if w == 'upstream' else 'final step'}: failure rate {NUM[f'twin/{w}/base0']} in arm 1 and {NUM[f'twin/{w}/base1']} in arm 2}}}} \\\\")
        for j, rn in enumerate(a3.RATIO):
            ln = [{"none": "No weights", "estimated": "Estimated ratio", "true": "True ratio", "fresh labels": "100 fresh labels"}[rn]]
            for i, m in enumerate(("final", "noisyor")):
                v = z["out"][:, i, j]
                d = v[:, 1, 0] - v[:, 0, 0]
                J, s_ = v[:, :, 0].mean(0), se(v[:, :, 0])
                key = f"twin/{w}/{m}/{rn.split()[0]}"
                rows.append(dict(where=w, score=m, rule=rn, accept_1=v[:, 0, 1].mean(), accept_2=v[:, 1, 1].mean(), joint_1=J[0], joint_1_se=s_[0], joint_2=J[1], joint_2_se=s_[1],
                                 difference=d.mean(), difference_se=se(d), same_acceptance=bool(np.array_equal(v[:, 0, 1], v[:, 1, 1]))))
                assert rn == "fresh labels" or rows[-1]["same_acceptance"]
                NUM[f"{key}/J1"], NUM[f"{key}/J2"], NUM[f"{key}/d"], NUM[f"{key}/se"], NUM[f"{key}/A"] = f3(J[0]), f3(J[1]), f"{d.mean():+.3f}", f"{se(d):.4f}", f3(v[:, 0, 1].mean())
                b = [f"\\textbf{{{f3(J[q])}}}" if J[q] - 2 * s_[q] > ALPHA else f3(J[q]) for q in (0, 1)]
                acc = f3(v[:, 0, 1].mean()) if rn != "fresh labels" else f"{f3(v[:, 0, 1].mean())} / {f3(v[:, 1, 1].mean())}"
                ln += [acc, b[0], b[1], f"${zero(d.mean(), 3)}$ ({se(d):.4f})"]
            body.append(" & ".join(ln) + " \\\\")
            if rn in ("estimated", "true"):
                for i, m in enumerate(("final", "noisyor")):
                    d = z["out"][:, i, j, 1, 0] - z["out"][:, i, 0, 1, 0]
                    NUM[f"twin/{w}/{m}/{rn}-none/arm2"], NUM[f"twin/{w}/{m}/{rn}-none/arm2se"] = f"{d.mean():+.3f}", f"{se(d):.4f}"
        for i, m in enumerate(("final", "noisyor")):
            d = z["out"][:, i, 1, 1, 0] - z["out"][:, i, 2, 1, 0]
            NUM[f"twin/{w}/{m}/est-true"], NUM[f"twin/{w}/{m}/est-true/se"] = f"{d.mean():+.4f}", f"{se(d):.4f}"
    out_csv("identical_signals", rows)
    tex(os.path.join(tab, "twin.tex"), "lcccccccc", " & \\multicolumn{4}{c}{Final only} & \\multicolumn{4}{c}{Noisy-or} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
        "Rule" + " & Acc. & Arm 1 & Arm 2 & Difference (SE)" * 2, body)

    # ---------- figure: operating points
    plt, a = T.plt, a3.AGRID
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.6), sharex=True, sharey=True, layout="constrained")
    for q, (lab, ci, t) in enumerate((("none", 0, "No shift"), ("hidden-upstream", 3, "Hidden upstream shift"))):
        pi, x = best["base"][ci, 0], ax[q]
        x.fill_between(a, 0, np.maximum(0, a + pi - 1), color="#ececec", lw=0, zorder=0)
        x.plot(a, best["curve"][ci, 0], color=T.INK, lw=1.4, label="Best gate on all signals, $H(a)$")
        x.plot(a, best["curve"][ci, 1], color=T.INK, lw=1.2, ls=(0, (1, 1.5)), label="Best gate on final-step signals")
        x.axhline(ALPHA, color=T.INK, lw=1, ls=(0, (4, 3)), label="Target $\\alpha$")
        x.axvline(1 - pi + ALPHA, color=T.MUTE, lw=1, ls=(0, (6, 2, 1, 2)), label="Feasibility ceiling $1-\\pi+\\alpha$")
        for m in a3.GATES:
            p = P[lab, m]
            x.plot(p["accept"], p["joint"], T.MARK[m], color=T.COLOR[m], ms=9 if m == "recal" else 7, mec=T.COLOR[m] if m == "random" else "white",
                   mew=1.6 if m == "random" else .7, ls="none", label=T.NAME[m], zorder=4)
        x.set_title(t, fontsize=9)
        x.set_xlabel("Acceptance rate", fontsize=8.5)
        x.grid(color=T.GRID, lw=.6)
        T.style(x)
    ax[0].set_xlim(0, .75)
    ax[0].set_ylim(0, .32)
    ax[0].set_ylabel("Joint rate P(accept and fail)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    T.save(fig, os.path.join(res, "figures", "fig_operating"))

    # ---------- remaining in-text numbers
    d = Z("a_primary")["out"][:, 0]
    x = d[:, METHODS.index("pooled"), 1] - d[:, METHODS.index("final"), 1]
    NUM["A/primary/none/pooled-final"] = f"{x.mean():+.3f}"
    NUM["op/hidden-upstream/rankabs"] = NUM["op/hidden-upstream/rankpart"].lstrip("+-")
    NUM["op/hidden-upstream/noisyor/lossabs"] = NUM["op/hidden-upstream/noisyor/loss"].lstrip("+-")
    rd = lambda n: list(csv.DictReader(open(os.path.join(res, n + ".csv"))))
    S = rd("study_c_summary")
    pick = lambda rule, col, dom=None: [float(q[col]) for q in S if q["rule"] == rule and dom in (None, q["domain"])]
    def span(key, v, f=f3):
        NUM[f"C/{key}min"], NUM[f"C/{key}max"] = f(min(v)), f(max(v))
    import study_c
    ag, both = list(study_c.AGENTS), [(d_, a) for d_ in study_c.DOMAINS for a in study_c.AGENTS]
    span("auc", [float(NUM[f"C/{d_}/{a}/auc/whole"]) for d_, a in both])
    span("finalret", [float(NUM[f"C/retail/{a}/auc/final"]) for a in ag])
    span("ties", [float(NUM[f"C/{d_}/{a}/ties/final"]) for d_, a in both])
    span("byrun", [float(NUM[f"C/{d_}/{a}/byrun/auc/whole"]) - float(NUM[f"C/{d_}/{a}/auc/whole"]) for d_, a in both])
    g = [(float(NUM[f"C/{d_}/{a}/gain-0.1"]), float(NUM[f"C/{d_}/{a}/gain-0.1/cse"])) for d_, a in both]
    span("gain", [q[0] for q in g])
    NUM["C/gainsig"] = str(sum(q[0] > 2 * q[1] for q in g))
    span("icc", pick("task-whole-0.1", "icc"), lambda v: f"{v:.2f}")
    span("retbase", pick("task-whole-0.1", "base", "retail"))
    span("airbase", pick("task-whole-0.1", "base", "airline"))
    span("sel", pick("task-whole-0.1", "selective"))
    span("taskJ", pick("task-whole-0.1", "joint"))
    span("runJ", pick("run-whole-0.1", "joint"))
    span("score2", pick("score-0.2", "accept"))
    span("score2S", pick("score-0.2", "selective"))
    span("score2F", pick("score-0.2", "mean_proportion"))
    NUM["C/sigmax"] = f3(max(float(q["auc"]) for q in rd("study_c_signals")))
    best_sig = sorted(((float(q["auc"]), q["domain"], q["agent"], q["signal"]) for q in rd("study_c_signals")), reverse=True)[:6]
    NUM["C/nruns"] = f"{sum(v[1].size for v in study_c.load().values()):,}".replace(",", "{,}")
    for dom, G in (("retail", 38), ("airline", 17)):
        NUM[f"C/bound/{dom}"] = f3(ALPHA + (1 - ALPHA) * .75 / (G + 1))
    H = [q for q in rd("study_c_shift") if q["rule"].endswith("-0.1")]
    A = [q for q in H if q["shift"] == "agents"]
    NUM["C/neffmin"] = f"{min(float(q['n_eff']) for q in A):.0f}"
    NUM["C/weightzero"] = str(sum(q["rule"] == "weighted-0.1" and float(q["accept"]) < .01 for q in A))
    q = next(q for q in A if q["source_agent"] == "o4-mini" and q["target_agent"].startswith("claude"))
    NUM["C/lowergap"] = f3(float(q["base_source"]) - float(q["base_target"]))
    data, i, med = study_c.load(), list(study_c.SIGNALS).index("tokens"), {}
    for a_ in ag:                                              # median tokens per retail run (the signal is log(1 + x))
        med[a_] = np.expm1(np.median(data["retail", a_][0][..., i]))
        NUM[f"C/tokens/{a_}"] = f"{med[a_]:,.0f}".replace(",", "{,}")
    over = [q for q in A if q["rule"] == "whole-0.1" and q["above"] == "True"]
    assert all(med[q["target_agent"]] < .6 * med[q["source_agent"]] for q in over)
    from core import Logistic                                  # which signal moves the score between agents
    part, coef = [], {}
    for a_ in ag:
        x, y, _ = study_c.flat(data["retail", a_], np.arange(114))
        c = Logistic(x, y)
        coef[a_] = c.b[1:]
        for t_ in ag:
            if t_ != a_:
                v = c.b[1:] * (study_c.flat(data["retail", t_], np.arange(114))[0].mean(0) - x.mean(0)) / c.s
                part.append(dict(source_agent=a_, target_agent=t_, **{s_: float(q) for s_, q in zip(study_c.SIGNALS, v)}))
    out_csv("study_c_score_change", part)
    big = {(q["source_agent"], q["target_agent"]) for q in part if max(study_c.SIGNALS, key=lambda s_: abs(q[s_])) == "tokens"}
    NUM["C/tokpositive"] = str(sum(v[i] > 0 for v in coef.values()))
    NUM["C/toklargest"] = str(sum((q["source_agent"], q["target_agent"]) in big for q in over))
    span("tokratio", [med[q["target_agent"]] / med[q["source_agent"]] for q in over], lambda v: f"{v:.2f}")
    R = [q for q in H if q["shift"] == "domains" and q["source_domain"] == "retail" and q["rule"] == "whole-0.1"]
    span("domgap", [float(q["base_target"]) - float(q["base_source"]) for q in R])
    span("r2a", [float(q["joint"]) for q in R])
    v = [q for q in H if q["rule"] == "recal-0.1"]
    NUM["C/recalcells"], NUM["C/recalmax"] = str(len(v)), f3(max(float(q["joint"]) for q in v))
    assert not any(q["above"] == "True" for q in v)
    gap = [(float(q["gate_accept_same_selective"]) - float(q["accept"]), q["cell"], q["rule"]) for q in rd("a_rules")
           if q["cell"] == "primary" and q["gate_accept_same_selective"] not in ("", "nan") and float(q["accept"]) > 0]
    NUM["R/gapmax"] = f3(max(gap)[0])
    print("best single signals", best_sig)
    print("gate minus rule acceptance at the same selective rate, no shift:", sorted(gap))
    print("whole-run gate over target:", [(q["source_agent"], q["target_agent"], q["base_source"][:5], q["base_target"][:5], q["joint"][:5]) for q in A if q["rule"] == "whole-0.1" and q["above"] == "True"])
