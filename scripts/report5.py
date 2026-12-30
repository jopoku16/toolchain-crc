"""Tables and numbers for the exploratory task checks of study C (Amendment 4), and for the comparison of
the whole-run and final-only gates after a change of agent."""
import os
import numpy as np
import study_c
import study_c2 as C2
from report2 import ratio


def main(res, NUM, T):
    f3 = T.f3
    Z = lambda n: np.load(os.path.join(res, "raw", n + ".npz"))
    csv = lambda n, r: T.write_csv(os.path.join(res, n + ".csv"), r)
    ag, al_ = list(study_c.AGENTS), [f"{a:g}" for a in C2.ALPHAS]
    pairs = [(ag[i], ag[j]) for i, j in study_c.PAIRS]
    vkey, vi = ["raw", "all"], [study_c.SCALING.index(v) for v in C2.VARIANTS]
    S = [Z(f"c_scaling_agents_{p}") for p in range(len(pairs))]
    y = {a: study_c.load()["retail", a][1] for a in ag}

    # ---------- joint task bootstrap; rates and standard errors are those of the main analysis
    b = Z("c_bootstrap")
    boot, plain, n = b["boot"], b["plain"].mean(0), S[0]["by_task"].shape[-1]
    P, rows = {}, []
    for v, vk in enumerate(vkey):
        for p, (src, tgt) in enumerate(pairs):
            for k, a in enumerate(al_):
                z = S[p]
                J, sJ = ratio(z["by_task"][vi[v], study_c.SHIFT.index(f"whole-{a}"), 0], z["runs"][vi[v]][0], n)
                x = boot[:, v, p, k]
                P[vk, p, a] = q = dict(signals=C2.VARIANTS[v], source=src, target=tgt, alpha=float(a), joint=J, se_tasks=sJ, se_bootstrap=x.std(ddof=1),
                                       bootstrap_mean=x.mean(), no_resampling=plain[v, p, k], above_tasks=bool(J - 2 * sJ > float(a)),
                                       above_bootstrap=bool(J - 2 * x.std(ddof=1) > float(a)),
                                       raw_minus_scaled_se=(boot[:, 0, p, k] - boot[:, 1, p, k]).std(ddof=1))
                rows.append(q)
    csv("study_c_task_bootstrap", rows)
    margin = lambda q: q["joint"] - 2 * q["se_bootstrap"] - q["alpha"]
    for vk in vkey:
        for a in al_:
            q = [P[vk, p, a] for p in range(len(pairs))]
            NUM[f"BT/{vk}-{a}/before"], NUM[f"BT/{vk}-{a}/after"] = str(sum(r["above_tasks"] for r in q)), str(sum(r["above_bootstrap"] for r in q))
    NUM["BT/close"] = str(sum(0 < margin(P["raw", p, "0.1"]) < 0.01 for p in range(len(pairs))))
    NUM["BT/ratio"] = f"{np.median([r['se_bootstrap'] / r['se_tasks'] for r in rows]):.1f}"
    NUM["BT/gap"] = f3(max(abs(r["no_resampling"] - r["joint"]) for r in rows))
    ex = [r["joint"] - r["bootstrap_mean"] for r in rows if r["above_tasks"] and r["signals"] == "raw"]
    NUM["BT/lowmin"], NUM["BT/lowmax"] = f3(min(ex)), f3(max(ex))
    for a in al_:
        d = [abs(P["raw", p, a]["joint"] - P["all", p, a]["joint"]) > 2 * P["raw", p, a]["raw_minus_scaled_se"] for p in range(len(pairs))]
        NUM[f"BT/paired-{a}"] = str(sum(d))
    NUM["BT/n"], NUM["BT/splits"], NUM["BT/plain"] = str(C2.BOOT), str(C2.BOOT_SPLITS), str(C2.PLAIN * C2.PLAIN_SPLITS)
    assert min(ex) > 0                                              # stated in words in the text
    print("bootstrap, pairs above before and after:", {k: v for k, v in NUM.items() if k.startswith("BT/")})

    # ---------- tasks that version 1.0.0 left unchanged
    t = Z("c_task_sets")
    kept, key = t["kept"], t["key"]

    def table(i, tasks):
        out = {}
        for v, vk in enumerate(vkey):
            for p, (src, tgt) in enumerate(pairs):
                for k, a in enumerate(al_):
                    J, s = ratio(t["fails"][i, v, p, k][tasks], t["runs"][i][tasks], len(tasks))
                    out[vk, p, a] = dict(signals=C2.VARIANTS[v], source=src, target=tgt, alpha=float(a), joint=J, se=s, base_source=y[src][tasks].mean(),
                                         base_target=y[tgt][tasks].mean(), above=bool(J - 2 * s > float(a)))
        return out
    count = lambda q: {f"{vk}-{a}": sum(q[vk, p, a]["above"] for p in range(len(pairs))) for vk in vkey for a in al_}
    U = table(0, kept)
    csv("study_c_unchanged_tasks", U.values())
    sets = {int(k): i for i, k in enumerate(key)}
    ctl = [count(table(sets[k], j)) for k, j, _ in C2.task_sets(kept) if 1 <= k <= C2.CONTROLS]
    rep = [count(table(sets[1001 + k], kept)) for k in range(C2.REPEATS)]
    csv("study_c_unchanged_control", ctl)
    csv("study_c_unchanged_repeats", rep)
    NUM["UT/n"], NUM["UT/changed"], NUM["UT/third"], NUM["UT/samecriteria"] = str(len(kept)), str(C2.N - len(kept)), str(len(kept) // 3), str(int(t["same_criteria"]))
    NUM["UT/controls"], NUM["UT/repeats"], NUM["UT/short"], NUM["UT/long"] = str(C2.CONTROLS), str(C2.REPEATS), str(C2.SHORT), str(C2.LONG)
    full = count(table(sets[999], np.arange(C2.N)))
    for c, v in count(U).items():
        x, r = np.array([q[c] for q in ctl]), [q[c] for q in rep]
        lo, hi = (f"{np.quantile(x, q):.0f}" for q in (.05, .95))
        NUM[f"UT/{c}/k"], NUM[f"UT/{c}/lo"], NUM[f"UT/{c}/hi"], NUM[f"UT/{c}/full"] = str(v), lo, hi, str(full[c])
        NUM[f"UT/{c}/repmin"], NUM[f"UT/{c}/repmax"] = str(min(r)), str(max(r))
        print(f"unchanged tasks {c}: {v} above | random sets {x.mean():.2f}, {lo} to {hi} | repeats {np.bincount(r, minlength=6)} | all tasks {full[c]}")

    # facts stated in words in the text
    assert (NUM["BT/close"], NUM["BT/raw-0.1/after"], NUM["BT/all-0.1/before"], NUM["BT/all-0.1/after"], NUM["BT/all-0.2/after"]) == ("2", "5", "1", "0", "1")
    assert NUM["UT/raw-0.2/lo"] == NUM["UT/raw-0.2/hi"] and int(NUM["UT/raw-0.2/k"]) > int(NUM["UT/raw-0.2/hi"]) and NUM["UT/samecriteria"] == "0"
    assert all(int(NUM[f"UT/{c}/lo"]) <= int(NUM[f"UT/{c}/k"]) <= int(NUM[f"UT/{c}/hi"]) for c in ("raw-0.1", "all-0.1", "all-0.2"))
    assert NUM["rev/degraded/upstream"] == NUM["rev/degraded/k"]

    # ---------- table of both checks
    bold = lambda x, hit: f"\\textbf{{{f3(x)}}}" if hit else f3(x)
    body = []
    for vk, lab in zip(vkey, ("Raw signals", "All signals scaled")):
        body.append(("\\addlinespace\n" if vk == "all" else "") + f"\\multicolumn{{13}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for p, (src, tgt) in enumerate(pairs):
            line = [f"{src} $\\to$ {tgt}"]
            for a in al_:
                q, u = P[vk, p, a], U[vk, p, a]
                line += [bold(q["joint"], q["above_tasks"]), f3(q["se_tasks"]), bold(q["se_bootstrap"], q["above_bootstrap"]), f3(q["bootstrap_mean"]),
                         f"{bold(u['joint'], u['above'])} ({f3(u['se'])[1:]})"]
            line += [f"${P['raw', p, a]['joint'] - P['all', p, a]['joint']:+.3f}$ ({f3(P['raw', p, a]['raw_minus_scaled_se'])[1:]})" if vk == "raw" else "" for a in al_]
            body.append(" & ".join(line) + " \\\\")
    T.tex(os.path.join(res, "tables", "task_checks.tex"), "l" + "c" * 12, " & \\multicolumn{5}{c}{$\\alpha=0.10$} & \\multicolumn{5}{c}{$\\alpha=0.20$} & \\multicolumn{2}{c}{Raw minus scaled} \\\\\n"
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-13}\nCalibrated on $\\to$ used on" + " & Joint & SE & Boot.\\ SE & Boot.\\ mean & Unchanged" * 2 + " & $0.10$ & $0.20$", body)

    # ---------- whole-run against final-only gate after a change of agent: lower failure share and higher joint rate at once
    sign = clear = 0
    for v, vk in zip(vi, vkey):
        for a in al_:
            k = 0
            for z in S:
                N, B = z["runs"][v][0].astype(float), z["by_task"][v].astype(float)
                w, f = B[study_c.SHIFT.index(f"whole-{a}")], B[study_c.SHIFT.index(f"final-{a}")]
                dJ, sJ = ratio(w[0] - f[0], N, n)
                rw, rf = w[0].sum() / w[1].sum(), f[0].sum() / f[1].sum()
                e = (w[0] - rw * w[1]) / w[1].sum() - (f[0] - rf * f[1]) / f[1].sum()
                sS = np.sqrt(n / (n - 1) * np.sum(e ** 2))
                k += dJ > 0 and rw < rf
                clear += dJ > 2 * sJ and rf - rw > 2 * sS
            NUM[f"CR/{vk}-{a}"], sign = str(int(k)), sign + k
    NUM["CR/clear"], NUM["CR/sign"], NUM["CR/n"] = str(int(clear)), str(int(sign)), str(len(S) * len(vi) * len(al_))
    assert clear == 0
    print("agents, whole-run against final-only gate:", {k: v for k, v in NUM.items() if k.startswith("CR/")})
