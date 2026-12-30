"""Turn results/raw into CSV files, LaTeX tables, the number file and figures."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ALPHA, COVER, METHODS, SCORES
import study_a
import study_b
from report2 import ratio

NAME = {"random": "Random", "final": "Final only", "retrieval": "Retrieval only", "noisyor": "Noisy-or",
        "max": "Maximum", "pooled": "Pooled logistic", "weighted": "Weighted noisy-or",
        "recal": "Recalibrated noisy-or", "finallabel": "Final only, final label"}
SHORT = {"random": "Random", "final": "Final", "retrieval": "Retr.", "noisyor": "Noisy-or", "max": "Max.",
         "pooled": "Pooled", "weighted": "Weighted", "recal": "Recal.", "finallabel": "Final label"}
SETNAME = {"primary": "Primary", "weak": "Weak signals", "strong": "Strong signals", "indep": "Independent steps",
           "corr": "Correlated steps", "finalheavy": "Final step dominates"}
SETHEAD = {"primary": "Primary", "weak": "Weak", "strong": "Strong", "indep": "Indep.", "corr": "Corr.",
           "finalheavy": "Final dom."}
KIND = {"none": "None", "observable": "Observable", "partly": "Partly visible", "hidden": "Hidden",
        "degraded": "Degraded"}
CONDB = {"none": "None", "stale": "Stale index", "dropped": "Dropped words", "topic": "Topic change",
         "growth": "Index growth"}
INK, MUTE, GRID = "#191919", "#666666", "#dddddd"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
COLOR = {"random": GREY, "final": ORANGE, "retrieval": AQUA, "noisyor": BLUE, "max": BLUE, "pooled": BLUE,
         "weighted": BLUE, "recal": BLUE, "finallabel": ORANGE}
MARK = {"random": "x", "final": "o", "retrieval": "^", "noisyor": "o", "max": "s", "pooled": "D",
        "weighted": "P", "recal": "*", "finallabel": "v"}
NUM = {}


def f3(x):
    return "--" if not np.isfinite(x) else f"{x:.3f}"


def se(x):
    return np.std(x, axis=0, ddof=1) / np.sqrt(len(x))


def flag(j, s):
    return "above" if j - 2 * s > ALPHA else "below" if j + 2 * s < ALPHA else "at"


def summarise(out, base, key, base0=None, j0=None):
    """out: reps x methods x (joint, accept, auc, any). Returns rows and fills NUM."""
    rows, pi = [], base.mean()
    NUM[f"{key}/base"] = f3(pi)
    for i, m in enumerate(METHODS):
        j, a = out[:, i, 0], out[:, i, 1]
        J, A, sJ = j.mean(), a.mean(), se(j)
        S = J / A if A > 0 else np.nan
        sS = se((j - S * a) / A) if A > 0 else np.nan
        r = dict(method=m, base=pi, auc=np.nanmean(out[:, i, 2]), joint=J, joint_se=sJ, flag=flag(J, sJ),
                 share_above=np.mean(j > ALPHA), accept=A, accept_se=se(a), selective=S, selective_se=sS,
                 share_none_accepted=1 - out[:, i, 3].mean())
        if j0 is not None and m not in ("weighted", "recal", "finallabel"):
            r["base_ratio"] = pi / base0
            r["pass_ratio"] = (J / pi) / (j0[i] / base0)
            NUM[f"{key}/{m}/passratio"] = f"{r['pass_ratio']:.2f}"
            NUM[f"{key}/baseratio"] = f"{r['base_ratio']:.2f}"
        rows.append(r)
        for t, v in (("J", J), ("A", A), ("S", S), ("AUC", r["auc"]), ("share", r["share_above"])):
            NUM[f"{key}/{m}/{t}"] = f3(v)
    return rows


def write_csv(path, rows):
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def tex(path, cols, head, body):
    with open(path, "w", newline="\n") as f:
        f.write("\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n")
        f.write("\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")


def mark(r):
    v = f3(r["joint"])
    return f"\\textbf{{{v}}}" if r["flag"] == "above" else v


def weighted_row(extra, joint_w, label, key):
    d = extra[:, 2] - joint_w
    r = dict(label, n_eff=extra[:, 1].mean(), weighted_joint=joint_w.mean(), matched_unweighted_joint=extra[:, 2].mean(),
             difference=d.mean(), difference_se=se(d), share_test_no_threshold=extra[:, 3].mean())
    NUM[f"{key}/neff"] = f"{r['n_eff']:.0f}"
    NUM[f"{key}/matched"] = f3(r["matched_unweighted_joint"])
    NUM[f"{key}/matcheddiff"] = f"{r['difference']:.4f}"
    NUM[f"{key}/matcheddiffse"] = f"{r['difference_se']:.4f}"
    return r


def paired(out, a, b):
    d = out[:, METHODS.index(a), 1] - out[:, METHODS.index(b), 1]
    return d.mean(), se(d)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTE)
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.set_axisbelow(True)


def dots(ax, rows, order, stat, target=True):
    rows = {r["method"]: r for r in rows}
    for i, m in enumerate(order):
        r = rows[m]
        ax.errorbar(r[stat], i, xerr=2 * r[stat + "_se"], fmt=MARK[m], color=COLOR[m], ms=6.5 if m != "recal" else 9,
                    lw=1.4, mec=COLOR[m] if m == "random" else "white", mew=1.6 if m == "random" else 0.7)
    if target:
        ax.axvline(ALPHA, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_yticks(range(len(order)), [NAME[m] for m in order])
    ax.grid(axis="x", color=GRID, lw=0.6)
    style(ax)


def save(fig, path):
    fig.savefig(path + ".pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(path + ".png", dpi=130)
    plt.close(fig)


def main(res):
    raw, tab, figs = (os.path.join(res, d) for d in ("raw", "tables", "figures"))
    os.makedirs(tab, exist_ok=True)
    os.makedirs(figs, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    A, rowsA, weights, checks, curves, pairs = {}, [], [], [], [], []

    # ---------- study A
    for s in study_a.SETTINGS:
        z = np.load(os.path.join(raw, f"a_{s}.npz"))
        out, extra, curve, cells = z["out"], z["extra"], z["curve"], study_a.cells(s)
        j0, b0 = out[:, 0, :, 0].mean(0), extra[:, 0, 0].mean()
        for c, cell in enumerate(cells):
            key = f"A/{s}/" + ("none" if cell[0] == "none" else f"{cell[0]}-{cell[1]}-{cell[2]:g}")
            lab = dict(setting=s, shift=cell[0], where=cell[1], delta=cell[2])
            rows = summarise(out[:, c], extra[:, c, 0], key, b0, j0)
            A[key] = rows
            rowsA += [dict(lab, **r) for r in rows]
            weights.append(weighted_row(extra[:, c], out[:, c, METHODS.index("weighted"), 0], lab, key))
            for a, b in (("noisyor", "final"), ("noisyor", "pooled"), ("noisyor", "max")):
                d, sd = paired(out[:, c], a, b)
                pairs.append(dict(lab, a=a, b=b, accept_difference=d, accept_difference_se=sd))
                NUM[f"{key}/{a}-{b}"], NUM[f"{key}/{a}-{b}/se"] = f"{d:+.3f}", f"{sd:.3f}"
            for i, m in enumerate(SCORES):
                for q, v, e in zip(COVER, curve[:, c, i].mean(0), se(curve[:, c, i])):
                    curves.append(dict(study="A", **lab, method=m, accepted_percent=int(q), failure_rate=v, se=e))
        ex = z["exact"].mean()
        for i, m in enumerate(METHODS[:6]):
            checks.append(dict(setting=s, method=m, exact=ex, simulated=j0[i], se=se(out[:, 0, i, 0]),
                               z=(j0[i] - ex) / se(out[:, 0, i, 0] - z["exact"])))
        NUM[f"A/{s}/exact"] = f"{ex:.4f}"
    write_csv(os.path.join(res, "study_a_summary.csv"), rowsA)
    write_csv(os.path.join(res, "study_a_weighted.csv"), weights)
    write_csv(os.path.join(res, "study_a_exact_check.csv"), checks)
    write_csv(os.path.join(res, "study_a_acceptance_differences.csv"), pairs)
    NUM["maxz"] = f"{max(abs(r['z']) for r in checks):.1f}"
    mc = [r["joint_se"] for r in rowsA if r["method"] != "recal"]
    NUM["A/maxseJ"] = f"{max(mc):.4f}"
    NUM["A/maxseJrecal"] = f"{max(r['joint_se'] for r in rowsA if r['method'] == 'recal'):.4f}"
    NUM["A/minS"] = f3(min(r["selective"] for r in rowsA if r["method"] in METHODS[:6] + ["weighted", "recal"]))
    NUM["A/minSnone"] = f3(min(r["selective"] for r in rowsA if r["shift"] == "none" and r["method"] in METHODS[:6]))
    un = [r for r in rowsA if r["shift"] in ("hidden", "partly", "observable") and r["method"] in SCORES]
    NUM["A/shiftcells"], NUM["A/shiftabove"] = str(len(un)), str(sum(r["flag"] == "above" for r in un))
    rc = [r for r in rowsA if r["method"] == "recal"]
    NUM["A/recalmax"], NUM["A/recalabove"], NUM["A/cells"] = (
        f3(max(r["joint"] for r in rc)), str(sum(r["flag"] == "above" for r in rc)), str(len(rc)))
    grp = lambda **kw: [r for r in rowsA if all(r[k] in v for k, v in kw.items())]
    for tag, sel in (("hid", grp(shift=["hidden"], method=SCORES)), ("wpart", grp(shift=["partly"], method=["weighted"])),
                     ("npart", grp(shift=["partly"], method=["noisyor"])), ("whid", grp(shift=["hidden"], method=["weighted"]))):
        NUM[f"A/{tag}cells"], NUM[f"A/{tag}above"] = str(len(sel)), str(sum(r["flag"] == "above" for r in sel))
    wo = [r["joint"] for r in grp(shift=["observable"], method=["weighted"])]
    NUM["A/wobsmin"], NUM["A/wobsmax"] = f3(min(wo)), f3(max(wo))
    NUM["A/maxmatched"] = f"{max(abs(r['difference']) for r in weights):.4f}"
    for s in study_a.SETTINGS:                            # lower bound of the selective rate for a perfect score
        j, pi = float(NUM[f"A/{s}/exact"]), float(NUM[f"A/{s}/none/base"])
        NUM[f"A/{s}/floor"] = f3(j / (j + 1 - pi))
    for nm, delt in (("0.5", .5), ("1", 1.), ("1.5", 1.5)):
        d = delt * np.array([1, 1, 0.])
        sx = .36 * (.7 * np.eye(3) + .3) + .64 * np.eye(3)
        from math import erf, sqrt
        NUM[f"tv/{nm}"] = f"{erf(sqrt(d @ np.linalg.solve(sx, d)) / 2 / sqrt(2)):.3f}"
        NUM[f"tv/{nm}/bound"] = f"{ALPHA + float(NUM[f'tv/{nm}']):.3f}"

    show = ["random", "final", "retrieval", "noisyor", "max", "pooled", "finallabel"]
    body = []
    for t, stat in (("AUC for run failure", "auc"), ("Joint rate $\\Prob$(accept and fail)", "joint"),
                    ("Acceptance rate", "accept"), ("Selective failure rate $\\Prob$(fail $\\mid$ accept)", "selective")):
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{t}}}}} \\\\")
        for m in show:
            v = [next(r for r in A[f"A/{s}/none"] if r["method"] == m) for s in study_a.SETTINGS]
            body.append(NAME[m] + " & " + " & ".join(mark(r) if stat == "joint" else f3(r[stat]) for r in v) + " \\\\")
        if stat != "selective":
            body.append("\\addlinespace")
    body += ["\\midrule", "Base failure rate & " + " & ".join(NUM[f"A/{s}/none/base"] for s in study_a.SETTINGS) + " \\\\"]
    tex(os.path.join(tab, "noshift.tex"), "lcccccc", " & " + " & ".join(SETHEAD.values()), body)

    order = ["random", "final", "retrieval", "noisyor", "max", "pooled", "weighted", "recal"]

    def shift_rows(s, deltas, stats=("joint",)):
        b = []
        for d in deltas:
            for w in study_a.WHERE:
                for k in study_a.KINDS:
                    key = f"A/{s}/{k}-{w}-{d:g}"
                    r = {x["method"]: x for x in A[key]}
                    b.append((k, w, d, key, r))
        return b

    def block(rows, fn, ncol):
        b, last = [], None
        for k, w, d, key, r in rows:
            if w != last:
                b.append(("" if last is None else "\\addlinespace\n") +
                         f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{Shift in the {'upstream steps' if w == 'upstream' else 'final step'}}}}} \\\\")
                last = w
            b.append(KIND[k] + " & " + fn(key, r) + " \\\\")
        return b

    base = lambda key: NUM[f"{key}/base"]
    none = {r["method"]: r for r in A["A/primary/none"]}
    jrow = lambda key, r: base(key) + " & " + " & ".join(mark(r[m]) for m in order)
    head = "Condition & Base rate & " + " & ".join(SHORT[m] for m in order)
    tex(os.path.join(tab, "shift_joint.tex"), "l" + "c" * 9, head,
        ["No shift & " + jrow("A/primary/none", none) + " \\\\", "\\addlinespace"] + block(shift_rows("primary", [1.0]), jrow, 10))
    sub = ["final", "noisyor", "pooled", "weighted", "recal"]
    asrow = lambda key, r: " & ".join(f3(r[m]["accept"]) for m in sub) + " & " + " & ".join(f3(r[m]["selective"]) for m in sub)
    tex(os.path.join(tab, "shift_accept.tex"), "l" + "c" * 10,
        " & \\multicolumn{5}{c}{Acceptance rate} & \\multicolumn{5}{c}{Selective failure rate} \\\\\n"
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\nCondition & " + " & ".join([SHORT[m] for m in sub] * 2),
        ["No shift & " + asrow("", none) + " \\\\", "\\addlinespace"] + block(shift_rows("primary", [1.0]), asrow, 11))
    dec = ["random", "final", "retrieval", "noisyor", "pooled"]
    drow = lambda key, r: NUM[f"{key}/baseratio"] + " & " + " & ".join(NUM[f"{key}/{m}/passratio"] for m in dec)
    tex(os.path.join(tab, "decomposition.tex"), "l" + "c" * 6,
        " & & \\multicolumn{5}{c}{$F_1'(\\lambda)/F_1(\\lambda)$} \\\\\n\\cmidrule(lr){3-7}\nCondition & $\\pi'/\\pi$ & "
        + " & ".join(SHORT[m] for m in dec), block(shift_rows("primary", [1.0]), drow, 7))
    W = {(r["setting"], r["shift"], r["where"], r["delta"]): r for r in weights}
    wrow = lambda k, w, d: (lambda r: f"{r['n_eff']:.0f} & {f3(r['weighted_joint'])} & {f3(r['matched_unweighted_joint'])} & "
                            f"${1e4 * r['difference']:.1f}$ ({1e4 * r['difference_se']:.1f}) & {f3(r['share_test_no_threshold'])}")(W[("primary", k, w, d)])
    tex(os.path.join(tab, "weighted.tex"), "lccccc",
        "Condition & $n_{\\mathrm{eff}}$ & Weighted & Unweighted, matched & Difference (SE) & No threshold",
        ["No shift & " + wrow("none", "none", 0.0) + " \\\\", "\\addlinespace"] +
        block([(k, w, 1.0, (k, w), None) for w in study_a.WHERE for k in study_a.KINDS], lambda key, r: wrow(*key, 1.0), 6))
    parts = []
    for s in list(study_a.SETTINGS)[1:]:
        parts += [("\\addlinespace\n" if parts else "") + f"\\multicolumn{{10}}{{l}}{{\\textbf{{{SETNAME[s]}}}}} \\\\"]
        parts += [f"{KIND[k]}, {w} & " + jrow(key, r) + " \\\\" for k, w, d, key, r in shift_rows(s, [1.0])]
    tex(os.path.join(tab, "app_settings.tex"), "l" + "c" * 9, head, parts)
    parts = []
    for d in (0.5, 1.5):
        parts += [("\\addlinespace\n" if parts else "") + f"\\multicolumn{{10}}{{l}}{{\\textbf{{$\\delta={d}$}}}} \\\\"]
        parts += [f"{KIND[k]}, {w} & " + jrow(key, r) + " \\\\" for k, w, _, key, r in shift_rows("primary", [d])]
    tex(os.path.join(tab, "app_delta.tex"), "l" + "c" * 9, head, parts)

    # ---------- sweeps
    z = np.load(os.path.join(raw, "sweeps.npz"))
    rows, body = [], []
    for i, al in enumerate(study_a.SWEEP_ALPHA):
        line = [f"{al:.2f}"]
        for t, lab in enumerate(("none", "partly-upstream")):
            for q, m in enumerate(study_a.SWEEP_SCORES):
                v = z["alpha"][:, t, i, q]
                J, s_, ac = v[:, 0].mean(), se(v[:, 0]), v[:, 1].mean()
                fl = "above" if J - 2 * s_ > al else "below" if J + 2 * s_ < al else "at"
                rows.append(dict(alpha=al, condition=lab, method=m, joint=J, joint_se=s_, flag=fl, accept=ac,
                                 selective=J / ac, exact=z["ex_alpha"][:, i].mean() if t == 0 else np.nan))
                line.append(f"\\textbf{{{J:.3f}}}" if fl == "above" else f"{J:.3f}")
                NUM[f"alpha/{al}/{lab}/{m}/J"], NUM[f"alpha/{al}/{lab}/{m}/A"] = f3(J), f3(ac)
                NUM[f"alpha/{al}/{lab}/{m}/S"] = f3(J / ac)
        body.append(" & ".join(line) + " \\\\")
    write_csv(os.path.join(res, "sweep_alpha.csv"), rows)
    hd = " & ".join(SHORT[m] for m in study_a.SWEEP_SCORES)
    tex(os.path.join(tab, "alpha.tex"), "c" * 9, " & \\multicolumn{4}{c}{No shift} & \\multicolumn{4}{c}{Partly visible upstream shift} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n$\\alpha$ & " + hd + " & " + hd, body)
    rows, body = [], []
    for i, n in enumerate(study_a.SWEEP_N):
        line = [str(n), f"{z['ex_n'][:, i].mean():.4f}"]
        for q, m in enumerate(study_a.SWEEP_SCORES):
            v = z["n"][:, i, q]
            rows.append(dict(n=n, method=m, exact=z["ex_n"][:, i].mean(), joint=v[:, 0].mean(), joint_se=se(v[:, 0]),
                             joint_sd=v[:, 0].std(ddof=1), accept=v[:, 1].mean()))
            NUM[f"n/{n}/{m}/sd"], NUM[f"n/{n}/{m}/A"] = f3(rows[-1]["joint_sd"]), f3(rows[-1]["accept"])
        line += [f"{r['joint']:.4f}" for r in rows[-4:]] + [f"{r['accept']:.3f}" for r in rows[-4:]]
        body.append(" & ".join(line) + " \\\\")
        NUM[f"n/{n}/exact"] = line[1]
    write_csv(os.path.join(res, "sweep_n.csv"), rows)
    tex(os.path.join(tab, "app_n.tex"), "c" * 10, " & & \\multicolumn{4}{c}{Joint rate} & \\multicolumn{4}{c}{Acceptance rate} \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n$n$ & Exact & " + hd + " & " + hd, body)

    # ---------- study B
    z = np.load(os.path.join(raw, "b.npz"))
    B, rowsB, wB = {}, [], []
    for c, cond in enumerate(study_b.CONDITIONS):
        rows = summarise(z["out"][:, c], z["extra"][:, c, 0], f"B/{cond}")
        B[cond] = rows
        rowsB += [dict(condition=cond, retrieval_failure=z["extra"][:, c, 4].mean(),
                       final_failure=z["extra"][:, c, 5].mean(), **r) for r in rows]
        NUM[f"B/{cond}/retfail"], NUM[f"B/{cond}/finfail"] = f3(rowsB[-1]["retrieval_failure"]), f3(rowsB[-1]["final_failure"])
        wB.append(weighted_row(z["extra"][:, c], z["out"][:, c, METHODS.index("weighted"), 0], dict(condition=cond), f"B/{cond}"))
        for a, b in (("noisyor", "final"), ("noisyor", "pooled"), ("retrieval", "final"), ("noisyor", "retrieval")):
            d, sd = paired(z["out"][:, c], a, b)
            NUM[f"B/{cond}/{a}-{b}"], NUM[f"B/{cond}/{a}-{b}/se"] = f"{d:+.3f}", f"{sd:.3f}"
        for i, m in enumerate(SCORES):
            for q, v, e in zip(COVER, z["curve"][:, c, i].mean(0), se(z["curve"][:, c, i])):
                curves.append(dict(study="B", setting="squad", shift=cond, where="", delta=0.0, method=m,
                                   accepted_percent=int(q), failure_rate=v, se=e))
    write_csv(os.path.join(res, "study_b_summary.csv"), rowsB)
    write_csv(os.path.join(res, "study_b_weighted.csv"), wB)
    write_csv(os.path.join(res, "matched_acceptance_curves.csv"), curves)
    NUM["B/dropped/maxunw"] = f3(max(r["joint"] for r in B["dropped"] if r["method"] in SCORES[1:]))
    NUM["B/dropped/minunw"] = f3(min(r["joint"] for r in B["dropped"] if r["method"] in SCORES[1:]))
    NUM["B/minS"] = f3(min(r["selective"] for r in rowsB))
    NUM["B/maxseJ"] = f"{max(r['joint_se'] for r in rowsB):.4f}"
    body, om = [], order + ["finallabel"]
    for t, stat in (("AUC for run failure", "auc"), ("Joint rate", "joint"), ("Acceptance rate", "accept"),
                    ("Selective failure rate", "selective")):
        body.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{t}}}}} \\\\")
        for m in om:
            if stat == "auc" and m in ("weighted", "recal"):
                continue
            v = [next(r for r in B[c] if r["method"] == m) for c in study_b.CONDITIONS]
            body.append(NAME[m] + " & " + " & ".join(mark(r) if stat == "joint" else f3(r[stat]) for r in v) + " \\\\")
        if stat != "selective":
            body.append("\\addlinespace")
    body += ["\\midrule"] + [f"{n} & " + " & ".join(NUM[f"B/{c}/{k}"] for c in study_b.CONDITIONS) + " \\\\" for n, k in
                             (("Run failure rate", "base"), ("Retrieval failure rate", "retfail"), ("Final failure rate", "finfail"))]
    tex(os.path.join(tab, "squad.tex"), "lccccc", " & " + " & ".join(CONDB.values()), body)

    import report2
    import sys
    report2.main(res, NUM, sys.modules[__name__])
    import report3
    report3.main(res, NUM, sys.modules[__name__])
    import report4
    report4.main(res, NUM, sys.modules[__name__])
    import report5
    report5.main(res, NUM, sys.modules[__name__])
    import report6
    report6.main(res, NUM, sys.modules[__name__])
    import report7
    report7.main(res, sys.modules[__name__])
    import report8
    report8.main(res, NUM, sys.modules[__name__])
    with open(os.path.join(res, "numbers.tex"), "w", newline="\n") as f:
        f.write("% written by run_all.py; do not edit\n")
        for k, v in NUM.items():
            f.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v.replace('-0.', '$-$0.').replace('+0.', '0.') if v[0] in '+-' and v != '--' else v}}}\n")

    # ---------- figures
    ord1 = ["random", "final", "retrieval", "noisyor", "max", "pooled", "finallabel"]
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True, layout="constrained")
    for a, stat, t in zip(ax, ("joint", "accept", "selective"),
                          ("(a) Joint rate", "(b) Acceptance rate", "(c) Selective failure rate")):
        dots(a, A["A/primary/none"], ord1, stat, target=stat != "accept")
        a.set_xlim(0)
        a.set_title(t, fontsize=9)
    save(fig, os.path.join(figs, "fig_noshift"))

    fig, ax = plt.subplots(2, 4, figsize=(6.6, 4.5), sharex=True, sharey=True, layout="constrained")
    for i, w in enumerate(study_a.WHERE):
        for j, k in enumerate(study_a.KINDS):
            dots(ax[i, j], A[f"A/primary/{k}-{w}-1"], order, "joint")
            ax[i, j].set_title(f"{KIND[k]},\n{w}", fontsize=8.5)
    ax[0, 0].set_xlim(0)
    fig.supxlabel("Joint rate P(accept and fail)", fontsize=9)
    save(fig, os.path.join(figs, "fig_shift"))

    def curve_panel(ax, sel, base_rate):
        for m, ls in (("final", "-"), ("retrieval", "--"), ("noisyor", "-"), ("pooled", ":")):
            v = [c["failure_rate"] for c in curves if c["method"] == m and sel(c)]
            ax.plot(COVER / 100, v, ls, color=COLOR[m] if m != "pooled" else INK, lw=1.7, label=NAME[m])
        ax.axhline(base_rate, color=MUTE, lw=0.8, zorder=0)
        ax.set_xlim(0, 1)
        ax.grid(color=GRID, lw=0.6)
        style(ax)

    pan = [("No shift", "none", "none", 0.0), ("Partly visible, upstream", "partly", "upstream", 1.0),
           ("Partly visible, final", "partly", "final", 1.0), ("Hidden, upstream", "hidden", "upstream", 1.0)]
    fig, ax = plt.subplots(1, 4, figsize=(6.6, 2.7), sharey=True, layout="constrained")
    for a, (t, k, w, d) in zip(ax, pan):
        key = "A/primary/" + ("none" if k == "none" else f"{k}-{w}-1")
        curve_panel(a, lambda c: c["study"] == "A" and c["setting"] == "primary" and (c["shift"], c["where"], c["delta"]) == (k, w, d),
                    float(NUM[f"{key}/base"]))
        a.set_title(t.replace(", ", ",\n"), fontsize=8.5)
        a.set_xlabel("Share accepted", fontsize=8.5)
    ax[0].set_ylim(0)
    ax[0].set_ylabel("Failure rate among accepted")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    save(fig, os.path.join(figs, "fig_matched"))

    fig, ax = plt.subplots(2, 5, figsize=(6.6, 4.4), sharex="row", sharey="row", layout="constrained")
    for j, c in enumerate(study_b.CONDITIONS):
        e = np.load(os.path.join(raw, "b_ext_squad.npz"))            # standard errors with articles as units
        N = e["runs"][j, 0]
        rows = [dict(r, joint_se=ratio(e["by_cluster"][j, METHODS.index(r["method"]), 0], N, int(np.sum(N > 0)))[1]) for r in B[c]]
        dots(ax[0, j], rows, order, "joint")
        ax[0, j].set_title(CONDB[c], fontsize=8.5)
        curve_panel(ax[1, j], lambda r: r["study"] == "B" and r["shift"] == c, float(NUM[f"B/{c}/base"]))
    ax[0, 0].set_xlim(0)
    ax[0, 2].set_xlabel("Joint rate P(accept and fail)", fontsize=8.5)
    ax[1, 2].set_xlabel("Share of runs accepted", fontsize=8.5)
    ax[1, 0].set_ylim(0)
    ax[1, 0].set_ylabel("Failure rate among accepted", fontsize=8)
    fig.legend(*ax[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    save(fig, os.path.join(figs, "fig_squad"))
    print("tables, numbers and figures written to", res)
