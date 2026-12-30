"""Figure 1 of the article: one target, before and after a change of agent. Reads stored results only."""
import csv
import os
import matplotlib.pyplot as plt

GROUPS = [(("random",), "Random", 1, "center"), (("final", "retrieval"), "Final only,\nretrieval only", 1, "center"),
          (("max",), "Maximum", -1, "center"),
          (("noisyor", "pooled"), "Noisy-or,\npooled logistic", 1, "left")]   # scores with nearly equal acceptance share a label
RULES = [("random-0.1", "Random gate", "x", "GREY"), ("whole-0.1", "Whole-run gate, raw signals", "o", "BLUE"),
         ("recal-0.1", "Recalibrated whole-run gate", "D", "AQUA")]


def main(res, T):
    rd = lambda n: list(csv.DictReader(open(os.path.join(res, n + ".csv"))))
    A = {r["method"]: r for r in rd("study_a_summary") if (r["setting"], r["shift"]) == ("primary", "none")}
    C = {(r["source_agent"], r["target_agent"], r["rule"]): r for r in rd("study_c_shift") if r["shift"] == "agents"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.15), width_ratios=(1, 1.25), layout="constrained")

    a.axhline(T.ALPHA, color=T.INK, lw=1, ls=(0, (4, 3)), zorder=1.5)
    for methods, label, side, ha in GROUPS:
        x = [float(A[m]["accept"]) for m in methods]
        assert max(x) - min(x) < .002
        for m, v in zip(methods, x):
            J, s = float(A[m]["joint"]), float(A[m]["joint_se"])
            two = m in ("retrieval", "pooled")                        # drawn open, so that the point below stays visible
            a.errorbar(v, J, yerr=2 * s, fmt=T.MARK[m], color=T.COLOR[m], ms=10 if two else 6, mew=1.4 if two or m == "random" else .7,
                       mfc="none" if two else T.COLOR[m], mec=T.COLOR[m] if two or m == "random" else "white", lw=1.2)
        a.annotate(label, (sum(x) / len(x) - .012 * (ha == "left"), T.ALPHA), xytext=(0, 11 * side), textcoords="offset points", ha=ha,
                   va="bottom" if side > 0 else "top", fontsize=7.5, color=T.INK)
    a.set(xlim=(.22, .58), ylim=(0, .2), xlabel="Acceptance rate", ylabel="Joint rate P(accept and fail)")
    a.set_yticks([0, .05, .1, .15, .2])
    a.set_title("(a) Simulation, no shift: six scores", fontsize=9)
    a.grid(color=T.GRID, lw=.6)
    T.style(a)

    agents, y, ticks, names = list(dict.fromkeys(k[0] for k in C)), 0, [], []
    for s in agents:
        b.text(.004, y, f"Set on {s}, used on", fontsize=7.5, va="center", style="italic", color=T.INK,
               bbox=dict(fc="white", ec="none", pad=1))
        for t in (t for t in agents if t != s):
            y += 1
            ticks.append(y)
            names.append(t)
            for i, (rule, label, mark, col) in enumerate(RULES):
                r, col = C[s, t, rule], getattr(T, col)
                b.errorbar(float(r["joint"]), y + .24 * (i - 1), xerr=2 * float(r["joint_se"]), fmt=mark, color=col, ms=4.2, lw=1.2,
                           mec=col if mark == "x" else "white", mew=1.4 if mark == "x" else .5, label=label if len(ticks) == 1 else None)
        y += 1.3
    b.axvline(T.ALPHA, color=T.INK, lw=1, ls=(0, (4, 3)), zorder=1.5)
    b.set(xlim=(0, .38), ylim=(y - .6, -.7), xlabel="Joint rate P(accept and fail)")
    b.set_yticks(ticks, names)
    b.set_title("(b) Agent logs: 12 changes of agent", fontsize=9)
    b.grid(axis="x", color=T.GRID, lw=.6)
    T.style(b)
    b.tick_params(axis="y", labelsize=7.5, length=0)
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    T.save(fig, os.path.join(res, "figures", "fig_target"))
