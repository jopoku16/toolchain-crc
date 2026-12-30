"""Tables and numbers for the exploratory scaling analysis of study C (Amendment 3)."""
import os
import numpy as np
import study_c
from report2 import ratio

KEY = ["raw", "notok", "tok", "all"]
LABEL = ["Raw signals", "Token count removed", "Token count scaled", "All signals scaled"]


def main(res, NUM, T):
    f3 = T.f3
    Z = lambda n: np.load(os.path.join(res, "raw", n + ".npz"))
    ag, data = list(study_c.AGENTS), study_c.load()
    jobs = [("agents", f"{p}", ag[i], ag[j], "retail", "retail") for p, (i, j) in enumerate(study_c.PAIRS)]
    jobs += [("domains", f"{s}_{i}", a, a, study_c.DOMAINS[s], study_c.DOMAINS[1 - s]) for s in (1, 0) for i, a in enumerate(ag)]
    rows, R = [], {}
    for case, (kind, key, src, tgt, d0, d1) in enumerate(jobs):
        z, old = Z(f"c_scaling_{kind}_{key}"), Z(f"c_{kind}_{key}")
        # same seeds: the raw variant equals the main run, and the random gate never changes
        assert all(np.array_equal(z[k][0], old[k]) for k in ("by_task", "runs", "auc"))
        assert all(np.array_equal(z["by_task"][v, :2], old["by_task"][:2]) and np.array_equal(z["runs"][v], old["runs"]) for v in range(4))
        N, G = old["runs"][0], old["runs"].shape[1]
        pi, p0 = ratio(old["runs"][1], N, G)[0], data[d0, src][1].mean()
        for v, k in enumerate(KEY):
            for i, r in enumerate(study_c.SHIFT):
                m, al = r.split("-")
                if m not in ("random", "final", "whole"):
                    continue
                (J, sJ), (A, _) = ratio(z["by_task"][v, i, 0], N, G), ratio(z["by_task"][v, i, 1], N, G)
                R[case, k, r] = q = dict(shift=kind, source_agent=src, target_agent=tgt, source_domain=d0, target_domain=d1, variant=study_c.SCALING[v],
                                         rule=r, base_source=p0, base_target=pi, auc_whole=z["auc"][v, :, 2].mean(), joint=J, joint_se=sJ, accept=A,
                                         selective=J / A, above=bool(J - 2 * sJ > float(al)))
                rows.append(q)
    T.write_csv(os.path.join(res, "study_c_scaling.csv"), rows)

    cases = {"agents": range(12), "domains": range(12, 20), "r2a": range(12, 16), "a2r": range(16, 20)}
    for g, cs in cases.items():
        for k in KEY:
            au = [R[c, k, "whole-0.1"]["auc_whole"] for c in cs]
            NUM[f"SC/{g}/{k}/auc"] = f3(np.mean(au))
            for r in ("random-0.1", "random-0.2", "final-0.1", "final-0.2", "whole-0.1", "whole-0.2"):
                q, al = [R[c, k, r] for c in cs], float(r.split("-")[1])
                n = f"SC/{g}/{k}/{r}"
                NUM[f"{n}/above"] = str(sum(x["above"] for x in q))
                NUM[f"{n}/less"] = str(sum(x["above"] and x["base_target"] < x["base_source"] for x in q))
                NUM[f"{n}/min"], NUM[f"{n}/max"] = f3(min(x["joint"] for x in q)), f3(max(x["joint"] for x in q))
                NUM[f"{n}/A"], NUM[f"{n}/S"] = f3(np.mean([x["accept"] for x in q])), f3(np.mean([x["selective"] for x in q]))
        for al in ("0.1", "0.2"):                        # scaled whole-run gate against the random gate
            dJ = [R[c, "all", f"whole-{al}"]["joint"] - R[c, "all", f"random-{al}"]["joint"] for c in cs]
            dS = [R[c, "all", f"whole-{al}"]["selective"] - R[c, "all", f"random-{al}"]["selective"] for c in cs]
            for t, d in (("dJ", dJ), ("dS", dS)):
                NUM[f"SC/{g}/{t}-{al}/min"], NUM[f"SC/{g}/{t}-{al}/max"] = f"{min(d):+.3f}", f"{max(d):+.3f}"
    less = [c for c in cases["agents"] if R[c, "raw", "whole-0.1"]["above"] and R[c, "raw", "whole-0.1"]["base_target"] < R[c, "raw", "whole-0.1"]["base_source"]]
    gaps = sorted(R[c, "raw", "whole-0.1"]["base_source"] - R[c, "raw", "whole-0.1"]["base_target"] for c in less)
    NUM["SC/lessgapmin"], NUM["SC/lessgapmax"] = f3(gaps[0]), f3(gaps[-1])
    left = [c for c in cases["agents"] if R[c, "all", "whole-0.1"]["above"]]
    # facts stated in words in the text
    rise = lambda c: R[c, "raw", "whole-0.1"]["base_target"] - R[c, "raw", "whole-0.1"]["base_source"]
    assert left == [max(cases["agents"], key=rise)] == [c for c in cases["agents"] if R[c, "all", "whole-0.2"]["above"]]
    assert all(R[left[0], "raw", f"random-{al}"]["above"] for al in ("0.1", "0.2")) and jobs[left[0]][2:4] == ("claude-3-7-sonnet", "gpt-4.1-mini")
    assert len(less) == 2 and all(jobs[c][2] == "o4-mini" for c in less)
    assert not any(R[c, k, f"{m}-{al}"]["above"] for c in cases["a2r"] for k in KEY for m in ("random", "whole") for al in ("0.1", "0.2"))
    print("scaling: raw excess with a new agent that fails less:", [jobs[c][2:4] for c in less], "| excess left at 0.10 and 0.20:",
          [jobs[c][2:4] for c in left], [jobs[c][2:4] for c in cases["agents"] if R[c, "all", "whole-0.2"]["above"]])

    def cell(q):
        return f"\\textbf{{{f3(q['joint'])}}}" if q["above"] else f3(q["joint"])
    body = []
    for c, (kind, key, src, tgt, d0, d1) in enumerate(jobs):
        if c == 0:
            body.append("\\multicolumn{14}{l}{\\emph{Change of agent, retail tasks}} \\\\")
        if c == 12:
            body.append("\\addlinespace\n\\multicolumn{14}{l}{\\emph{Change of domain, same agent}} \\\\")
        q = R[c, "raw", "whole-0.1"]
        line = [f"{src} $\\to$ {tgt}" if kind == "agents" else f"{src}, {d0} $\\to$ {d1}", f"${q['base_target'] - q['base_source']:+.3f}$"]
        for al in ("0.1", "0.2"):
            line += [cell(R[c, "raw", f"random-{al}"])] + [cell(R[c, k, f"whole-{al}"]) for k in KEY]
        line += [f3(R[c, "raw", "whole-0.1"]["accept"])] + [f3(R[c, "all", "whole-0.1"]["accept"])]
        body.append(" & ".join(line) + " \\\\")
    T.tex(os.path.join(res, "tables", "scaling.tex"), "l" + "c" * 13, " & & \\multicolumn{5}{c}{Joint rate, $\\alpha=0.10$} & \\multicolumn{5}{c}{Joint rate, $\\alpha=0.20$} & \\multicolumn{2}{c}{Acc., $\\alpha=0.10$} \\\\\n"
          "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\\cmidrule(lr){13-14}\nCalibrated on $\\to$ used on & $\\pi'-\\pi$" + " & Rand. & Raw & No tok. & Tok. & All" * 2 + " & Raw & All",
          body)
    cols = [(g, al, t) for g in ("agents", "domains") for al in ("0.1", "0.2") for t in (("above", "less", "max") if g == "agents" else ("above", "max"))]
    line = lambda lab, k, m, last: f"{lab} & " + " & ".join(NUM[f"SC/{g}/{k}/{m}-{al}/{t}"] for g, al, t in cols) + f" & {last} \\\\"
    body = [line(lab, k, "whole", NUM[f"SC/agents/{k}/auc"]) for k, lab in zip(KEY, LABEL)] + [line("Random gate", "raw", "random", "--")]
    T.tex(os.path.join(res, "tables", "scaling_counts.tex"), "l" + "c" * 11, " & \\multicolumn{6}{c}{Change of agent (12 pairs)} & \\multicolumn{4}{c}{Change of domain (8 cases)} & \\\\\n"
          "\\cmidrule(lr){2-7}\\cmidrule(lr){8-11}\n & \\multicolumn{3}{c}{$\\alpha=0.10$} & \\multicolumn{3}{c}{$\\alpha=0.20$} & \\multicolumn{2}{c}{$\\alpha=0.10$} & \\multicolumn{2}{c}{$\\alpha=0.20$} & \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\nSignals" + " & Above & Fewer & Max." * 2 + " & Above & Max." * 2 + " & AUC", body)
