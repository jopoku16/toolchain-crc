"""Additions made after all other results were known: the hidden-shift identity, and generated tokens per visible word."""
import csv
import glob
import json
import os
import numpy as np
import study_a
import study_a4 as a4
import study_c


def visible_words(messages):
    """Words in the agent's messages and in the arguments of its tool calls, split at white space."""
    n = 0
    for m in messages:
        if m["role"] == "assistant":
            n += len((m["content"] or "").split()) + sum(len(json.dumps(c["arguments"]).split()) for c in m["tool_calls"] or [])
    return n


def main(res, NUM, T):
    f3 = T.f3
    # ---------- generated tokens per visible word
    rows, per = [], {}
    for dom in ("retail", "airline"):
        for ag, tag in study_c.AGENTS.items():
            path = [p for p in glob.glob(os.path.join(study_c.DATA, "*.json")) if os.path.basename(p).startswith(tag) and f"_{dom}_" in os.path.basename(p)]
            if ag == "gpt-4.1":
                path = [p for p in path if "mini-2025-04-14_" + dom not in os.path.basename(p)]
            assert len(path) == 1
            sims = json.load(open(path[0], encoding="utf-8"))["simulations"]
            t = np.array([sum((m["usage"] or {}).get("completion_tokens", 0) for m in s["messages"] if m["role"] == "assistant") for s in sims], float)
            w = np.array([visible_words(s["messages"]) for s in sims], float)
            per[dom, ag] = r = dict(domain=dom, agent=ag, tokens=np.median(t), words=np.median(w), ratio=np.median(t / w),
                                    ratio_q05=np.quantile(t / w, .05), ratio_q95=np.quantile(t / w, .95))
            rows.append(r)
            NUM[f"TW/{dom}/{ag}/ratio"], NUM[f"TW/{dom}/{ag}/words"] = f"{r['ratio']:.1f}", f"{r['words']:,.0f}".replace(",", "{,}")
    T.write_csv(os.path.join(res, "study_c_tokens_per_word.csv"), rows)
    o4, rest = [r["ratio"] for r in rows if r["agent"] == "o4-mini"], [r["ratio"] for r in rows if r["agent"] != "o4-mini"]
    NUM["TW/o4min"], NUM["TW/o4max"], NUM["TW/restmin"], NUM["TW/restmax"] = (f"{v:.1f}" for v in (min(o4), max(o4), min(rest), max(rest)))
    big = lambda v: f"{v:,.0f}".replace(",", "{,}")
    T.tex(os.path.join(res, "tables", "tokens.tex"), "lcccccc", " & \\multicolumn{3}{c}{Retail} & \\multicolumn{3}{c}{Airline} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nAgent" + " & Tokens & Words & Tokens per word" * 2,
          [f"{ag} & " + " & ".join(f"{big(per[d, ag]['tokens'])} & {big(per[d, ag]['words'])} & {per[d, ag]['ratio']:.1f}" for d in ("retail", "airline")) + " \\\\" for ag in study_c.AGENTS])
    # stated in words in the text: o4-mini has the most tokens and the fewest visible words in both domains
    for d in ("retail", "airline"):
        assert max(study_c.AGENTS, key=lambda a: per[d, a]["tokens"]) == "o4-mini" == min(study_c.AGENTS, key=lambda a: per[d, a]["words"])

    # ---------- token count removed: which raw excesses remain
    q = {(r["source_agent"], r["target_agent"], r["variant"], r["rule"]): r for r in csv.DictReader(open(os.path.join(res, "study_c_scaling.csv"))) if r["shift"] == "agents"}
    pairs = sorted({k[:2] for k in q})
    over = lambda v, a: {p for p in pairs if q[(*p, v, f"whole-{a}")]["above"] == "True"}
    raw, no = over("raw", "0.1"), over("no tokens", "0.1")
    NUM["NT/rawo4"], NUM["NT/keep"], NUM["NT/new"] = str(sum(p[0] == "o4-mini" for p in raw)), str(len(raw & no)), str(len(no - raw))
    assert not any(p[0] == "o4-mini" for p in no | over("no tokens", "0.2")) and no - raw == {("claude-3-7-sonnet", "o4-mini")}
    assert all(p[0] == "claude-3-7-sonnet" for p in no)
    print("token count removed: kept", sorted(raw & no), "new", sorted(no - raw))

    # ---------- hidden-shift identity
    z = np.load(os.path.join(res, "raw", "a_identity.npz"))["out"]                          # cells x reps x gates x 5
    assert np.abs(z[..., 1] + z[..., 3] - z[..., 2]).max() < 1e-12 and z[..., 4].max() == 0     # no accepted failure vanishes
    S = {(r["setting"], r["shift"], r["where"], float(r["delta"]), r["method"]): r for r in csv.DictReader(open(os.path.join(res, "study_a_summary.csv")))}
    k = np.floor(.1 * (study_a.N_CAL + 1) + 1e-9) / (study_a.N_CAL + 1)
    rows, body, gap, agree = [], [], [], 0
    zA = []
    for c, (si, ci, cell) in enumerate(a4.CELLS):
        s, d = list(study_a.SETTINGS)[si], {}
        for g, m in enumerate(a4.GATES):
            m0, m1 = S[s, "none", "none", 0.0, m], S[(s, *cell, m)]
            A, h = float(m0["accept"]), z[c, :, g, 3].mean() / (z[c, :, g, 0] - z[c, :, g, 1]).mean()
            d[m] = dict(setting=s, where=cell[1], delta=cell[2], gate=m, accept_no_shift=A, accept_shift=float(m1["accept"]), h=h, extra=h * (A - k),
                        joint_from_identity=k + h * (A - k), joint_stored=float(m1["joint"]), joint_stored_se=float(m1["joint_se"]),
                        share_from_identity=h + (1 - h) * k / A, share_stored=float(m1["selective"]))
            gap.append(abs(d[m]["joint_from_identity"] - d[m]["joint_stored"]))
            rows.append(d[m])
        n, f = d["noisyor"], d["final"]
        rev = lambda t: (n["joint_" + t] > f["joint_" + t], n["share_" + t] < f["share_" + t])
        agree += rev("from_identity") == rev("stored")
        if rev("from_identity") != rev("stored"):                  # stated in words in the text: a near tie
            assert (s, cell[1]) == ("indep", "final") and abs(n["share_stored"] - f["share_stored"]) < .001 and abs(n["share_from_identity"] - f["share_from_identity"]) < .0015
        body.append(f"{T.SETNAME[s]}, {cell[1]}, {cell[2]:g} & " + " & ".join(f"{f3(d[m]['h'])} & {f3(d[m]['extra'])} & {f3(d[m]['joint_from_identity'])} & {f3(d[m]['joint_stored'])}" for m in a4.GATES)
                    + f" & {'yes' if all(rev('stored')) else 'no'} \\\\")
    for key, r in S.items():                                       # acceptance does not move under a hidden shift
        if key[1] == "hidden" and key[4] in T.SCORES:
            o = S[key[0], "none", "none", 0.0, key[4]]
            zA.append(abs(float(r["accept"]) - float(o["accept"])) / np.hypot(float(r["accept_se"]), float(o["accept_se"])))
    T.write_csv(os.path.join(res, "hidden_identity.csv"), rows)
    T.tex(os.path.join(res, "tables", "identity.tex"), "l" + "c" * 9, " & \\multicolumn{4}{c}{Final only} & \\multicolumn{4}{c}{Noisy-or} & \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
          "Setting, location, $\\delta$" + " & $h$ & $h(A-J)$ & $J'$, identity & $J'$, study A" * 2 + " & Reversal", body)
    NUM["ID/gap"], NUM["ID/agree"], NUM["ID/n"], NUM["ID/zA"], NUM["ID/nA"] = f3(max(gap)), str(agree), str(len(a4.CELLS)), f"{max(zA):.1f}", str(len(zA))
    NUM["ID/reps"], NUM["ID/runs"] = str(a4.REPS), f"{a4.N_COUNT:,}".replace(",", "{,}")
    p = [r for r in rows if (r["setting"], r["where"], r["delta"]) == ("primary", "upstream", 1.0)]
    for r in p:
        NUM[f"ID/{r['gate']}/h"], NUM[f"ID/{r['gate']}/extra"] = f3(r["h"]), f3(r["extra"])
    print("identity: largest gap", NUM["ID/gap"], "same signs in", agree, "of", len(a4.CELLS), "| acceptance moves by at most", NUM["ID/zA"], "SE")

    # ---------- changes of agent and domain with raw signals, without the token count and with all signals scaled, for the article
    rd = lambda n: list(csv.DictReader(open(os.path.join(res, n + ".csv"))))
    key = lambda r: (r["shift"], r["source_agent"], r["target_agent"], r["source_domain"], r["target_domain"])
    M = {(key(r), r["rule"]): r for r in rd("study_c_shift")}
    V = {(key(r), r["variant"], r["rule"]): r for r in rd("study_c_scaling")}
    cell = lambda r: f"\\textbf{{{f3(float(r['joint']))}}}" if r["above"] == "True" else f3(float(r["joint"]))
    body = dict(agents=[], domains=[])
    for c in dict.fromkeys(k_[0] for k_ in V):
        w, kind = M[c, "whole-0.1"], c[0]
        assert abs(float(w["joint"]) - float(V[c, "raw", "whole-0.1"]["joint"])) < 1e-9
        lab = f"{c[1]} $\\to$ {c[2]}" if kind == "agents" else f"{c[1]}, {c[3]} $\\to$ {c[4]}"
        body[kind].append(" & ".join([lab, f3(float(w["base_source"])), f3(float(w["base_target"])), cell(M[c, "random-0.1"]), cell(M[c, "final-0.1"]), f"{cell(w)} ({f3(float(w['joint_se']))[1:]})",
                                cell(V[c, "no tokens", "whole-0.1"]), cell(V[c, "all scaled", "whole-0.1"]), cell(M[c, "weighted-0.1"]), cell(M[c, "recal-0.1"])]
                               + [f3(float(M[c, r]["accept"])) for r in ("whole-0.1", "recal-0.1")]) + " \\\\")
    for kind, name in (("agents", "agentshift_main"), ("domains", "agentshift_domain")):
        T.tex(os.path.join(res, "tables", name + ".tex"), "l" + "c" * 11, " & \\multicolumn{2}{c}{Base rate} & \\multicolumn{7}{c}{Joint rate} & \\multicolumn{2}{c}{Acceptance} \\\\\n"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-10}\\cmidrule(lr){11-12}\nCalibrated on $\\to$ used on & Cal. & Use & Rand. & Final & Whole & No tok. & Scaled & Weight. & Recal. & Whole & Recal.", body[kind])
