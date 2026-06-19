from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def choose_threshold(scores, risks, alpha):
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 180)))
    chosen = grid[0]
    n = len(scores)
    for lam in grid:
        corrected = (1.0 + np.sum(risks * (scores <= lam))) / (n + 1.0)
        if corrected <= alpha:
            chosen = lam
    return float(chosen)


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=1.9, penalty_scale=0.18):
    mu = x_cal.mean(axis=0)
    sd = x_cal.std(axis=0) + 1e-6
    z_cal = (x_cal - mu) / sd
    z_now = (x_now - mu) / sd
    dist2 = ((z_cal - z_now) ** 2).sum(axis=1)
    w = np.exp(-dist2 / (2 * bandwidth**2))
    w /= w.sum()
    n_eff = 1.0 / np.sum(w**2)
    penalty = penalty_scale * np.sqrt(np.log(20.0) / (2.0 * n_eff))
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 140)))
    chosen = grid[0]
    for lam in grid:
        wrisk = np.sum(w * risks * (scores <= lam))
        if wrisk + penalty <= alpha:
            chosen = lam
    return float(chosen)


def simulate_toolchain(n, rng, drift=False):
    x = rng.normal(size=(n, 3))
    if drift:
        x[:, 0] += 1.25
        x[:, 1] += 0.85
        x[:, 2] += 0.55
    p_ret = sigmoid(-2.70 + 1.45 * x[:, 0] + 0.55 * x[:, 2])
    e_ret = rng.binomial(1, p_ret)
    p_tool = sigmoid(-2.85 + 1.35 * x[:, 1] + 0.45 * x[:, 2] + 0.75 * e_ret)
    e_tool = rng.binomial(1, p_tool)
    p_final = sigmoid(-3.05 + 0.90 * x[:, 2] + 0.55 * e_ret + 0.80 * e_tool)
    e_final = rng.binomial(1, p_final)
    fail = 1 - (1 - e_ret) * (1 - e_tool) * (1 - e_final)
    ret_s = np.clip(p_ret + rng.normal(0, 0.06, n), 0, 1)
    tool_s = np.clip(p_tool + rng.normal(0, 0.06, n), 0, 1)
    final_s = np.clip(p_final + rng.normal(0, 0.06, n), 0, 1)
    traj_s = 1 - (1 - ret_s) * (1 - tool_s) * (1 - final_s)
    return {"x": x, "final": final_s, "trajectory": traj_s, "fail": fail.astype(float)}


def simulate_rag_tool(n, rng, shifted=False):
    if shifted:
        task = rng.choice([0, 1, 2], size=n, p=[0.18, 0.32, 0.50])
        scarcity = rng.beta(3.0, 2.0, size=n)
        tool_noise = rng.beta(2.4, 2.2, size=n)
        diff = rng.normal(0.75, 0.85, size=n)
    else:
        task = rng.choice([0, 1, 2], size=n, p=[0.50, 0.32, 0.18])
        scarcity = rng.beta(1.5, 3.5, size=n)
        tool_noise = rng.beta(1.4, 4.0, size=n)
        diff = rng.normal(0.0, 0.75, size=n)
    tool_req = (task == 2).astype(float)
    tech = (task == 1).astype(float)
    p_ret = sigmoid(-2.55 + 2.55 * scarcity + 0.55 * tech + 0.35 * diff)
    e_ret = rng.binomial(1, p_ret)
    p_tool = sigmoid(-3.15 + 2.20 * tool_noise + 1.25 * tool_req + 0.55 * diff + 0.40 * e_ret)
    e_tool = rng.binomial(1, p_tool)
    p_syn = sigmoid(-3.45 + 0.95 * diff + 0.25 * e_ret + 0.25 * e_tool + 0.45 * tech)
    e_syn = rng.binomial(1, p_syn)
    fail = 1 - (1 - e_ret) * (1 - e_tool) * (1 - e_syn)
    ret_s = np.clip(p_ret + rng.normal(0, 0.055, n), 0, 1)
    tool_s = np.clip(p_tool + rng.normal(0, 0.055, n), 0, 1)
    syn_s = np.clip(p_syn + rng.normal(0, 0.055, n), 0, 1)
    final_s = np.clip(sigmoid(-3.10 + 0.75 * diff + 0.40 * tech) + rng.normal(0, 0.07, n), 0, 1)
    prompt_s = np.clip(sigmoid(-2.7 + 0.85 * diff + 0.45 * tech + 0.75 * tool_req) + rng.normal(0, 0.06, n), 0, 1)
    traj_s = 1 - (1 - ret_s) * (1 - tool_s) * (1 - syn_s)
    feat = np.column_stack([diff, tech, tool_req, scarcity, tool_noise])
    return {"x": feat, "final": final_s, "prompt": prompt_s, "trajectory": traj_s, "fail": fail.astype(float)}


def evaluate(cal, stable, shifted, alpha=0.08, prompt=False):
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    start = len(stable["fail"])
    out = {}

    for name, score_key in [("final-only", "final"), ("trajectory", "trajectory")]:
        lam = choose_threshold(cal[score_key], cal["fail"], alpha)
        intervention = (test[score_key] > lam).astype(float)
        risk = test["fail"] * (1 - intervention)
        out[name] = (float(risk[start:].mean()), float(intervention.mean()))

    if prompt:
        lam = choose_threshold(cal["prompt"], cal["fail"], alpha)
        intervention = (test["prompt"] > lam).astype(float)
        risk = test["fail"] * (1 - intervention)
        out["prompt-only"] = (float(risk[start:].mean()), float(intervention.mean()))

    risks = np.zeros_like(test["fail"])
    ints = np.zeros_like(test["fail"])
    for i, x_now in enumerate(test["x"]):
        lam = weighted_threshold(cal["trajectory"], cal["fail"], cal["x"], x_now, alpha)
        ints[i] = float(test["trajectory"][i] > lam)
        risks[i] = test["fail"][i] * (1 - ints[i])
    out["ToolChain"] = (float(risks[start:].mean()), float(ints.mean()))
    return out


def summarize(records):
    rows = []
    for experiment in sorted(set(r["experiment"] for r in records)):
        for method in sorted(set(r["method"] for r in records if r["experiment"] == experiment)):
            vals = np.array([r["post_shift_risk"] for r in records if r["experiment"] == experiment and r["method"] == method])
            ints = np.array([r["intervention_rate"] for r in records if r["experiment"] == experiment and r["method"] == method])
            rows.append({
                "experiment": experiment,
                "method": method,
                "risk_mean": float(vals.mean()),
                "risk_se": float(vals.std(ddof=1) / np.sqrt(len(vals))),
                "int_mean": float(ints.mean()),
                "int_se": float(ints.std(ddof=1) / np.sqrt(len(ints))),
            })
    return rows


def draw_figure(rows):
    img = Image.new("RGB", (1450, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 25), "Multi-seed robustness of post-shift accepted trajectory risk", fill=(10, 10, 10))
    draw.text((40, 52), "Bars show mean over 20 random seeds; whiskers show roughly +/- two standard errors.", fill=(75, 75, 75))

    experiments = sorted(set(r["experiment"] for r in rows))
    colors = {
        "final-only": (170, 70, 70),
        "prompt-only": (135, 90, 165),
        "trajectory": (80, 120, 175),
        "ToolChain": (65, 145, 100),
    }
    for eidx, exp in enumerate(experiments):
        x0 = 55 + eidx * 690
        y0, x1, y1 = 105, x0 + 630, 805
        left, top, right, bottom = x0 + 55, y0 + 55, x1 - 20, y1 - 95
        draw.text((x0 + 10, y0 + 12), exp, fill=(20, 20, 20))
        draw.rectangle([left, top, right, bottom], outline=(75, 75, 75), width=1)
        exp_rows = [r for r in rows if r["experiment"] == exp]
        ymax = max(max(r["risk_mean"] + 2 * r["risk_se"] for r in exp_rows) * 1.3, 0.10)
        target = 0.08
        yy = bottom - (target / ymax) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
        draw.text((right - 85, yy - 18), "target", fill=(0, 0, 0))

        w = (right - left) / len(exp_rows)
        for i, r in enumerate(exp_rows):
            cx = left + i * w + w / 2
            val = r["risk_mean"]
            se = r["risk_se"]
            by = bottom - (val / ymax) * (bottom - top)
            bx0 = cx - w * 0.28
            bx1 = cx + w * 0.28
            draw.rectangle([bx0, by, bx1, bottom], fill=colors.get(r["method"], (100, 100, 100)))
            err_hi = bottom - ((val + 2 * se) / ymax) * (bottom - top)
            err_lo = bottom - (max(val - 2 * se, 0) / ymax) * (bottom - top)
            draw.line([cx, err_hi, cx, err_lo], fill=(25, 25, 25), width=2)
            draw.line([cx - 8, err_hi, cx + 8, err_hi], fill=(25, 25, 25), width=2)
            draw.line([cx - 8, err_lo, cx + 8, err_lo], fill=(25, 25, 25), width=2)
            draw.text((bx0, by - 18), f"{val:.3f}", fill=(35, 35, 35))
            draw.text((bx0 - 6, bottom + 10), r["method"].replace("-", "\n"), fill=(40, 40, 40))

    img.save(FIG_DIR / "figure5_multiseed_robustness.png")


def main():
    records = []
    seeds = range(20)
    for seed in seeds:
        rng = np.random.default_rng(9000 + seed)
        cal = simulate_toolchain(900, rng, drift=False)
        stable = simulate_toolchain(500, rng, drift=False)
        shifted = simulate_toolchain(700, rng, drift=True)
        out = evaluate(cal, stable, shifted)
        for method, (risk, intervention) in out.items():
            records.append({"experiment": "tool-chain simulation", "seed": seed, "method": method, "post_shift_risk": risk, "intervention_rate": intervention})

        rng = np.random.default_rng(12000 + seed)
        cal = simulate_rag_tool(1000, rng, shifted=False)
        stable = simulate_rag_tool(500, rng, shifted=False)
        shifted = simulate_rag_tool(700, rng, shifted=True)
        out = evaluate(cal, stable, shifted, prompt=True)
        for method, (risk, intervention) in out.items():
            records.append({"experiment": "RAG/tool stress test", "seed": seed, "method": method, "post_shift_risk": risk, "intervention_rate": intervention})

    with (RES_DIR / "multiseed_robustness_raw.csv").open("w", encoding="utf-8") as f:
        f.write("experiment,seed,method,post_shift_risk,intervention_rate\n")
        for r in records:
            f.write(f"{r['experiment']},{r['seed']},{r['method']},{r['post_shift_risk']:.6f},{r['intervention_rate']:.6f}\n")

    rows = summarize(records)
    with (RES_DIR / "multiseed_robustness_summary.csv").open("w", encoding="utf-8") as f:
        f.write("experiment,method,risk_mean,risk_se,intervention_mean,intervention_se\n")
        for r in rows:
            f.write(f"{r['experiment']},{r['method']},{r['risk_mean']:.6f},{r['risk_se']:.6f},{r['int_mean']:.6f},{r['int_se']:.6f}\n")

    draw_figure(rows)
    for r in rows:
        print(
            f"{r['experiment']} | {r['method']}: "
            f"risk={r['risk_mean']:.3f} +/- {2*r['risk_se']:.3f}, "
            f"intervention={r['int_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
