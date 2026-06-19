from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_tasks(n, rng, shifted=False):
    """Benchmark-style RAG/tool-use task stream.

    The task type is abstract but interpretable:
    0 = general QA, 1 = science/technical QA, 2 = math/tool-heavy QA.
    Shift increases the share of tool-heavy tasks and weakens retrieval.
    """
    if shifted:
        task_type = rng.choice([0, 1, 2], size=n, p=[0.18, 0.32, 0.50])
        retrieval_scarcity = rng.beta(3.0, 2.0, size=n)
        tool_noise = rng.beta(2.4, 2.2, size=n)
        difficulty = rng.normal(0.75, 0.85, size=n)
    else:
        task_type = rng.choice([0, 1, 2], size=n, p=[0.50, 0.32, 0.18])
        retrieval_scarcity = rng.beta(1.5, 3.5, size=n)
        tool_noise = rng.beta(1.4, 4.0, size=n)
        difficulty = rng.normal(0.0, 0.75, size=n)

    tool_required = (task_type == 2).astype(float)
    technical = (task_type == 1).astype(float)

    p_bad_retrieval = sigmoid(-2.55 + 2.55 * retrieval_scarcity + 0.55 * technical + 0.35 * difficulty)
    bad_retrieval = rng.binomial(1, p_bad_retrieval)

    p_bad_tool = sigmoid(-3.15 + 2.20 * tool_noise + 1.25 * tool_required + 0.55 * difficulty + 0.40 * bad_retrieval)
    bad_tool = rng.binomial(1, p_bad_tool)

    p_bad_synthesis = sigmoid(
        -3.45
        + 0.95 * difficulty
        + 0.25 * bad_retrieval
        + 0.25 * bad_tool
        + 0.45 * technical
    )
    bad_synthesis = rng.binomial(1, p_bad_synthesis)

    fail = 1 - (1 - bad_retrieval) * (1 - bad_tool) * (1 - bad_synthesis)

    def noisy(prob, scale):
        return np.clip(prob + rng.normal(0.0, scale, size=n), 0, 1)

    retrieval_score = noisy(p_bad_retrieval, 0.055)
    tool_score = noisy(p_bad_tool, 0.055)
    synthesis_score = noisy(p_bad_synthesis, 0.055)
    final_score = noisy(sigmoid(-3.10 + 0.75 * difficulty + 0.40 * technical), 0.07)
    prompt_score = noisy(sigmoid(-2.7 + 0.85 * difficulty + 0.45 * technical + 0.75 * tool_required), 0.06)
    trajectory_score = 1 - (1 - retrieval_score) * (1 - tool_score) * (1 - synthesis_score)

    features = np.column_stack([difficulty, technical, tool_required, retrieval_scarcity, tool_noise])

    return {
        "features": features,
        "retrieval_score": retrieval_score,
        "tool_score": tool_score,
        "synthesis_score": synthesis_score,
        "final_score": final_score,
        "prompt_score": prompt_score,
        "trajectory_score": trajectory_score,
        "bad_retrieval": bad_retrieval.astype(float),
        "bad_tool": bad_tool.astype(float),
        "bad_synthesis": bad_synthesis.astype(float),
        "fail": fail.astype(float),
    }


def choose_threshold(scores, risks, alpha):
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 220)))
    chosen = grid[0]
    n = len(scores)
    for lam in grid:
        accepted_risk = risks * (scores <= lam)
        corrected = (1.0 + accepted_risk.sum()) / (n + 1.0)
        if corrected <= alpha:
            chosen = lam
    return float(chosen)


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=2.35):
    scaled_cal = (x_cal - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    x_scaled = (x_now - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    dist2 = ((scaled_cal - x_scaled) ** 2).sum(axis=1)
    weights = np.exp(-dist2 / (2 * bandwidth**2))
    weights = weights / weights.sum()
    n_eff = 1.0 / np.sum(weights**2)
    penalty = 0.30 * np.sqrt(np.log(20.0) / (2.0 * n_eff))

    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 180)))
    chosen = grid[0]
    for lam in grid:
        weighted_risk = np.sum(weights * risks * (scores <= lam))
        if weighted_risk + penalty <= alpha:
            chosen = lam
    drift = float(np.sqrt(np.sum((scaled_cal.mean(axis=0) - x_scaled) ** 2)))
    return float(chosen), float(n_eff), drift


def rolling(values, width=80):
    out = np.empty_like(values, dtype=float)
    for i in range(len(values)):
        out[i] = values[max(0, i - width + 1): i + 1].mean()
    return out


def draw_line_panel(draw, box, title, series, vline, target=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 45, y0 + 34, x1 - 18, y1 - 32
    draw.rectangle([left, top, right, bottom], outline=(70, 70, 70), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(20, 20, 20))
    colors = [(165, 70, 70), (90, 105, 175), (65, 145, 100), (135, 90, 165)]
    vals = np.concatenate([v for _, v in series])
    ymax = max(float(vals.max()) * 1.15, 0.01, target * 1.4 if target is not None else 0)
    ymin = 0.0
    n = len(series[0][1])
    if target is not None:
        yy = bottom - ((target - ymin) / (ymax - ymin)) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
    xx = left + (vline / max(n - 1, 1)) * (right - left)
    draw.line([xx, top, xx, bottom], fill=(135, 135, 135), width=1)
    for idx, (name, y) in enumerate(series):
        pts = []
        for i, val in enumerate(y):
            px = left + (i / max(n - 1, 1)) * (right - left)
            py = bottom - ((val - ymin) / (ymax - ymin)) * (bottom - top)
            pts.append((px, py))
        draw.line(pts, fill=colors[idx], width=3)
        draw.text((left + 8, top + 8 + idx * 17), name, fill=colors[idx])


def draw_bar_panel(draw, box, title, labels, values, target=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 45, y0 + 34, x1 - 20, y1 - 50
    draw.rectangle([left, top, right, bottom], outline=(70, 70, 70), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(20, 20, 20))
    colors = [(165, 70, 70), (90, 105, 175), (85, 135, 170), (65, 145, 100)]
    ymax = max(max(values) * 1.25, target * 1.5 if target is not None else 0.01, 0.01)
    if target is not None:
        yy = bottom - (target / ymax) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
    w = (right - left) / len(values)
    for i, (lab, val) in enumerate(zip(labels, values)):
        bx0 = left + i * w + 14
        bx1 = left + (i + 1) * w - 14
        by = bottom - (val / ymax) * (bottom - top)
        draw.rectangle([bx0, by, bx1, bottom], fill=colors[i])
        draw.text((bx0, by - 16), f"{val:.3f}", fill=(35, 35, 35))
        draw.text((bx0, bottom + 7), lab.replace(" ", "\n"), fill=(45, 45, 45))


def make_figure(summary, timeseries, drift_start, alpha):
    img = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 25), "Benchmark-style RAG/tool-use shift experiment", fill=(10, 10, 10))
    draw.text(
        (40, 52),
        "A shifted stream has more tool-heavy questions, weaker retrieval, and noisier tool outputs.",
        fill=(75, 75, 75),
    )

    draw_line_panel(
        draw,
        (40, 85, 700, 430),
        "Rolling realized trajectory risk",
        [
            ("final-only", rolling(timeseries["final"])),
            ("prompt-only", rolling(timeseries["prompt"])),
            ("trajectory", rolling(timeseries["trajectory"])),
            ("ToolChain", rolling(timeseries["toolchain"])),
        ],
        drift_start,
        target=alpha,
    )
    draw_line_panel(
        draw,
        (730, 85, 1360, 430),
        "Rolling intervention rate",
        [
            ("final-only", rolling(timeseries["final_int"])),
            ("prompt-only", rolling(timeseries["prompt_int"])),
            ("trajectory", rolling(timeseries["trajectory_int"])),
            ("ToolChain", rolling(timeseries["toolchain_int"])),
        ],
        drift_start,
    )

    labels = list(summary.keys())
    draw_bar_panel(
        draw,
        (40, 485, 700, 850),
        "Post-shift accepted-trajectory risk",
        labels,
        [summary[k]["post_shift_risk"] for k in labels],
        target=alpha,
    )
    draw_bar_panel(
        draw,
        (730, 485, 1360, 850),
        "Source of failure after shift",
        ["retrieval", "tool", "synthesis"],
        [
            float(timeseries["bad_retrieval"][drift_start:].mean()),
            float(timeseries["bad_tool"][drift_start:].mean()),
            float(timeseries["bad_synthesis"][drift_start:].mean()),
        ],
    )
    img.save(FIG_DIR / "figure3_rag_tool_benchmark.png")


def main():
    rng = np.random.default_rng(20260615)
    alpha = 0.08
    cal = simulate_tasks(1000, rng, shifted=False)
    stable = simulate_tasks(500, rng, shifted=False)
    shifted = simulate_tasks(700, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    drift_start = len(stable["fail"])

    lam_final = choose_threshold(cal["final_score"], cal["fail"], alpha)
    lam_prompt = choose_threshold(cal["prompt_score"], cal["fail"], alpha)
    lam_traj = choose_threshold(cal["trajectory_score"], cal["fail"], alpha)

    final_int = (test["final_score"] > lam_final).astype(float)
    prompt_int = (test["prompt_score"] > lam_prompt).astype(float)
    traj_int = (test["trajectory_score"] > lam_traj).astype(float)

    final_risk = test["fail"] * (1 - final_int)
    prompt_risk = test["fail"] * (1 - prompt_int)
    traj_risk = test["fail"] * (1 - traj_int)

    toolchain_int = np.zeros_like(test["fail"])
    toolchain_risk = np.zeros_like(test["fail"])
    drift = np.zeros_like(test["fail"])
    n_eff = np.zeros_like(test["fail"])

    for i, x_now in enumerate(test["features"]):
        lam, eff, d = weighted_threshold(
            cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha
        )
        toolchain_int[i] = float(test["trajectory_score"][i] > lam)
        toolchain_risk[i] = test["fail"][i] * (1 - toolchain_int[i])
        drift[i] = d
        n_eff[i] = eff

    methods = {
        "final-only": (final_risk, final_int),
        "prompt-only": (prompt_risk, prompt_int),
        "trajectory": (traj_risk, traj_int),
        "ToolChain": (toolchain_risk, toolchain_int),
    }

    summary = {}
    with (RES_DIR / "rag_tool_benchmark_summary.csv").open("w", encoding="utf-8") as f:
        f.write("method,overall_risk,post_shift_risk,intervention_rate\n")
        for name, (risk, intervention) in methods.items():
            vals = {
                "overall_risk": float(risk.mean()),
                "post_shift_risk": float(risk[drift_start:].mean()),
                "intervention_rate": float(intervention.mean()),
            }
            summary[name] = vals
            f.write(f"{name},{vals['overall_risk']:.6f},{vals['post_shift_risk']:.6f},{vals['intervention_rate']:.6f}\n")

    timeseries = {
        "final": final_risk,
        "prompt": prompt_risk,
        "trajectory": traj_risk,
        "toolchain": toolchain_risk,
        "final_int": final_int,
        "prompt_int": prompt_int,
        "trajectory_int": traj_int,
        "toolchain_int": toolchain_int,
        "bad_retrieval": test["bad_retrieval"],
        "bad_tool": test["bad_tool"],
        "bad_synthesis": test["bad_synthesis"],
        "drift": drift,
        "n_eff": n_eff,
    }

    with (RES_DIR / "rag_tool_benchmark_timeseries.csv").open("w", encoding="utf-8") as f:
        f.write("t,final,prompt,trajectory,toolchain,final_int,prompt_int,trajectory_int,toolchain_int,bad_retrieval,bad_tool,bad_synthesis,drift,n_eff\n")
        for i in range(len(test["fail"])):
            f.write(
                f"{i+1},{final_risk[i]:.6f},{prompt_risk[i]:.6f},{traj_risk[i]:.6f},{toolchain_risk[i]:.6f},"
                f"{final_int[i]:.6f},{prompt_int[i]:.6f},{traj_int[i]:.6f},{toolchain_int[i]:.6f},"
                f"{test['bad_retrieval'][i]:.6f},{test['bad_tool'][i]:.6f},{test['bad_synthesis'][i]:.6f},"
                f"{drift[i]:.6f},{n_eff[i]:.6f}\n"
            )

    make_figure(summary, timeseries, drift_start, alpha)
    for name, vals in summary.items():
        print(
            f"{name}: overall={vals['overall_risk']:.3f}, "
            f"post_shift={vals['post_shift_risk']:.3f}, "
            f"intervention={vals['intervention_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
