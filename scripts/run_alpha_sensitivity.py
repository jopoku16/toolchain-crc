from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def font(size=22, bold=False):
    names = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_tasks(n, rng, shifted=False):
    if shifted:
        task = rng.choice(3, size=n, p=[0.25, 0.30, 0.45])
        retrieval_quality = rng.beta(4.0, 3.2, size=n)
        tool_quality = rng.beta(3.4, 3.0, size=n)
        synthesis_quality = rng.beta(4.0, 2.5, size=n)
    else:
        task = rng.choice(3, size=n, p=[0.45, 0.35, 0.20])
        retrieval_quality = rng.beta(6.0, 2.2, size=n)
        tool_quality = rng.beta(5.8, 2.0, size=n)
        synthesis_quality = rng.beta(5.6, 2.0, size=n)

    hard = (task == 1).astype(float)
    tool_heavy = (task == 2).astype(float)

    retrieval_fail_prob = sigmoid(-4.1 + 3.2 * (1 - retrieval_quality) + 0.35 * hard + 0.45 * shifted)
    tool_fail_prob = sigmoid(-4.3 + 3.1 * (1 - tool_quality) + 0.75 * tool_heavy + 0.50 * shifted)
    synthesis_fail_prob = sigmoid(
        -4.0
        + 2.6 * (1 - synthesis_quality)
        + 0.55 * hard
        + 0.45 * tool_heavy
        + 0.55 * shifted
    )

    bad_retrieval = rng.binomial(1, retrieval_fail_prob)
    bad_tool = rng.binomial(1, tool_fail_prob)
    bad_synthesis = rng.binomial(1, synthesis_fail_prob)
    fail = np.maximum.reduce([bad_retrieval, bad_tool, bad_synthesis])

    # Final-answer scores are deliberately less sensitive to upstream retrieval/tool failures.
    final_score = (
        0.20 * bad_retrieval
        + 0.18 * bad_tool
        + 0.72 * bad_synthesis
        + 0.20 * (1 - synthesis_quality)
        + rng.normal(0, 0.08, n)
    )
    prompt_score = (
        0.62 * bad_retrieval
        + 0.22 * bad_tool
        + 0.18 * bad_synthesis
        + 0.20 * (1 - retrieval_quality)
        + rng.normal(0, 0.08, n)
    )
    trajectory_score = (
        0.42 * bad_retrieval
        + 0.36 * bad_tool
        + 0.40 * bad_synthesis
        + 0.18 * (1 - retrieval_quality)
        + 0.18 * (1 - tool_quality)
        + 0.15 * (1 - synthesis_quality)
        + 0.10 * tool_heavy
        + rng.normal(0, 0.06, n)
    )

    features = np.column_stack(
        [
            retrieval_quality,
            tool_quality,
            synthesis_quality,
            hard,
            tool_heavy,
        ]
    )

    return {
        "fail": fail.astype(float),
        "final_score": np.clip(final_score, 0, 1.5),
        "prompt_score": np.clip(prompt_score, 0, 1.5),
        "trajectory_score": np.clip(trajectory_score, 0, 1.8),
        "features": features,
    }


def choose_threshold(scores, risks, alpha):
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 240)))
    chosen = float(grid[0])
    n = len(scores)
    for lam in grid:
        corrected = (1.0 + np.sum(risks * (scores <= lam))) / (n + 1.0)
        if corrected <= alpha:
            chosen = float(lam)
    return chosen


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=2.8):
    z_cal = (x_cal - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    z_now = (x_now - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    dist = np.sum((z_cal - z_now) ** 2, axis=1)
    weights = np.exp(-dist / (2 * bandwidth**2))
    weights = weights / np.sum(weights)
    n_eff = 1.0 / np.sum(weights**2)
    penalty = 1.0 / np.sqrt(max(n_eff, 1.0))

    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 240)))
    chosen = float(grid[0])
    for lam in grid:
        weighted_risk = np.sum(weights * risks * (scores <= lam))
        if weighted_risk + penalty <= alpha:
            chosen = float(lam)
    return chosen


def evaluate(cal, test, alpha):
    out = {}
    for name, score in [
        ("final-only", "final_score"),
        ("prompt-only", "prompt_score"),
        ("trajectory", "trajectory_score"),
    ]:
        lam = choose_threshold(cal[score], cal["fail"], alpha)
        intervention = (test[score] > lam).astype(float)
        accepted_risk = test["fail"] * (1.0 - intervention)
        out[name] = (float(accepted_risk.mean()), float(intervention.mean()))

    tool_int = np.zeros_like(test["fail"])
    for i, x_now in enumerate(test["features"]):
        lam = weighted_threshold(cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha)
        tool_int[i] = float(test["trajectory_score"][i] > lam)
    tool_risk = test["fail"] * (1.0 - tool_int)
    out["ToolChain-CRC"] = (float(tool_risk.mean()), float(tool_int.mean()))
    return out


def line_panel(draw, box, title, xvals, series, ylabel, ymax):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 70, y0 + 55, x1 - 35, y1 - 60
    draw.text((x0, y0), title, fill=(20, 30, 45), font=font(26, True))
    draw.rectangle((left, top, right, bottom), outline=(80, 80, 80), width=2)

    for frac in [0.25, 0.50, 0.75]:
        yy = bottom - frac * (bottom - top)
        draw.line((left, yy, right, yy), fill=(220, 220, 220), width=1)

    colors = {
        "final-only": (185, 70, 70),
        "prompt-only": (100, 110, 185),
        "trajectory": (70, 145, 115),
        "ToolChain-CRC": (115, 75, 165),
    }
    xmin, xmax = min(xvals), max(xvals)
    for label, vals in series.items():
        pts = []
        for x, y in zip(xvals, vals):
            xx = left + (x - xmin) / (xmax - xmin) * (right - left)
            yy = bottom - min(y, ymax) / ymax * (bottom - top)
            pts.append((xx, yy))
        draw.line(pts, fill=colors[label], width=4)
        for xx, yy in pts:
            draw.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=colors[label])

    for x in xvals:
        xx = left + (x - xmin) / (xmax - xmin) * (right - left)
        draw.text((xx - 16, bottom + 12), f"{x:.2f}", fill=(40, 40, 40), font=font(16))
    draw.text((left, bottom + 34), "target risk alpha", fill=(40, 40, 40), font=font(18))
    draw.text((x0, top - 28), ylabel, fill=(40, 40, 40), font=font(18))

    legend_x = left + 10
    legend_y = top + 8
    for label, color in colors.items():
        draw.line((legend_x, legend_y + 10, legend_x + 28, legend_y + 10), fill=color, width=4)
        draw.text((legend_x + 36, legend_y), label, fill=(30, 30, 30), font=font(17))
        legend_y += 25


def main():
    rng = np.random.default_rng(20260617)
    cal = simulate_tasks(1200, rng, shifted=False)
    stable = simulate_tasks(500, rng, shifted=False)
    shifted = simulate_tasks(1200, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    post = {k: v[len(stable["fail"]) :] if k != "features" else v[len(stable["fail"]) :, :] for k, v in test.items()}

    alphas = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    risks = {m: [] for m in ["final-only", "prompt-only", "trajectory", "ToolChain-CRC"]}
    interventions = {m: [] for m in risks}

    rows = []
    for alpha in alphas:
        vals = evaluate(cal, post, alpha)
        for method, (risk, intervention) in vals.items():
            risks[method].append(risk)
            interventions[method].append(intervention)
            rows.append((alpha, method, risk, intervention))

    with (RES_DIR / "alpha_sensitivity_summary.csv").open("w", encoding="utf-8") as f:
        f.write("alpha,method,post_shift_risk,intervention_rate\n")
        for alpha, method, risk, intervention in rows:
            f.write(f"{alpha:.2f},{method},{risk:.6f},{intervention:.6f}\n")

    img = Image.new("RGB", (1500, 820), "white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (45, 25),
        "Alpha-sensitivity check: post-shift risk and intervention tradeoff",
        fill=(15, 25, 40),
        font=font(30, True),
    )
    line_panel(
        draw,
        (45, 95, 735, 760),
        "Accepted trajectory risk",
        alphas,
        risks,
        "post-shift risk",
        0.18,
    )
    line_panel(
        draw,
        (790, 95, 1480, 760),
        "Intervention rate",
        alphas,
        interventions,
        "fraction intervened",
        1.0,
    )

    out = FIG_DIR / "figure7_alpha_sensitivity.png"
    img.save(out, dpi=(180, 180))

    for method in risks:
        print(method, "risk@0.08=", f"{risks[method][3]:.3f}", "int@0.08=", f"{interventions[method][3]:.3f}")
    print(out)


if __name__ == "__main__":
    main()
