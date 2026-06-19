from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_agent_runs(n, rng, drift=False):
    """Simulate tool-using agent trajectories.

    The three coordinates represent retrieval shift, tool shift, and task
    complexity. Drift moves the current population away from calibration.
    """
    x = rng.normal(size=(n, 3))
    if drift:
        x[:, 0] += 1.25
        x[:, 1] += 0.85
        x[:, 2] += 0.55

    p_retrieval = sigmoid(-2.70 + 1.45 * x[:, 0] + 0.55 * x[:, 2])
    e_retrieval = rng.binomial(1, p_retrieval)

    p_tool = sigmoid(-2.85 + 1.35 * x[:, 1] + 0.45 * x[:, 2] + 0.75 * e_retrieval)
    e_tool = rng.binomial(1, p_tool)

    p_final = sigmoid(-3.05 + 0.90 * x[:, 2] + 0.55 * e_retrieval + 0.80 * e_tool)
    e_final = rng.binomial(1, p_final)

    fail = 1 - (1 - e_retrieval) * (1 - e_tool) * (1 - e_final)

    noise = lambda scale: rng.normal(0.0, scale, size=n)
    retrieval_score = np.clip(p_retrieval + noise(0.06), 0, 1)
    tool_score = np.clip(p_tool + noise(0.06), 0, 1)
    final_score = np.clip(p_final + noise(0.06), 0, 1)
    trajectory_score = 1 - (1 - retrieval_score) * (1 - tool_score) * (1 - final_score)

    return {
        "x": x,
        "retrieval_score": retrieval_score,
        "tool_score": tool_score,
        "final_score": final_score,
        "trajectory_score": trajectory_score,
        "fail": fail.astype(float),
    }


def choose_crc_threshold(scores, risks, alpha):
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 240)))
    chosen = grid[0]
    n = len(scores)
    for lam in grid:
        policy_risk = risks * (scores <= lam)
        corrected = (1.0 + policy_risk.sum()) / (n + 1.0)
        if corrected <= alpha:
            chosen = lam
    return float(chosen)


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=1.15):
    dist2 = ((x_cal - x_now) ** 2).sum(axis=1)
    weights = np.exp(-dist2 / (2 * bandwidth**2))
    weights = weights / weights.sum()
    n_eff = 1.0 / np.sum(weights**2)
    penalty = 1.0 / (n_eff + 1.0)
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 200)))
    chosen = grid[0]
    for lam in grid:
        weighted_risk = np.sum(weights * risks * (scores <= lam))
        if weighted_risk + penalty <= alpha:
            chosen = lam
    drift = float(np.sqrt(np.sum((x_cal.mean(axis=0) - x_now) ** 2)))
    return float(chosen), float(n_eff), drift


def rolling_mean(values, width=80):
    out = np.empty_like(values, dtype=float)
    for i in range(len(values)):
        lo = max(0, i - width + 1)
        out[i] = values[lo : i + 1].mean()
    return out


def draw_panel(draw, box, title, series, y_label, vline=None, hline=None, bars=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 48, y0 + 34, x1 - 20, y1 - 38
    draw.rectangle([left, top, right, bottom], outline=(80, 80, 80), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(20, 20, 20))
    draw.text((x0 + 8, bottom - 10), y_label, fill=(80, 80, 80))

    colors = [(170, 80, 80), (80, 120, 175), (70, 145, 105), (120, 80, 155)]
    if bars is not None:
        names, vals, target = bars
        ymax = max(max(vals) * 1.25, target * 1.4, 0.01)
        if target is not None:
            yy = bottom - (target / ymax) * (bottom - top)
            draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
        width = (right - left) / len(vals)
        for i, (name, val) in enumerate(zip(names, vals)):
            bx0 = left + i * width + 18
            bx1 = left + (i + 1) * width - 18
            by = bottom - (val / ymax) * (bottom - top)
            draw.rectangle([bx0, by, bx1, bottom], fill=colors[i])
            draw.text((bx0, bottom + 5), name.replace(" ", "\n"), fill=(50, 50, 50))
            draw.text((bx0 + 5, by - 16), f"{val:.3f}", fill=(40, 40, 40))
        return

    all_vals = np.concatenate([np.asarray(vals) for _, vals in series])
    ymin = min(0.0, float(all_vals.min()))
    ymax = max(float(all_vals.max()) * 1.12, hline * 1.5 if hline is not None else 0.01, 0.01)
    n = len(series[0][1])

    if hline is not None:
        yy = bottom - ((hline - ymin) / (ymax - ymin)) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
    if vline is not None:
        xx = left + (vline / max(n - 1, 1)) * (right - left)
        draw.line([xx, top, xx, bottom], fill=(130, 130, 130), width=1)

    for idx, (name, vals) in enumerate(series):
        pts = []
        for i, val in enumerate(vals):
            xx = left + (i / max(n - 1, 1)) * (right - left)
            yy = bottom - ((val - ymin) / (ymax - ymin)) * (bottom - top)
            pts.append((xx, yy))
        draw.line(pts, fill=colors[idx], width=3)
        draw.text((left + 8, top + 8 + idx * 16), name, fill=colors[idx])


def make_figure(t, drift_start, alpha, final_risk, traj_risk, weighted_risk,
                final_intervene, traj_intervene, weighted_intervene,
                drift_score, n_eff, summary_rows):
    img = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 25), "ToolChain-CRC controls trajectory risk after tool-use drift", fill=(10, 10, 10))

    draw_panel(
        draw,
        (40, 70, 690, 430),
        "Rolling realized trajectory risk",
        [
            ("final-only CRC", rolling_mean(final_risk)),
            ("trajectory CRC", rolling_mean(traj_risk)),
            ("ToolChain-CRC", rolling_mean(weighted_risk)),
        ],
        "risk",
        vline=drift_start,
        hline=alpha,
    )
    draw_panel(
        draw,
        (720, 70, 1370, 430),
        "Rolling intervention rate",
        [
            ("final-only CRC", rolling_mean(final_intervene)),
            ("trajectory CRC", rolling_mean(traj_intervene)),
            ("ToolChain-CRC", rolling_mean(weighted_intervene)),
        ],
        "rate",
        vline=drift_start,
    )
    draw_panel(
        draw,
        (40, 480, 690, 850),
        "Post-drift trajectory risk",
        [],
        "mean risk",
        bars=([r[0] for r in summary_rows], [r[2] for r in summary_rows], alpha),
    )
    scaled_neff = n_eff / max(n_eff.max(), 1)
    draw_panel(
        draw,
        (720, 480, 1370, 850),
        "Drift score and effective sample support",
        [
            ("tool-use drift", drift_score / max(drift_score.max(), 1e-8)),
            ("scaled n_eff", scaled_neff),
        ],
        "scaled value",
        vline=drift_start,
    )
    img.save(FIG_DIR / "figure1_toolchain_crc_simulation.png")


def main():
    rng = np.random.default_rng(20260614)
    alpha = 0.08

    cal = make_agent_runs(900, rng, drift=False)
    test_stable = make_agent_runs(500, rng, drift=False)
    test_drift = make_agent_runs(700, rng, drift=True)

    test = {}
    for key in test_stable:
        test[key] = np.concatenate([test_stable[key], test_drift[key]], axis=0)

    lam_final = choose_crc_threshold(cal["final_score"], cal["fail"], alpha)
    lam_traj = choose_crc_threshold(cal["trajectory_score"], cal["fail"], alpha)

    final_risk = test["fail"] * (test["final_score"] <= lam_final)
    final_intervene = (test["final_score"] > lam_final).astype(float)

    traj_risk = test["fail"] * (test["trajectory_score"] <= lam_traj)
    traj_intervene = (test["trajectory_score"] > lam_traj).astype(float)

    weighted_risk = np.zeros_like(test["fail"])
    weighted_intervene = np.zeros_like(test["fail"])
    n_eff = np.zeros_like(test["fail"])
    drift_score = np.zeros_like(test["fail"])

    for i, x_now in enumerate(test["x"]):
        lam_w, n_eff_i, drift_i = weighted_threshold(
            cal["trajectory_score"], cal["fail"], cal["x"], x_now, alpha
        )
        weighted_risk[i] = test["fail"][i] * (test["trajectory_score"][i] <= lam_w)
        weighted_intervene[i] = float(test["trajectory_score"][i] > lam_w)
        n_eff[i] = n_eff_i
        drift_score[i] = drift_i

    t = np.arange(1, len(test["fail"]) + 1)
    drift_start = len(test_stable["fail"])

    summary_rows = [
        ("Final-only CRC", final_risk.mean(), final_risk[drift_start:].mean(), final_intervene.mean()),
        ("Trajectory CRC", traj_risk.mean(), traj_risk[drift_start:].mean(), traj_intervene.mean()),
        ("ToolChain-CRC", weighted_risk.mean(), weighted_risk[drift_start:].mean(), weighted_intervene.mean()),
    ]

    with (RES_DIR / "first_simulation_summary.csv").open("w", encoding="utf-8") as f:
        f.write("method,overall_risk,post_drift_risk,intervention_rate\n")
        for row in summary_rows:
            f.write(",".join([row[0], *(f"{x:.6f}" for x in row[1:])]) + "\n")

    with (RES_DIR / "first_simulation_timeseries.csv").open("w", encoding="utf-8") as f:
        f.write("t,final_crc,trajectory_crc,toolchain_crc,drift_score,n_eff\n")
        for i in range(len(t)):
            f.write(
                f"{t[i]},{final_risk[i]:.6f},{traj_risk[i]:.6f},"
                f"{weighted_risk[i]:.6f},{drift_score[i]:.6f},{n_eff[i]:.6f}\n"
            )

    make_figure(
        t, drift_start, alpha,
        final_risk, traj_risk, weighted_risk,
        final_intervene, traj_intervene, weighted_intervene,
        drift_score, n_eff, summary_rows,
    )
    print("Wrote results and figure for first ToolChain-CRC simulation.")
    for row in summary_rows:
        print(f"{row[0]}: overall={row[1]:.3f}, post_drift={row[2]:.3f}, intervention={row[3]:.3f}")


if __name__ == "__main__":
    main()
