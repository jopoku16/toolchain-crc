from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(SCRIPT_DIR))

from run_rag_tool_benchmark import choose_threshold, simulate_tasks, weighted_threshold  # noqa: E402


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


def weighted_threshold_no_penalty(scores, risks, x_cal, x_now, alpha, bandwidth=2.35):
    scaled_cal = (x_cal - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    x_scaled = (x_now - x_cal.mean(axis=0)) / (x_cal.std(axis=0) + 1e-6)
    dist2 = ((scaled_cal - x_scaled) ** 2).sum(axis=1)
    weights = np.exp(-dist2 / (2 * bandwidth**2))
    weights = weights / weights.sum()
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 180)))
    chosen = float(grid[0])
    for lam in grid:
        weighted_risk = np.sum(weights * risks * (scores <= lam))
        if weighted_risk <= alpha:
            chosen = float(lam)
    return chosen


def evaluate_risk(test, score, lam):
    intervention = (test[score] > lam).astype(float)
    risk = test["fail"] * (1.0 - intervention)
    return risk, intervention


def draw_figure(summary, alpha):
    labels = list(summary)
    risks = [summary[k]["post_shift_risk"] for k in labels]
    interventions = [summary[k]["intervention_rate"] for k in labels]
    colors = [
        (175, 70, 70),
        (70, 145, 105),
        (90, 115, 180),
        (125, 75, 165),
    ]

    img = Image.new("RGB", (1500, 780), "white")
    draw = ImageDraw.Draw(img)
    draw.text((45, 25), "ToolChain-CRC component ablation", fill=(15, 25, 40), font=font(32, True))
    draw.text(
        (45, 62),
        "Same shifted RAG/tool-use stream; lower risk is better, lower intervention is cheaper.",
        fill=(75, 75, 75),
        font=font(18),
    )

    def panel(box, title, values, target=None):
        x0, y0, x1, y1 = box
        left, top, right, bottom = x0 + 70, y0 + 55, x1 - 30, y1 - 100
        draw.text((x0, y0), title, fill=(20, 30, 45), font=font(27, True))
        draw.rectangle((left, top, right, bottom), outline=(85, 85, 85), width=2)
        ymax = max(max(values) * 1.25, target * 1.5 if target is not None else 0.01, 0.01)
        if target is not None:
            yy = bottom - (target / ymax) * (bottom - top)
            draw.line((left, yy, right, yy), fill=(25, 25, 25), width=2)
            draw.text((right - 82, yy - 24), "target", fill=(25, 25, 25), font=font(16))
        w = (right - left) / len(values)
        for i, (lab, val) in enumerate(zip(labels, values)):
            bx0 = left + i * w + 18
            bx1 = left + (i + 1) * w - 18
            by = bottom - (val / ymax) * (bottom - top)
            draw.rectangle((bx0, by, bx1, bottom), fill=colors[i])
            draw.text((bx0 + 1, by - 25), f"{val:.3f}", fill=(35, 35, 35), font=font(16))
            for j, part in enumerate(lab.split()):
                draw.text((bx0 - 4, bottom + 13 + 18 * j), part, fill=(35, 35, 35), font=font(15))

    panel((45, 115, 735, 740), "Post-shift accepted risk", risks, alpha)
    panel((790, 115, 1480, 740), "Intervention rate", interventions)
    out = FIG_DIR / "figure9_component_ablation.png"
    img.save(out, dpi=(180, 180))
    return out


def main():
    rng = np.random.default_rng(20260619)
    alpha = 0.08
    cal = simulate_tasks(1000, rng, shifted=False)
    stable = simulate_tasks(500, rng, shifted=False)
    shifted = simulate_tasks(1200, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    drift_start = len(stable["fail"])

    summary = {}

    lam_final = choose_threshold(cal["final_score"], cal["fail"], alpha)
    final_risk, final_int = evaluate_risk(test, "final_score", lam_final)
    summary["final only"] = {
        "post_shift_risk": float(final_risk[drift_start:].mean()),
        "intervention_rate": float(final_int.mean()),
    }

    lam_traj = choose_threshold(cal["trajectory_score"], cal["fail"], alpha)
    traj_risk, traj_int = evaluate_risk(test, "trajectory_score", lam_traj)
    summary["trajectory only"] = {
        "post_shift_risk": float(traj_risk[drift_start:].mean()),
        "intervention_rate": float(traj_int.mean()),
    }

    local_int = np.zeros_like(test["fail"])
    full_int = np.zeros_like(test["fail"])
    n_eff = np.zeros_like(test["fail"])
    for i, x_now in enumerate(test["features"]):
        lam_local = weighted_threshold_no_penalty(
            cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha
        )
        lam_full, eff, _ = weighted_threshold(
            cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha
        )
        local_int[i] = float(test["trajectory_score"][i] > lam_local)
        full_int[i] = float(test["trajectory_score"][i] > lam_full)
        n_eff[i] = eff

    local_risk = test["fail"] * (1.0 - local_int)
    full_risk = test["fail"] * (1.0 - full_int)
    summary["local no penalty"] = {
        "post_shift_risk": float(local_risk[drift_start:].mean()),
        "intervention_rate": float(local_int.mean()),
    }
    summary["full ToolChain"] = {
        "post_shift_risk": float(full_risk[drift_start:].mean()),
        "intervention_rate": float(full_int.mean()),
        "mean_n_eff": float(n_eff[drift_start:].mean()),
    }

    out_csv = RES_DIR / "component_ablation_summary.csv"
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("method,post_shift_risk,intervention_rate,mean_n_eff\n")
        for name, vals in summary.items():
            f.write(
                f"{name},{vals['post_shift_risk']:.6f},{vals['intervention_rate']:.6f},{vals.get('mean_n_eff', '')}\n"
            )

    out_fig = draw_figure(summary, alpha)
    for name, vals in summary.items():
        print(f"{name}: risk={vals['post_shift_risk']:.3f}, intervention={vals['intervention_rate']:.3f}")
    print(out_fig)


if __name__ == "__main__":
    main()
