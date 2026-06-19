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

from run_public_rag_support_experiment import (  # noqa: E402
    choose_threshold,
    load_examples,
    make_stream,
    weighted_threshold,
)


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


def summarize(risk, intervention):
    return float(risk.mean()), float(intervention.mean())


def draw_bars(draw, box, title, labels, vals, target=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 65, y0 + 55, x1 - 30, y1 - 95
    draw.text((x0, y0), title, fill=(20, 30, 45), font=font(27, True))
    draw.rectangle((left, top, right, bottom), outline=(85, 85, 85), width=2)
    ymax = max(max(vals) * 1.20, target * 1.45 if target is not None else 0.01, 0.01)
    if target is not None:
        yy = bottom - (target / ymax) * (bottom - top)
        draw.line((left, yy, right, yy), fill=(25, 25, 25), width=2)
        draw.text((right - 82, yy - 24), "target", fill=(25, 25, 25), font=font(16))
    colors = [
        (170, 95, 70),
        (95, 120, 180),
        (185, 70, 70),
        (70, 150, 105),
        (120, 75, 165),
    ]
    width = (right - left) / len(vals)
    for i, (lab, val) in enumerate(zip(labels, vals)):
        bx0 = left + i * width + 16
        bx1 = left + (i + 1) * width - 16
        by = bottom - (val / ymax) * (bottom - top)
        draw.rectangle((bx0, by, bx1, bottom), fill=colors[i])
        draw.text((bx0 + 2, by - 25), f"{val:.3f}", fill=(35, 35, 35), font=font(16))
        parts = lab.split()
        for j, part in enumerate(parts):
            draw.text((bx0 - 3, bottom + 13 + 18 * j), part, fill=(35, 35, 35), font=font(15))


def make_figure(summary, alpha):
    labels = list(summary)
    risks = [summary[k]["post_shift_risk"] for k in labels]
    interventions = [summary[k]["intervention_rate"] for k in labels]
    img = Image.new("RGB", (1500, 760), "white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (45, 25),
        "Public SQuAD-derived baseline comparison",
        fill=(15, 25, 40),
        font=font(32, True),
    )
    draw_bars(draw, (45, 95, 735, 720), "Post-shift accepted risk", labels, risks, target=alpha)
    draw_bars(draw, (790, 95, 1480, 720), "Intervention rate", labels, interventions, target=None)
    out = FIG_DIR / "figure8_public_baseline_comparison.png"
    img.save(out, dpi=(180, 180))
    return out


def main():
    rng = np.random.default_rng(20260615)
    alpha = 0.08
    examples, contexts = load_examples(limit=3600)
    rng.shuffle(examples)

    cal = make_stream(examples[:1200], contexts, rng, shifted=False)
    stable = make_stream(examples[1200:1900], contexts, rng, shifted=False)
    shifted = make_stream(examples[1900:3000], contexts, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    drift_start = len(stable["fail"])

    fail = test["fail"]
    summary = {}

    # A common nonconformal selective baseline: abstain on the worst 30% by final confidence.
    conf_cut = float(np.quantile(cal["final_score"], 0.70))
    conf_intervention = (test["final_score"] > conf_cut).astype(float)
    conf_risk = fail * (1.0 - conf_intervention)
    summary["confidence gate"] = {
        "post_shift_risk": float(conf_risk[drift_start:].mean()),
        "intervention_rate": float(conf_intervention.mean()),
    }

    methods = [
        ("retrieval CRC", "retrieval_score"),
        ("final CRC", "final_score"),
        ("trajectory CRC", "trajectory_score"),
    ]
    for name, score in methods:
        lam = choose_threshold(cal[score], cal["fail"], alpha)
        intervention = (test[score] > lam).astype(float)
        risk = fail * (1.0 - intervention)
        summary[name] = {
            "post_shift_risk": float(risk[drift_start:].mean()),
            "intervention_rate": float(intervention.mean()),
        }

    tc_intervention = np.zeros_like(fail)
    n_eff = np.zeros_like(fail)
    for i, x_now in enumerate(test["features"]):
        lam, eff, _ = weighted_threshold(
            cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha
        )
        tc_intervention[i] = float(test["trajectory_score"][i] > lam)
        n_eff[i] = eff
    tc_risk = fail * (1.0 - tc_intervention)
    summary["ToolChain CRC"] = {
        "post_shift_risk": float(tc_risk[drift_start:].mean()),
        "intervention_rate": float(tc_intervention.mean()),
        "mean_n_eff": float(n_eff[drift_start:].mean()),
    }

    out_csv = RES_DIR / "public_baseline_comparison_summary.csv"
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("method,post_shift_risk,intervention_rate,mean_n_eff\n")
        for name, vals in summary.items():
            f.write(
                f"{name},{vals['post_shift_risk']:.6f},{vals['intervention_rate']:.6f},{vals.get('mean_n_eff', '')}\n"
            )

    out_fig = make_figure(summary, alpha)
    for name, vals in summary.items():
        print(f"{name}: risk={vals['post_shift_risk']:.3f}, intervention={vals['intervention_rate']:.3f}")
    print(out_fig)


if __name__ == "__main__":
    main()
