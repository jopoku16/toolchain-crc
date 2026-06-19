from pathlib import Path
import csv
import math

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


def read_rows(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in rows[0]:
        out[key] = np.array([float(r[key]) for r in rows], dtype=float)
    return out


def rolling_mean(x, window):
    vals = []
    centers = []
    for start in range(0, len(x) - window + 1, window):
        end = start + window
        vals.append(float(np.mean(x[start:end])))
        centers.append(start + window / 2.0)
    return np.array(centers), np.array(vals)


def estimate_lipschitz(cal_drift, cal_fail, window, min_denominator=0.25):
    _, drift_means = rolling_mean(cal_drift, window)
    _, fail_means = rolling_mean(cal_fail, window)
    drift_sd = float(np.std(drift_means) + 1e-8)
    drift_z = (drift_means - float(np.mean(drift_means))) / drift_sd
    slopes = []
    for i in range(len(drift_z)):
        for j in range(i + 1, len(drift_z)):
            denom = abs(drift_z[i] - drift_z[j]) + 1e-6
            if denom >= min_denominator:
                slopes.append(abs(fail_means[i] - fail_means[j]) / denom)
    slopes = np.array(slopes, dtype=float)
    return {
        "l50": float(np.quantile(slopes, 0.50)),
        "l90": float(np.quantile(slopes, 0.90)),
        "l95": float(np.quantile(slopes, 0.95)),
        "cal_drift_mean": float(np.mean(drift_means)),
        "cal_drift_sd": drift_sd,
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def draw_panel(draw, box, title, xs, ys, color, y_max=None, target=None, ylabel=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 70, y0 + 58, x1 - 28, y1 - 75
    draw.text((x0, y0), title, fill=(15, 25, 40), font=font(25, True))
    if ylabel:
        draw.text((x0, y0 + 30), ylabel, fill=(80, 80, 80), font=font(16))
    draw.rectangle((left, top, right, bottom), outline=(90, 90, 90), width=2)
    if y_max is None:
        y_max = max(float(np.max(ys)) * 1.18, target * 1.4 if target else 0.05)
    y_min = 0.0
    if target is not None:
        ty = bottom - (target - y_min) / (y_max - y_min) * (bottom - top)
        draw.line((left, ty, right, ty), fill=(45, 45, 45), width=2)
        draw.text((right - 70, ty - 24), "target", fill=(45, 45, 45), font=font(14))
    points = []
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    for x, y in zip(xs, ys):
        px = left + (x - x_min) / (x_max - x_min + 1e-9) * (right - left)
        py = bottom - (y - y_min) / (y_max - y_min + 1e-9) * (bottom - top)
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=color, width=4)
    for px, py in points[:: max(1, len(points) // 20)]:
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
    draw.text((left, bottom + 18), "early", fill=(70, 70, 70), font=font(15))
    draw.text((right - 35, bottom + 18), "late", fill=(70, 70, 70), font=font(15))


def draw_figure(series_rows, summary):
    xs = np.array([r["center_t"] for r in series_rows], dtype=float)
    risk = np.array([r["accepted_risk"] for r in series_rows], dtype=float)
    margin90 = np.array([r["margin_l90"] for r in series_rows], dtype=float)
    neff = np.array([r["n_eff"] for r in series_rows], dtype=float)
    alpha = summary["alpha"]

    img = Image.new("RGB", (1650, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((45, 28), "Drift-margin audit for ToolChain-CRC", fill=(15, 25, 40), font=font(34, True))
    draw.text(
        (45, 68),
        "Rolling windows on the shifted RAG/tool-use benchmark; the margin uses the estimated 90th-percentile Lipschitz slope.",
        fill=(75, 75, 75),
        font=font(18),
    )
    draw_panel(
        draw,
        (55, 135, 545, 760),
        "Accepted risk",
        xs,
        risk,
        (175, 70, 70),
        y_max=max(0.14, float(np.max(risk)) * 1.25),
        target=alpha,
        ylabel="lower is better",
    )
    draw_panel(
        draw,
        (600, 135, 1090, 760),
        "Drift margin",
        xs,
        margin90,
        (80, 125, 185),
        y_max=max(0.20, float(np.max(margin90)) * 1.15),
        ylabel="audit warning level",
    )
    draw_panel(
        draw,
        (1145, 135, 1635, 760),
        "Effective sample size",
        xs,
        neff,
        (70, 145, 105),
        y_max=float(np.max(neff)) * 1.10,
        ylabel="calibration support",
    )

    footer = (
        f"L90={summary['l90']:.3f}, L95={summary['l95']:.3f}; "
        f"post-shift risk={summary['post_shift_risk']:.3f}; "
        f"median post-shift margin={summary['post_shift_margin_l90']:.3f}."
    )
    draw.text((55, 805), footer, fill=(30, 30, 30), font=font(22, True))
    draw.text(
        (55, 838),
        "The margin is not claimed as exact distribution-free control under drift. It is a transparent warning score for when calibration support is weakening.",
        fill=(75, 75, 75),
        font=font(18),
    )
    img.save(FIG_DIR / "figure10_drift_margin_audit.png")


def main():
    alpha = 0.08
    delta = 0.10
    m_grid = 180
    window = 60
    data = read_rows(RES_DIR / "rag_tool_benchmark_timeseries.csv")
    n = len(data["t"])
    split = n // 2

    fail = np.maximum.reduce([data["bad_retrieval"], data["bad_tool"], data["bad_synthesis"]])
    accepted_risk = data["toolchain"]
    intervention = data["toolchain_int"]
    drift = data["drift"]
    neff = data["n_eff"]

    lips = estimate_lipschitz(drift[:split], fail[:split], window)
    correction = np.sqrt(np.log(m_grid / delta) / (2.0 * np.maximum(neff, 1.0)))
    drift_z = np.abs(drift - lips["cal_drift_mean"]) / lips["cal_drift_sd"]
    margin_l50 = lips["l50"] * drift_z + correction
    margin_l90 = lips["l90"] * drift_z + correction
    margin_l95 = lips["l95"] * drift_z + correction

    series_rows = []
    for start in range(0, n - window + 1, window):
        end = start + window
        row = {
            "center_t": start + window / 2.0,
            "accepted_risk": float(np.mean(accepted_risk[start:end])),
            "intervention_rate": float(np.mean(intervention[start:end])),
            "drift": float(np.mean(drift[start:end])),
            "n_eff": float(np.mean(neff[start:end])),
            "margin_l50": float(np.mean(margin_l50[start:end])),
            "margin_l90": float(np.mean(margin_l90[start:end])),
            "margin_l95": float(np.mean(margin_l95[start:end])),
            "post_shift": int(start >= split),
        }
        series_rows.append(row)

    post = [r for r in series_rows if r["post_shift"]]
    summary = {
        "alpha": alpha,
        "delta": delta,
        "m_grid": m_grid,
        "window": window,
        "l50": lips["l50"],
        "l90": lips["l90"],
        "l95": lips["l95"],
        "cal_drift_mean": lips["cal_drift_mean"],
        "cal_drift_sd": lips["cal_drift_sd"],
        "post_shift_risk": float(np.mean([r["accepted_risk"] for r in post])),
        "post_shift_intervention": float(np.mean([r["intervention_rate"] for r in post])),
        "post_shift_margin_l90": float(np.median([r["margin_l90"] for r in post])),
        "post_shift_n_eff": float(np.mean([r["n_eff"] for r in post])),
    }

    write_csv(
        RES_DIR / "drift_margin_audit_timeseries.csv",
        series_rows,
        [
            "center_t",
            "accepted_risk",
            "intervention_rate",
            "drift",
            "n_eff",
            "margin_l50",
            "margin_l90",
            "margin_l95",
            "post_shift",
        ],
    )
    write_csv(
        RES_DIR / "drift_margin_audit_summary.csv",
        [summary],
        [
            "alpha",
            "delta",
            "m_grid",
            "window",
            "l50",
            "l90",
            "l95",
            "cal_drift_mean",
            "cal_drift_sd",
            "post_shift_risk",
            "post_shift_intervention",
            "post_shift_margin_l90",
            "post_shift_n_eff",
        ],
    )
    draw_figure(series_rows, summary)
    print(summary)


if __name__ == "__main__":
    main()
