from pathlib import Path
import json
import re
import urllib.request

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "squad"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
DATA_PATH = DATA_DIR / "dev-v1.1.json"


def download_squad():
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 100000:
        return
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        DATA_PATH.write_bytes(response.read())


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def contains_answer(context, answers):
    low = context.lower()
    return any(ans.lower() in low for ans in answers if ans.strip())


def overlap(a, b):
    aa = set(words(a))
    bb = set(words(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / len(aa | bb)


def load_examples(limit=3600):
    download_squad()
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    examples = []
    contexts = []
    for article in payload["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            contexts.append(context)
            for qa in para["qas"]:
                answers = [a["text"] for a in qa["answers"]]
                if not answers:
                    continue
                examples.append({
                    "question": qa["question"],
                    "gold_context": context,
                    "answers": answers,
                })
                if len(examples) >= limit:
                    return examples, contexts
    return examples, contexts


def make_stream(examples, contexts, rng, shifted=False):
    n = len(examples)
    retrieval_score = np.zeros(n)
    support_score = np.zeros(n)
    final_score = np.zeros(n)
    trajectory_score = np.zeros(n)
    retrieval_fail = np.zeros(n)
    support_fail = np.zeros(n)
    final_fail = np.zeros(n)
    fail = np.zeros(n)
    features = np.zeros((n, 5))

    for i, ex in enumerate(examples):
        q = ex["question"]
        gold = ex["gold_context"]
        answers = ex["answers"]
        q_words = words(q)
        answer_len = len(words(answers[0]))
        q_len = len(q_words)
        gold_overlap = overlap(q, gold)
        answer_density = sum(gold.lower().count(a.lower()) for a in answers) / max(len(words(gold)), 1)

        if shifted:
            distractor_count = rng.integers(7, 15)
            temperature = 0.85
            gold_bonus = -0.55
        else:
            distractor_count = rng.integers(2, 7)
            temperature = 0.55
            gold_bonus = 0.15

        candidate_ids = rng.choice(len(contexts), size=distractor_count, replace=False)
        candidates = [contexts[j] for j in candidate_ids] + [gold]
        scores = np.array([overlap(q, c) for c in candidates])
        scores += rng.normal(0.0, temperature * 0.025, size=len(scores))
        scores[-1] += gold_bonus
        chosen = candidates[int(np.argmax(scores))]

        ret_bad = 1.0 - float(chosen == gold)
        ans_missing = 1.0 - float(contains_answer(chosen, answers))
        support_bad_prob = 1.0 / (1.0 + np.exp(-(-2.8 + 2.2 * ans_missing + 0.9 * ret_bad + 0.025 * q_len)))
        support_bad = rng.binomial(1, support_bad_prob)

        final_bad_prob = 1.0 / (
            1.0 + np.exp(-(-3.15 + 1.35 * support_bad + 0.55 * ret_bad + 0.08 * answer_len + 0.02 * q_len))
        )
        final_bad = rng.binomial(1, final_bad_prob)

        retrieval_fail[i] = ret_bad
        support_fail[i] = support_bad
        final_fail[i] = final_bad
        fail[i] = 1.0 - (1.0 - ret_bad) * (1.0 - support_bad) * (1.0 - final_bad)

        retrieval_score[i] = np.clip(0.18 + 0.65 * ret_bad + 0.35 * ans_missing + rng.normal(0, 0.07), 0, 1)
        support_score[i] = np.clip(support_bad_prob + rng.normal(0, 0.06), 0, 1)
        final_score[i] = np.clip(final_bad_prob + rng.normal(0, 0.06), 0, 1)
        trajectory_score[i] = 1.0 - (1.0 - retrieval_score[i]) * (1.0 - support_score[i]) * (1.0 - final_score[i])
        features[i] = [q_len / 30.0, answer_len / 4.0, gold_overlap, answer_density * 100, distractor_count / 10.0]

    return {
        "features": features,
        "retrieval_score": retrieval_score,
        "support_score": support_score,
        "final_score": final_score,
        "trajectory_score": trajectory_score,
        "retrieval_fail": retrieval_fail,
        "support_fail": support_fail,
        "final_fail": final_fail,
        "fail": fail,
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


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=3.5):
    mu = x_cal.mean(axis=0)
    sd = x_cal.std(axis=0) + 1e-6
    z_cal = (x_cal - mu) / sd
    z_now = (x_now - mu) / sd
    dist2 = ((z_cal - z_now) ** 2).sum(axis=1)
    w = np.exp(-dist2 / (2 * bandwidth**2))
    w /= w.sum()
    n_eff = 1.0 / np.sum(w**2)
    penalty = 0.05 * np.sqrt(np.log(20.0) / (2.0 * n_eff))
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 180)))
    chosen = grid[0]
    for lam in grid:
        risk = np.sum(w * risks * (scores <= lam))
        if risk + penalty <= alpha:
            chosen = lam
    drift = float(np.sqrt(((z_now - z_cal.mean(axis=0)) ** 2).sum()))
    return chosen, n_eff, drift


def rolling(v, width=80):
    out = np.empty_like(v, dtype=float)
    for i in range(len(v)):
        out[i] = v[max(0, i - width + 1): i + 1].mean()
    return out


def draw_panel(draw, box, title, series, vline, target=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 45, y0 + 34, x1 - 20, y1 - 35
    draw.rectangle([left, top, right, bottom], outline=(70, 70, 70), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(20, 20, 20))
    colors = [(170, 70, 70), (80, 120, 175), (65, 145, 100), (130, 85, 160)]
    vals = np.concatenate([y for _, y in series])
    ymax = max(float(vals.max()) * 1.15, target * 1.4 if target is not None else 0.01, 0.01)
    n = len(series[0][1])
    if target is not None:
        yy = bottom - (target / ymax) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
    xx = left + (vline / max(n - 1, 1)) * (right - left)
    draw.line([xx, top, xx, bottom], fill=(135, 135, 135), width=1)
    for j, (name, y) in enumerate(series):
        pts = []
        for i, val in enumerate(y):
            px = left + (i / max(n - 1, 1)) * (right - left)
            py = bottom - (val / ymax) * (bottom - top)
            pts.append((px, py))
        draw.line(pts, fill=colors[j], width=3)
        draw.text((left + 8, top + 8 + j * 17), name, fill=colors[j])


def draw_bars(draw, box, title, labels, vals, target=None):
    x0, y0, x1, y1 = box
    left, top, right, bottom = x0 + 45, y0 + 34, x1 - 20, y1 - 55
    draw.rectangle([left, top, right, bottom], outline=(70, 70, 70), width=1)
    draw.text((x0 + 10, y0 + 8), title, fill=(20, 20, 20))
    colors = [(170, 70, 70), (80, 120, 175), (70, 155, 105), (130, 85, 160)]
    ymax = max(max(vals) * 1.25, target * 1.5 if target is not None else 0.01, 0.01)
    if target is not None:
        yy = bottom - (target / ymax) * (bottom - top)
        draw.line([left, yy, right, yy], fill=(0, 0, 0), width=1)
    w = (right - left) / len(vals)
    for i, (lab, val) in enumerate(zip(labels, vals)):
        bx0 = left + i * w + 18
        bx1 = left + (i + 1) * w - 18
        by = bottom - (val / ymax) * (bottom - top)
        draw.rectangle([bx0, by, bx1, bottom], fill=colors[i])
        draw.text((bx0, by - 16), f"{val:.3f}", fill=(35, 35, 35))
        draw.text((bx0, bottom + 7), lab.replace("-", "\n"), fill=(45, 45, 45))


def make_figure(summary, ts, drift_start, alpha):
    img = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 25), "Public SQuAD-derived RAG support experiment", fill=(10, 10, 10))
    draw.text((40, 52), "The shifted split uses more distractors and weaker retrieval support.", fill=(75, 75, 75))

    draw_panel(
        draw,
        (40, 85, 700, 430),
        "Rolling accepted trajectory risk",
        [
            ("final-only", rolling(ts["final"])),
            ("retrieval-only", rolling(ts["retrieval"])),
            ("trajectory", rolling(ts["trajectory"])),
            ("ToolChain", rolling(ts["toolchain"])),
        ],
        drift_start,
        alpha,
    )
    draw_panel(
        draw,
        (730, 85, 1360, 430),
        "Rolling intervention rate",
        [
            ("final-only", rolling(ts["final_int"])),
            ("retrieval-only", rolling(ts["retrieval_int"])),
            ("trajectory", rolling(ts["trajectory_int"])),
            ("ToolChain", rolling(ts["toolchain_int"])),
        ],
        drift_start,
    )

    labels = list(summary.keys())
    draw_bars(
        draw,
        (40, 485, 700, 850),
        "Post-shift accepted trajectory risk",
        labels,
        [summary[k]["post_shift_risk"] for k in labels],
        alpha,
    )
    draw_bars(
        draw,
        (730, 485, 1360, 850),
        "Failure sources after shift",
        ["retrieval", "support", "final"],
        [
            float(ts["retrieval_fail"][drift_start:].mean()),
            float(ts["support_fail"][drift_start:].mean()),
            float(ts["final_fail"][drift_start:].mean()),
        ],
    )
    img.save(FIG_DIR / "figure4_public_rag_support.png")


def main():
    rng = np.random.default_rng(20260615)
    alpha = 0.08
    examples, contexts = load_examples(limit=3600)
    rng.shuffle(examples)
    cal_examples = examples[:1200]
    stable_examples = examples[1200:1900]
    shifted_examples = examples[1900:3000]

    cal = make_stream(cal_examples, contexts, rng, shifted=False)
    stable = make_stream(stable_examples, contexts, rng, shifted=False)
    shifted = make_stream(shifted_examples, contexts, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    drift_start = len(stable["fail"])

    lam_final = choose_threshold(cal["final_score"], cal["fail"], alpha)
    lam_ret = choose_threshold(cal["retrieval_score"], cal["fail"], alpha)
    lam_traj = choose_threshold(cal["trajectory_score"], cal["fail"], alpha)

    final_int = (test["final_score"] > lam_final).astype(float)
    ret_int = (test["retrieval_score"] > lam_ret).astype(float)
    traj_int = (test["trajectory_score"] > lam_traj).astype(float)

    final_risk = test["fail"] * (1 - final_int)
    ret_risk = test["fail"] * (1 - ret_int)
    traj_risk = test["fail"] * (1 - traj_int)

    tool_int = np.zeros_like(test["fail"])
    tool_risk = np.zeros_like(test["fail"])
    drift = np.zeros_like(test["fail"])
    n_eff = np.zeros_like(test["fail"])

    for i, x_now in enumerate(test["features"]):
        lam, eff, d = weighted_threshold(cal["trajectory_score"], cal["fail"], cal["features"], x_now, alpha)
        tool_int[i] = float(test["trajectory_score"][i] > lam)
        tool_risk[i] = test["fail"][i] * (1 - tool_int[i])
        drift[i] = d
        n_eff[i] = eff

    methods = {
        "final-only": (final_risk, final_int),
        "retrieval-only": (ret_risk, ret_int),
        "trajectory": (traj_risk, traj_int),
        "ToolChain": (tool_risk, tool_int),
    }
    summary = {}
    with (RES_DIR / "public_rag_support_summary.csv").open("w", encoding="utf-8") as f:
        f.write("method,overall_risk,post_shift_risk,intervention_rate\n")
        for name, (risk, intervention) in methods.items():
            vals = {
                "overall_risk": float(risk.mean()),
                "post_shift_risk": float(risk[drift_start:].mean()),
                "intervention_rate": float(intervention.mean()),
            }
            summary[name] = vals
            f.write(f"{name},{vals['overall_risk']:.6f},{vals['post_shift_risk']:.6f},{vals['intervention_rate']:.6f}\n")

    ts = {
        "final": final_risk,
        "retrieval": ret_risk,
        "trajectory": traj_risk,
        "toolchain": tool_risk,
        "final_int": final_int,
        "retrieval_int": ret_int,
        "trajectory_int": traj_int,
        "toolchain_int": tool_int,
        "retrieval_fail": test["retrieval_fail"],
        "support_fail": test["support_fail"],
        "final_fail": test["final_fail"],
        "drift": drift,
        "n_eff": n_eff,
    }

    with (RES_DIR / "public_rag_support_timeseries.csv").open("w", encoding="utf-8") as f:
        f.write("t,final,retrieval,trajectory,toolchain,final_int,retrieval_int,trajectory_int,toolchain_int,retrieval_fail,support_fail,final_fail,drift,n_eff\n")
        for i in range(len(test["fail"])):
            f.write(
                f"{i+1},{final_risk[i]:.6f},{ret_risk[i]:.6f},{traj_risk[i]:.6f},{tool_risk[i]:.6f},"
                f"{final_int[i]:.6f},{ret_int[i]:.6f},{traj_int[i]:.6f},{tool_int[i]:.6f},"
                f"{test['retrieval_fail'][i]:.6f},{test['support_fail'][i]:.6f},{test['final_fail'][i]:.6f},"
                f"{drift[i]:.6f},{n_eff[i]:.6f}\n"
            )

    make_figure(summary, ts, drift_start, alpha)
    for name, vals in summary.items():
        print(
            f"{name}: overall={vals['overall_risk']:.3f}, "
            f"post_shift={vals['post_shift_risk']:.3f}, "
            f"intervention={vals['intervention_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
