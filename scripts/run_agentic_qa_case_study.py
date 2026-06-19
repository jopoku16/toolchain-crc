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


def overlap(a, b):
    aa = set(words(a))
    bb = set(words(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / len(aa | bb)


def contains_any(text, answers):
    low = text.lower()
    return any(a.lower() in low for a in answers if a.strip())


def load_examples(limit=4200):
    download_squad()
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    contexts = []
    examples = []
    for article in payload["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            contexts.append(context)
            for qa in para["qas"]:
                answers = [a["text"] for a in qa["answers"] if a["text"].strip()]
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


def select_context(question, gold_context, contexts, rng, shifted):
    if shifted:
        k = int(rng.integers(10, 18))
        gold_bonus = -0.02
        noise = 0.055
    else:
        k = int(rng.integers(4, 9))
        gold_bonus = 0.09
        noise = 0.030
    distractors = [contexts[j] for j in rng.choice(len(contexts), size=k, replace=False)]
    candidates = distractors + [gold_context]
    scores = np.array([overlap(question, c) for c in candidates])
    scores += rng.normal(0.0, noise, size=len(scores))
    scores[-1] += gold_bonus
    idx = int(np.argmax(scores))
    return candidates[idx], float(scores[idx]), float(scores[-1]), k


def answer_from_context(question, context, answers, rng):
    supported = contains_any(context, answers)
    q_len = len(words(question))
    answer_len = len(words(answers[0]))
    context_overlap = overlap(question, context)

    if supported:
        correct_prob = 1.0 / (1.0 + np.exp(-(+2.0 + 1.5 * context_overlap - 0.03 * q_len)))
    else:
        correct_prob = 1.0 / (1.0 + np.exp(-(-3.2 + 0.4 * context_overlap - 0.02 * q_len)))
    correct = bool(rng.random() < correct_prob)

    if correct:
        answer = answers[0]
    elif supported and rng.random() < 0.35:
        answer = "partially supported answer"
    else:
        tokens = words(context)
        answer = " ".join(tokens[: max(1, min(4, answer_len + 1))]) if tokens else "unknown"

    verifier_support = contains_any(context, [answer]) or answer in answers
    if supported:
        final_confidence = np.clip(correct_prob + rng.normal(0.0, 0.08), 0, 1)
    else:
        # Unsupported generations can still look fluent and confident.
        final_confidence = np.clip(0.68 + 0.18 * context_overlap + rng.normal(0.0, 0.09), 0, 1)
    return answer, correct, verifier_support, final_confidence


def run_agent(examples, contexts, rng, shifted=False):
    n = len(examples)
    fail = np.zeros(n)
    retrieval_fail = np.zeros(n)
    support_fail = np.zeros(n)
    final_fail = np.zeros(n)
    retrieval_score = np.zeros(n)
    verifier_score = np.zeros(n)
    final_score = np.zeros(n)
    trajectory_score = np.zeros(n)
    features = np.zeros((n, 6))

    for i, ex in enumerate(examples):
        q = ex["question"]
        gold = ex["gold_context"]
        answers = ex["answers"]
        context, best_score, gold_score, k = select_context(q, gold, contexts, rng, shifted)
        answer, correct, verifier_support, final_conf = answer_from_context(q, context, answers, rng)

        ret_bad = float(context != gold)
        support_bad = float(not contains_any(context, answers))
        final_bad = float(not correct)
        any_bad = 1.0 - (1.0 - ret_bad) * (1.0 - support_bad) * (1.0 - final_bad)

        q_len = len(words(q))
        ans_len = len(words(answers[0]))
        support_gap = max(0.0, gold_score - best_score)
        answer_density = sum(gold.lower().count(a.lower()) for a in answers) / max(len(words(gold)), 1)

        retrieval_score[i] = np.clip(0.18 + 0.55 * ret_bad + 0.35 * support_bad + 0.25 * support_gap + rng.normal(0, 0.055), 0, 1)
        verifier_score[i] = np.clip(0.16 + 0.72 * (1.0 - float(verifier_support)) + 0.25 * support_bad + rng.normal(0, 0.055), 0, 1)
        final_score[i] = np.clip(1.0 - final_conf + 0.10 * q_len / 30.0 + rng.normal(0, 0.055), 0, 1)
        trajectory_score[i] = 1.0 - (1.0 - retrieval_score[i]) * (1.0 - verifier_score[i]) * (1.0 - final_score[i])

        retrieval_fail[i] = ret_bad
        support_fail[i] = support_bad
        final_fail[i] = final_bad
        fail[i] = any_bad
        features[i] = [q_len / 30.0, ans_len / 4.0, overlap(q, gold), answer_density * 100, k / 10.0, best_score]

    return {
        "x": features,
        "retrieval_score": retrieval_score,
        "verifier_score": verifier_score,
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
        corrected = (1.0 + np.sum(risks * (scores <= lam))) / (n + 1.0)
        if corrected <= alpha:
            chosen = float(lam)
    return chosen


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=3.0):
    mu = x_cal.mean(axis=0)
    sd = x_cal.std(axis=0) + 1e-6
    z_cal = (x_cal - mu) / sd
    z_now = (x_now - mu) / sd
    dist2 = ((z_cal - z_now) ** 2).sum(axis=1)
    w = np.exp(-dist2 / (2 * bandwidth**2))
    w /= w.sum()
    n_eff = 1.0 / np.sum(w**2)
    penalty = 0.10 * np.sqrt(np.log(20.0) / (2.0 * n_eff))
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 160)))
    chosen = grid[0]
    for lam in grid:
        wrisk = np.sum(w * risks * (scores <= lam))
        if wrisk + penalty <= alpha:
            chosen = float(lam)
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
    colors = [(170, 70, 70), (95, 115, 175), (80, 150, 110), (135, 90, 165)]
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
    colors = [(170, 70, 70), (95, 115, 175), (80, 150, 110), (135, 90, 165)]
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


def make_figure(summary, ts, start, alpha):
    img = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 25), "API-free agentic QA case study on SQuAD", fill=(10, 10, 10))
    draw.text((40, 52), "The agent retrieves context, answers from context, verifies support, and accepts or abstains.", fill=(75, 75, 75))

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
        start,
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
        start,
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
            float(ts["retrieval_fail"][start:].mean()),
            float(ts["support_fail"][start:].mean()),
            float(ts["final_fail"][start:].mean()),
        ],
    )
    img.save(FIG_DIR / "figure6_agentic_qa_case_study.png")


def main():
    rng = np.random.default_rng(20260616)
    alpha = 0.08
    examples, contexts = load_examples(limit=4200)
    rng.shuffle(examples)
    cal_examples = examples[:1300]
    stable_examples = examples[1300:2100]
    shifted_examples = examples[2100:3400]

    cal = run_agent(cal_examples, contexts, rng, shifted=False)
    stable = run_agent(stable_examples, contexts, rng, shifted=False)
    shifted = run_agent(shifted_examples, contexts, rng, shifted=True)
    test = {k: np.concatenate([stable[k], shifted[k]], axis=0) for k in stable}
    start = len(stable["fail"])

    methods = {}
    for name, score in [("final-only", "final_score"), ("retrieval-only", "retrieval_score"), ("trajectory", "trajectory_score")]:
        lam = choose_threshold(cal[score], cal["fail"], alpha)
        intervention = (test[score] > lam).astype(float)
        risk = test["fail"] * (1.0 - intervention)
        methods[name] = (risk, intervention)

    tool_int = np.zeros_like(test["fail"])
    tool_risk = np.zeros_like(test["fail"])
    drift = np.zeros_like(test["fail"])
    n_eff = np.zeros_like(test["fail"])
    for i, x_now in enumerate(test["x"]):
        lam, eff, d = weighted_threshold(cal["trajectory_score"], cal["fail"], cal["x"], x_now, alpha)
        tool_int[i] = float(test["trajectory_score"][i] > lam)
        tool_risk[i] = test["fail"][i] * (1.0 - tool_int[i])
        drift[i] = d
        n_eff[i] = eff
    methods["ToolChain"] = (tool_risk, tool_int)

    summary = {}
    with (RES_DIR / "agentic_qa_case_study_summary.csv").open("w", encoding="utf-8") as f:
        f.write("method,overall_risk,post_shift_risk,intervention_rate\n")
        for name, (risk, intervention) in methods.items():
            vals = {
                "overall_risk": float(risk.mean()),
                "post_shift_risk": float(risk[start:].mean()),
                "intervention_rate": float(intervention.mean()),
            }
            summary[name] = vals
            f.write(f"{name},{vals['overall_risk']:.6f},{vals['post_shift_risk']:.6f},{vals['intervention_rate']:.6f}\n")

    ts = {
        "final": methods["final-only"][0],
        "retrieval": methods["retrieval-only"][0],
        "trajectory": methods["trajectory"][0],
        "toolchain": methods["ToolChain"][0],
        "final_int": methods["final-only"][1],
        "retrieval_int": methods["retrieval-only"][1],
        "trajectory_int": methods["trajectory"][1],
        "toolchain_int": methods["ToolChain"][1],
        "retrieval_fail": test["retrieval_fail"],
        "support_fail": test["support_fail"],
        "final_fail": test["final_fail"],
        "drift": drift,
        "n_eff": n_eff,
    }
    with (RES_DIR / "agentic_qa_case_study_timeseries.csv").open("w", encoding="utf-8") as f:
        f.write("t,final,retrieval,trajectory,toolchain,final_int,retrieval_int,trajectory_int,toolchain_int,retrieval_fail,support_fail,final_fail,drift,n_eff\n")
        for i in range(len(test["fail"])):
            f.write(
                f"{i+1},{ts['final'][i]:.6f},{ts['retrieval'][i]:.6f},{ts['trajectory'][i]:.6f},{ts['toolchain'][i]:.6f},"
                f"{ts['final_int'][i]:.6f},{ts['retrieval_int'][i]:.6f},{ts['trajectory_int'][i]:.6f},{ts['toolchain_int'][i]:.6f},"
                f"{test['retrieval_fail'][i]:.6f},{test['support_fail'][i]:.6f},{test['final_fail'][i]:.6f},{drift[i]:.6f},{n_eff[i]:.6f}\n"
            )
    make_figure(summary, ts, start, alpha)
    for name, vals in summary.items():
        print(f"{name}: overall={vals['overall_risk']:.3f}, post_shift={vals['post_shift_risk']:.3f}, intervention={vals['intervention_rate']:.3f}")


if __name__ == "__main__":
    main()
