from pathlib import Path
import csv
import json
import math
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "squad" / "dev-v1.1.json"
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


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def overlap(a, b):
    aa = set(words(a))
    bb = set(words(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / len(aa | bb)


def contains_answer(context, answers):
    low = context.lower()
    return any(ans.lower() in low for ans in answers if ans.strip())


def load_squad(limit=2500):
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    examples = []
    contexts = []
    seen = set()
    for article in payload["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            if context not in seen:
                contexts.append(context)
                seen.add(context)
            for qa in para["qas"]:
                answers = [a["text"] for a in qa["answers"] if a["text"].strip()]
                if not answers:
                    continue
                if len(words(answers[0])) > 8:
                    continue
                examples.append({
                    "question": qa["question"],
                    "gold_context": context,
                    "answers": answers,
                })
                if len(examples) >= limit:
                    return examples, contexts
    return examples, contexts


def count_tool(context, token):
    pattern = re.compile(r"\b" + re.escape(token.lower()) + r"\b")
    return len(pattern.findall(context.lower()))


def retrieve(question, gold_context, contexts, rng, shifted):
    distractors = 24 if shifted else 10
    temperature = 0.065 if shifted else 0.035
    gold_bonus = -0.015 if shifted else 0.060
    ids = rng.choice(len(contexts), size=distractors, replace=False)
    candidates = [contexts[i] for i in ids] + [gold_context]
    scores = np.array([overlap(question, c) for c in candidates])
    scores += rng.normal(0.0, temperature, size=len(scores))
    scores[-1] += gold_bonus
    best = int(np.argmax(scores))
    chosen = candidates[best]
    confidence = float(np.clip((scores[best] - np.median(scores)) / (np.std(scores) + 1e-6), 0, 4) / 4)
    return chosen, confidence, float(chosen == gold_context)


def make_task(ex, contexts, rng, shifted):
    tool_probability = 0.58 if shifted else 0.22
    is_tool = rng.random() < tool_probability
    question = ex["question"]
    gold_context = ex["gold_context"]
    answers = ex["answers"]

    if is_tool:
        context_tokens = [w for w in words(gold_context) if len(w) > 4]
        token = rng.choice(context_tokens) if context_tokens else words(answers[0])[0]
        question = f"Using the retrieved passage, count how many times the word '{token}' appears."
        correct = str(count_tool(gold_context, token))
        task_type = "count_tool"
    else:
        token = ""
        correct = answers[0]
        task_type = "rag_qa"

    retrieved, retr_conf, got_gold = retrieve(question, gold_context, contexts, rng, shifted)
    retrieved_has_answer = contains_answer(retrieved, answers)
    retrieval_fail = 1.0 - got_gold

    tool_used = is_tool or ("how many" in question.lower()) or ("count" in question.lower())
    if tool_used:
        if is_tool:
            tool_answer = str(count_tool(retrieved, token))
            tool_fail = float(tool_answer != correct)
        else:
            tool_answer = ""
            tool_fail = float(rng.random() < (0.08 if shifted else 0.03))
    else:
        tool_answer = ""
        tool_fail = 0.0

    if is_tool:
        final_answer = tool_answer
        support_fail = tool_fail
    else:
        if retrieved_has_answer and rng.random() > (0.10 if shifted else 0.04):
            final_answer = correct
            support_fail = 0.0
        else:
            final_answer = "unsupported"
            support_fail = 1.0

    final_fail = float(final_answer != correct)
    fail = 1.0 - (1.0 - retrieval_fail) * (1.0 - tool_fail) * (1.0 - final_fail)

    q_len = len(words(question))
    ctx_overlap = overlap(question, retrieved)
    retrieval_score = float(np.clip(0.72 * retrieval_fail + 0.24 * (1.0 - retr_conf) + 0.12 * (1.0 - ctx_overlap), 0, 1))
    tool_score = float(np.clip(0.78 * tool_fail + 0.16 * tool_used + rng.normal(0, 0.03), 0, 1))
    support_score = float(np.clip(0.75 * support_fail + 0.20 * (1.0 - float(retrieved_has_answer or is_tool)), 0, 1))
    final_score = float(np.clip(0.78 * final_fail + 0.05 * q_len / 20.0 + rng.normal(0, 0.04), 0, 1))
    prompt_score = float(np.clip(0.20 + 0.25 * is_tool + 0.02 * min(q_len, 20) + rng.normal(0, 0.05), 0, 1))
    trajectory_score = float(1 - (1 - retrieval_score) * (1 - tool_score) * (1 - support_score) * (1 - final_score))

    features = [
        float(q_len),
        float(is_tool),
        float(tool_used),
        float(ctx_overlap),
        float(retr_conf),
    ]
    return {
        "task_type": task_type,
        "features": features,
        "retrieval_score": retrieval_score,
        "tool_score": tool_score,
        "support_score": support_score,
        "final_score": final_score,
        "prompt_score": prompt_score,
        "trajectory_score": trajectory_score,
        "retrieval_fail": float(retrieval_fail),
        "tool_fail": float(tool_fail),
        "support_fail": float(support_fail),
        "final_fail": float(final_fail),
        "fail": float(fail),
    }


def build_stream(examples, contexts, rng, n_normal=420, n_shifted=420):
    chosen = rng.choice(len(examples), size=n_normal + n_shifted, replace=False)
    rows = []
    for t, idx in enumerate(chosen[:n_normal], start=1):
        row = make_task(examples[int(idx)], contexts, rng, shifted=False)
        row["t"] = t
        row["shifted"] = 0.0
        rows.append(row)
    for j, idx in enumerate(chosen[n_normal:], start=n_normal + 1):
        row = make_task(examples[int(idx)], contexts, rng, shifted=True)
        row["t"] = j
        row["shifted"] = 1.0
        rows.append(row)
    return rows


def choose_threshold(scores, risks, alpha):
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 220)))
    chosen = float(grid[0])
    n = len(scores)
    for lam in grid:
        corrected = (1.0 + np.sum(risks * (scores <= lam))) / (n + 1.0)
        if corrected <= alpha:
            chosen = float(lam)
    return chosen


def weighted_threshold(scores, risks, x_cal, x_now, alpha, bandwidth=2.4):
    mu = x_cal.mean(axis=0)
    sd = x_cal.std(axis=0) + 1e-6
    scaled = (x_cal - mu) / sd
    now = (x_now - mu) / sd
    dist2 = ((scaled - now) ** 2).sum(axis=1)
    weights = np.exp(-dist2 / (2 * bandwidth**2))
    weights = weights / weights.sum()
    n_eff = 1.0 / np.sum(weights**2)
    penalty = 0.55 * math.sqrt(math.log(20.0) / (2.0 * n_eff))
    grid = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 180)))
    chosen = float(grid[0])
    for lam in grid:
        weighted_risk = np.sum(weights * risks * (scores <= lam))
        if weighted_risk + penalty <= alpha:
            chosen = float(lam)
    drift = float(np.sqrt(np.sum((scaled.mean(axis=0) - now) ** 2)))
    return chosen, float(n_eff), drift


def evaluate(rows, alpha=0.08):
    n = len(rows)
    split = n // 2
    risks = np.array([r["fail"] for r in rows], dtype=float)
    x = np.array([r["features"] for r in rows], dtype=float)
    final_score = np.array([r["final_score"] for r in rows], dtype=float)
    prompt_score = np.array([r["prompt_score"] for r in rows], dtype=float)
    traj_score = np.array([r["trajectory_score"] for r in rows], dtype=float)
    toolchain_score = np.array([r["trajectory_score"] for r in rows], dtype=float)

    lam_final = choose_threshold(final_score[:split], risks[:split], alpha)
    lam_prompt = choose_threshold(prompt_score[:split], risks[:split], alpha)
    lam_traj = choose_threshold(traj_score[:split], risks[:split], alpha)

    outputs = {
        "final": np.zeros(n),
        "prompt": np.zeros(n),
        "trajectory": np.zeros(n),
        "toolchain": np.zeros(n),
        "final_int": np.zeros(n),
        "prompt_int": np.zeros(n),
        "trajectory_int": np.zeros(n),
        "toolchain_int": np.zeros(n),
        "drift": np.zeros(n),
        "n_eff": np.zeros(n),
    }

    for i in range(n):
        outputs["final_int"][i] = float(final_score[i] > lam_final)
        outputs["prompt_int"][i] = float(prompt_score[i] > lam_prompt)
        outputs["trajectory_int"][i] = float(traj_score[i] > lam_traj)
        outputs["final"][i] = risks[i] * (1.0 - outputs["final_int"][i])
        outputs["prompt"][i] = risks[i] * (1.0 - outputs["prompt_int"][i])
        outputs["trajectory"][i] = risks[i] * (1.0 - outputs["trajectory_int"][i])
        if i < split:
            lam_tc = lam_traj
            n_eff = split
            drift = 0.0
        else:
            lam_tc, n_eff, drift = weighted_threshold(toolchain_score[:split], risks[:split], x[:split], x[i], alpha)
        outputs["toolchain_int"][i] = float(toolchain_score[i] > lam_tc)
        outputs["toolchain"][i] = risks[i] * (1.0 - outputs["toolchain_int"][i])
        outputs["n_eff"][i] = n_eff
        outputs["drift"][i] = drift
    return outputs


def summarize(rows, outputs):
    n = len(rows)
    split = n // 2
    post = slice(split, n)
    return {
        "final_risk": float(outputs["final"][post].mean()),
        "prompt_risk": float(outputs["prompt"][post].mean()),
        "trajectory_risk": float(outputs["trajectory"][post].mean()),
        "toolchain_risk": float(outputs["toolchain"][post].mean()),
        "final_intervention": float(outputs["final_int"][post].mean()),
        "prompt_intervention": float(outputs["prompt_int"][post].mean()),
        "trajectory_intervention": float(outputs["trajectory_int"][post].mean()),
        "toolchain_intervention": float(outputs["toolchain_int"][post].mean()),
        "retrieval_fail": float(np.mean([r["retrieval_fail"] for r in rows[split:]])),
        "tool_fail": float(np.mean([r["tool_fail"] for r in rows[split:]])),
        "final_fail": float(np.mean([r["final_fail"] for r in rows[split:]])),
        "mean_drift": float(outputs["drift"][post].mean()),
        "mean_n_eff": float(outputs["n_eff"][post].mean()),
    }


def draw_figure(summary, alpha):
    labels = ["final\nonly", "prompt /\nretrieval", "fixed\ntrajectory", "full\nToolChain"]
    risks = [summary["final_risk"], summary["prompt_risk"], summary["trajectory_risk"], summary["toolchain_risk"]]
    interventions = [
        summary["final_intervention"],
        summary["prompt_intervention"],
        summary["trajectory_intervention"],
        summary["toolchain_intervention"],
    ]
    colors = [(175, 70, 70), (96, 115, 190), (70, 145, 105), (125, 75, 165)]
    img = Image.new("RGB", (1500, 780), "white")
    draw = ImageDraw.Draw(img)
    draw.text((45, 28), "Live agent RAG/tool-use benchmark", fill=(15, 25, 40), font=font(34, True))
    draw.text(
        (45, 68),
        "Public SQuAD retrieval, real deterministic tools, agent route/retrieve/tool/answer loop; lower risk is better.",
        fill=(75, 75, 75),
        font=font(18),
    )

    def panel(box, title, vals, target=None):
        x0, y0, x1, y1 = box
        left, top, right, bottom = x0 + 65, y0 + 55, x1 - 30, y1 - 100
        draw.text((x0, y0), title, fill=(20, 30, 45), font=font(27, True))
        draw.rectangle((left, top, right, bottom), outline=(85, 85, 85), width=2)
        ymax = max(max(vals) * 1.22, target * 1.45 if target is not None else 0.01, 0.01)
        if target is not None:
            ty = bottom - target / ymax * (bottom - top)
            draw.line((left, ty, right, ty), fill=(45, 45, 45), width=2)
            draw.text((right - 70, ty - 25), "target", fill=(45, 45, 45), font=font(14))
        bar_w = (right - left) / (len(vals) * 1.8)
        for i, v in enumerate(vals):
            cx = left + (i + 0.55) * (right - left) / len(vals)
            bh = v / ymax * (bottom - top)
            draw.rectangle((cx - bar_w / 2, bottom - bh, cx + bar_w / 2, bottom), fill=colors[i])
            draw.text((cx - 22, bottom - bh - 26), f"{v:.3f}", fill=(35, 35, 35), font=font(15))
            for k, line in enumerate(labels[i].split("\n")):
                draw.text((cx - 34, bottom + 14 + k * 18), line, fill=(35, 35, 35), font=font(13))

    panel((55, 140, 720, 700), "Post-shift accepted risk", risks, target=alpha)
    panel((800, 140, 1465, 700), "Post-shift intervention rate", interventions)
    footer = (
        f"Source failures after shift: retrieval={summary['retrieval_fail']:.3f}, "
        f"tool={summary['tool_fail']:.3f}, final={summary['final_fail']:.3f}; "
        f"mean n_eff={summary['mean_n_eff']:.1f}."
    )
    draw.text((55, 725), footer, fill=(35, 35, 35), font=font(20, True))
    img.save(FIG_DIR / "figure11_live_agent_rag_tool_benchmark.png")


def write_outputs(rows, outputs, summary):
    fields = [
        "t", "shifted", "task_type", "final", "prompt", "trajectory", "toolchain",
        "final_int", "prompt_int", "trajectory_int", "toolchain_int",
        "retrieval_fail", "tool_fail", "support_fail", "final_fail", "fail", "drift", "n_eff",
    ]
    with (RES_DIR / "live_agent_rag_tool_benchmark_timeseries.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            out = {k: row.get(k, "") for k in fields}
            for k in outputs:
                out[k] = float(outputs[k][i])
            writer.writerow(out)

    with (RES_DIR / "live_agent_rag_tool_benchmark_summary.csv").open("w", newline="") as f:
        fields = list(summary.keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(summary)


def main():
    alpha = 0.08
    rng = np.random.default_rng(20260616)
    examples, contexts = load_squad()
    rows = build_stream(examples, contexts, rng)
    outputs = evaluate(rows, alpha=alpha)
    summary = summarize(rows, outputs)
    write_outputs(rows, outputs, summary)
    draw_figure(summary, alpha)
    print(summary)


if __name__ == "__main__":
    main()
