"""Study C, exploratory checks of the changes of agent (design record, Amendment 4): a joint task bootstrap,
and the same comparison on the retail tasks that version 1.0.0 of the benchmark left unchanged."""
import glob
import json
import os
import numpy as np
import study_c as C
from core import rng_for

VARIANTS, ALPHAS, N = ["raw", "all scaled"], C.ALPHAS, 114
BOOT, BOOT_SPLITS = 300, 30                    # resamples of the tasks, splits of each
PLAIN, PLAIN_SPLITS = 20, 50                   # the same code without resampling: 1000 splits in 20 blocks
CONTROLS, REPEATS, LONG, SHORT = 200, 20, 1000, 200


def gates(data_of, tf, tc, tt, seed):
    """For each variant and pair: indices, test labels and decisions of the whole-run gate at each target."""
    agents = list(C.AGENTS)
    for vi, variant in enumerate(VARIANTS):
        data = {a: C.scaled(data_of[a], tf, variant) for a in agents}
        fits = {a: C.flat(data[a], tf) for a in agents}
        models = {a: C.Fit(fits[a][0], fits[a][1]) for a in agents}
        for pi, (i, j) in enumerate(C.PAIRS):
            cal, test = C.flat(data[agents[i]], tc), C.flat(data[agents[j]], tt)
            rng = rng_for(*seed, pi)
            sc, st = models[agents[i]].score(cal[0], rng)["whole"], models[agents[i]].score(test[0], rng)["whole"]
            for k, al in enumerate(ALPHAS):
                yield vi, pi, k, test, st < C.task_crc_threshold(sc, cal[1], cal[2], al)


def bootstrap(b):
    """Joint rate by variant x pair x target for one resample of the tasks; b >= 1000 keeps every task once."""
    d = {a: C.load()["retail", a] for a in C.AGENTS}
    draw = rng_for(20, b).integers(N, size=N) if b < 1000 else np.arange(N)
    splits = BOOT_SPLITS if b < 1000 else PLAIN_SPLITS
    out = np.zeros((len(VARIANTS), len(C.PAIRS), len(ALPHAS)))
    for s in range(splits):
        order = rng_for(21, b, s).permutation(N)           # split of the distinct tasks; copies stay together
        tf, tc, tt = [np.concatenate([draw[draw == t] for t in order[a:a + 38]]) for a in (0, 38, 76)]
        for vi, pi, k, test, acc in gates(d, tf, tc, tt, (22, b, s)):
            out[vi, pi, k] += np.mean(acc & (test[1] == 1))
    return out / splits


def unchanged():
    """Rows of the retail tasks whose scenario, expected actions and items to be communicated equal those of version
    1.0.0, and the number of tasks whose evaluation criteria as a whole are equal."""
    new = {str(t["id"]): t for t in json.load(open(os.path.join(C.DATA, "retail_tasks_v1.0.0.json"), encoding="utf-8"))}
    path = sorted(glob.glob(os.path.join(C.DATA, "*_retail_*.json")))[0]
    old = {str(t["id"]): t for t in json.load(open(path, encoding="utf-8"))["tasks"]}

    def what(t):
        e = t["evaluation_criteria"]
        return (t["user_scenario"], [(x["name"], x.get("arguments")) for x in e["actions"] or []], e.get("communicate_info") or [])
    ids = sorted(old, key=int)                             # the order of the rows in study_c.load()
    same = sum(old[i]["evaluation_criteria"] == new[i]["evaluation_criteria"] for i in ids)
    return np.array([k for k, i in enumerate(ids) if what(old[i]) == what(new[i])]), same


def task_sets(kept):
    """(seed key, tasks, splits): the unchanged tasks, all tasks, random sets of the same size, repeats."""
    jobs = [(0, kept, LONG), (999, np.arange(N), LONG)]
    jobs += [(k + 1, np.sort(rng_for(32, k).choice(N, len(kept), replace=False)), SHORT) for k in range(CONTROLS)]
    return jobs + [(1001 + k, kept, SHORT) for k in range(REPEATS)]


def on_tasks(args):
    """Accepted failures by variant x pair x target x task, and test runs by task, using the given tasks only."""
    key, tasks, reps = args
    d = {a: tuple(v[tasks] for v in C.load()["retail", a]) for a in C.AGENTS}
    third, fails, runs = len(tasks) // 3, np.zeros((len(VARIANTS), len(C.PAIRS), len(ALPHAS), N), np.int32), np.zeros(N, np.int32)
    for r in range(reps):
        p = rng_for(30, key, r).permutation(len(tasks))
        tf, tc, tt = p[:third], p[third:2 * third], p[2 * third:3 * third]
        runs[tasks[tt]] += 4
        for vi, pi, k, test, acc in gates(d, tf, tc, tt, (31, key, r)):
            np.add.at(fails[vi, pi, k], tasks[tt[test[2]]], acc & (test[1] == 1))
    return fails, runs
