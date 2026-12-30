"""Rebuild every number, table and figure of the paper.

    python run_all.py              full run (simulations, tables, figures)
    python run_all.py --report     rebuild tables and figures from results/raw only
    python run_all.py --identity   run the check of the hidden-shift identity only, then rebuild as with --report
    python run_all.py --scaling    run the scaling analysis of study C only, then rebuild as with --report
    python run_all.py --checks     run the two task checks of study C only, then rebuild as with --report

Output goes to results/. The result does not depend on the number of workers.
"""
import argparse
import os
import sys
import time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ["PYTHONPATH"] = os.path.join(ROOT, "scripts")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import numpy as np  # noqa: E402
import study_a  # noqa: E402
import study_a2  # noqa: E402
import study_a3  # noqa: E402
import study_a4  # noqa: E402
import study_b  # noqa: E402
import study_c  # noqa: E402
import study_c2  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
R_A, R_B, R_C, R_COST, R_LAW = 1000, 500, 1000, 200, 20


def save(name, **arrays):
    np.savez_compressed(os.path.join(RAW, name + ".npz"), **arrays)


def simulate(workers):
    os.makedirs(RAW, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for si, name in enumerate(study_a.SETTINGS):
            t = time.time()
            res = list(ex.map(study_a.one_rep, [(1, si, r) for r in range(R_A)], chunksize=8))
            np.savez_compressed(os.path.join(RAW, f"a_{name}.npz"), out=np.stack([r[0] for r in res]),
                                extra=np.stack([r[1] for r in res]), curve=np.stack([r[2] for r in res]),
                                exact=np.array([r[3] for r in res]))
            save(f"a_pairs_{name}", pair=np.stack([r[4] for r in res]))
            print(f"study A {name}: {R_A} repetitions, {time.time() - t:.0f} s", flush=True)
        res = list(ex.map(study_a.one_sweep, [(2, r) for r in range(R_A)], chunksize=8))
        np.savez_compressed(os.path.join(RAW, "sweeps.npz"), **{
            k: np.stack([r[i] for r in res]) for i, k in enumerate(["alpha", "n", "ex_alpha", "ex_n", "base"])})
        print("sweeps done", flush=True)
        res = list(ex.map(study_a2.one_law, range(R_LAW)))
        save("a_law", out=np.stack([r[0] for r in res]), base=np.array([r[1] for r in res]))
        for ci in range(len(study_a2.CELLS)):
            res = list(ex.map(study_a2.one_rules, [(ci, r) for r in range(R_A)], chunksize=8))
            save(f"a_rules_{ci}", **{k: np.stack([r[k] for r in res]) for k in res[0]})
        print("study A, second part done", flush=True)
        n = len(study_a3.CELLS)
        res = list(ex.map(study_a3.best_curves, range(n)))
        save("a_best", base=np.stack([r[0] for r in res]), curve=np.stack([r[1] for r in res]))
        for ci in range(n):
            res = list(ex.map(study_a3.one_point, [(ci, r) for r in range(R_A)], chunksize=8))
            save(f"a_point_{ci}", out=np.stack([r[0] for r in res]), rank=np.array([r[1] for r in res]))
        for wi, where in enumerate(study_a.WHERE):
            res = list(ex.map(study_a3.one_twin, [(wi, r) for r in range(R_A)], chunksize=8))
            save(f"a_twin_{where}", out=np.stack([r[0] for r in res]), base=np.stack([r[1] for r in res]))
        print("study A, exploratory part done", flush=True)
        for corpus, block in (("squad", 3), ("nq", 7)):
            t, keep, total = time.time(), [], None
            for r in ex.map(study_b.one_split, [(block, r, corpus) for r in range(R_B)], chunksize=2):
                keep.append([r[i] for i in (0, 1, 2, 5, 6, 7, 8)])
                part = [r[3].astype(np.int64), r[4].astype(np.int64)]
                total = part if total is None else [u + v for u, v in zip(total, part)]
            cols = {k: np.stack([r[i] for r in keep]) for i, k in enumerate(["out", "extra", "curve", "prop", "grid", "done", "pair"])}
            save("b" if corpus == "squad" else "b_nq", **{k: cols[k] for k in ("out", "extra", "curve")})
            save(f"b_ext_{corpus}", by_cluster=total[0], runs=total[1], prop=cols["prop"], grid=cols["grid"],
                 done=cols["done"][0], pair=cols["pair"])
            print(f"study B {corpus}: {R_B} splits, {time.time() - t:.0f} s", flush=True)
        t = time.time()
        for di, dom in enumerate(study_c.DOMAINS):
            for ai in range(len(study_c.AGENTS)):
                res = list(ex.map(study_c.one_split, [(di, ai, r) for r in range(R_C)], chunksize=16))
                save(f"c_{dom}_{ai}", by_task=sum(r[0].astype(np.int64) for r in res), runs=sum(r[1].astype(np.int64) for r in res),
                     auc=np.stack([r[2] for r in res]), prop=np.stack([r[3] for r in res]),
                     ties=np.stack([r[4] for r in res]), byrun=np.stack([r[5] for r in res]))
                save(f"c_cost_{dom}_{ai}", out=np.stack(list(ex.map(
                    study_c.one_cost, [(di, ai, r) for r in range(R_COST)], chunksize=4))))
        jobs = [("agents", study_c.one_agents, (p,)) for p in range(len(study_c.PAIRS))]
        jobs += [("domains", study_c.one_domains, (s, a)) for s in (0, 1) for a in range(len(study_c.AGENTS))]
        for name, fn, key in jobs:
            res = list(ex.map(fn, [(*key, r) for r in range(R_C)], chunksize=16))
            save(f"c_{name}_" + "_".join(map(str, key)), by_task=sum(r[0].astype(np.int64) for r in res),
                 runs=sum(r[1].astype(np.int64) for r in res), auc=np.stack([r[2] for r in res]))
        print(f"study C: {time.time() - t:.0f} s", flush=True)
    identity(workers)
    scaling(workers)
    checks(workers)


def identity(workers):
    """Check of the hidden-shift identity by counting, all hidden-shift cells of study A."""
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(study_a4.one_identity, [(c, r) for c in range(len(study_a4.CELLS)) for r in range(study_a4.REPS)], chunksize=16))
    save("a_identity", out=np.stack(res).reshape(len(study_a4.CELLS), study_a4.REPS, *res[0].shape))
    print(f"study A, identity: {time.time() - t:.0f} s", flush=True)


def scaling(workers):
    """Exploratory: the changes of agent and domain of study C with rescaled signals."""
    t = time.time()
    jobs = [("agents", study_c.scaled_agents, (p,)) for p in range(len(study_c.PAIRS))]
    jobs += [("domains", study_c.scaled_domains, (s, a)) for s in (0, 1) for a in range(len(study_c.AGENTS))]
    with ProcessPoolExecutor(workers) as ex:
        for name, fn, key in jobs:
            out = []
            for v in range(len(study_c.SCALING)):
                res = list(ex.map(fn, [(*key, v, r) for r in range(R_C)], chunksize=16))
                out.append((sum(r[0].astype(np.int64) for r in res), sum(r[1].astype(np.int64) for r in res),
                            np.stack([r[2] for r in res])))
            save(f"c_scaling_{name}_" + "_".join(map(str, key)), **{k: np.stack([o[i] for o in out])
                                                                    for i, k in enumerate(("by_task", "runs", "auc"))})
    print(f"study C, scaling: {time.time() - t:.0f} s", flush=True)


def checks(workers):
    """Exploratory: joint task bootstrap, and the changes of agent on unchanged retail tasks."""
    t = time.time()
    kept, same = study_c2.unchanged()
    jobs = study_c2.task_sets(kept)
    with ProcessPoolExecutor(workers) as ex:
        plain = [1000 + b for b in range(study_c2.PLAIN)]
        r = np.stack(list(ex.map(study_c2.bootstrap, plain + list(range(study_c2.BOOT)))))
        save("c_bootstrap", plain=r[:study_c2.PLAIN], boot=r[study_c2.PLAIN:])
        r = list(ex.map(study_c2.on_tasks, jobs))
    save("c_task_sets", kept=kept, same_criteria=same, key=np.array([j[0] for j in jobs]),
         fails=np.stack([q[0] for q in r]), runs=np.stack([q[1] for q in r]))
    print(f"study C, task checks: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--identity", action="store_true")
    ap.add_argument("--scaling", action="store_true")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.identity:
        identity(a.workers)
    elif a.scaling:
        scaling(a.workers)
    elif a.checks:
        checks(a.workers)
    elif not a.report:
        simulate(a.workers)
    import report
    report.main(os.path.join(ROOT, "results"))
