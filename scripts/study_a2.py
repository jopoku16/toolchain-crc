"""Study A, second part (design record, Amendment 1, A1 to A4)."""
import numpy as np
from core import ALPHA, Scorer, crc_threshold, rng_for
from rules import (BETAS, clopper_pearson, fdp, fit_grid, hp_k, kth_failed, score_sdr, scrc_i, tie_share, usual_k)
from study_a import N_CAL, N_FIT, SETTINGS, SWEEP_N, generate

LAW_N, LAW_REF, LAW_CAL = [50, 100, 500], 200_000, 500
CELLS = [(s, ("none", "none", 0.0)) for s in SETTINGS] + [("primary", ("partly", "upstream", 1.0)),
                                                          ("primary", ("hidden", "upstream", 1.0))]
REF, BATCH = 20_000, 1000
GRID = np.arange(1, 61) / 200
BUDGET = [25, 50, 100, 200, 400]
SIZES = [1, 10, 100, 1000]
RULES = ["score", "cp", "scrc"]


def fitted(rng, setting):
    fit = generate(rng, N_FIT, setting)
    return fit, Scorer(fit["x"], fit["y"], fit["run"])


def one_law(rep):
    """Realised joint rate given the calibration sample, for one fitted score."""
    rng = rng_for(4, 0, rep, 0)
    _, sc = fitted(rng, "primary")
    ref = generate(rng, LAW_REF, "primary")
    f = np.sort(sc.score(ref["x"], rng)["noisyor"][ref["run"] == 1])
    out = np.empty((len(LAW_N), 2, LAW_CAL))
    for i, n in enumerate(LAW_N):
        c = generate(rng, n * LAW_CAL, "primary")
        s, y = sc.score(c["x"], rng)["noisyor"].reshape(LAW_CAL, n), c["run"].reshape(LAW_CAL, n)
        for q, k in enumerate((usual_k(n, ALPHA), hp_k(n, ALPHA))):
            lam = np.array([kth_failed(s[r], y[r], k) for r in range(LAW_CAL)])
            out[i, q] = np.searchsorted(f, lam, side="left") / LAW_REF
    return out, len(f) / LAW_REF


def one_rules(args):
    ci, rep = args
    setting, cell = CELLS[ci]
    rng = rng_for(5, ci, rep, 0)
    fit, sc = fitted(rng, setting)
    cal = generate(rng, N_CAL, setting)
    sf, scal = sc.score(fit["x"], rng), sc.score(cal["x"], rng)
    ref = generate(rng, REF, setting, cell)
    sref, y, yc = sc.score(ref["x"], rng), ref["run"], cal["run"]

    def rates(name, lam, strict=True):
        a = sref[name] < lam if strict else sref[name] <= lam
        return [np.mean(a & (y == 1)), a.mean()]

    s = "noisyor"
    curve = np.array([rates(s, crc_threshold(scal[s], yc, a)) for a in GRID])
    gate = np.array([rates(m, kth_failed(scal[m], yc, k)) for m in ("final", s)
                     for k in (usual_k(N_CAL, ALPHA), hp_k(N_CAL, ALPHA))])
    grid = fit_grid(sf[s])
    sb, yb = sref[s][:BATCH], y[:BATCH]
    sel = np.empty((len(RULES), len(BETAS), 3))                      # joint, accept, batch proportion or realised rate
    for j, b in enumerate(BETAS):
        a = score_sdr(scal[s], yc, sb, b)
        sel[0, j] = [np.mean(a & (yb == 1)), a.mean(), fdp(a, yb)]
        for q, rule in ((1, clopper_pearson), (2, scrc_i)):
            J, A = rates(s, rule(scal[s], yc, grid, b), strict=False)
            sel[q, j] = [J, A, J / A if A > 0 else 0.0]
    a = sb < crc_threshold(scal[s], yc, ALPHA)
    r = np.zeros(BATCH, bool)
    r[rng.permutation(BATCH)[: a.sum()]] = True
    refuse = np.array([np.mean(r & (yb == 1)), r.mean(), np.mean(a & (yb == 1))])
    sizes = np.full((len(SIZES), 2, 3), np.nan)
    two, nsweep, budget = np.full(2, np.nan), np.full((len(SWEEP_N), 2, 2), np.nan), np.full((len(BUDGET), 2), np.nan)
    if ci == 0:
        for i, m in enumerate(SIZES):
            for j, b in enumerate((0.10, 0.20)):
                v = []
                for t in range(0, BATCH, m):
                    a = score_sdr(scal[s], yc, sb[t:t + m], b)
                    v.append([np.sum(a & (yb[t:t + m] == 1)), a.sum(), fdp(a, yb[t:t + m])])
                v = np.array(v, float)
                sizes[i, j] = [v[:, 0].sum() / BATCH, v[:, 1].sum() / BATCH, v[:, 2].mean()]
        cut = np.quantile(sf["pooled"], 0.05)                        # two-valued score
        sref["two"] = (sref["pooled"] > cut).astype(float)
        two = np.array(rates("two", crc_threshold((scal["pooled"] > cut).astype(float), yc, ALPHA)))
        big = generate(rng, max(SWEEP_N), setting)
        sbig = sc.score(big["x"], rng)[s]
        for i, n in enumerate(SWEEP_N):
            for q, k in enumerate((usual_k(n, ALPHA), hp_k(n, ALPHA))):
                nsweep[i, q] = rates(s, kth_failed(sbig[:n], big["run"][:n], k))
    if cell[0] == "hidden":
        for i, m in enumerate(BUDGET):
            fr = generate(rng, m, setting, cell)
            budget[i] = rates(s, crc_threshold(sc.score(fr["x"], rng)[s], fr["run"], ALPHA))
    return dict(curve=curve, gate=gate, sel=sel, refuse=refuse, sizes=sizes, two=two, nsweep=nsweep, budget=budget,
                info=np.array([y.mean(), tie_share(scal[s], yc)]))
