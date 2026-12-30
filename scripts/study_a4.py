"""Study A: check of the hidden-shift identity J' = J + h (A - J). Added after all other results were known.

The same draws are labelled twice, once under the calibration law and once under the hidden shift, so an accepted
success that becomes a failure can be counted."""
import numpy as np
from core import Scorer, crc_threshold, ALPHA, rng_for
import study_a

GATES = ["final", "noisyor"]
REPS, N_COUNT = 200, 20000
CELLS = [(si, ci, cell) for si, s in enumerate(study_a.SETTINGS) for ci, cell in enumerate(study_a.cells(s)) if cell[0] == "hidden"]


def one_identity(args):
    """Gates x (A, J, shifted J, accepted successes that become failures, accepted failures that vanish)."""
    k, rep = args
    si, ci, cell = CELLS[k]
    setting, rng = list(study_a.SETTINGS)[si], rng_for(40, si, ci, rep, 0)
    fit, cal = study_a.generate(rng, study_a.N_FIT, setting), study_a.generate(rng, study_a.N_CAL, setting)
    sc = Scorer(fit["x"], fit["y"], fit["run"])
    s_cal = sc.score(cal["x"], rng)
    before = study_a.generate(rng_for(40, si, ci, rep, 1), N_COUNT, setting)
    after = study_a.generate(rng_for(40, si, ci, rep, 1), N_COUNT, setting, cell)
    assert all(np.array_equal(before["x"][s], after["x"][s]) for s in study_a.STEPS)       # signals do not move
    s, y, z = sc.score(before["x"], rng), before["run"], after["run"]
    out = []
    for m in GATES:
        a = s[m] < crc_threshold(s_cal[m], cal["run"], ALPHA)
        out.append([a.mean(), np.mean(a & (y == 1)), np.mean(a & (z == 1)), np.mean(a & (y == 0) & (z == 1)), np.mean(a & (y == 1) & (z == 0))])
    return np.array(out)
