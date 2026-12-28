"""Check the ADMM iteration count, the single precision and the paired stability."""

import numpy as np
from common import RESULTS, load_json, machine, save_json
from study import TUNE_SPEEDS

from quadarena import sim
from quadarena.params import Quad

QUAD = Quad()
SEEDS = tuple(range(100, 130))


def retuned(method, tuned):
    """Gains, scenario and indices of the retuned test runs."""
    best = tuned["methods"][method]["best"]
    speeds = [v for v, b in zip(TUNE_SPEEDS, best, strict=True) if b]
    gains = sim.make_gains(QUAD, method, np.array([b["theta"] for b in best if b]))
    which = np.repeat(np.arange(len(speeds)), len(SEEDS))
    wind = np.tile(np.arange(len(SEEDS)), len(speeds))
    return gains.take(which), sim.scenarios(QUAD, speeds, SEEDS), which, wind


def compare(a, b):
    both = np.isfinite(a.rms) & np.isfinite(b.rms)
    difference = np.abs(a.rms[both] - b.rms[both]) / b.rms[both]
    return {
        "runs": len(a.rms),
        "outcome_differs": int((np.isfinite(a.rms) != np.isfinite(b.rms)).sum()),
        "rms_relative_difference_median": float(np.median(difference)),
        "rms_relative_difference_max": float(difference.max()),
    }


def main():
    tuned = load_json("tune.json")
    record = {"machine": machine(), "float_against_double": {}}
    for method in sim.METHODS:
        gains, sc, ref, wind = retuned(method, tuned)
        single = sim.run(QUAD, gains, sc, ref, wind, backend="gpu")
        double = sim.run(QUAD, gains, sc, ref, wind, backend="cpu")
        record["float_against_double"][method] = compare(single, double)
        if method == "mpc":
            more = sim.run(QUAD, gains, sc, ref, wind, backend="gpu", iters=100)
            record["admm_20_against_100_iterations"] = compare(single, more)
    # The LQR and MPC candidates have the same weights, so they compare one to one.
    scores = np.load(RESULTS / "tune_scores.npz")
    lqr, mpc = np.isfinite(scores["lqr"]), np.isfinite(scores["mpc"])
    record["paired_screen"] = {
        "speeds": TUNE_SPEEDS,
        "both": (lqr & mpc).sum(1).tolist(),
        "mpc_only": (mpc & ~lqr).sum(1).tolist(),
        "lqr_only": (lqr & ~mpc).sum(1).tolist(),
    }
    save_json("check.json", record)
    print(record)


if __name__ == "__main__":
    main()
