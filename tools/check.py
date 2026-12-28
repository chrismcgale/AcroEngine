"""Check the ADMM iteration count, the single precision and the paired stability."""

from dataclasses import replace

import numpy as np
from common import RESULTS, candidates, load_json, machine, save_json
from study import TUNE_SEEDS, TUNE_SPEEDS, cross, run_all

from quadarena import design, sim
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


def error_sources(tuned, speed=4.0):
    """Mean RMS error [m] of the tuned gains with drag, wind or both removed."""
    cases = {
        "all": (QUAD, 1.0),
        "no_drag": (replace(QUAD, drag=(0.0, 0.0, 0.0)), 1.0),
        "no_wind": (QUAD, 0.0),
        "neither": (replace(QUAD, drag=(0.0, 0.0, 0.0)), 0.0),
    }
    out = {}
    for name, (quad, wind_scale) in cases.items():
        sc = sim.scenarios(quad, [speed], SEEDS, wind_scale)
        out[name] = {}
        for method in sim.METHODS:
            theta = tuned["methods"][method]["best"][TUNE_SPEEDS.index(speed)]["theta"]
            gains = sim.make_gains(quad, method, np.array([theta])).take(np.zeros(len(SEEDS), int))
            rms = sim.run(quad, gains, sc, 0, np.arange(len(SEEDS))).rms
            out[name][method] = float(rms[np.isfinite(rms)].mean())
    return out


def rate_weight(speed=4.0, count=2048):
    """Does a fifth LQR number help? Best screen error for other body-rate weights."""
    sc = sim.scenarios(QUAD, [speed], TUNE_SEEDS)
    out, fixed = {}, design.RATE_WEIGHT
    for weight in (0.001, 0.01, fixed, 0.3, 2.0):
        design.RATE_WEIGHT = weight
        gains = sim.make_gains(QUAD, "lqr", candidates("lqr", count))
        ref, wind = cross(count, 1, len(TUNE_SEEDS))
        rms = run_all(gains, sc, ref, wind)[0].reshape(len(TUNE_SEEDS), count).mean(0)
        out[f"{weight:g}"] = float(rms.min())
    design.RATE_WEIGHT = fixed
    return out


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
    record["error_sources_4_m_s"] = error_sources(tuned)
    record["lqr_best_rms_for_rate_weight"] = rate_weight()
    save_json("check.json", record)
    print(record)


if __name__ == "__main__":
    main()
