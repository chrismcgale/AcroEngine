"""Tune the three controllers with equal effort, test them on new wind, and compute gain maps.

python tools/study.py tune     16384 candidates x 8 speeds x 2 wind seeds for each method,
                               then the best 256 of each speed x 64 wind seeds
python tools/study.py test     the selected gains on 200 new wind seeds
python tools/study.py maps     128 x 128 gain maps at each tuning speed
"""

import sys
import time

import numpy as np
from common import RANGES, RESULTS, candidates, load_json, machine, save_json

from quadarena import sim
from quadarena.params import Quad

QUAD = Quad()
CANDIDATES = 16384
TUNE_SPEEDS = (3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 7.25, 7.5)
TUNE_SEEDS = (0, 1)  # screen
SELECT_SEEDS = tuple(range(64))  # second stage
SELECT_TOP = 256
TEST_SEEDS = tuple(range(1000, 1200))
TEST_SPEEDS = tuple(float(v) for v in np.arange(3.0, 8.01, 0.25))
FIXED = (4.0, 6.0)  # speeds whose tuned gains run at all test speeds
MAP_BASE_SPEED = 6.0  # tuned gains that give the two numbers that a map does not change
MAP_SIZE = 128
MAP_AXES = {"pd": (0, 2), "lqr": (0, 3), "mpc": (0, 3)}  # indices of the two tuning numbers
BLOCK = 4096  # trajectories in one call


def run_all(gains, sc, ref_index, wind_index):
    """Run a long list of trajectories in blocks, without a copy of the gains for all of them."""
    total = len(ref_index)
    rms = np.empty(total)
    saturation = np.empty(total)
    for first in range(0, total, BLOCK):
        part = slice(first, first + BLOCK)
        result = sim.run(
            QUAD, gains.take(np.arange(total)[part] % len(gains)), sc,
            ref_index[part], wind_index[part],
        )  # fmt: skip
        rms[part], saturation[part] = result.rms, result.saturation
    return rms, saturation


def cross(n_gains, n_refs, n_winds):
    """Indices for all combinations in the order (ref, wind, gain)."""
    ref = np.repeat(np.arange(n_refs), n_winds * n_gains)
    wind = np.tile(np.repeat(np.arange(n_winds), n_gains), n_refs)
    return ref, wind


def rank(rms):
    """Order of gain sets from rms (seeds, sets): most successful runs, then smallest mean error.

    A set with no successful run is not in the result.
    """
    ok = np.isfinite(rms)
    count = ok.sum(0)
    mean = np.where(ok, rms, 0).sum(0) / np.maximum(count, 1)
    order = np.lexsort((mean, -count))
    return order[count[order] > 0]


def select(gains, sc, screen):
    """Second stage for one speed: the best SELECT_TOP candidates on more wind seeds.

    screen holds the errors of all candidates on the screen seeds, shape (seeds, sets). A choice
    on the screen alone takes the luckiest of the gain sets, which often fails on new wind.
    """
    order = rank(screen)[:SELECT_TOP]
    if not len(order):
        return None
    ref, wind = cross(len(order), 1, len(SELECT_SEEDS))
    rms, _ = run_all(gains.take(order), sc, ref, wind)
    rms = rms.reshape(len(SELECT_SEEDS), len(order))
    ranked = rank(rms)
    if not len(ranked):
        return None
    best = ranked[0]
    ok = np.isfinite(rms[:, best])
    return int(order[best]), float(rms[ok, best].mean()), float(ok.mean())


def tune_method(method, thetas, sc):
    """Screen all candidates, then select one gain set for each tuning speed."""
    start = time.perf_counter()
    gains = sim.make_gains(QUAD, method, thetas)
    designed = time.perf_counter()
    ref, wind = cross(len(thetas), len(TUNE_SPEEDS), len(TUNE_SEEDS))
    rms, _ = run_all(gains, sc, ref, wind)
    screened = time.perf_counter()
    screen = rms.reshape(len(TUNE_SPEEDS), len(TUNE_SEEDS), len(thetas))
    score = screen.mean(1)  # inf if a screen seed fails: the set does not "fly"
    best = []
    for v, speed in enumerate(TUNE_SPEEDS):
        chosen = select(gains, sim.scenarios(QUAD, [speed], SELECT_SEEDS), screen[v])
        best.append(
            chosen and {"theta": thetas[chosen[0]].tolist(), "rms": chosen[1], "success": chosen[2]}
        )
    end = time.perf_counter()
    entry = {
        "design_s": round(designed - start, 2),
        "screen_s": round(screened - designed, 2),
        "select_s": round(end - screened, 2),
        "stable_share": [round(float(np.isfinite(s).mean()), 4) for s in score],
        "best": best,
    }
    return entry, score


def tune():
    sc = sim.scenarios(QUAD, TUNE_SPEEDS, TUNE_SEEDS)
    record = {"candidates": CANDIDATES, "speeds": TUNE_SPEEDS, "seeds": TUNE_SEEDS,
              "select_seeds": SELECT_SEEDS, "select_top": SELECT_TOP,
              "ranges": RANGES, "machine": machine(), "methods": {}}  # fmt: skip
    arrays = {}
    for method in sim.METHODS:
        entry, score = tune_method(method, candidates(method, CANDIDATES), sc)
        arrays[method] = score.astype(np.float32)
        record["methods"][method] = entry
        print(method, entry["stable_share"], flush=True)
        print(method, [b and (round(b["rms"], 4), b["success"]) for b in entry["best"]])
    save_json("tune.json", record)
    np.savez_compressed(RESULTS / "tune_scores.npz", **arrays)


def test():
    tuned = load_json("tune.json")
    sc = sim.scenarios(QUAD, TEST_SPEEDS, TEST_SEEDS)
    record = {"speeds": TEST_SPEEDS, "seeds": TEST_SEEDS, "machine": machine(), "methods": {}}
    for method in sim.METHODS:
        best = tuned["methods"][method]["best"]
        entry = {}
        # One gain set for all speeds.
        for speed in FIXED:
            chosen = best[TUNE_SPEEDS.index(speed)]
            gains = sim.make_gains(QUAD, method, np.array([chosen["theta"]]))
            ref, wind = cross(1, len(TEST_SPEEDS), len(TEST_SEEDS))
            rms, saturation = run_all(gains, sc, ref, wind)
            entry[f"fixed_{speed:g}"] = summary(rms, saturation, TEST_SPEEDS)
        # The gain set of each tuning speed, at that speed.
        rows = [i for i, b in enumerate(best) if b]
        speeds = [TUNE_SPEEDS[i] for i in rows]
        gains = sim.make_gains(QUAD, method, np.array([best[i]["theta"] for i in rows]))
        ref = np.repeat([TEST_SPEEDS.index(v) for v in speeds], len(TEST_SEEDS))
        wind = np.tile(np.arange(len(TEST_SEEDS)), len(speeds))
        which = np.repeat(np.arange(len(rows)), len(TEST_SEEDS))
        result = sim.run(QUAD, gains.take(which), sc, ref, wind)
        entry["retuned"] = summary(result.rms, result.saturation, speeds)
        record["methods"][method] = entry
        print(method, {k: v["success"] for k, v in entry.items()}, flush=True)
    save_json("test.json", record)


def summary(rms, saturation, speeds):
    rms = rms.reshape(len(speeds), -1)
    saturation = saturation.reshape(len(speeds), -1)
    ok = np.isfinite(rms)
    good = [r[o] for r, o in zip(rms, ok, strict=True)]
    return {
        "speeds": list(speeds),
        "success": [round(float(o.mean()), 4) for o in ok],
        "rms_median": [float(np.median(g)) if len(g) else None for g in good],
        "rms_p90": [float(np.quantile(g, 0.9)) if len(g) else None for g in good],
        "saturation": [round(float(s.mean()), 4) for s in saturation],
    }


def map_thetas(method, base):
    """Grid over the two map axes; the other two numbers keep the tuned values."""
    i, j = MAP_AXES[method]
    low, high = RANGES[method]
    xs = np.geomspace(low[i], high[i], MAP_SIZE)
    ys = np.geomspace(low[j], high[j], MAP_SIZE)
    thetas = np.tile(base, (MAP_SIZE, MAP_SIZE, 1))
    thetas[..., i] = xs[None, :]
    thetas[..., j] = ys[:, None]
    return xs, ys, thetas.reshape(-1, 4)


def maps():
    tuned = load_json("tune.json")
    record = {"speeds": TUNE_SPEEDS, "size": MAP_SIZE, "seeds": TUNE_SEEDS,
              "base_speed": MAP_BASE_SPEED, "machine": machine()}  # fmt: skip
    arrays = {}
    for method in sim.METHODS:
        best = tuned["methods"][method]["best"]
        base = np.array(best[TUNE_SPEEDS.index(MAP_BASE_SPEED)]["theta"])
        xs, ys, thetas = map_thetas(method, base)
        gains = sim.make_gains(QUAD, method, thetas)
        ref, wind = cross(len(thetas), 1, len(TUNE_SEEDS))
        out = []
        for speed in TUNE_SPEEDS:
            rms, _ = run_all(gains, sim.scenarios(QUAD, [speed], TUNE_SEEDS), ref, wind)
            out.append(rms.reshape(len(TUNE_SEEDS), MAP_SIZE, MAP_SIZE).mean(0))
        arrays[f"{method}_rms"] = np.array(out, np.float32)
        arrays[f"{method}_x"], arrays[f"{method}_y"] = xs, ys
        stable = [round(float(np.isfinite(r).mean()), 4) for r in out]
        record[method] = {"base": base.tolist(), "axes": MAP_AXES[method], "stable_share": stable}
        print(method, stable, flush=True)
    save_json("maps.json", record)
    np.savez_compressed(RESULTS / "maps.npz", **arrays)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["tune", "test", "maps"]:
        {"tune": tune, "test": test, "maps": maps}[step]()
