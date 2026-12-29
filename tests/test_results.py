"""The stored results and the README agree with the code."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from quadarena import sim

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def load(name):
    return json.loads((ROOT / "docs" / "results" / name).read_text())


def test_stored_gains_give_the_stored_success(quad):
    """A change of a model or controller equation makes the stored study stale."""
    tune, test = load("tune.json"), load("test.json")
    for method in ("pd", "lqr"):
        theta = tune["methods"][method]["best"][tune["speeds"].index(6.0)]["theta"]
        stored = test["methods"][method]["retuned"]
        row = stored["speeds"].index(6.0)
        seeds = test["seeds"][:20]
        sc = sim.scenarios(quad, [6.0], seeds)
        gains = sim.make_gains(quad, method, np.array([theta])).take(np.zeros(len(seeds), int))
        rms = sim.run(quad, gains, sc, 0, np.arange(len(seeds)), backend="cpu").rms
        assert np.isfinite(rms).mean() >= stored["success"][row] - 0.1
        np.testing.assert_allclose(
            np.median(rms[np.isfinite(rms)]), stored["rms_median"][row], rtol=0.15
        )


@pytest.mark.parametrize("speed", [6.0, 7.0, 7.25, 7.5])
def test_readme_table_matches_the_results(speed):
    test = load("test.json")
    line = next(s for s in README.splitlines() if s.startswith(f"| {speed:g} m/s |"))
    cells = [c.strip() for c in line.split("|")[2:5]]
    for method, cell in zip(sim.METHODS, cells, strict=True):
        entry = test["methods"][method]["retuned"]
        row = entry["speeds"].index(speed)
        share, error = re.fullmatch(r"([\d.]+) %, ([\d.]+) cm", cell).groups()
        assert float(share) == pytest.approx(100 * entry["success"][row], abs=0.051)
        assert float(error) == pytest.approx(100 * entry["rms_median"][row], rel=0.05)


def test_readme_run_length_matches_the_benchmark():
    steps = load("bench.json")["control_steps"]
    assert f"({steps} control steps)" in README
