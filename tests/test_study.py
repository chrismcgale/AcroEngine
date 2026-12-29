"""The selection rule of the tuning."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from study import rank  # noqa: E402


def test_success_comes_before_error():
    inf = np.inf
    # sets: both succeed (large error), one succeeds (small), none, both succeed (small)
    rms = np.array([[0.5, 0.01, inf, 0.2], [0.5, inf, inf, 0.2]])
    np.testing.assert_array_equal(rank(rms), [3, 0, 1])
