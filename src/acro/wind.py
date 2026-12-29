"""Wind: a mean and first-order Gauss-Markov gusts, fixed for each seed.

The gust has the correlation form of the Dryden model along the flight direction
(MIL-F-8785C), here with one time constant for each axis. All methods and all gain sets get the
same series for a seed (common random numbers).
"""

import numpy as np

from .params import CONTROL_DT

GUST_STD = (1.0, 1.0, 0.5)  # m/s
GUST_TAU = 1.0  # s
MEAN_SPEED = 2.0  # m/s, horizontal, direction from the seed


def series(seed: int, steps: int, scale: float = 1.0) -> np.ndarray:
    """Wind velocity [m/s] at each control step, shape (steps, 3)."""
    rng = np.random.default_rng(seed)
    heading = rng.uniform(0, 2 * np.pi)
    mean = MEAN_SPEED * np.array([np.cos(heading), np.sin(heading), 0.0])
    phi = np.exp(-CONTROL_DT / GUST_TAU)
    std = np.array(GUST_STD)
    noise = rng.standard_normal((steps, 3))
    out = np.empty((steps, 3))
    gust = std * noise[0]
    for k in range(steps):
        out[k] = mean + gust
        if k + 1 < steps:
            gust = phi * gust + np.sqrt(1 - phi**2) * std * noise[k + 1]
    return scale * out
