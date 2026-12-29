"""Closed-loop batch simulation. One call runs many gain sets, references and wind seeds."""

from dataclasses import dataclass

import numpy as np

from . import control, design, model, reference, wind
from .params import CONTROL_DT, Quad

METHODS = ("pd", "lqr", "mpc")
FAIL_DISTANCE = 1.0  # m from the reference


@dataclass
class Scenarios:
    """Reference tables and wind series, shared by all trajectories."""

    refs: np.ndarray  # (NR, T + 1, reference.WIDTH), padded with the last row
    steps: np.ndarray  # (NR,) control steps of each reference
    winds: np.ndarray  # (NW, T, 3)
    speeds: tuple
    seeds: tuple


def scenarios(quad: Quad, speeds, seeds, wind_scale: float = 1.0) -> Scenarios:
    tables = [reference.table(quad, s) for s in speeds]
    steps = np.array([len(t) - 1 for t in tables])
    longest = steps.max()
    refs = np.stack([np.pad(t, ((0, longest + 1 - len(t)), (0, 0)), "edge") for t in tables])
    winds = np.stack([wind.series(s, longest, wind_scale) for s in seeds])
    return Scenarios(refs, steps, winds, tuple(speeds), tuple(seeds))


@dataclass
class Gains:
    """Online arrays of a batch of gain sets of one method."""

    method: str
    arrays: tuple  # pd: (B, 4). lqr: (B, 4, 12). mpc: (B, N, 4, 12), (B, N, 4, 4), (B,)

    def __len__(self):
        return len(self.arrays[0])

    def take(self, index) -> "Gains":
        return Gains(self.method, tuple(a[index] for a in self.arrays))


def make_gains(quad: Quad, method: str, thetas: np.ndarray) -> Gains:
    """Design one controller for each row of thetas (B, 4)."""
    if method == "pd":
        return Gains(method, (design.pd_gains(thetas),))
    if method == "lqr":
        return Gains(method, (design.lqr(quad, thetas)[0],))
    return Gains(method, design.mpc_cache(quad, thetas))


@dataclass
class Result:
    rms: np.ndarray  # (B,) m, position error after the ramp, inf if the run failed
    max_err: np.ndarray  # (B,) m
    fail_step: np.ndarray  # (B,) first step past FAIL_DISTANCE, -1 if none
    saturation: np.ndarray  # (B,) share of rotor commands on a limit
    states: np.ndarray | None = None  # (B, T + 1, 17)
    commands: np.ndarray | None = None  # (B, T, 4)


def initial_state(quad: Quad, ref0: np.ndarray) -> np.ndarray:
    x = np.zeros((len(ref0), model.NX))
    x[:, model.P] = ref0[:, reference.POS]
    x[:, 6] = 1.0
    x[:, model.F] = quad.hover_thrust
    return x


def run_numpy(
    quad, gains: Gains, sc: Scenarios, ref_index, wind_index, trace=False, iters=design.ADMM_ITERS
) -> Result:
    batch = len(gains)
    steps = sc.steps[ref_index]
    total = int(steps.max())
    ramp = int(round(reference.RAMP / CONTROL_DT))
    x = initial_state(quad, sc.refs[ref_index, 0])
    a, b = design.linear_model(quad)
    if gains.method == "mpc":
        z = np.zeros((batch, gains.arrays[0].shape[1], 4))
        y = np.zeros_like(z)
    square = np.zeros(batch)
    count = np.zeros(batch)
    max_err = np.zeros(batch)
    saturated = np.zeros(batch)
    done = np.zeros(batch)
    fail = np.full(batch, -1)
    states = np.zeros((batch, total + 1, model.NX)) if trace else None
    commands = np.zeros((batch, total, 4)) if trace else None
    if trace:
        states[:, 0] = x
    for k in range(total):
        active = (k < steps) & (fail < 0)
        if active.any():
            ref = sc.refs[ref_index, k]
            if gains.method == "pd":
                f = control.pd(quad, gains.arrays[0], x, ref)
            elif gains.method == "lqr":
                f = control.lqr(quad, gains.arrays[0], x, ref)
            else:
                f = control.mpc(quad, gains.arrays, a, b, x, ref, z, y, iters)
            new = model.step(quad, x, f, sc.winds[wind_index, k])
            x = np.where(active[:, None], new, x)
            err = np.linalg.norm(x[:, model.P] - sc.refs[ref_index, k + 1, :3], axis=-1)
            on_limit = (f <= quad.thrust_min + 1e-4) | (f >= quad.thrust_max - 1e-4)
            saturated += np.where(active, on_limit.mean(-1), 0)
            done += active
            worst = np.where(np.isfinite(err), err, np.inf)  # a state that is not finite
            max_err = np.where(active, np.maximum(max_err, worst), max_err)
            scored = active & (k + 1 >= ramp)
            square += np.where(scored, err**2, 0)
            count += scored
            failed = active & ~(err <= FAIL_DISTANCE)
            fail[failed] = k + 1
            x[failed] = np.nan_to_num(x[failed])
            if trace:
                commands[:, k] = np.where(active[:, None], f, 0)  # as the native code
        if trace:
            states[:, k + 1] = x
    rms = np.where(fail < 0, np.sqrt(square / np.maximum(count, 1)), np.inf)
    return Result(rms, max_err, fail, saturated / np.maximum(done, 1), states, commands)


def run(
    quad, gains: Gains, sc: Scenarios, ref_index=None, wind_index=None, backend="gpu", trace=False,
    iters=design.ADMM_ITERS,
) -> Result:  # fmt: skip
    """Run a batch. backend: "numpy" (reference), "cpu" (C++ host) or "gpu" (CUDA)."""
    batch = len(gains)
    zero = np.zeros(batch, int)
    ref_index = zero if ref_index is None else np.broadcast_to(ref_index, batch)
    wind_index = zero if wind_index is None else np.broadcast_to(wind_index, batch)
    if backend == "numpy":
        return run_numpy(quad, gains, sc, ref_index, wind_index, trace, iters)
    from .native import binding

    return binding.run(quad, gains, sc, ref_index, wind_index, backend, trace, iters)
