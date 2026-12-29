"""The three controllers and the rotor limiter, batch NumPy version (reference for the native code).

All controllers read the same things: the full state, and the reference row of the present time.
None has integral action, preview, or a model of drag, wind or motor lag.
"""

import numpy as np

from .design import ADMM_ITERS
from .model import P, Q, V, W, rotation
from .params import GRAVITY, Quad
from .reference import ACC, OMEGA, POS, ROT, THRUST, VEL

YAW_PATTERN = np.array([1.0, 1.0, -1.0, -1.0])


def limit(quad: Quad, f: np.ndarray) -> np.ndarray:
    """Rotor limits with priority: roll and pitch, then collective, with yaw reduced first.

    Same idea as the priority scheme of Faessler, Falanga and Scaramuzza (RA-L 2017).
    """
    span = quad.thrust_max - quad.thrust_min
    mean = f.mean(-1, keepdims=True)
    diff = f - mean
    yaw = (diff @ YAW_PATTERN / 4)[..., None] * YAW_PATTERN
    tilt = diff - yaw
    spread = lambda d: d.max(-1, keepdims=True) - d.min(-1, keepdims=True)  # noqa: E731
    tilt_spread = spread(tilt)
    tilt = tilt * np.minimum(1.0, span / np.maximum(tilt_spread, 1e-12))
    full = spread(tilt + yaw)
    # The spread is convex in the yaw share, so linear interpolation stays inside the span.
    share = np.where(
        full <= span,
        1.0,
        np.clip((span - tilt_spread) / np.maximum(full - tilt_spread, 1e-12), 0, 1),
    )
    diff = tilt + share * yaw
    low = quad.thrust_min - diff.min(-1, keepdims=True)
    high = quad.thrust_max - diff.max(-1, keepdims=True)
    return np.minimum(np.maximum(mean, low), high) + diff


def _vee(m):
    return 0.5 * np.stack(
        [m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1
    )


def error_state(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(B, 12): position, velocity, attitude vector log(Rr^T R), body rate errors."""
    rot = rotation(x[:, Q])
    ref_rot = ref[:, ROT].reshape(-1, 3, 3)
    rel = np.einsum("bki,bkj->bij", ref_rot, rot)
    angle = np.arccos(np.clip(0.5 * (np.trace(rel, axis1=1, axis2=2) - 1), -1, 1))
    sine = np.sin(angle)
    scale = np.where(sine > 1e-6, angle / np.maximum(sine, 1e-6), 1.0)
    attitude = scale[:, None] * _vee(rel)
    rate = x[:, W] - np.einsum("bji,bj->bi", rel, ref[:, OMEGA])
    return np.concatenate([x[:, P] - ref[:, POS], x[:, V] - ref[:, VEL], attitude, rate], -1)


def pd(quad: Quad, gains: np.ndarray, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Geometric tracking control on SE(3) (Lee, Leok and McClamroch, CDC 2010)."""
    kp, kv, kr, kw = gains.T[:, :, None]
    rot = rotation(x[:, Q])
    acc = ref[:, ACC] - kp * (x[:, P] - ref[:, POS]) - kv * (x[:, V] - ref[:, VEL])
    acc[:, 2] += GRAVITY
    thrust = quad.mass * np.sum(acc * rot[:, :, 2], -1)
    zb = acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-9)
    cross = np.cross(zb, np.array([1.0, 0.0, 0.0]))
    yb = cross / np.maximum(np.linalg.norm(cross, axis=-1, keepdims=True), 1e-9)
    des = np.stack([np.cross(yb, zb), yb, zb], -1)
    rel = np.einsum("bki,bkj->bij", des, rot)  # Rd^T R
    er = _vee(rel)
    ref_rot = ref[:, ROT].reshape(-1, 3, 3)
    body = np.einsum("bki,bkj->bij", rot, ref_rot)  # R^T Rr
    w = x[:, W]
    ew = w - np.einsum("bij,bj->bi", body, ref[:, OMEGA])
    inertia = np.array(quad.inertia)
    torque = inertia * (-kr * er - kw * ew) + np.cross(w, inertia * w)
    wrench = np.concatenate([thrust[:, None], torque], -1)
    return limit(quad, np.linalg.solve(quad.mixer(), wrench.T).T)


def lqr(quad: Quad, gain: np.ndarray, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Time-invariant LQR on the error state with rotor thrust feedforward."""
    e = error_state(x, ref)
    return limit(quad, ref[:, THRUST] - np.einsum("bij,bj->bi", gain, e))


def admm(cache, a, b, e0, low, high, z, y, iters=ADMM_ITERS):
    """Box-constrained LQ problem by ADMM (Boyd et al. 2011) as in TinyMPC.

    cache = (K (B, N, m, n), inverses (B, N, m, m), rho (B,)). low and high (B, m) bound the
    input. z and y (B, N, m) carry the warm start and change in place. Returns the first input.
    """
    gains, inverses, rho = cache
    horizon = gains.shape[1]
    d = np.empty_like(z)
    for _ in range(iters):
        p = np.zeros_like(e0)
        for k in range(horizon - 1, -1, -1):
            g = p @ b - rho[:, None] * (z[:, k] - y[:, k])
            d[:, k] = np.einsum("bij,bj->bi", inverses[:, k], g)
            p = p @ a - np.einsum("bij,bi->bj", gains[:, k], g)
        e = e0
        for k in range(horizon):
            u = -np.einsum("bij,bj->bi", gains[:, k], e) - d[:, k]
            z[:, k] = np.clip(u + y[:, k], low, high)
            y[:, k] += u - z[:, k]
            e = e @ a.T + u @ b.T
    return z[:, 0]


def mpc(quad, cache, a, b, x, ref, z, y, iters=ADMM_ITERS):
    """Linear MPC with rotor limits. The reference rotor thrust stays constant over the horizon."""
    low = quad.thrust_min - ref[:, THRUST]
    high = quad.thrust_max - ref[:, THRUST]
    return ref[:, THRUST] + admm(cache, a, b, error_state(x, ref), low, high, z, y, iters)
