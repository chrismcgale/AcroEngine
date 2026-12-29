"""Controller designs: map the 4 tuning numbers of each method to the arrays that run online.

PD   : position frequency and damping, attitude frequency and damping.
LQR  : weights on position, velocity, attitude and rotor thrust (Bryson form).
MPC  : the same 4 weights, the same model, plus the rotor limits over a finite horizon.
"""

import numpy as np

from .params import CONTROL_DT, GRAVITY, Quad

HORIZON = 30  # MPC steps of CONTROL_DT
ADMM_ITERS = 20
RATE_WEIGHT = 0.05  # weight on body rate error, fixed
NE = 12  # error state: position, velocity, attitude vector, body rate


def linear_model(quad: Quad, dt: float = CONTROL_DT):
    """Zero-order-hold model of the error state at hover. Input: rotor thrust change."""
    a = np.zeros((NE, NE))
    b = np.zeros((NE, 4))
    a[0:3, 3:6] = np.eye(3)
    a[3, 7] = GRAVITY
    a[4, 6] = -GRAVITY
    a[6:9, 9:12] = np.eye(3)
    mix = quad.mixer()
    b[5] = mix[0] / quad.mass
    b[9:12] = mix[1:] / np.array(quad.inertia)[:, None]
    # a is nilpotent (a^4 = 0), so the series of the exponential is exact and finite.
    powers = [np.linalg.matrix_power(a, i) for i in range(4)]
    ad = sum(p * dt**i / f for i, (p, f) in enumerate(zip(powers, (1, 1, 2, 6), strict=True)))
    bd = sum(
        p @ b * dt ** (i + 1) / f
        for i, (p, f) in enumerate(zip(powers, (1, 2, 6, 24), strict=True))
    )
    return ad, bd


def weights(thetas: np.ndarray):
    """thetas (..., 4) = (q_position, q_velocity, q_attitude, r_thrust). Returns Q and R."""
    thetas = np.asarray(thetas, float)
    q = np.zeros(thetas.shape[:-1] + (NE,))
    q[..., 0:3] = thetas[..., 0, None]
    q[..., 3:6] = thetas[..., 1, None]
    q[..., 6:9] = thetas[..., 2, None]
    q[..., 9:12] = RATE_WEIGHT
    return q[..., None] * np.eye(NE), thetas[..., 3, None, None] * np.eye(4)


def _t(m):
    return np.swapaxes(m, -1, -2)


def dare(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray, iterations: int = 60):
    """Batch solution P of the discrete Riccati equation for q (B, n, n) and r (B, m, m).

    Doubling algorithm (Anderson, Int. J. Control 28, 1978), structure-preserving form. Step i
    covers a horizon of 2^i control periods.
    """
    eye = np.eye(a.shape[0])
    ai = np.broadcast_to(a, q.shape)
    g = b @ np.linalg.solve(r, np.broadcast_to(b.T, (len(q), *b.T.shape)))
    h = q
    for _ in range(iterations):
        solved = np.linalg.solve(eye + g @ h, np.concatenate([ai, g], -1))
        wa, wg = solved[..., : a.shape[0]], solved[..., a.shape[0] :]
        step = _t(ai) @ h @ wa
        g = g + ai @ wg @ _t(ai)
        ai = ai @ wa
        h_next = h + step
        h_next = 0.5 * (h_next + _t(h_next))
        change = np.abs(h_next - h).max((-1, -2)) / np.abs(h_next).max((-1, -2))
        h = h_next
        if change.max() < 1e-13:
            break
    return h


def lqr(quad: Quad, thetas: np.ndarray):
    """Gains K (B, 4, 12) with du = -K e, and the Riccati matrices P, for thetas (B, 4)."""
    a, b = linear_model(quad)
    q, r = weights(thetas)
    p = dare(a, b, q, r)
    return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a), p


def position_stiffness(quad: Quad, gain: np.ndarray) -> np.ndarray:
    """Static horizontal stiffness (x, y) [1/s^2] of one LQR gain (4, 12) at hover.

    A constant disturbance acceleration d holds a tilt d / g. The torque must then be zero,
    thus w_p e + w_theta d / g = 0, where w is a torque row of the mixer times K. The offset
    is e = d / k. The same quantity for the PD controller is its position frequency squared.
    """
    torque = quad.mixer() @ gain
    x = GRAVITY * torque[2, 0] / torque[2, 7]
    y = -GRAVITY * torque[1, 1] / torque[1, 6]
    return np.array([x, y])


def mpc_cache(quad: Quad, thetas: np.ndarray, horizon: int = HORIZON):
    """Riccati recursion for ADMM with penalty rho (TinyMPC, Nguyen et al., ICRA 2024).

    The terminal cost is the LQR cost, the stage input weight is R + rho I. Returns the
    gains K_k (B, N, 4, 12), the inverses of R + rho I + B' P B (B, N, 4, 4) and rho (B,).
    """
    a, b = linear_model(quad)
    q, r = weights(thetas)
    rho = np.asarray(thetas, float)[:, 3]
    _, p = lqr(quad, thetas)
    return riccati_cache(a, b, q, r, p, rho, horizon)


def riccati_cache(a, b, q, r, p, rho, horizon):
    """The cache for control.admm: q (B, n, n), r (B, m, m), terminal cost p (B, n, n)."""
    n, m = b.shape
    weight = r + rho[:, None, None] * np.eye(m)
    gains = np.empty((len(rho), horizon, m, n))
    inverses = np.empty((len(rho), horizon, m, m))
    for k in range(horizon - 1, -1, -1):
        inverses[:, k] = np.linalg.inv(weight + b.T @ p @ b)
        gains[:, k] = inverses[:, k] @ (b.T @ p @ a)
        p = q + a.T @ p @ (a - b @ gains[:, k])
        p = 0.5 * (p + _t(p))
    return gains, inverses, rho


def pd_gains(thetas: np.ndarray):
    """thetas (B, 4) = (position frequency, position damping, attitude frequency, attitude damping).

    Returns (kp, kv, kR, kw) per unit mass and per unit inertia.
    """
    wp, zp, wa, za = np.asarray(thetas, float).T
    return np.stack([wp**2, 2 * zp * wp, wa**2, 2 * za * wa], -1)
