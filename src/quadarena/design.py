"""Controller designs: map the 4 tuning numbers of each method to the arrays that run online.

PD   : position frequency and damping, attitude frequency and damping.
LQR  : weights on position, velocity, attitude and rotor thrust (Bryson form).
MPC  : the same 4 weights, the same model, plus the rotor limits over a finite horizon.
"""

import numpy as np
from scipy.linalg import solve_discrete_are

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


def weights(theta: np.ndarray):
    """theta = (q_position, q_velocity, q_attitude, r_thrust)."""
    qp, qv, qa, r = theta
    q = np.diag([qp] * 3 + [qv] * 3 + [qa] * 3 + [RATE_WEIGHT] * 3)
    return q, r * np.eye(4)


def lqr(quad: Quad, theta: np.ndarray):
    """Gain K (4 x 12) with du = -K e, and the Riccati matrix P."""
    a, b = linear_model(quad)
    q, r = weights(theta)
    p = solve_discrete_are(a, b, q, r)
    k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return k, p


def mpc_cache(quad: Quad, theta: np.ndarray, horizon: int = HORIZON):
    """Riccati recursion for ADMM with penalty rho (TinyMPC, Nguyen et al., ICRA 2024).

    The terminal cost is the LQR cost, the stage input weight is R + rho I. Returns the
    gains K_k (N, 4, 12), the inverses of R + rho I + B' P B (N, 4, 4) and rho.
    """
    a, b = linear_model(quad)
    q, r = weights(theta)
    rho = theta[3]
    _, p = lqr(quad, theta)
    gains = np.empty((horizon, 4, NE))
    inverses = np.empty((horizon, 4, 4))
    for k in range(horizon - 1, -1, -1):
        inv = np.linalg.inv(r + rho * np.eye(4) + b.T @ p @ b)
        gain = inv @ (b.T @ p @ a)
        gains[k], inverses[k] = gain, inv
        p = q + a.T @ p @ (a - b @ gain)
        p = 0.5 * (p + p.T)
    return gains, inverses, rho


def pd_gains(theta: np.ndarray):
    """theta = (position frequency, position damping, attitude frequency, attitude damping).

    Returns (kp, kv, kR, kw) per unit mass and per unit inertia.
    """
    wp, zp, wa, za = theta
    return np.array([wp**2, 2 * zp * wp, wa**2, 2 * za * wa])
