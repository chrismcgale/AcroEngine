"""Closed 3D figure-eight track and the reference that all controllers get.

The phase theta(t) starts at rest: its rate rises from 0 to `rate` with a quintic step in
RAMP seconds. Position, velocity, acceleration and jerk are analytic. Attitude, body rate and
rotor thrust follow from differential flatness without drag (Mellinger and Kumar, ICRA 2011;
Faessler, Franchi and Scaramuzza, RA-L 2018) with zero yaw.
"""

import numpy as np

from .params import CONTROL_DT, GRAVITY, Quad

RAMP = 3.0  # s
SIZE = (3.0, 1.5, 0.5)  # m, half extents in x, y, z
HEIGHT = 1.5  # m

# Columns of a reference table row.
POS, VEL, ACC = slice(0, 3), slice(3, 6), slice(6, 9)
ROT, OMEGA, THRUST = slice(9, 18), slice(18, 21), slice(21, 25)
WIDTH = 25


def path(theta: np.ndarray) -> np.ndarray:
    """Position and its first three derivatives in theta, shape (4, n, 3)."""
    ax, ay, az = SIZE
    s1, c1 = np.sin(theta), np.cos(theta)
    s2, c2 = np.sin(2 * theta), np.cos(2 * theta)
    return np.stack(
        [
            np.stack([ax * s1, ay * s2, HEIGHT + az * s1], -1),
            np.stack([ax * c1, 2 * ay * c2, az * c1], -1),
            np.stack([-ax * s1, -4 * ay * s2, -az * s1], -1),
            np.stack([-ax * c1, -8 * ay * c2, -az * c1], -1),
        ]
    )


def phase(t: np.ndarray, rate: float) -> np.ndarray:
    """theta and its first three time derivatives, shape (4, n)."""
    u = np.clip(t / RAMP, 0.0, 1.0)
    ramping = t < RAMP
    s = u**3 * (10 - 15 * u + 6 * u**2)
    ds = np.where(ramping, 30 * u**2 * (1 - u) ** 2, 0.0) / RAMP
    dds = np.where(ramping, 60 * u * (1 - u) * (1 - 2 * u), 0.0) / RAMP**2
    integral = RAMP * u**4 * (2.5 - 3 * u + u**2) + np.maximum(t - RAMP, 0.0)
    return rate * np.stack([integral, s, ds, dds])


def derivatives(t: np.ndarray, rate: float) -> np.ndarray:
    """p, v, a, j at the times t, shape (4, n, 3) (chain rule)."""
    th, d1, d2, d3 = phase(t, rate)
    p, q1, q2, q3 = path(th)
    d1, d2, d3 = d1[:, None], d2[:, None], d3[:, None]
    return np.stack([p, q1 * d1, q2 * d1**2 + q1 * d2, q3 * d1**3 + 3 * q2 * d1 * d2 + q1 * d3])


def flatness(quad: Quad, acc: np.ndarray, jerk: np.ndarray):
    """Attitude matrix, body rate and rotor thrusts for zero yaw."""
    force = acc + np.array([0.0, 0.0, GRAVITY])
    norm = np.linalg.norm(force, axis=-1, keepdims=True)
    zb = force / norm
    cross = np.cross(zb, np.array([1.0, 0.0, 0.0]))
    yb = cross / np.linalg.norm(cross, axis=-1, keepdims=True)
    xb = np.cross(yb, zb)
    rot = np.stack([xb, yb, zb], -1)
    h = (jerk - np.sum(zb * jerk, -1, keepdims=True) * zb) / norm
    wx = -np.sum(h * yb, -1)
    wy = np.sum(h * xb, -1)
    # Zero yaw keeps y_b normal to world x. The time derivative of y_b . e1 = 0 gives w_z.
    wz = wx * zb[..., 0] / xb[..., 0]
    omega = np.stack([wx, wy, wz], -1)
    inertia = np.array(quad.inertia)
    torque = np.cross(omega, inertia * omega)  # no angular acceleration feedforward
    wrench = np.concatenate([quad.mass * norm, torque], -1)
    thrust = np.linalg.solve(quad.mixer(), wrench.T).T
    return rot, omega, thrust


def rate_for_speed(peak_speed: float) -> float:
    """Phase rate [rad/s] that gives this peak speed after the ramp."""
    theta = np.linspace(0, 2 * np.pi, 100001)
    return peak_speed / np.linalg.norm(path(theta)[1], axis=-1).max()


def steps_for(rate: float) -> int:
    """Control steps: the ramp and then one full lap."""
    return int(round((RAMP + 2 * np.pi / rate) / CONTROL_DT))


def table(quad: Quad, peak_speed: float) -> np.ndarray:
    """Reference rows at the control times, shape (steps + 1, WIDTH)."""
    rate = rate_for_speed(peak_speed)
    t = np.arange(steps_for(rate) + 1) * CONTROL_DT
    p, v, a, j = derivatives(t, rate)
    rot, omega, thrust = flatness(quad, a, j)
    return np.concatenate([p, v, a, rot.reshape(len(t), 9), omega, thrust], -1)
