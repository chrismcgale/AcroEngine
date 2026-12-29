"""Rigid-body model, batch NumPy version. This is the reference for the native code.

State, shape (B, 17): position, velocity (world), attitude quaternion w x y z (body to world),
body rate, rotor thrusts.

    p' = v
    v' = -g e3 + R (T e3 - D R^T (v - wind)) / m
    q' = q (0, omega) / 2
    J omega' = tau - omega x J omega
    f' = (f_cmd - f) / tau_motor
"""

import numpy as np

from .params import CONTROL_DT, GRAVITY, SUBSTEPS, Quad

P, V, Q, W, F = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 17)
NX = 17


def rotation(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from unit quaternions w x y z."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return np.stack(rows, -1).reshape(*q.shape[:-1], 3, 3)


def derivative(quad: Quad, x: np.ndarray, f_cmd: np.ndarray, wind: np.ndarray) -> np.ndarray:
    v, q, w, f = x[..., V], x[..., Q], x[..., W], x[..., F]
    rot = rotation(q)
    body_air = np.einsum("...ji,...j->...i", rot, v - wind)
    body_force = -np.array(quad.drag) * body_air
    wrench = f @ quad.mixer().T
    body_force[..., 2] += wrench[..., 0]
    acc = np.einsum("...ij,...j->...i", rot, body_force) / quad.mass
    acc[..., 2] -= GRAVITY
    qw, qx, qy, qz = np.moveaxis(q, -1, 0)
    wx, wy, wz = np.moveaxis(w, -1, 0)
    dq = 0.5 * np.stack(
        [
            -qx * wx - qy * wy - qz * wz,
            qw * wx + qy * wz - qz * wy,
            qw * wy + qz * wx - qx * wz,
            qw * wz + qx * wy - qy * wx,
        ],
        -1,
    )
    inertia = np.array(quad.inertia)
    dw = (wrench[..., 1:] - np.cross(w, inertia * w)) / inertia
    df = (f_cmd - f) / quad.motor_tau
    return np.concatenate([v, acc, dq, dw, df], -1)


def rk4(quad: Quad, x, f_cmd, wind, dt):
    k1 = derivative(quad, x, f_cmd, wind)
    k2 = derivative(quad, x + 0.5 * dt * k1, f_cmd, wind)
    k3 = derivative(quad, x + 0.5 * dt * k2, f_cmd, wind)
    k4 = derivative(quad, x + dt * k3, f_cmd, wind)
    out = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out[..., Q] /= np.linalg.norm(out[..., Q], axis=-1, keepdims=True)
    return out


def step(quad: Quad, x, f_cmd, wind):
    """One control period with a constant command and wind."""
    for _ in range(SUBSTEPS):
        x = rk4(quad, x, f_cmd, wind, CONTROL_DT / SUBSTEPS)
    return x
