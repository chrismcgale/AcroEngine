"""The three arena controllers for a vehicle that takes collective thrust and body rates.

A pilot maps (time, state) to (c, w): collective thrust per mass [m/s^2] and body rate [rad/s].
This is the interface for each future pilot, including a learned gate policy.

PD, LQR and MPC track the same path and get the same state, predicted over the identified delay.
"""

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from ..control import admm
from ..design import riccati_cache
from ..params import GRAVITY
from .model import Model
from .path import Path
from .telemetry import State

DT = 0.01  # s, control period (the telemetry rate)
E3 = np.array([0.0, 0.0, 1.0])
METHODS = ("pd", "lqr", "mpc")


def exp_so3(phi):
    angle = np.linalg.norm(phi)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = phi / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def log_so3(rot):
    angle = np.arccos(np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0))
    vee = 0.5 * np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    if angle < 1e-6:
        return vee
    if angle > np.pi - 1e-3:  # near a half turn the antisymmetric part vanishes
        values, vectors = np.linalg.eigh((rot + rot.T) / 2)
        axis = vectors[:, np.argmax(values)]
        return angle * (axis if axis @ vee >= 0 else -axis)
    return vee * angle / np.sin(angle)


def attitude(force, yaw):
    """Attitude with z along `force` and x as near to the heading `yaw` as possible."""
    zb = force / max(np.linalg.norm(force), 1e-9)
    yb = np.cross(zb, np.array([np.cos(yaw), np.sin(yaw), 0.0]))
    yb /= max(np.linalg.norm(yb), 1e-9)
    return np.column_stack([np.cross(yb, zb), yb, zb])


def yaw_of(rot) -> float:
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


class Predictor:
    """Move the state forward over the delay with the commands that have no effect yet."""

    def __init__(self, model: Model):
        self.model = model
        self.sent = []  # (time, c, w)
        self.c = 0.0  # estimate of the present collective thrust
        self.last = None

    def record(self, t, c, w):
        self.sent.append((t, c, w))
        del self.sent[:-100]

    def _at(self, t):
        for when, c, w in reversed(self.sent):
            if when <= t:
                return c, w
        return (self.sent[0][1], self.sent[0][2]) if self.sent else (GRAVITY, np.zeros(3))

    def __call__(self, t, state: State):
        """(state after the delay, collective thrust at that time)."""
        m = self.model
        if self.last is not None:
            c, _ = self._at(t - m.command_delay - m.thrust_delay)
            self.c += (c - self.c) * (1 - np.exp(-max(t - self.last, 0.0) / m.thrust_tau))
        self.last = t
        p, v, rot, w, thrust = state.p, state.v, state.rot, state.w, self.c
        horizon = m.total_delay()
        steps = int(np.ceil(horizon / 0.005))
        h = horizon / steps if steps else 0.0
        for k in range(steps):
            ahead = t + k * h - horizon
            c_cmd = self._at(ahead + m.rate_delay - m.thrust_delay)[0]
            w_cmd = self._at(ahead)[1]
            thrust += (c_cmd - thrust) * (1 - np.exp(-h / m.thrust_tau))
            w = w + (w_cmd - w) * (1 - np.exp(-h / m.rate_tau))
            acc = rot @ (thrust * E3 - m.drag(rot.T @ v)) - GRAVITY * E3
            # On the ground the vehicle cannot go down.
            if p[2] <= 1e-3 and acc[2] < 0 and abs(v[2]) < 0.05:
                acc = np.zeros(3)
            p = p + v * h + 0.5 * acc * h * h
            v = v + acc * h
            rot = rot @ exp_so3(w * h)
        return State(state.t + horizon, p, v, rot, w, state.sticks), thrust


class Tracker:
    """Common part: reference, feedforward, delay compensation and limits."""

    def __init__(self, model: Model, path: Path, max_rate: float = 6.0, compensate: bool = True):
        self.model = model
        self.path = path
        self.w_max = np.minimum(model.max_rate(), max_rate)
        self.c_max = 0.95 * model.max_collective()
        self.predictor = Predictor(model)
        self.compensate = compensate

    def feedforward(self, t):
        """Reference p, v, attitude, collective thrust and body rate at the time t."""
        h = 0.005

        def at(time):
            p, v, a = self.path(time)
            force = a + GRAVITY * E3
            rot = attitude(force, self.path.yaw)
            force = force + rot @ self.model.drag(rot.T @ v)  # identified drag
            return p, v, attitude(force, self.path.yaw), np.linalg.norm(force)

        p, v, rot, c = at(t)
        w = log_so3(at(t - h)[2].T @ at(t + h)[2]) / (2 * h)
        return p, v, rot, c, w

    def __call__(self, t: float, state: State):
        horizon = self.model.total_delay() if self.compensate else 0.0
        if self.compensate:
            state, thrust = self.predictor(t, state)
        else:
            thrust = self.predictor(t, state)[1]
        c, w = self.law(t + horizon, state, thrust)
        c = float(np.clip(c, 0.0, self.c_max))
        w = np.clip(w, -self.w_max, self.w_max)
        self.predictor.record(t, c, w)
        return c, w


class PD(Tracker):
    """Geometric tracking on SE(3) (Lee, Leok and McClamroch, CDC 2010), body-rate output."""

    def __init__(self, model, path, gains=(2.0, 0.9, 7.0, 3.0), **kwargs):
        """gains = position frequency [rad/s], its damping, tilt gain, yaw gain [1/s]."""
        super().__init__(model, path, **kwargs)
        wp, zp, self.tilt, self.yaw_gain = gains
        self.kp, self.kv = wp**2, 2 * zp * wp

    def law(self, t, s, thrust):
        p, v, rot_ref, _, w_ref = self.feedforward(t)
        a_ref = self.path(t)[2]
        force = a_ref + GRAVITY * E3 + self.kp * (p - s.p) + self.kv * (v - s.v)
        force[2] = max(force[2], 0.3 * GRAVITY)  # never ask for an inverted attitude
        force = force + s.rot @ self.model.drag(s.rot.T @ s.v)
        des = attitude(force, self.path.yaw)
        rel = des.T @ s.rot
        er = 0.5 * np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
        w = s.rot.T @ rot_ref @ w_ref - np.array([self.tilt, self.tilt, self.yaw_gain]) * er
        return force @ s.rot[:, 2], w


def linear_model(model: Model, dt: float = DT):
    """Hover model in the heading frame. State: p, v, attitude vector, c, w (13). Input: c, w."""
    a = np.zeros((13, 13))
    b = np.zeros((13, 4))
    a[0:3, 3:6] = np.eye(3)
    a[3, 7] = GRAVITY
    a[4, 6] = -GRAVITY
    a[5, 9] = 1.0
    a[6:9, 10:13] = np.eye(3)
    lag = np.array([1 / model.thrust_tau] + [1 / model.rate_tau] * 3)
    a[9:13, 9:13] = -np.diag(lag)
    b[9:13] = np.diag(lag)
    block = np.zeros((17, 17))
    block[:13, :13], block[:13, 13:] = a, b
    full = expm(block * dt)
    return full[:13, :13], full[:13, 13:]


class LQR(Tracker):
    """Linear quadratic regulator about hover, with the actuator lags in the state."""

    def __init__(self, model, path, weights=(4.0, 1.5, 2.0, 1.0), **kwargs):
        """weights = position, velocity, attitude (state) and input weight."""
        super().__init__(model, path, **kwargs)
        qp, qv, qa, r = weights
        self.a, self.b = linear_model(model)
        self.q = np.diag([qp] * 3 + [qv] * 3 + [qa] * 3 + [0.0] + [0.02] * 3)
        self.r = r * np.diag([0.05, 1.0, 1.0, 1.0])
        self.p = solve_discrete_are(self.a, self.b, self.q, self.r)
        self.k = np.linalg.solve(self.r + self.b.T @ self.p @ self.b, self.b.T @ self.p @ self.a)

    def error(self, t, s, thrust):
        p, v, rot_ref, c_ref, w_ref = self.feedforward(t)
        c, sn = np.cos(self.path.yaw), np.sin(self.path.yaw)
        head = np.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])  # world to heading
        rel = rot_ref.T @ s.rot
        w_in = rel.T @ w_ref
        e = np.concatenate([
            head @ np.clip(s.p - p, -2.0, 2.0),
            head @ np.clip(s.v - v, -4.0, 4.0),
            log_so3(rel),
            [thrust - c_ref],
            s.w - w_in,
        ])
        return e, c_ref, w_in

    def law(self, t, s, thrust):
        e, c_ref, w_ref = self.error(t, s, thrust)
        u = -self.k @ e
        return c_ref + u[0], w_ref + u[1:]


class MPC(LQR):
    """The LQR cost and model with the input limits over a finite horizon (ADMM, TinyMPC)."""

    def __init__(self, model, path, weights=(4.0, 1.5, 2.0, 1.0), horizon=50, iters=10, **kwargs):
        super().__init__(model, path, weights, **kwargs)
        rho = np.array([self.r[1, 1]])
        self.cache = riccati_cache(
            self.a, self.b, self.q[None], self.r[None], self.p[None], rho, horizon
        )
        self.z = np.zeros((1, horizon, 4))
        self.y = np.zeros((1, horizon, 4))
        self.iters = iters

    def law(self, t, s, thrust):
        e, c_ref, w_ref = self.error(t, s, thrust)
        ref = np.concatenate([[c_ref], w_ref])
        low = np.concatenate([[0.0], -self.w_max]) - ref
        high = np.concatenate([[self.c_max], self.w_max]) - ref
        u = admm(
            self.cache, self.a, self.b, e[None], low[None], high[None], self.z, self.y, self.iters
        )[0]
        return c_ref + u[0], w_ref + u[1:]


def make(method: str, model: Model, path: Path, **kwargs) -> Tracker:
    return {"pd": PD, "lqr": LQR, "mpc": MPC}[method](model, path, **kwargs)


def sticks(model: Model, c: float, w: np.ndarray) -> np.ndarray:
    """Commands (throttle, roll, pitch, yaw) for a collective thrust and a body rate."""
    return np.array(
        [model.command(0, model.thrust_stick(c))]
        + [model.command(i + 1, model.rate_stick(i, w[i])) for i in range(3)]
    )
