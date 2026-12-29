"""Excitation flight for identification: a cautious hover and then stick pulses.

It needs no identified thrust curve. The throttle command integrates the climb speed error. The
attitude loop has low gains and uses the guessed rate curve, thus it stays stable if the real
rates differ by a factor of two. The signs of the sticks are those of the radio convention.
"""

import numpy as np

from ..params import GRAVITY
from .model import Model
from .pilot import attitude, log_so3, yaw_of
from .telemetry import State

# (axis, value, duration): axis 1..3 = roll, pitch, yaw (value = processed stick),
# 0 = throttle (value = command change), "tilt_x"/"tilt_y" = tilt angle in rad.
PULSES = (
    [(a, s * v, 0.25) for a in (1, 2) for v in (0.2, 0.35, 0.5) for s in (1, -1)]
    + [(3, s * v, 0.5) for v in (0.25, 0.45, 0.65) for s in (1, -1)]
    + [(0, v, 0.4) for v in (0.1, -0.1, 0.2, -0.15, 0.3)]
    + [("tilt_x", 0.3, 1.8), ("tilt_x", -0.3, 3.6), ("tilt_x", 0.45, 2.0), ("tilt_x", -0.45, 2.0),
       ("tilt_y", 0.3, 1.8), ("tilt_y", -0.3, 3.6), ("tilt_y", 0.45, 2.0), ("tilt_y", -0.45, 2.0)]
)


class Excite:
    def __init__(self, model: Model, start: np.ndarray, yaw: float, height: float = 5.0,
                 pulses=PULSES):
        self.model = model
        self.start, self.yaw, self.height = np.array(start, float), yaw, height
        self.queue = list(pulses)
        self.throttle = -1.0  # integrator, command units
        self.last = 0.0
        self.pulse = None
        self.pulse_end = 0.0
        self.calm_since = None
        self.done = False

    def __call__(self, t: float, s: State):
        dt = min(max(t - self.last, 0.0), 0.05)
        self.last = t
        offset = s.p - self.start
        if self.pulse and t >= self.pulse_end:
            self.pulse = None
        calm = (
            abs(offset[2] - self.height) < 0.6
            and np.linalg.norm(s.v) < 0.8
            and np.linalg.norm(s.w) < 0.6
            and s.rot[2, 2] > 0.97
        )
        self.calm_since = (self.calm_since or t) if calm and not self.pulse else None
        if self.calm_since is not None and t - self.calm_since > 1.0 and not self.done:
            if self.queue:
                self.pulse = self.queue.pop(0)
                self.pulse_end = t + self.pulse[2]
                self.calm_since = None
            else:
                self.done = True
        axis, value = (self.pulse[0], self.pulse[1]) if self.pulse else (None, 0.0)

        # Vertical: climb speed reference, integrated into the throttle command.
        target = 0.0 if self.done else self.height
        vz_ref = np.clip(1.2 * (target - offset[2]), -1.0, 1.5)
        error = vz_ref - s.v[2]
        self.throttle = float(np.clip(self.throttle + 0.25 * error * dt, -1.0, 0.8))
        throttle = self.throttle + 0.12 * error + (value if axis == 0 else 0.0)

        # Horizontal: damp the speed and return to the launch point with a small tilt.
        acc = -0.8 * s.v[:2] - 0.25 * offset[:2]
        acc = np.clip(acc, -2.0, 2.0)
        if axis in ("tilt_x", "tilt_y"):
            c, sn = np.cos(self.yaw), np.sin(self.yaw)
            head = np.array([c, sn]) if axis == "tilt_x" else np.array([-sn, c])
            acc = GRAVITY * np.tan(value) * head
        des = attitude(np.array([acc[0], acc[1], GRAVITY]), self.yaw)
        if offset[2] < 0.5 and not self.done:  # on or near the ground: rates only, level
            des = attitude(np.array([0.0, 0.0, 1.0]), yaw_of(s.rot))
        er = log_so3(des.T @ s.rot)
        w = -np.array([5.0, 5.0, 2.0]) * er
        w = np.clip(w, -3.0, 3.0)
        sticks = [self.model.rate_stick(i, w[i]) for i in range(3)]
        if axis in (1, 2, 3):
            sticks[axis - 1] = value
        commands = [float(np.clip(throttle, -1.0, 1.0))]
        commands += [float(self.model.command(i + 1, sticks[i])) for i in range(3)]
        return np.array(commands)
