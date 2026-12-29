"""Stand-in for Liftoff: takes stick commands and returns telemetry datagrams, in virtual time.

It has the delays, lags, stick curves and drag of a `Model`. It is a test bed for the program,
not a model of Liftoff that agrees with measurements.
"""

import numpy as np

from ..params import GRAVITY
from .model import Model
from .pilot import E3, exp_so3, yaw_of
from .telemetry import UNITY_TO_ARENA, Packet, pack, parse


def matrix_to_quat(r):
    """x y z w from a rotation matrix (Shepperd)."""
    i = int(np.argmax([np.trace(r), r[0, 0], r[1, 1], r[2, 2]]))
    if i == 0:
        w = np.sqrt(1 + np.trace(r)) / 2
        return np.array(
            [(r[2, 1] - r[1, 2]), (r[0, 2] - r[2, 0]), (r[1, 0] - r[0, 1]), 4 * w * w]
        ) / (4 * w)
    j, k, m = i - 1, i % 3, (i + 1) % 3
    q = np.zeros(4)
    q[j] = np.sqrt(1 + r[j, j] - r[k, k] - r[m, m]) / 2
    q[k] = (r[k, j] + r[j, k]) / (4 * q[j])
    q[m] = (r[m, j] + r[j, m]) / (4 * q[j])
    q[3] = (r[m, k] - r[k, m]) / (4 * q[j])
    return q


def radio_tables(deadzone: float = 0.1):
    """Stick tables of a radio axis with a centre deadzone on roll, pitch and yaw."""
    x = [-1.0, -deadzone, deadzone, 1.0]
    centred = [x, [-1.0, 0.0, 0.0, 1.0]]
    flipped = [x, [1.0, 0.0, 0.0, -1.0]]
    return [[[-1.0, 1.0], [-1.0, 1.0]], centred, flipped, centred]


class StandIn:
    def __init__(self, model: Model, yaw: float = 0.0, start=(0.0, 0.0, 0.0),
                 frame_dt: float = 0.01, step_dt: float = 0.002, noise: float = 0.0, seed: int = 0):
        self.model = model
        self.frame_dt, self.step_dt = frame_dt, step_dt
        self.time = 0.0
        self.p = np.array(start, float)
        self.ground = float(start[2])
        self.v = np.zeros(3)
        self.rot = exp_so3(np.array([0.0, 0.0, yaw]))
        self.w = np.zeros(3)
        self.c = 0.0
        self.commands = [(-1.0, np.array([-1.0, 0.0, 0.0, 0.0]))]
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def send(self, command) -> None:
        """command = (throttle, roll, pitch, yaw)."""
        self.commands.append((self.time, np.array(command, float)))
        del self.commands[:-200]

    def _sticks(self, delay):
        when = self.time - self.model.command_delay - delay
        command = next(
            (c for t, c in reversed(self.commands) if t <= when + 1e-9), self.commands[0][1]
        )
        return np.array([self.model.stick(i, command[i]) for i in range(4)])

    def _step(self, h):
        m = self.model
        rate_sticks = self._sticks(m.rate_delay)
        target = np.array([m.body_rate(i, rate_sticks[i + 1]) for i in range(3)])
        self.w = self.w + (target - self.w) * (1 - np.exp(-h / m.rate_tau))
        c_target = max(m.collective(self._sticks(m.thrust_delay)[0]), 0.0)
        self.c += (c_target - self.c) * (1 - np.exp(-h / m.thrust_tau))
        acc = self.rot @ (self.c * E3 - m.drag(self.rot.T @ self.v)) - GRAVITY * E3
        if self.p[2] <= self.ground + 1e-9 and acc[2] <= 0:
            # Rest on the ground: no motion, level attitude.
            self.p[2] = self.ground
            self.v, self.w = np.zeros(3), np.zeros(3)
            self.rot = exp_so3(np.array([0.0, 0.0, yaw_of(self.rot)]))
        else:
            self.p = self.p + self.v * h + 0.5 * acc * h * h
            self.v = self.v + acc * h
            self.rot = self.rot @ exp_so3(self.w * h)
            if self.p[2] < self.ground:
                self.p[2], self.v[2] = self.ground, 0.0
        self.time += h

    def datagram(self) -> bytes:
        m = UNITY_TO_ARENA
        jitter = self.noise * self.rng.standard_normal(3)
        sticks = self._sticks(0.0)
        roll, pitch, yaw = np.degrees(self.w)
        return pack(Packet(
            timestamp=self.time,
            position=m.T @ (self.p + 0.001 * jitter),
            attitude=matrix_to_quat(m.T @ self.rot @ m),
            velocity=m.T @ (self.v + 0.01 * jitter),
            gyro=np.array([pitch, -roll, -yaw]),
            input=np.array([sticks[0], sticks[3], sticks[2], sticks[1]]),
            battery=np.array([16.0, 1.0]),
            rpm=np.zeros(4),
        ))

    def read(self):
        """(time, datagram, packet) of the next frame."""
        for _ in range(int(round(self.frame_dt / self.step_dt))):
            self._step(self.step_dt)
        data = self.datagram()
        return self.time, data, parse(data)

    def now(self) -> float:
        return self.time

    def close(self) -> None:
        pass
