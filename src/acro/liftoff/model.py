"""Identified response of a Liftoff drone: the numbers that the pilots and the stand-in use.

    stick_i  = table_i(command_i)                after `command_delay`
    w_i'     = (rate_i(stick_i) - w_i) / tau_w   stick delayed by `rate_delay`
    c'       = (thrust(throttle) - c) / tau_c    stick delayed by `thrust_delay`
    v'       = R (c e3 - D(v_body)) - g e3

c is the collective thrust divided by the mass [m/s^2]. rate_i is an odd polynomial in the stick
(powers 1, 3, 5). thrust is a polynomial (powers 0 to 3) in u = (throttle + 1) / 2.
D_i(v) = linear_i v + quad_i |v| v.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

STICKS = ("throttle", "roll", "pitch", "yaw")
RATE_POWERS = (1, 3, 5)
THRUST_POWERS = (0, 1, 2, 3)


def radio_tables(deadzone: float = 0.1):
    """Stick curves of the virtual radio with the Radiomaster Pocket profile, as measured in
    Liftoff: linear throttle, a centre dead zone on the other sticks, roll inverted."""
    x = [-1.0, -deadzone, deadzone, 1.0]
    return [
        [[-1.0, 1.0], [-1.0, 1.0]],
        [x, [1.0, 0.0, 0.0, -1.0]],
        [x, [-1.0, 0.0, 0.0, 1.0]],
        [x, [-1.0, 0.0, 0.0, 1.0]],
    ]


@dataclass
class Model:
    """The stick curves are measured. The other defaults are a guess for a racing drone."""

    # For each stick: [commands, processed inputs], both increasing in command.
    tables: list = field(default_factory=radio_tables)
    command_delay: float = 0.03
    # For body x, y, z: coefficients of the stick polynomial [rad/s].
    rate: list = field(default_factory=lambda: [
        [-3.5, -5.0, -3.0],  # roll right is a negative rate about x (forward)
        [3.5, 5.0, 3.0],  # stick forward is a positive rate about y (left)
        [-3.5, -5.0, -3.0],  # yaw right is a negative rate about z (up)
    ])
    rate_tau: float = 0.03
    rate_delay: float = 0.01
    thrust: list = field(default_factory=lambda: [0.0, 10.0, 30.0, 0.0])
    thrust_tau: float = 0.05
    thrust_delay: float = 0.01
    drag_linear: list = field(default_factory=lambda: [0.2, 0.2, 0.2])
    drag_quad: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def stick(self, i: int, command):
        x, y = self.tables[i]
        return np.interp(command, x, y)

    def command(self, i: int, stick):
        """Command that gives this processed input (inverse of `stick`).

        At a deadzone the result is at the edge on the side of the request.
        """
        x, y = (np.asarray(a, float) for a in self.tables[i])
        if y[-1] < y[0]:
            x, y = x[::-1], y[::-1]
        # A very small slope makes flat parts invertible and keeps both of their edges.
        y = y + 1e-12 * np.arange(len(y))
        return np.interp(stick, y, x)

    def body_rate(self, axis: int, stick):
        s = np.asarray(stick, float)
        return sum(k * s**p for k, p in zip(self.rate[axis], RATE_POWERS, strict=True))

    def rate_stick(self, axis: int, rate):
        """Processed input that gives this body rate."""
        grid = np.linspace(-1.0, 1.0, 401)
        values = self.body_rate(axis, grid)
        if values[-1] < values[0]:
            grid, values = grid[::-1], values[::-1]
        return np.interp(rate, values, grid)

    def max_rate(self) -> np.ndarray:
        return np.array([abs(self.body_rate(i, 1.0)) for i in range(3)])

    def collective(self, stick):
        u = (np.asarray(stick, float) + 1.0) / 2.0
        return sum(k * u**p for k, p in zip(self.thrust, THRUST_POWERS, strict=True))

    def thrust_stick(self, c):
        lo, hi = sorted((self.stick(0, -1.0), self.stick(0, 1.0)))
        grid = np.linspace(lo, hi, 401)
        values = np.maximum.accumulate(self.collective(grid))
        keep = np.concatenate([[True], np.diff(values) > 1e-9])
        return np.interp(c, values[keep], grid[keep])

    def max_collective(self) -> float:
        return float(self.collective(max(self.stick(0, -1.0), self.stick(0, 1.0))))

    def drag(self, v_body: np.ndarray) -> np.ndarray:
        return np.array(self.drag_linear) * v_body + np.array(self.drag_quad) * v_body * np.abs(
            v_body
        )

    def total_delay(self) -> float:
        """Time from a command to half of the response of the body rate, for state prediction."""
        return self.command_delay + self.rate_delay

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path) -> "Model":
        return Model(**json.loads(Path(path).read_text()))
