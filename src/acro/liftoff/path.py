"""Reference for a flight from the launch point: climb, hover, track, hover.

The track is the figure-eight of the simulation study, scaled, at `height` above the launch point
and turned to the launch heading.
"""

from dataclasses import dataclass

import numpy as np

from .. import reference


def quintic(u):
    """Step from 0 to 1 with zero velocity and acceleration at both ends, and its derivatives."""
    u = np.clip(u, 0.0, 1.0)
    return (
        u**3 * (10 - 15 * u + 6 * u**2),
        30 * u**2 * (1 - u) ** 2,
        60 * u * (1 - u) * (1 - 2 * u),
    )


@dataclass
class Path:
    start: np.ndarray  # launch point (world)
    yaw: float  # launch heading [rad]
    kind: str = "eight"  # "hover" or "eight"
    height: float = 3.0  # m above the launch point
    speed: float = 2.0  # peak speed on the track [m/s]
    scale: float = 1.0  # of the 6 m by 3 m track
    climb: float = 4.0  # s
    hold: float = 3.0  # s
    laps: int = 1

    def __post_init__(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.rate = reference.rate_for_speed(self.speed / self.scale)
        self.lap_time = (
            reference.RAMP + 2 * np.pi * self.laps / self.rate if self.kind == "eight" else 0.0
        )
        self.duration = self.climb + 2 * self.hold + self.lap_time

    def __call__(self, t: float):
        """Position, velocity and acceleration at the time t."""
        p, v, a = np.zeros(3), np.zeros(3), np.zeros(3)
        s, ds, dds = quintic(t / self.climb)
        p[2] = self.height * s
        v[2] = self.height * ds / self.climb
        a[2] = self.height * dds / self.climb**2
        tau = t - self.climb - self.hold
        if self.kind == "eight" and tau > 0:
            # The phase starts at rest. After the laps, a mirrored ramp stops it again.
            end = 2 * np.pi * self.laps / self.rate + reference.RAMP
            d = self._eight(min(tau, end), end)
            p = d[0] - np.array([0.0, 0.0, reference.HEIGHT])
            p = p * self.scale + np.array([0.0, 0.0, self.height])
            v, a = d[1] * self.scale, d[2] * self.scale
        return self.start + self.turn @ p, self.turn @ v, self.turn @ a

    def _eight(self, tau: float, end: float):
        ramp = reference.RAMP
        if tau < end - ramp:
            return reference.derivatives(np.array([tau]), self.rate)[:3, 0]
        # theta(tau) = theta_end - theta(end - tau): the start ramp in reverse.
        th, d1, d2, _ = reference.phase(np.array([end - tau]), self.rate)[:, 0]
        theta = 2 * np.pi * self.laps - th
        p, q1, q2, _ = reference.path(np.array([theta]))[:, 0]
        return np.stack([p, q1 * d1, q2 * d1**2 - q1 * d2])
