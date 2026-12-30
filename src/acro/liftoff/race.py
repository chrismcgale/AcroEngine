"""A reference through the gates of a Liftoff track, from the telemetry state.

`load_track` reads the XML of a track: gate positions and the cones that mark the line. `Route` is a
closed curve through these points with a speed limit from a lateral and a longitudinal
acceleration. It has the same interface as `path.Path`, thus each pilot can fly it. The heading
stays that of the launch. The camera does not look along the route.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .path import quintic
from .telemetry import UNITY_TO_WORLD


@dataclass
class Gate:
    centre: np.ndarray  # on the ground (world)
    normal: np.ndarray  # horizontal unit vector, sign not defined


@dataclass
class Track:
    gates: list
    marks: np.ndarray  # cone positions (world), (n, 3)


def load_track(file) -> Track:
    gates, marks = [], []
    for item in ET.parse(file).getroot().iter("TrackBlueprint"):
        name = item.findtext("itemID")
        position = item.find("position")
        p = UNITY_TO_WORLD @ np.array([float(position.findtext(a)) for a in "xyz"])
        if "Cone" in name:
            marks.append(p)
        elif "gate" in name.lower():
            turn = np.radians(float(item.find("rotation").findtext("y")))  # about Unity up
            normal = UNITY_TO_WORLD @ np.array([np.sin(turn), 0.0, np.cos(turn)])
            gates.append(Gate(p, normal))
    return Track(gates, np.array(marks))


def loop_order(points: np.ndarray, start: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Order points along a loop, first ahead of `start` in the direction of `heading`.

    Each step goes to the near point that needs the smallest turn (distance with a penalty).
    """
    left = list(range(len(points)))
    here, direction = np.asarray(start, float), np.asarray(heading, float)
    order = []
    while left:
        def cost(i, here=here, direction=direction):
            step = points[i] - here
            length = np.linalg.norm(step)
            turn = 1 - step @ direction / max(length, 1e-9)  # 0 ahead, 2 behind
            return length * (1 + 2 * turn)

        i = min(left, key=cost)
        step = points[i] - here
        direction = step / max(np.linalg.norm(step), 1e-9)
        here = points[i]
        order.append(i)
        left.remove(i)
    return points[order]


class Route:
    """Climb, hover, `laps` of the loop from rest to rest, hover."""

    def __init__(self, track: Track, start: np.ndarray, yaw: float, speed: float = 3.0,
                 height: float = 1.5, lateral: float = 4.0, tangential: float = 3.0,
                 laps: int = 1, climb: float = 3.0, hold: float = 2.0, spacing: float = 2.0):
        self.start, self.yaw, self.speed = np.asarray(start, float), yaw, speed
        self.climb, self.hold, self.laps, self.height = climb, hold, laps, height
        gates = np.array([g.centre for g in track.gates])
        keep = [m for m in track.marks if np.linalg.norm((gates - m)[:, :2], axis=1).min() > 3.0]
        points = np.vstack([gates, keep])[:, :2]
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        loop = loop_order(points, self.start[:2], heading)
        # Thin out the points, but keep each gate.
        chosen = [self.start[:2]]
        for p in loop:
            is_gate = np.linalg.norm(gates[:, :2] - p, axis=1).min() < 0.1
            if is_gate and np.linalg.norm(p - chosen[-1]) < spacing:
                chosen.pop()
            if is_gate or np.linalg.norm(p - chosen[-1]) >= spacing:
                chosen.append(p)
        if np.linalg.norm(chosen[-1] - chosen[0]) < spacing:
            chosen.pop()
        chosen = np.array(chosen + [chosen[0]])
        chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(chosen, axis=0), axis=1))])
        curve = CubicSpline(chord, chosen, bc_type="periodic")

        ds = 0.1
        lap = chord[-1]
        s = np.arange(0.0, laps * lap + ds, ds)
        d1, d2 = curve(s % lap, 1), curve(s % lap, 2)
        norm = np.linalg.norm(d1, axis=1)
        curvature = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / norm**3
        limit = np.minimum(speed, np.sqrt(lateral / np.maximum(curvature, 1e-6)))
        limit[[0, -1]] = 0.3  # nearly at rest at both ends
        square = limit**2
        for i in range(1, len(s)):
            square[i] = min(square[i], square[i - 1] + 2 * tangential * ds)
        for i in range(len(s) - 2, -1, -1):
            square[i] = min(square[i], square[i + 1] + 2 * tangential * ds)
        v = np.sqrt(square)
        time = np.concatenate([[0.0], np.cumsum(2 * ds / (v[1:] + v[:-1]))])
        self.lap_time = float(time[-1])
        # Sample on a time grid and smooth the speed corners over 0.3 s.
        grid = np.arange(0.0, self.lap_time + 0.01, 0.01)
        along = np.interp(grid, time, s)
        window = np.ones(31) / 31
        along = np.convolve(np.pad(along, 15, mode="edge"), window, mode="valid")
        xy = curve(along % lap)
        self.grid, self.xy = grid, xy
        self.v_xy = np.gradient(xy, grid, axis=0)
        self.a_xy = np.gradient(self.v_xy, grid, axis=0)
        self.duration = climb + 2 * hold + self.lap_time

    def __call__(self, t: float):
        """Position, velocity and acceleration at the time t."""
        p, v, a = np.zeros(3), np.zeros(3), np.zeros(3)
        s, ds, dds = quintic(t / self.climb)
        rise = self.height - 0.0
        p[2] = rise * s
        v[2] = rise * ds / self.climb
        a[2] = rise * dds / self.climb**2
        p[:2] = self.start[:2]
        tau = t - self.climb - self.hold
        if tau > 0:
            tau = min(tau, self.lap_time)
            for i in range(2):
                p[i] = np.interp(tau, self.grid, self.xy[:, i])
                if tau < self.lap_time:
                    v[i] = np.interp(tau, self.grid, self.v_xy[:, i])
                    a[i] = np.interp(tau, self.grid, self.a_xy[:, i])
        p[2] += self.start[2]
        return p, v, a


def passages(track: Track, times: np.ndarray, p: np.ndarray, ground: float, half_width: float,
             top: float):
    """Gate passages of a flown path: (time, gate index, sideways offset, height)."""
    found = []
    for k, gate in enumerate(track.gates):
        d = (p - gate.centre) @ gate.normal
        for i in np.flatnonzero(np.signbit(d[1:]) != np.signbit(d[:-1])):
            u = d[i] / (d[i] - d[i + 1])
            at = p[i] + u * (p[i + 1] - p[i])
            side = abs((at - gate.centre)[0] * gate.normal[1] - (at - gate.centre)[1]
                       * gate.normal[0])
            height = at[2] - ground
            if side <= half_width and 0.0 < height <= top:
                found.append((float(times[i]), k, float(side), float(height)))
    return sorted(found)
