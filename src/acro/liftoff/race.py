"""A reference through the gates of a Liftoff track, from the telemetry state.

`load_track` reads the XML of a track: gate and arch positions, and the cones or ground lights
that mark the line. `Route` is a curve through these points with a speed limit from a lateral and a
longitudinal acceleration. It has the same interface as `path.Path`, thus each pilot can fly it. The
heading stays that of the launch. The camera does not look along the route.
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
    item: str = ""  # instanceID in the track file


@dataclass
class Track:
    gates: list
    marks: np.ndarray  # cone and ground light positions (world), (n, 3)


def load_track(file) -> Track:
    gates, marks = [], []
    for item in ET.parse(file).getroot().iter("TrackBlueprint"):
        name = item.findtext("itemID")
        position = item.find("position")
        p = UNITY_TO_WORLD @ np.array([float(position.findtext(a)) for a in "xyz"])
        if "Cone" in name or "TrackLight" in name:
            marks.append(p)
        elif "gate" in name.lower() or "Arch" in name:
            turn = np.radians(float(item.find("rotation").findtext("y")))  # about Unity up
            normal = UNITY_TO_WORLD @ np.array([np.sin(turn), 0.0, np.cos(turn)])
            gates.append(Gate(p, normal, item.findtext("instanceID") or ""))
    return Track(gates, np.array(marks))


def load_race(file, track: Track) -> list:
    """Gate indices of one lap in passage order, from the XML of a Liftoff race."""
    passes = {p.findtext("uniqueId"): p for p in ET.parse(file).getroot().iter(
        "RaceCheckpointPassage")}
    item = {g.item: i for i, g in enumerate(track.gates)}
    here = next(p for p in passes.values() if p.findtext("passageType") == "Start")
    order = []
    while here is not None and here.findtext("passageType") != "Finish":
        order.append(item[here.findtext("checkPointID")])
        after = [x.text for x in here.find("nextPassageIDs")]
        here = passes[after[0]] if after else None
    return order


def along_order(sequence: list, order: list) -> int:
    """How many steps of `sequence` follow the cyclic `order`."""
    after = {a: b for a, b in zip(order, order[1:] + order[:1], strict=True)}
    return sum(after[a] == b for a, b in zip(sequence, sequence[1:] + sequence[:1], strict=True))


def loop_order(points: np.ndarray, start: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Indices of the points in loop order, first ahead of `start` in the direction of `heading`.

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
    return np.array(order)


class Route:
    """Climb, hover, one lap from rest to rest through the start gate again, hover.

    The route follows the ground height of the points, `height` above it.
    """

    def __init__(self, track: Track, start: np.ndarray, yaw: float, speed: float = 3.0,
                 height: float = 1.5, lateral: float = 4.0, tangential: float = 3.0,
                 climb: float = 3.0, hold: float = 2.0, spacing: float = 2.0,
                 order: list | None = None, vertical: float = 3.0):
        self.start, self.yaw, self.speed = np.asarray(start, float), yaw, speed
        self.climb, self.hold, self.height = climb, hold, height
        gates = np.array([g.centre for g in track.gates])
        keep = [m for m in track.marks if np.linalg.norm((gates - m)[:, :2], axis=1).min() > 4.5]
        if order:  # drop the marks of the lead-in from the launch point to the start gate
            lead = (gates[order[0]] - self.start)[:2]
            u = [np.clip((m - self.start)[:2] @ lead / (lead @ lead), 0, 1) for m in keep]
            keep = [m for m, f in zip(keep, u, strict=True)
                    if f > 0.85 or np.linalg.norm((m - self.start)[:2] - f * lead) > 4.0]
        points = np.vstack([gates, keep])
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        loop = points[loop_order(points[:, :2], self.start[:2], heading)]
        is_gate = np.array([np.linalg.norm(gates - p, axis=1).min() < 0.1 for p in loop])
        first = int(np.flatnonzero(is_gate)[0])  # the start gate comes again at the end
        if order:  # the race gives the direction and the start gate
            def gate_of(q):
                return int(np.argmin(np.linalg.norm(gates - q, axis=1)))

            passed = [gate_of(q) for q in loop[is_gate]]
            if along_order(passed[::-1], order) > along_order(passed, order):
                loop, is_gate = loop[::-1], is_gate[::-1]
            first = next(int(i) for i in np.flatnonzero(is_gate) if gate_of(loop[i]) == order[0])
            loop, is_gate = np.roll(loop, -first, axis=0), np.roll(is_gate, -first)
            first = 0
        loop = np.vstack([loop, loop[first : first + 3]])
        is_gate = np.concatenate([is_gate, is_gate[first : first + 3]])
        # Thin out the points, but keep each gate.
        chosen, kept_gate = [self.start], [False]
        for p, gate in zip(loop, is_gate, strict=True):
            near = np.linalg.norm((p - chosen[-1])[:2]) < spacing
            if gate and near and not kept_gate[-1] and len(chosen) > 1:
                chosen.pop()
                kept_gate.pop()
                near = False
            if gate or not near:
                chosen.append(p)
                kept_gate.append(bool(gate))
        chosen = np.array(chosen)
        steps = np.linalg.norm(np.diff(chosen[:, :2], axis=0), axis=1)
        chord = np.concatenate([[0.0], np.cumsum(steps)])
        curve = CubicSpline(chord, chosen, bc_type="natural")

        ds = 0.1
        lap = chord[-1]
        # The spline parameter is not the arc length. Map the arc length to the parameter.
        u = np.linspace(0.0, lap, int(lap / 0.02) + 1)
        arc = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(curve(u)[:, :2], axis=0), axis=1))])
        s = np.arange(0.0, arc[-1], ds)
        at = np.interp(s, arc, u)
        d1, d2 = curve(at, 1), curve(at, 2)
        norm = np.linalg.norm(d1[:, :2], axis=1)
        curvature = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / norm**3
        limit = np.minimum(speed, np.sqrt(lateral / np.maximum(curvature, 1e-6)))
        # The ground heights are rough: smooth the height over 8 m. Crests and dips then get
        # their own limit for the vertical acceleration.
        half = int(4.0 / ds)
        hann = np.hanning(2 * half + 1)
        rise = np.convolve(np.pad(curve(at)[:, 2], half, mode="edge"), hann / hann.sum(), "valid")
        bend = np.gradient(np.gradient(rise, ds), ds)
        limit = np.minimum(limit, np.sqrt(vertical / np.maximum(np.abs(bend), 1e-6)))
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
        xyz = curve(np.interp(along, s, at))
        xyz[:, 2] = CubicSpline(s, rise)(along)  # smooth, for the derivatives
        self.grid, self.xyz = grid, xyz
        self.v_xyz = np.gradient(xyz, grid, axis=0)
        self.a_xyz = np.gradient(self.v_xyz, grid, axis=0)
        self.duration = climb + 2 * hold + self.lap_time

    def __call__(self, t: float):
        """Position, velocity and acceleration at the time t."""
        p, v, a = self.start.copy(), np.zeros(3), np.zeros(3)
        s, ds, dds = quintic(t / self.climb)
        p[2] += self.height * s
        v[2] = self.height * ds / self.climb
        a[2] = self.height * dds / self.climb**2
        tau = t - self.climb - self.hold
        if tau > 0:
            tau = min(tau, self.lap_time)
            for i in range(3):
                p[i] = np.interp(tau, self.grid, self.xyz[:, i])
                if tau < self.lap_time:
                    v[i] = np.interp(tau, self.grid, self.v_xyz[:, i])
                    a[i] = np.interp(tau, self.grid, self.a_xyz[:, i])
            p[2] += self.height
        return p, v, a


def passages(track: Track, times: np.ndarray, p: np.ndarray, half_width: float, top: float):
    """Gate passages of a flown path: (time, gate index, sideways offset, height above its base)."""
    found = []
    for k, gate in enumerate(track.gates):
        d = (p - gate.centre) @ gate.normal
        for i in np.flatnonzero(np.signbit(d[1:]) != np.signbit(d[:-1])):
            u = d[i] / (d[i] - d[i + 1])
            at = p[i] + u * (p[i + 1] - p[i])
            side = abs((at - gate.centre)[0] * gate.normal[1] - (at - gate.centre)[1]
                       * gate.normal[0])
            height = at[2] - gate.centre[2]
            if side <= half_width and 0.0 < height <= top:
                found.append((float(times[i]), k, float(side), float(height)))
    return sorted(found)
