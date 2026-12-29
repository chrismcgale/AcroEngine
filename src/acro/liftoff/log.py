"""Flight log: one row for each telemetry packet, with the command that was active.

A log is a .npz file with one array for each column of COLUMNS, plus the raw datagrams.
`recv` is CLOCK_MONOTONIC and `wall` is the Unix time of the same row, thus video frames with
either clock can be aligned. `t` is the game time.
`cmd_*` is NaN when the program did not command the drone (manual flight).
"""

import time
from pathlib import Path

import numpy as np

from .telemetry import Packet, to_state

COLUMNS = ("recv", "wall", "cmd_time", "cmd", "t", "p", "v", "rot", "w", "sticks")


class FlightLog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.rows = {name: [] for name in COLUMNS}
        self.raw = []

    def add(self, recv: float, data: bytes, packet: Packet, cmd=None, cmd_time=np.nan) -> None:
        """`cmd` = (throttle, roll, pitch, yaw) that was last sent, at `cmd_time`."""
        s = to_state(packet)
        cmd = np.full(4, np.nan) if cmd is None else np.asarray(cmd, float)
        wall = time.time() - (time.monotonic() - recv)
        row = (recv, wall, cmd_time, cmd, s.t, s.p, s.v, s.rot, s.w, s.sticks)
        for name, value in zip(COLUMNS, row, strict=True):
            self.rows[name].append(value)
        self.raw.append(data)

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: np.array(values) for name, values in self.rows.items()}

    def save(self) -> Path | None:
        if self.path is None or not self.raw:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lengths = np.array([len(r) for r in self.raw])
        raw = np.frombuffer(b"".join(self.raw), np.uint8)
        np.savez_compressed(self.path, raw=raw, lengths=lengths, **self.arrays())
        return self.path


def load(path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: data[name] for name in COLUMNS if name in data}
