"""Liftoff telemetry: configuration file, packet parser, UDP receiver and frame conversion.

Liftoff sends one UDP datagram for each frame when TelemetryConfiguration.json exists. The
datagram has no header: little-endian float32 values in the order of "StreamFormat". MotorRPM is
a uint8 count and then that many floats. Source: Steam community guide 3160488434.

Unity frame (left-handed): x right, y up, z forward. Attitude is a quaternion x y z w.
World frame of acro (right-handed): x forward, y left, z up, for the world and for the body.
"""

import json
import select
import shutil
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PORT = 9001
STREAM = ("Timestamp", "Position", "Attitude", "Velocity", "Gyro", "Input", "Battery", "MotorRPM")
SIZES = {"Timestamp": 1, "Position": 3, "Attitude": 4, "Velocity": 3, "Gyro": 3, "Input": 4,
         "Battery": 2}
CONFIG_NAME = "TelemetryConfiguration.json"
APP_ID = "410340"

# world = UNITY_TO_WORLD @ unity. An improper rotation: it also changes the handedness.
UNITY_TO_WORLD = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def config_dirs(home: Path | None = None) -> list[Path]:
    """Liftoff data folders that exist: the Proton prefix, then a native Linux install."""
    home = home or Path.home()
    tail = "LuGus Studios/Liftoff"
    candidates = [
        home / f".local/share/Steam/steamapps/compatdata/{APP_ID}/pfx/drive_c/users/steamuser"
        / "AppData/LocalLow" / tail,
        home / ".config/unity3d" / tail,
    ]
    return [c for c in candidates if c.is_dir()]


def write_config(folder: Path, port: int = PORT) -> Path:
    """Write the telemetry configuration. An existing different file goes to a numbered backup."""
    path = folder / CONFIG_NAME
    text = json.dumps({"EndPoint": f"127.0.0.1:{port}", "StreamFormat": list(STREAM)}, indent=2)
    if path.exists():
        if path.read_text() == text:
            return path
        n = 1
        while (backup := folder / f"{CONFIG_NAME}.bak{n}").exists():
            n += 1
        shutil.copy2(path, backup)
    path.write_text(text)
    return path


@dataclass
class Packet:
    """One datagram, in Liftoff units and frames."""

    timestamp: float
    position: np.ndarray
    attitude: np.ndarray  # x y z w
    velocity: np.ndarray
    gyro: np.ndarray  # deg/s: pitch, roll, yaw
    input: np.ndarray  # processed sticks: throttle, yaw, pitch, roll
    battery: np.ndarray  # charge fraction, voltage (0 if the drone has no battery model)
    rpm: np.ndarray


def parse(data: bytes, stream=STREAM) -> Packet:
    """Parse one datagram. Raises ValueError if the length does not agree with the stream."""
    values, off = {}, 0
    try:
        for name in stream:
            if name == "MotorRPM":
                count = data[off]
                off += 1
            else:
                count = SIZES[name]
            values[name] = np.array(struct.unpack_from(f"<{count}f", data, off), float)
            off += 4 * count
    except (struct.error, IndexError) as error:
        raise ValueError("telemetry datagram is too short") from error
    if off != len(data):
        raise ValueError(f"telemetry datagram has {len(data)} bytes, the stream needs {off}")
    empty = np.zeros(0)
    return Packet(
        float(values.get("Timestamp", [0.0])[0]),
        *(values.get(n, empty) for n in STREAM[1:]),
    )


def pack(packet: Packet) -> bytes:
    """Inverse of parse for the default stream (the stand-in simulator sends these)."""
    floats = np.concatenate([
        [packet.timestamp], packet.position, packet.attitude, packet.velocity, packet.gyro,
        packet.input, packet.battery,
    ])
    return (
        struct.pack(f"<{len(floats)}f", *floats)
        + struct.pack("<B", len(packet.rpm))
        + struct.pack(f"<{len(packet.rpm)}f", *packet.rpm)
    )


def quat_to_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = q_xyzw / np.linalg.norm(q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class State:
    """Vehicle state in the world frame. `rot` maps body to world."""

    t: float  # game time [s]
    p: np.ndarray
    v: np.ndarray
    rot: np.ndarray
    w: np.ndarray  # body rate [rad/s]
    sticks: np.ndarray  # processed input: throttle, roll, pitch, yaw


def to_state(packet: Packet) -> State:
    m = UNITY_TO_WORLD
    pitch, roll, yaw = np.radians(packet.gyro)
    throttle, yaw_in, pitch_in, roll_in = packet.input
    return State(
        t=packet.timestamp,
        p=m @ packet.position,
        v=m @ packet.velocity,
        rot=m @ quat_to_matrix(packet.attitude) @ m.T,
        # Signs of the gyro channels: sysid compares them with the attitude differences.
        w=np.array([-roll, pitch, -yaw]),
        sticks=np.array([throttle, roll_in, pitch_in, yaw_in]),
    )


class Receiver:
    """UDP receiver that returns the newest packet."""

    def __init__(self, port: int = PORT, host: str = "127.0.0.1"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.count = 0
        self.bad = 0

    def wait(self, timeout: float) -> tuple[float, bytes, Packet] | None:
        """(receive time, datagram, packet) of the newest datagram, or None after `timeout`."""
        end = time.monotonic() + timeout
        while True:
            newest = None
            while True:
                try:
                    data = self.sock.recv(65535)
                except BlockingIOError:
                    break
                try:
                    newest = (time.monotonic(), data, parse(data))
                    self.count += 1
                except ValueError:
                    self.bad += 1
            if newest is not None:
                return newest
            left = end - time.monotonic()
            if left <= 0:
                return None
            select.select([self.sock], [], [], left)

    def close(self) -> None:
        self.sock.close()
