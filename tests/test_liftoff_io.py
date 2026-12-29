"""Telemetry parser, frame conversion, configuration file and virtual radio safety."""

import json
import os
import signal
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from acro.liftoff import telemetry
from acro.liftoff.pad import SAFE, VirtualRadio


def datagram(position=(1, 2, 3), attitude=(0, 0, 0, 1), velocity=(4, 5, 6), gyro=(90, 0, 0),
             sticks=(-1, 0.1, 0.2, 0.3)):
    """A datagram built from the published layout, independent of telemetry.pack."""
    floats = [12.5, *position, *attitude, *velocity, *gyro, *sticks, 16.2, 0.9]
    return struct.pack(f"<{len(floats)}f", *floats) + struct.pack("<B4f", 4, 1, 2, 3, 4)


def test_parse_layout():
    packet = telemetry.parse(datagram())
    assert packet.timestamp == 12.5
    np.testing.assert_allclose(packet.position, [1, 2, 3])
    np.testing.assert_allclose(packet.rpm, [1, 2, 3, 4])
    assert telemetry.pack(packet) == datagram()


@pytest.mark.parametrize("data", [datagram()[:-1], datagram() + b"\0", b""])
def test_parse_rejects_wrong_length(data):
    with pytest.raises(ValueError):
        telemetry.parse(data)


def test_frames_by_hand():
    state = telemetry.to_state(telemetry.parse(datagram()))
    # Unity (right 1, up 2, forward 3) is world (forward 3, left -1, up 2).
    np.testing.assert_allclose(state.p, [3, -1, 2])
    np.testing.assert_allclose(state.v, [6, -4, 5])
    np.testing.assert_allclose(state.rot, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(state.sticks, [-1, 0.3, 0.2, 0.1], rtol=1e-6)


@pytest.mark.parametrize(
    "axis, angle, column, expected",
    [
        # Unity yaw: a positive angle about up turns the nose to the right.
        (1, 90, 0, [0, -1, 0]),
        # Unity pitch: a positive angle about right puts the nose down.
        (0, 90, 0, [0, 0, -1]),
        # Unity roll: a positive angle about forward puts the right side up.
        (2, 90, 1, [0, 0, -1]),
    ],
)
def test_attitude_direction(axis, angle, column, expected):
    q = [0.0, 0.0, 0.0, np.cos(np.radians(angle) / 2)]
    q[axis] = np.sin(np.radians(angle) / 2)
    state = telemetry.to_state(telemetry.parse(datagram(attitude=q)))
    np.testing.assert_allclose(state.rot[:, column], expected, atol=1e-6)


def test_config_keeps_a_backup(tmp_path):
    path = tmp_path / telemetry.CONFIG_NAME
    path.write_text("old")
    telemetry.write_config(tmp_path)
    assert (tmp_path / f"{telemetry.CONFIG_NAME}.bak1").read_text() == "old"
    assert json.loads(path.read_text())["StreamFormat"] == list(telemetry.STREAM)
    telemetry.write_config(tmp_path)  # same text: no second backup
    assert not (tmp_path / f"{telemetry.CONFIG_NAME}.bak2").exists()


def test_receiver_gets_the_newest_datagram():
    import socket

    receiver = telemetry.Receiver(port=0)
    port = receiver.sock.getsockname()[1]
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for x in (1, 2):
        sender.sendto(datagram(position=(x, 0, 0)), ("127.0.0.1", port))
    time.sleep(0.05)
    assert receiver.wait(1.0)[2].position[0] == 2
    assert receiver.wait(0.05) is None
    receiver.close()
    sender.close()


class Device:
    def __init__(self):
        self.writes, self.closed = [], False

    def write(self, values):
        assert not self.closed
        self.writes.append(dict(values))

    def close(self):
        self.closed = True


def test_radio_starts_and_ends_safe():
    device = Device()
    with VirtualRadio(device) as radio:
        radio.send(throttle=0.5, roll=2.0)
        assert device.writes[-1]["roll"] == 1.0
    assert device.writes[0] == SAFE and device.writes[-1] == SAFE and device.closed


def test_radio_is_safe_after_an_error():
    device = Device()
    with pytest.raises(KeyError), VirtualRadio(device) as radio:
        radio.send(throttle=0.5)
        raise KeyError
    assert device.writes[-1] == SAFE and device.closed


def test_radio_rejects_nan():
    device = Device()
    with VirtualRadio(device) as radio:
        radio.send(throttle=0.5)
        with pytest.raises(ValueError):
            radio.send(throttle=float("nan"))
        assert device.writes[-1] == SAFE


def test_deadman():
    device = Device()
    with VirtualRadio(device, deadman=0.05) as radio:
        radio.send(throttle=0.5)
        time.sleep(0.2)
        assert device.writes[-1] == SAFE


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_radio_is_safe_on_a_signal(number):
    device = Device()
    before = signal.getsignal(number)
    radio = VirtualRadio(device)
    radio.send(throttle=0.5)
    with pytest.raises(SystemExit):
        os.kill(os.getpid(), number)
        time.sleep(1.0)
    assert device.writes[-1] == SAFE and device.closed
    assert signal.getsignal(number) == before


def test_recorded_packet():
    """One datagram from Liftoff (The Drawing Board, during a figure-eight at 5 m/s)."""
    data = (Path(__file__).parent / "data" / "liftoff_packet.bin").read_bytes()
    packet = telemetry.parse(data)
    assert len(data) == 97 and packet.timestamp == pytest.approx(12.92, abs=1e-3)
    assert np.linalg.norm(packet.attitude) == pytest.approx(1.0, abs=1e-3)
    state = telemetry.to_state(packet)
    np.testing.assert_allclose(state.p, [0.902, -0.847, 4.124], atol=1e-3)
    np.testing.assert_allclose(state.v, [-3.321, 2.978, -0.507], atol=1e-3)
    np.testing.assert_allclose(state.rot[:, 2], [-0.151, 0.455, 0.878], atol=1e-3)
