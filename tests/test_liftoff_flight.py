"""Pilots, safety limits and identification on the stand-in simulator."""

import time

import numpy as np
import pytest

from acro.liftoff import pilot
from acro.liftoff.excite import Excite
from acro.liftoff.flight import Limits, LiveLink, fly
from acro.liftoff.log import FlightLog, load
from acro.liftoff.model import Model
from acro.liftoff.path import Path
from acro.liftoff.standin import StandIn
from acro.liftoff.sysid import identify
from acro.liftoff.telemetry import to_state

YAW = 0.7


def truth() -> Model:
    """A vehicle that differs from the default model in each response."""
    return Model(
        command_delay=0.045,
        rate=[[-4.5, -2, -5], [4.0, 2.5, 4.0], [-2.5, -1, -1.5]], rate_tau=0.04, rate_delay=0.02,
        thrust=[0, 4, 42, 0], thrust_tau=0.08, thrust_delay=0.02,
        drag_linear=[0.3, 0.45, 0.1], drag_quad=[0.02, 0.03, 0.0],
    )


def flight(method, model, speed=3.0, noise=0.0, schedule=None, **kwargs):
    link = StandIn(truth(), yaw=YAW, noise=noise)
    first = to_state(link.read()[2])
    path = Path(first.p, YAW, speed=speed)
    log = FlightLog()
    options = {} if schedule is None else {"schedule": schedule}
    reason = fly(link, pilot.make(method, model, path, **options), model, log, path.duration,
                 Limits(speed=15.0, tilt=89.0), **kwargs)
    data = log.arrays()
    t = data["t"] - data["t"][0]
    err = np.array([np.linalg.norm(p - path(ti)[0]) for ti, p in zip(t, data["p"], strict=True)])
    return reason, float(np.sqrt(np.mean(err**2))), link


@pytest.fixture(scope="module")
def identified(tmp_path_factory):
    model = Model()
    link = StandIn(truth(), yaw=YAW)
    first = to_state(link.read()[2])
    excite = Excite(model, first.p, YAW)
    log = FlightLog(tmp_path_factory.mktemp("logs") / "excite.npz")
    reason = fly(link, lambda t, s: (excite(t, s), None), model, log, 250.0,
                 Limits(radius=80, height=40, speed=30), convert=lambda c, _: c)
    assert reason == "done" and excite.done
    return identify([load(log.save())], model)


def test_identification_recovers_the_stand_in(identified):
    model, report = identified
    true = truth()
    assert model.command_delay + model.rate_delay == pytest.approx(0.065, abs=0.011)
    assert model.rate_tau == pytest.approx(true.rate_tau, abs=0.006)
    assert model.thrust_tau == pytest.approx(true.thrust_tau, abs=0.011)
    stick = np.array([-0.5, -0.2, 0.2, 0.5])
    for axis in range(3):
        np.testing.assert_allclose(
            model.body_rate(axis, stick), true.body_rate(axis, stick), rtol=0.03, atol=0.02
        )
    used = np.array([-0.3, -0.15, 0.0])
    np.testing.assert_allclose(model.collective(used), true.collective(used), rtol=0.03)
    np.testing.assert_allclose(model.drag_linear[:2], true.drag_linear[:2], rtol=0.15)
    assert report["gyro_sign"] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("method", pilot.METHODS)
def test_pilot_tracks_with_the_identified_model(identified, method):
    reason, rms, _ = flight(method, identified[0])
    assert reason == "done" and rms < 0.05


@pytest.mark.parametrize("method", pilot.METHODS)
def test_pilot_survives_the_guessed_model_and_noise(method):
    reason, rms, _ = flight(method, Model(), noise=1.0)
    assert reason == "done" and rms < 0.6


def test_sweep_gives_the_stick_tables():
    from acro.liftoff.__main__ import sweep_commands

    link = StandIn(truth())
    base = Model(tables=[[[-1.0, 1.0], [-1.0, 1.0]]] * 4)
    log, command, sent_at = FlightLog(), None, np.nan
    for _, value in sweep_commands(amplitudes=(0.1, 0.5, 0.9)):
        log.add(*link.read(), cmd=command, cmd_time=sent_at)
        command, sent_at = value, link.now()
        link.send(command)
    model, report = identify([log.arrays()], base)
    assert "flight" in report  # the drone stayed on the ground
    assert model.command_delay == pytest.approx(truth().command_delay, abs=0.011)
    x = np.linspace(-0.9, 0.9, 19)
    for i in (1, 2, 3):
        np.testing.assert_allclose(model.stick(i, x), truth().stick(i, x), atol=0.05)


def test_command_table_inverse():
    model = Model()
    for i in range(1, 4):
        for value in (-0.8, -0.05, 0.05, 0.8):
            assert model.stick(i, model.command(i, value)) == pytest.approx(value, abs=1e-9)
        assert model.command(i, 0.0) == pytest.approx(0.0, abs=0.101)


def test_path_derivatives():
    path = Path(np.array([1.0, 2.0, 0.0]), YAW, speed=3.0)
    h = 1e-4
    for t in np.linspace(0.3, path.duration - 0.3, 40):
        p, v, a = path(t)
        np.testing.assert_allclose(v, (path(t + h)[0] - path(t - h)[0]) / (2 * h), atol=1e-4)
        np.testing.assert_allclose(a, (path(t + h)[1] - path(t - h)[1]) / (2 * h), atol=1e-2)
    np.testing.assert_allclose(path(path.duration)[1], 0.0, atol=1e-9)


class Broken(StandIn):
    """Stops the telemetry, or moves a stick that the program did not move."""

    def __init__(self, fault, **kwargs):
        super().__init__(truth(), **kwargs)
        self.fault, self.sent = fault, []

    def read(self):
        if self.fault == "lost" and self.time > 2.0:
            return None
        if self.fault == "pause" and self.time > 2.0:
            now, data, packet = self.last
            return now + (self.time - now), data, packet
        frame = super().read()
        self.last = frame
        return frame

    def send(self, command):
        self.sent.append(np.array(command, float))
        if self.fault == "takeover" and self.time > 2.0:
            command = np.array([-1.0, 1.0, 0.0, 0.0])
        super().send(command)
        if self.fault == "pause" and self.time > 2.0:
            self.time += 0.01


@pytest.mark.parametrize("fault, reason", [
    ("lost", "telemetry lost"), ("pause", "pause"), ("takeover", "do not agree"),
])
def test_loop_stops_with_zero_throttle(fault, reason):
    model = truth()
    link = Broken(fault)
    first = to_state(link.read()[2])
    path = Path(first.p, 0.0, kind="hover")
    result = fly(link, pilot.make("pd", model, path), model, FlightLog(), 8.0)
    assert reason in result
    np.testing.assert_array_equal(link.sent[-1], [-1, 0, 0, 0])


def test_start_waits_until_the_game_reads_zero_throttle():
    """A new radio reads as centred in the game until a stick value changes."""

    class Game(LiveLink):
        def __init__(self):
            self.stand_in, self.radio, self.focus = StandIn(truth()), object(), False
            self.sent = []

        def read(self):
            moved = len(set(self.sent)) > 1
            self.stand_in.commands = [(-1.0, np.array([-1.0 if moved else 0.0, 0, 0, 0]))]
            time.sleep(0.001)
            return self.stand_in.read()

        def send(self, command):
            self.sent.append(command[0])

    game = Game()
    game.wait_for_start(timeout=5.0, settle=0.05)
    assert to_state(game.read()[2]).sticks[0] < -0.95
    assert max(game.sent) <= -0.998


def test_scheduled_gains_at_a_large_tilt():
    """At 8 m/s the path needs about 70 deg of tilt. The hover regulator is much worse there."""
    _, hover, _ = flight("lqr", truth(), speed=8.0, schedule=False)
    reason, scheduled, _ = flight("lqr", truth(), speed=8.0)
    assert reason == "done" and scheduled < 0.6 * hover
