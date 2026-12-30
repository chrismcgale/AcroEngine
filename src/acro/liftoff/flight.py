"""The control loop, its safety limits and the link to the game.

A link has read() -> (time, datagram, packet) or None, send(command), now() and close(). The
stand-in and the live link have the same four methods, thus the same loop flies both.
"""

import json
import subprocess
import time
from dataclasses import dataclass, replace

import numpy as np

from . import pilot as pilots
from .log import FlightLog
from .model import Model
from .pad import VirtualRadio
from .telemetry import PORT, Receiver, to_state

WINDOW_CLASS = "steam_app_410340"


def game_focused() -> bool:
    """True if the Liftoff window has the focus (Hyprland)."""
    try:
        out = subprocess.run(
            ["hyprctl", "activewindow", "-j"], capture_output=True, text=True, timeout=1
        ).stdout
        return json.loads(out).get("class") == WINDOW_CLASS
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class LiveLink:
    def __init__(self, port: int = PORT, radio: bool = True, focus: bool = True,
                 stale: float = 0.4):
        self.receiver = Receiver(port)
        self.radio = VirtualRadio() if radio else None
        self.focus = focus
        self.stale = stale
        self._checked, self._focused = 0.0, True

    def read(self):
        return self.receiver.wait(self.stale)

    def send(self, command) -> None:
        # After a signal the radio is already closed, and closed means zero throttle.
        if not self.radio.closed:
            self.radio.send(*command)

    def now(self) -> float:
        return time.monotonic()

    def focused(self) -> bool:
        if not self.focus:
            return True
        if time.monotonic() - self._checked > 0.2:
            self._checked, self._focused = time.monotonic(), game_focused()
        return self._focused

    def wait_for_start(self, timeout: float = 60.0, settle: float = 2.0) -> None:
        """Wait until the game has had the focus for `settle` seconds and reads zero throttle.

        The game reads a new radio as centred until a stick changes, and the drone arms only
        after it reads zero throttle. Thus the throttle moves by one step while this waits.
        """
        end, since, step = time.monotonic() + timeout, None, 0
        while time.monotonic() < end:
            if self.radio:
                step ^= 1
                self.send((-1.0 + step / 1000, 0.0, 0.0, 0.0))
            frame = self.read()
            ok = frame is not None and (not self.focus or game_focused())
            if ok and self.radio:
                ok = to_state(frame[2]).sticks[0] < -0.95
            since = (since or time.monotonic()) if ok else None
            if since and time.monotonic() - since > settle:
                return
        raise TimeoutError("no telemetry, no focus, or the game does not read zero throttle")

    def close(self) -> None:
        if self.radio:
            self.radio.close()
        self.receiver.close()


@dataclass
class Limits:
    radius: float = 12.0  # m from the launch point, horizontal
    height: float = 12.0  # m above the launch point
    speed: float = 10.0  # m/s
    tilt: float = 75.0  # deg, raised to the reference tilt plus a margin by `for_path`
    stick_error: float = 0.3  # processed input minus the expected value
    stick_time: float = 0.15  # s

    def for_reference_tilt(self, degrees: float, margin: float = 17.0) -> "Limits":
        """A path that needs a large tilt gets a tilt limit above it (at most 89 deg)."""
        return replace(self, tilt=min(89.0, max(self.tilt, degrees + margin)))


class Abort(Exception):
    pass


class Guard:
    """Stop the flight if it leaves the limits or if something else moves the sticks."""

    def __init__(self, limits: Limits, model: Model, start: np.ndarray, check_sticks: bool = True):
        self.limits, self.model, self.start = limits, model, start
        self.check_sticks = check_sticks
        self.sent = []
        self.wrong_since = None

    def record(self, now, command):
        self.sent.append((now, command))
        del self.sent[:-100]

    def __call__(self, now, state):
        lim = self.limits
        offset = state.p - self.start
        if not np.isfinite(np.concatenate([state.p, state.v, state.w])).all():
            raise Abort("telemetry is not finite")
        if np.hypot(*offset[:2]) > lim.radius:
            raise Abort(f"more than {lim.radius} m from the launch point")
        if offset[2] > lim.height:
            raise Abort(f"more than {lim.height} m above the launch point")
        if np.linalg.norm(state.v) > lim.speed:
            raise Abort(f"faster than {lim.speed} m/s")
        if state.rot[2, 2] < np.cos(np.radians(lim.tilt)):
            raise Abort(f"tilt more than {lim.tilt} deg")
        if not self.check_sticks:
            return
        # The command that the game must show now, one delay and one frame before.
        due = [c for t, c in self.sent if t <= now - self.model.command_delay - 0.02]
        if not due:
            return
        expected = np.array([self.model.stick(i, due[-1][i]) for i in range(4)])
        if np.abs(state.sticks - expected).max() > lim.stick_error:
            self.wrong_since = self.wrong_since or now
            if now - self.wrong_since > lim.stick_time:
                raise Abort("the sticks in the game do not agree with the commands")
        else:
            self.wrong_since = None


def fly(link, controller, model: Model, log: FlightLog, duration: float, limits=None,
        check_sticks: bool = True, convert=None) -> str:
    """Fly `controller(t, state) -> (c, w)` for `duration` seconds of game time.

    Returns "done" or the reason for the stop. The caller closes the link, which puts the
    throttle to zero.
    """
    convert = convert or (lambda c, w: pilots.sticks(model, c, w))
    frame = link.read()
    if frame is None:
        return "no telemetry"
    first = to_state(frame[2])
    guard = Guard(limits or Limits(), model, first.p, check_sticks)
    command, sent_at = None, np.nan
    last_t, last_change = first.t, link.now()
    try:
        while True:
            now, data, packet = frame
            log.add(now, data, packet, command, sent_at)
            state = to_state(packet)
            t = state.t - first.t
            if t < -1e-6:
                return "the game time went back (reset)"
            if state.t != last_t:
                last_t, last_change = state.t, now
            elif now - last_change > 0.3:
                return "the game time stopped (pause)"
            if t >= duration:
                return "done"
            if not getattr(link, "focused", lambda: True)():
                return "the Liftoff window lost the focus"
            guard(now, state)
            command = convert(*controller(t, state))
            sent_at = link.now()
            link.send(command)
            guard.record(sent_at, command)
            frame = link.read()
            if frame is None:
                return "telemetry lost"
    except Abort as stop:
        return str(stop)
    except KeyboardInterrupt:
        return "stopped by the user"
    finally:
        link.send((-1.0, 0.0, 0.0, 0.0))
