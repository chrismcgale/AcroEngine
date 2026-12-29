"""Virtual radio controller through uinput.

The device copies the identity and axis order of a Radiomaster Pocket in joystick mode, so that
Liftoff can use a controller profile that already exists for that radio. Sticks are in [-1, 1].
Throttle -1 is zero throttle.

Safety: throttle goes to -1 and the sticks to the centre on every exit path (context manager,
atexit, SIGINT, SIGTERM, SIGHUP) and if no new command arrives for `deadman` seconds. If the
process is killed, the kernel removes the device.
"""

import atexit
import signal
import threading
import time

AXES = ("roll", "pitch", "throttle", "yaw")  # AETR: ABS_X, ABS_Y, ABS_Z, ABS_RX
LIMIT = 2047
SAFE = {"throttle": -1.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
NAME = "Radiomaster Pocket Joystick"
VENDOR, PRODUCT = 0x1209, 0x4F54


class UInputDevice:
    """The kernel device. Needs write access to /dev/uinput."""

    def __init__(self):
        from evdev import AbsInfo, UInput, ecodes

        codes = [ecodes.ABS_X, ecodes.ABS_Y, ecodes.ABS_Z, ecodes.ABS_RX]
        self.codes = dict(zip(AXES, codes, strict=True))
        info = AbsInfo(value=0, min=-LIMIT, max=LIMIT, fuzz=0, flat=0, resolution=0)
        events = {
            ecodes.EV_ABS: [(c, info) for c in codes],
            # A button makes the kernel and SDL classify the device as a joystick.
            ecodes.EV_KEY: [ecodes.BTN_TRIGGER, ecodes.BTN_THUMB],
        }
        self.ecodes = ecodes
        self.ui = UInput(events, name=NAME, vendor=VENDOR, product=PRODUCT, bustype=0x03)

    def write(self, values: dict[str, float]) -> None:
        for axis, value in values.items():
            self.ui.write(self.ecodes.EV_ABS, self.codes[axis], int(round(value * LIMIT)))
        self.ui.syn()

    def close(self) -> None:
        self.ui.close()


class VirtualRadio:
    def __init__(self, device=None, deadman: float = 0.2):
        self.device = device or UInputDevice()
        self.deadman = deadman
        self.lock = threading.RLock()
        self.values = dict(SAFE)
        self.last = None  # time of the last command, None while the radio is safe
        self.closed = False
        self._handlers = {}
        with self.lock:
            self.device.write(SAFE)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        atexit.register(self.close)
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                self._handlers[number] = signal.signal(number, self._on_signal)

    def send(self, throttle=-1.0, roll=0.0, pitch=0.0, yaw=0.0) -> dict[str, float]:
        values = {"throttle": throttle, "roll": roll, "pitch": pitch, "yaw": yaw}
        for axis, value in values.items():
            if not -1e9 < value < 1e9:  # also rejects NaN
                self.neutral()
                raise ValueError(f"{axis} command is not finite")
            values[axis] = min(1.0, max(-1.0, float(value)))
        with self.lock:
            if self.closed:
                raise RuntimeError("the virtual radio is closed")
            self.values = values
            self.last = time.monotonic()
            self.device.write(values)
        return values

    def neutral(self) -> None:
        with self.lock:
            if not self.closed:
                self.values = dict(SAFE)
                self.last = None
                self.device.write(SAFE)

    def _watch(self) -> None:
        while not self.stop.wait(self.deadman / 4):
            with self.lock:
                if self.last is not None and time.monotonic() - self.last > self.deadman:
                    self.neutral()

    def _on_signal(self, number, frame) -> None:
        self.close()
        raise SystemExit(128 + number)

    def close(self, hold: float = 0.3) -> None:
        """Zero throttle, wait so that the game reads it, then remove the device."""
        with self.lock:
            if self.closed:
                return
            self.neutral()
        time.sleep(hold)
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.stop.set()
        self.device.close()
        for number, handler in self._handlers.items():
            signal.signal(number, handler)
        atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
