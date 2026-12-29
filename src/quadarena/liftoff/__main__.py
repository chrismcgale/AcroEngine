"""Command line: python -m quadarena.liftoff <command>. See the README section "Liftoff"."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import pilot as pilots
from .excite import Excite
from .flight import Limits, LiveLink, fly
from .log import FlightLog, load
from .model import STICKS, Model
from .path import Path as TrackPath
from .standin import StandIn, radio_tables
from .sysid import identify
from .telemetry import PORT, config_dirs, to_state, write_config

OUT = Path("out/liftoff")


def log_path(name: str) -> Path:
    return OUT / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.npz"


def load_model(path) -> Model:
    return Model.load(path) if path else Model()


def setup(args):
    folders = [Path(args.folder)] if args.folder else config_dirs()
    if not folders:
        sys.exit("no Liftoff data folder found; start Liftoff once, or give --folder")
    for folder in folders:
        print("wrote", write_config(folder))


def listen(args):
    link = LiveLink(args.port, radio=False, focus=False, stale=1.0)
    log = FlightLog(args.out)
    end, shown = time.monotonic() + args.seconds, 0.0
    try:
        while time.monotonic() < end:
            frame = link.read()
            if frame is None:
                print("no telemetry (start a flight and reset the drone one time)")
                continue
            now, data, packet = frame
            log.add(now, data, packet)
            if now - shown > args.every:
                shown = now
                s = to_state(packet)
                print(
                    f"t {s.t:8.2f}  p {np.round(s.p, 2)}  v {np.round(s.v, 2)}  "
                    f"up {np.round(s.rot[:, 2], 2)}  sticks(trpy) {np.round(s.sticks, 3)}  "
                    f"bytes {len(data)}"
                )
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print(f"{link.receiver.count} packets, {link.receiver.bad} bad")
        if log.save():
            print("saved", log.path)


def sweep_commands(rate_hz: float = 100.0):
    """Slow moves of one stick at a time. The throttle stays at zero for roll, pitch and yaw,
    and goes only to -0.6 in its own move."""
    steps = np.concatenate([np.linspace(0, 1, 21), np.linspace(1, -1, 41), np.linspace(-1, 0, 21)])
    hold = int(0.12 * rate_hz)
    safe = np.array([-1.0, 0.0, 0.0, 0.0])
    for axis in (1, 2, 3, 0):
        values = -1.0 + 0.4 * np.abs(steps) if axis == 0 else steps
        for value in values:
            command = safe.copy()
            command[axis] = value
            for _ in range(hold):
                yield axis, command
        for _ in range(int(0.5 * rate_hz)):
            yield axis, safe


def sweep(args):
    """Stick sweeps for the binding check and the stick tables. The drone stays on the ground."""
    link = LiveLink(args.port, radio=True, focus=not args.no_focus, stale=0.5)
    log = FlightLog(args.out or log_path("sweep"))
    seen = {}
    try:
        print("click into the Liftoff window; the sweep starts when it has the focus")
        link.wait_for_start()
        command, sent_at, axis_now = None, np.nan, None
        for axis, value in sweep_commands():
            frame = link.read()
            if frame is None or not link.focused():
                print("stop: telemetry lost or focus lost")
                break
            log.add(*frame, cmd=command, cmd_time=sent_at)
            state = to_state(frame[2])
            if axis != axis_now:
                axis_now = axis
                print("moving", STICKS[axis])
            seen.setdefault(axis, []).append(state.sticks)
            command, sent_at = value, time.monotonic()
            link.send(command)
    except KeyboardInterrupt:
        print("stopped by the user")
    finally:
        link.close()
        for axis, rows in seen.items():
            span = np.ptp(np.array(rows), axis=0)
            moved = STICKS[int(np.argmax(span))] if span.max() > 0.1 else "nothing"
            print(f"virtual {STICKS[axis]:8s} -> game input that moved: {moved:8s} "
                  f"(spans {np.round(span, 2)})")
        if log.save():
            print("saved", log.path)


def run(args, standin: bool):
    model = load_model(args.model)
    log = FlightLog(args.out or log_path(("sim-" if standin else "") + args.pilot))
    if standin:
        truth = load_model(args.truth) if args.truth else Model(tables=radio_tables())
        if not args.model:
            model = truth
        link = StandIn(truth)
    else:
        link = LiveLink(args.port, radio=True, focus=not args.no_focus)
    try:
        if not standin:
            print("click into the Liftoff window; the flight starts when it has the focus")
            link.wait_for_start()
        first = to_state(link.read()[2])
        yaw = pilots.yaw_of(first.rot)
        limits = Limits(radius=args.radius, height=args.ceiling, speed=args.max_speed)
        convert = None
        if args.pilot == "excite":
            controller = Excite(model, first.p, yaw, height=args.height)
            duration = args.seconds or 150.0
            convert = lambda commands, _: commands  # noqa: E731

            def command(t, s):
                return controller(t, s), None
        else:
            track = TrackPath(first.p, yaw, kind=args.traj, height=args.height, speed=args.speed,
                              scale=args.scale, laps=args.laps)
            command = pilots.make(args.pilot, model, track)
            duration = args.seconds or track.duration
        reason = fly(link, command, model, log, duration, limits, convert=convert)
        print("end:", reason)
    finally:
        link.close()
        if log.save():
            print("saved", log.path)
    if args.pilot != "excite" and log.raw:
        report_error(log.arrays(), track)


def report_error(data, track):
    t = data["t"] - data["t"][0]
    err = np.array([np.linalg.norm(p - track(ti)[0]) for ti, p in zip(t, data["p"], strict=True)])
    tracking = t > track.climb + track.hold
    for name, mask in (("whole flight", t >= 0), ("track", tracking)):
        if mask.any():
            print(f"{name}: RMS position error {np.sqrt(np.mean(err[mask] ** 2)):.3f} m, "
                  f"largest {err[mask].max():.3f} m over {t[mask].max() - t[mask].min():.1f} s")


def fit(args):
    base = load_model(args.base)
    model, report = identify([load(p) for p in args.logs], base)
    model.save(args.output)
    print(json.dumps(report, indent=2))
    print("saved", args.output)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m quadarena.liftoff", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("setup", help="write TelemetryConfiguration.json")
    s.add_argument("--folder")
    s.set_defaults(func=setup)

    s = sub.add_parser("listen", help="show and record telemetry; sends nothing")
    s.add_argument("--seconds", type=float, default=30.0)
    s.add_argument("--every", type=float, default=0.5)
    s.add_argument("--out", type=Path)
    s.set_defaults(func=listen)

    s = sub.add_parser("sweep", help="SENDS INPUT: stick sweeps with zero throttle")
    s.add_argument("--out", type=Path)
    s.add_argument("--no-focus", action="store_true")
    s.set_defaults(func=sweep)

    for name, standin in (("fly", False), ("sim", True)):
        s = sub.add_parser(name, help="stand-in flight" if standin else "SENDS INPUT: fly")
        s.add_argument("--pilot", choices=(*pilots.METHODS, "excite"), default="pd")
        s.add_argument("--model", help="identified model (json)")
        s.add_argument("--traj", choices=("hover", "eight"), default="hover")
        s.add_argument("--height", type=float, default=3.0)
        s.add_argument("--speed", type=float, default=2.0)
        s.add_argument("--scale", type=float, default=1.0)
        s.add_argument("--laps", type=int, default=1)
        s.add_argument("--seconds", type=float)
        s.add_argument("--radius", type=float, default=12.0)
        s.add_argument("--ceiling", type=float, default=12.0)
        s.add_argument("--max-speed", type=float, default=10.0)
        s.add_argument("--out", type=Path)
        if standin:
            s.add_argument("--truth", help="model of the stand-in (json)")
        else:
            s.add_argument("--no-focus", action="store_true")
        s.set_defaults(func=lambda a, st=standin: run(a, st))

    s = sub.add_parser("fit", help="identify a model from logs")
    s.add_argument("logs", nargs="+")
    s.add_argument("-o", "--output", default=str(OUT / "model.json"))
    s.add_argument("--base")
    s.set_defaults(func=fit)

    for s in sub.choices.values():
        s.add_argument("--port", type=int, default=PORT)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
