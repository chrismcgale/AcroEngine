"""Repeated Liftoff flights with one virtual radio. SENDS INPUT to the game.

Start a free flight in an empty level, then:

    python tools/liftoff_campaign.py --flights pd:2,lqr:2,mpc:2 --repeats 5

Each flight is a figure-eight from a reset of the drone (key R). The radio stays connected between
flights. The campaign stops if the game loses the focus, at `--until`, or if the file
`<out>/stop` exists. One line of JSON for each flight goes to `<out>/results.jsonl`.
A method with the suffix `_hover` (lqr_hover, mpc_hover) uses the hover model without the gain
schedule, for comparison.

With `--track <xml>` each flight is one lap of a Liftoff track (load the same track in free
flight). The speed of a flight is then the speed limit on the route.
"""

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from evdev import UInput, ecodes

from acro.liftoff import pilot
from acro.liftoff.flight import Limits, LiveLink, fly, game_focused
from acro.liftoff.log import FlightLog
from acro.liftoff.model import Model
from acro.liftoff.path import Path as Eight
from acro.liftoff.race import Route, load_race, load_track, passages
from acro.liftoff.telemetry import to_state


class Keys:
    def __init__(self):
        codes = [ecodes.KEY_R, ecodes.KEY_ESC]
        self.ui = UInput({ecodes.EV_KEY: codes}, name="acro-campaign-keys")
        time.sleep(0.5)

    def press(self, code):
        if not game_focused():
            raise SystemExit("the Liftoff window does not have the focus")
        for value in (1, 0):
            self.ui.write(ecodes.EV_KEY, code, value)
            self.ui.syn()
            time.sleep(0.12)


def measure(data, path, controller) -> dict:
    t = data["t"] - data["t"][0]
    reference = np.array([path(x)[0] for x in t])
    error = np.linalg.norm(data["p"] - reference, axis=1)
    on_track = t > path.climb + path.hold
    tilt = np.degrees(np.arccos(np.clip(data["rot"][:, 2, 2], -1, 1)))
    limit = controller.w_max - 1e-6
    out = dict(
        seconds=round(float(t[-1]), 2),
        top_speed=round(float(np.linalg.norm(data["v"], axis=1).max()), 2),
        max_tilt=round(float(tilt.max()), 1),
        rate_limited=round(float(np.mean(np.any(np.abs(data["w"]) >= limit, axis=1))), 3),
        loop_dt=round(float(np.median(np.diff(data["recv"]))), 4),
    )
    if on_track.any():
        out["rms"] = round(float(np.sqrt(np.mean(error[on_track] ** 2))), 4)
        out["largest"] = round(float(error[on_track].max()), 4)
    return out


def stop_time(clock: str | None) -> float:
    """Unix time of the next HH:MM, or no limit."""
    if clock is None:
        return float("inf")
    now = datetime.now()
    hour, minute = (int(x) for x in clock.split(":"))
    end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (end if end > now else end + timedelta(days=1)).timestamp()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flights", required=True, help="method:speed, separated by commas")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--model", default="docs/results/liftoff_model.json")
    parser.add_argument("--out", type=Path, default=Path("out/liftoff/campaign"))
    parser.add_argument("--until", help="HH:MM, do not start a flight after this time")
    parser.add_argument("--height", type=float, help="default 4 m, or 1.5 m on a track")
    parser.add_argument("--track", help="XML of a Liftoff track")
    parser.add_argument("--race", help="XML of the Liftoff race of the track, for the order")
    parser.add_argument("--lateral", type=float, default=0.6, help="lateral acceleration / speed")
    args = parser.parse_args()

    model = Model.load(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    flights = [(m, float(v)) for m, v in (f.split(":") for f in args.flights.split(","))]
    deadline = stop_time(args.until)
    gates = load_track(args.track) if args.track else None
    order = load_race(args.race, gates) if args.race else None
    height = args.height if args.height else (1.5 if gates else 4.0)
    keys = Keys()
    link = LiveLink()
    try:
        for repeat in range(args.repeats):
            for method, speed in flights:  # round robin, so that a slow change hits all methods
                if (args.out / "stop").exists():
                    return
                if time.time() >= deadline:
                    return
                if not game_focused():
                    print("the game lost the focus: stop")
                    return
                keys.press(ecodes.KEY_R)
                link.wait_for_start(timeout=20, settle=1.5)
                first = to_state(link.read()[2])
                yaw = pilot.yaw_of(first.rot)
                if gates:
                    lateral = args.lateral * speed
                    track = Route(gates, first.p, yaw, speed=speed, height=height,
                                  lateral=lateral, tangential=min(lateral, 6.0), order=order)
                else:
                    track = Eight(first.p, yaw, height=height, speed=speed)
                name = f"{method}-{speed:g}-{time.strftime('%H%M%S')}"
                options = {"schedule": False} if method.endswith("_hover") else {}
                if method.endswith("_hover"):
                    options["max_rate"] = 6.0
                controller = pilot.make(method.removesuffix("_hover"), model, track, **options)
                limits = Limits(radius=150 if gates else 30, height=12 if gates else 20, speed=22)
                limits = limits.for_reference_tilt(controller.reference_tilt())
                log = FlightLog(args.out / f"{name}.npz")
                wall = time.time()
                reason = fly(link, controller, model, log, track.duration, limits)
                log.save()
                row = dict(name=name, method=method, speed=speed, repeat=repeat, wall=wall,
                           reason=reason, tilt_limit=round(limits.tilt, 1))
                data = log.arrays()
                row.update(measure(data, track, controller))
                if gates:
                    t = data["t"] - data["t"][0]
                    passed = passages(gates, t, data["p"], 1.5, 3.0)
                    seen = [g for _, g, _, _ in passed]
                    row.update(gates_passed=len(set(seen)), gates=len(gates.gates), seen=seen,
                               race_order=order,
                               lap_planned=round(track.lap_time, 2),
                               start=first.p.round(2).tolist())
                    if passed:  # from the start of the route to the last gate
                        row["to_last_gate"] = round(passed[-1][0] - track.climb - track.hold, 2)
                with open(args.out / "results.jsonl", "a") as file:
                    file.write(json.dumps(row) + "\n")
                print(name, reason, row.get("rms"), row.get("largest"), row["max_tilt"], flush=True)
                if "focus" in reason or "do not agree" in reason:
                    return
    finally:
        link.send((-1.0, 0.0, 0.0, 0.0))
        if game_focused():
            keys.press(ecodes.KEY_R)
            keys.press(ecodes.KEY_ESC)  # pause before the radio goes away
            time.sleep(0.5)
        link.close()
        print("radio released")


if __name__ == "__main__":
    main()
