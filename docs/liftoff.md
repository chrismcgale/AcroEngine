# Liftoff

`acro.liftoff` connects PD, LQR and MPC to the FPV simulator Liftoff on Linux (Proton).

Use it only offline in single player. Do not submit leaderboard times.

## Flights

Liftoff 2.0.2 on 2026-12-29, model from one excitation flight of 100 s. The controllers get the
game telemetry (position, velocity, attitude, body rate), not a camera image. The gains are not
tuned, thus these tables do not rank the methods. The numbers are in
`results/liftoff_repeats.json`.

### Figure-eight

6 m by 3 m in the empty level "The Drawing Board". RMS position error after the climb, mean and
standard deviation of the flights. All 69 flights of this campaign finished.

| peak speed | flights | geometric PD | LQR | linear MPC |
|---|---|---|---|---|
| 2 m/s | 5 | 0.69 ± 0.00 cm | 0.71 ± 0.00 cm | 0.76 ± 0.00 cm |
| 5 m/s | 5 | 2.8 ± 0.0 cm | 2.2 ± 0.0 cm | 2.9 ± 0.0 cm |
| 8 m/s | 5 | 8.0 ± 0.2 cm | 5.4 ± 0.1 cm | 6.5 ± 0.1 cm |
| 10 m/s | 3 | 19 ± 0.5 cm | 12 ± 0.5 cm | 10 ± 0.6 cm |

### Race track

"04 - Flop Shot" in "The Green": 12 arches on hills, one lap in free flight. The route goes through
the arch centres of the race file and along the ground lights of the track, 1.3 m above the ground.
The time is from the start of motion to the finish arch.

| speed limit | lap time | geometric PD | LQR | linear MPC |
|---|---|---|---|---|
| 6 m/s | 122 s | 5.2 cm | 6.8 cm | 6.5 cm |
| 9 m/s | 84 s | 9 cm | 14 cm | 14 cm |
| 12 m/s | 68 s | 17 cm | 26 cm | 26 cm |
| 15 m/s | 61 s | 34 cm | 42 cm | 42 cm |

- All 18 flights of this table went through all 12 arches and the finish arch. The check uses the
  telemetry and an arch opening of 3 m by 3 m. The game did not count them.
- One PD flight at 12 m/s stopped on the stick check while it braked after the finish.
- One flight for each cell at 6 and 15 m/s, two at 9 and 12 m/s.
- An earlier route had a loop at the last arch. One MPC flight hit that arch.
- The heading does not change in flight, thus the camera does not look along the route.

### The stops at 8 m/s in the first flights

- MPC: the hover model was used at all tilt angles. At 8 m/s the reference needs 69 degrees, and
  MPC overshot to 75 degrees, which was the tilt limit. The same controller did this again in all 5
  repeat flights (13 cm RMS).
- LQR: the telemetry stalled for up to 210 ms in that flight. The same controller finished all 5
  repeat flights without a long stall.
- Now the gains of LQR and MPC are scheduled on the reference thrust, in the frame of the
  reference attitude. The rate limit went from 6 to 10 rad/s, and the tilt limit follows the
  reference. At 8 m/s MPC went from 13 cm to 6.5 cm, and LQR from 5.5 cm to 5.4 cm.

## Parts

- Telemetry: one UDP datagram for each frame, set by `TelemetryConfiguration.json`.
- Input: a uinput device with the identity and axis order of a Radiomaster Pocket.
- Safety: zero throttle on each exit and signal, after 0.2 s without a command and after 0.4 s
  without telemetry. The flight also stops if the game loses the focus, if the sticks in the game
  do not agree with the commands, or if the drone leaves the limits.
- `sysid.py`: finds stick curves, delays, rate response, thrust curve and drag from flight logs.
- `pilot.py`: each controller gets the state predicted over the delay. LQR and MPC also have the
  actuator lags in their state and gains for each reference thrust.
- `race.py`: a route from the gates, arches and markers of a track file, with the passage order of
  the race file and a speed limit from the accelerations.
- `standin.py`: the same loop without the game, for the tests.

## Run

Fly in a level with no obstacles. The pilots know nothing about walls.

Caution: Pause the game before you stop `fly`. When the virtual radio disconnects, Liftoff reads
mid throttle and the drone climbs. `fly` holds zero throttle after a flight.

```sh
uv sync --extra liftoff
python -m acro.liftoff setup          # writes the telemetry file, keeps a backup
python -m acro.liftoff listen         # sends nothing
python -m acro.liftoff sweep          # short stick pulses, for the binding check
python -m acro.liftoff fly --pilot excite --seconds 120 --radius 90 --ceiling 45 --max-speed 32
python -m acro.liftoff fit out/liftoff/excite-*.npz
python -m acro.liftoff fly --pilot lqr --model out/liftoff/model.json --traj eight
python -m acro.liftoff sim --pilot mpc --traj eight    # stand-in, no game
python tools/liftoff_campaign.py --flights pd:5,lqr:5,mpc:5 --repeats 5
python tools/liftoff_campaign.py --flights mpc:9 --repeats 1 --height 1.3 \
    --track out/liftoff/tracks/track.xml --race out/liftoff/tracks/race.xml
```

The track and race files are part of the game and are not in this repository.
