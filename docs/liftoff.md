# Liftoff

`acro.liftoff` connects PD, LQR and MPC to the FPV simulator Liftoff on Linux (Proton).

Use it only offline in single player. Do not submit leaderboard times.

## Flights

RMS position error after the climb, one flight for each cell. Liftoff 2.0.2, level "The Drawing
Board", one lap of a 6 m by 3 m figure-eight. The model comes from one excitation flight of 100 s.
The gains are not tuned.

| peak speed | geometric PD | LQR | linear MPC |
|---|---|---|---|
| 2 m/s | 0.8 cm | 0.8 cm | 2.8 cm |
| 5 m/s | 11 cm | 4.1 cm | 6.4 cm |
| 8 m/s | 16 cm | stopped, 6.4 cm with a higher tilt limit | stopped, also with a higher tilt limit |

At 8 m/s the reference needs 69 degrees of tilt. The first tilt limit was 75 degrees and the second
was 88 degrees.

## Parts

- Telemetry: one UDP datagram for each frame, set by `TelemetryConfiguration.json`.
- Input: a uinput device with the identity and axis order of a Radiomaster Pocket.
- Safety: zero throttle on each exit and signal, after 0.2 s without a command and after 0.4 s
  without telemetry. The flight also stops if the game loses the focus, if the sticks in the game
  do not agree with the commands, or if the drone leaves the limits.
- `sysid.py`: finds stick curves, delays, rate response, thrust curve and drag from flight logs.
- `pilot.py`: each controller gets the state predicted over the delay. LQR and MPC also have the
  actuator lags in their state.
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
```
