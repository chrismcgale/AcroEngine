# AcroEngine

Which controller flies a small quadrotor faster and more reliably: geometric PD, LQR or linear MPC?
This project answers the question in its own simulator. It runs thousands of gain sets for each
controller on a GPU, then tests the selected gains on wind that the tuning did not see.

![Three panels, one for each controller, with 30 quadrotors on a figure-eight track. A cross
marks each quadrotor that leaves the track.](docs/images/arena.webp)

The peak reference speed is 7.5 m/s. Each controller flies the same 30 wind seeds with the gains
that the tuning selected for this speed. The animation runs at real speed.

## Results

Gains tuned for each speed, 200 test seeds for each speed. A cell gives the share of runs that
succeed and the median RMS position error of those runs.

| peak speed | geometric PD | LQR | linear MPC |
|---|---|---|---|
| 6 m/s | 100.0 %, 1.5 cm | 100.0 %, 3.9 cm | 100.0 %, 3.8 cm |
| 7 m/s | 98.0 %, 4.9 cm | 100.0 %, 9.8 cm | 100.0 %, 9.4 cm |
| 7.25 m/s | 98.0 %, 18 cm | 99.5 %, 15 cm | 100.0 %, 15 cm |
| 7.5 m/s | 41.0 %, 49 cm | 94.0 %, 43 cm | 98.5 %, 26 cm |

- Up to 6.5 m/s, geometric PD has about one third of the error of the other two.
- Above 7.25 m/s the reference needs more than the 4 N rotor limit. At 7.5 m/s, LQR and MPC stay
  inside 1 m in most runs and geometric PD does not.
- With the same weights, MPC flies some gain sets that LQR cannot fly, mostly at 7 to 7.5 m/s. The
  opposite also occurs, mostly at 6 m/s.
- A second tuning with other candidates changes a success share by 4 points or less. The exception
  is PD at 7.5 m/s (27 % and 41 %). A median error changes by up to 31 %.
- These results apply to this vehicle, track, wind and set of four tuning numbers. The simulation
  has no sensor noise and no delay, thus it does not show how robust the high gains are.

## Model

![Block diagram: reference, one of three controllers, rotor limit, motor lag, rigid body with drag,
wind, and full-state feedback.](docs/images/loop.svg)

- Rigid body with a quaternion attitude, 0.75 kg, RK4 at 400 Hz.
- First-order rotor thrust lag of 33 ms. Rotor thrust from 0.05 N to 4 N.
- Linear rotor drag on the air speed. Wind is a 2 m/s mean and first-order Gauss-Markov gusts.
  Wind has an effect only through this drag.
- The vehicle numbers are assumed values for a small quadrotor. No hardware identified them.

The reference is a 6 m by 3 m figure-eight with a 1 m height change. It starts at rest and reaches
its speed in 3 s. A run is this ramp and one lap. It succeeds if the drone stays within 1 m of the
reference.

## Controllers

All three read the same data at 100 Hz: the full state and the reference of the present time
(position, velocity, acceleration, attitude, body rate, rotor thrust). No controller has noise,
delay, integral action, a preview of the reference, or a model of drag, wind or motor lag.

| method | law | four tuning numbers |
|---|---|---|
| geometric PD | SE(3) tracking [1], simplified (see below) | frequency and damping of position and attitude |
| LQR | linear model at hover, rotor thrust inputs [2] | weights: position, velocity, attitude, thrust |
| linear MPC | the LQR cost and model, rotor limits, 0.3 s horizon [3, 4] | the same four weights |

The PD law takes the body rate reference from the track, not from its own desired attitude. It has
no angular acceleration term.

PD and LQR commands go through one rotor limiter, which keeps roll and pitch first and reduces yaw
first [5]. MPC keeps the rotor limits in its own problem. If no limit is active, MPC and LQR give
the same command. A test makes sure of this for one gain set.

## Equal tuning effort

For each method and each speed:

1. 16384 points of one Sobol sequence, on a log scale over fixed ranges, on 2 wind seeds.
2. The best 256 points again, on 64 wind seeds. The most successful set wins, then the smallest
   error.
3. A test of the winner on 200 other wind seeds.

The second step is necessary. The best sets on 2 seeds are often lucky, and they fail on new wind.
The ranges are in `tools/common.py`. Some LQR and MPC winners are near the low end of a weight
range.

## Speed sweep

![Two plots against peak speed: share of runs that succeed, and median error.](docs/images/speed.svg)

A gain set that is tuned at 6 m/s fails quickly above this speed. At 6.5 m/s it succeeds in 95 %
of the runs for PD, 52 % for LQR and 22 % for MPC. Thus the high speeds need their own gains.

![Nine top views of the flown paths: three methods at 4, 6 and 7.5 m/s.](docs/images/paths.png)

The first 30 test seeds, with the gains for each speed. A cross marks the place where a run fails.

## Which gain sets fly

![Three maps of RMS error over two tuning numbers, one frame for each speed. The coloured area
shrinks as the speed increases.](docs/images/gainmap.webp)

Each map has 128 by 128 gain sets on 2 wind seeds. A set flies if both runs succeed. The other two
numbers keep the values that the tuning selected at 6 m/s. The PD axes differ from the LQR and MPC
axes, so do not compare the PD area with the others.

![Share of gain sets that fly against speed, and gain sets where only one of LQR and MPC flies.](docs/images/stability.svg)

The share of sets that fly depends on the ranges. The comparison of LQR and MPC is direct, because
both use the same 16384 weight sets.

## Why PD has a smaller error

The error comes mostly from drag, which no controller models. Mean RMS error at 4 m/s over 200
seeds:

| case | geometric PD | LQR | linear MPC |
|---|---|---|---|
| drag and wind | 0.76 cm | 2.22 cm | 2.23 cm |
| drag, no wind | 0.52 cm | 1.72 cm | 1.73 cm |
| no drag | 0.03 cm | 0.06 cm | 0.06 cm |

The tuned PD controller is stiffer. A steady horizontal force of 1 m/s² moves it by 0.5 cm, against
1.8 to 1.9 cm for LQR (200 against 53 to 56 s⁻²). The tuning did not find an LQR weight set that is
as stiff and also flies well. A fifth LQR number (the body rate weight) does not decrease the best
error in a search of 4096 sets. An integrator or a drag model can change this comparison. This
project does not test them.

## Simulation speed

`src/acro/native/core.h` holds one trajectory: model, controller, limiter and metrics. The
CUDA kernel and the C++ host build compile it. A separate NumPy version is the reference.

One run of 6 m/s (747 control steps) for each trajectory, RTX 5070 Laptop GPU and Core Ultra 9
285H. Other work ran on the machine (load 2 to 6 on 16 cores). Thus the numbers are approximate.

| trajectories per second | NumPy | C++, 4 threads | CUDA |
|---|---|---|---|
| geometric PD | 220 | 11,000 | 800,000 |
| LQR | 230 | 9,700 | 690,000 |
| linear MPC | 2.0 | 120 | 960 |

MPC costs much more: each step does 20 ADMM iterations over 30 horizon steps. With 100 iterations
in place of 20, 1 of 1600 test runs changes between success and failure. The GPU runs in single
precision. Against double precision, none of the 4800 test runs changes. A few gain sets near the
stability limit give different results in the two precisions.

## Tests

- Model: energy and angular momentum of free flight, closed-form fall with drag, motor lag, hover.
- Linear model: finite differences of the nonlinear model.
- Reference: finite differences of position, velocity, acceleration and attitude.
- Riccati solver: `scipy.linalg.solve_discrete_are`.
- MPC: the same problem solved by bounded least squares (BVLS).
- Closed loop: recovery from an offset and a tilt, and the offset in a steady wind against the
  linear stiffness.
- Stored results: the README table and the stored gains agree with the code.
- C++ and CUDA: the NumPy trajectories, with active limits and failed runs.

## Run

Needs Python 3.11 or later, [uv](https://docs.astral.sh/uv/), g++ and, for the GPU, CUDA with
`nvcc`. The native code builds on first use.

```sh
uv sync --extra viz
export TMPDIR=$PWD/build; mkdir -p build      # if /tmp is small
uv run pytest
uv run python tools/study.py                  # tune, test, gain maps
uv run python tools/check.py
uv run python tools/bench.py
uv run python tools/figures.py && uv run python tools/animate.py
```

The studies need the GPU. Without a GPU, `sim.run(..., backend="cpu")` runs small batches.

## Liftoff

`acro.liftoff` connects PD, LQR and MPC to the FPV simulator Liftoff on Linux (Proton). The
controllers command collective thrust and body rate through a virtual radio.

![The view from the drone in Liftoff as it flies the figure-eight under program
control](docs/images/liftoff.webp)

*The game camera in Liftoff at real speed. First LQR at a peak speed of 5 m/s, then PD at 8 m/s.
The text at the top is added. The controllers use the telemetry, not this image.*

### Results in Liftoff

Liftoff 2.0.2 on 2026-12-29, model from one excitation flight of 100 s. The controllers get the
game telemetry (position, velocity, attitude, body rate), not a camera image. The gains are not
tuned, thus these tables do not rank the methods.

Figure-eight of 6 m by 3 m in the empty level "The Drawing Board". RMS position error after the
climb, mean and standard deviation of the flights. All 69 flights of this campaign finished.

| peak speed | flights | geometric PD | LQR | linear MPC |
|---|---|---|---|---|
| 2 m/s | 5 | 0.69 ± 0.00 cm | 0.71 ± 0.00 cm | 0.76 ± 0.00 cm |
| 5 m/s | 5 | 2.8 ± 0.0 cm | 2.2 ± 0.0 cm | 2.9 ± 0.0 cm |
| 8 m/s | 5 | 8.0 ± 0.2 cm | 5.4 ± 0.1 cm | 6.5 ± 0.1 cm |
| 10 m/s | 3 | 19 ± 0.5 cm | 12 ± 0.5 cm | 10 ± 0.6 cm |

The race track "04 - Flop Shot" in "The Green": 12 arches on hills, one lap in free flight.
The route goes through the arch centres of the race file and along the ground lights of the track,
1.3 m above the ground. The time is from the start of motion to the finish arch.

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

Why LQR and MPC stopped at 8 m/s in the first flights:

- MPC: the hover model was used at all tilt angles. At 8 m/s the reference needs 69 degrees, and
  MPC overshot to 75 degrees, which was the tilt limit. The same controller did this again in all 5
  repeat flights (13 cm RMS).
- LQR: the telemetry stalled for up to 210 ms in that flight. The same controller finished all 5
  repeat flights without a long stall.
- Now the gains of LQR and MPC are scheduled on the reference thrust, in the frame of the
  reference attitude. The rate limit went from 6 to 10 rad/s, and the tilt limit follows the
  reference. At 8 m/s MPC went from 13 cm to 6.5 cm, and LQR from 5.5 cm to 5.4 cm.

### Parts

- Telemetry: one UDP datagram for each frame, configured by `TelemetryConfiguration.json`.
- Input: a uinput device with the identity and axis order of a Radiomaster Pocket.
- Safety: zero throttle on each exit, on a signal, after 0.2 s without a command and after 0.4 s
  without telemetry. The flight also stops if the game loses the focus, if the sticks in the game
  do not agree with the commands, or if the drone leaves the limits.
- Gate route (`race.py`): gates, arches and markers from the XML of a track file, the passage order
  from the race file, and a speed limit from the accelerations.
- Identification (`sysid.py`): stick curves, delays, body-rate curves and lag, thrust curve, lag
  and drag from flight logs.
- Controllers (`pilot.py`): each one gets the state predicted over the identified delay. LQR and
  MPC have the actuator lags in their state and gains for each reference thrust.
- Stand-in simulator (`standin.py`): the same loop without the game, for the tests.

Use it only offline in single player. Do not submit leaderboard times.

Caution: when the virtual radio disconnects, Liftoff reads mid throttle and the drone climbs.
`fly` holds zero throttle after a flight. Pause the game before you stop it.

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

The track and race files are part of the game and are not in this repository. The numbers of the
two tables are in `docs/results/liftoff_repeats.json`.

Fly in a level with no obstacles. The pilots know nothing about walls.

## References

1. T. Lee, M. Leok and N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)",
   IEEE CDC, 2010.
2. B. D. O. Anderson and J. B. Moore, *Optimal Control: Linear Quadratic Methods*, 1990.
3. S. Boyd et al., "Distributed optimization and statistical learning via the alternating direction
   method of multipliers", *Foundations and Trends in Machine Learning* 3(1), 2011.
4. K. Nguyen et al., "TinyMPC: model-predictive control on resource-constrained microcontrollers",
   IEEE ICRA, 2024.
5. M. Faessler, D. Falanga and D. Scaramuzza, "Thrust mixing, saturation, and body-rate control for
   accurate aggressive quadrotor flight", *IEEE RA-L* 2(2), 2017.
6. D. Mellinger and V. Kumar, "Minimum snap trajectory generation and control for quadrotors",
   IEEE ICRA, 2011. (Flatness of the reference.)
7. M. Faessler, A. Franchi and D. Scaramuzza, "Differential flatness of quadrotor dynamics subject
   to rotor drag for accurate tracking of high-speed trajectories", *IEEE RA-L* 3(2), 2018.
8. B. D. O. Anderson, "Second-order convergent algorithms for the steady-state Riccati equation",
   *Int. J. Control* 28(2), 1978.

## Licence

Copyright 2026 Chris McGale.

acro is available under the [Apache License, Version 2.0](LICENSE).
