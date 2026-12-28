# quadarena

Which controller flies a small quadrotor faster and more reliably: geometric PD, LQR or linear MPC?
This project answers the question in its own simulator. It runs thousands of gain sets for each
controller on a GPU, then tests the selected gains on wind that the tuning did not see.

![Ninety quadrotors fly one figure-eight track. Blue ones leave it and drop out; orange and green
ones mostly finish.](docs/images/arena.webp)

The peak reference speed is 7.5 m/s. Each method flies 30 wind seeds with the gains that the tuning
selected for this speed. A cross marks the place where a drone is 1 m from the reference. The
counter gives the seeds that have not failed.

## Results

Retuned gains, 30 test seeds for each speed. "Error" is the median RMS position error of the runs
that succeed.

| peak speed | geometric PD | LQR | linear MPC |
|---|---|---|---|
| 6 m/s | 30/30, 1.3 cm | 30/30, 3.8 cm | 30/30, 4.1 cm |
| 7 m/s | 28/30, 5.2 cm | 30/30, 9.2 cm | 27/30, 8.9 cm |
| 7.25 m/s | 27/30, 16 cm | 30/30, 15 cm | 30/30, 15 cm |
| 7.5 m/s | 2/30, 55 cm | 25/30, 28 cm | 28/30, 23 cm |

- Up to 6.5 m/s, geometric PD has about one third of the error of the other two.
- At 7.5 m/s the reference needs more than the 4 N rotor limit. LQR and MPC stay inside 1 m in most
  runs. Geometric PD does not.
- With the same weights, MPC flies some gain sets that LQR cannot fly, mostly above 7 m/s. The
  opposite also occurs, mostly at 6 m/s.
- These results apply to this vehicle, track, wind and set of four tuning numbers.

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
| geometric PD | SE(3) tracking [1] | frequency and damping of position and attitude |
| LQR | linear model at hover, rotor thrust inputs [2] | weights: position, velocity, attitude, thrust |
| linear MPC | the LQR cost and model, rotor limits, 0.3 s horizon [3, 4] | the same four weights |

PD and LQR commands go through one rotor limiter, which keeps roll and pitch first and reduces yaw
first [5]. MPC keeps the rotor limits in its own problem. If no limit is active, MPC and LQR give
the same command. A test makes sure of this.

## Equal tuning effort

For each method and each speed:

1. 4096 points of one Sobol sequence, on a log scale over fixed ranges, on 2 wind seeds.
2. The best 128 points again, on 16 wind seeds. The most successful set wins, then the smallest
   error.
3. A test of the winner on 30 other wind seeds.

The second step is necessary. The best of 4096 sets on 2 seeds is often a lucky set, and it fails on
new wind. The ranges are in `tools/common.py`. Some winners are near a range end (attitude weight,
thrust weight), so a wider range can change the numbers a little.

## Speed sweep

![Two plots against peak speed: share of runs that succeed, and median error.](docs/images/speed.svg)

A gain set that is tuned at 6 m/s holds to 6.25 m/s for all methods, then fails quickly. Thus the
high speeds in the table need gains for that speed.

![Nine top views of the flown paths: three methods at 4, 6 and 7.5 m/s.](docs/images/paths.png)

The same 30 test seeds, with retuned gains.

## Which gain sets fly

![Three maps of RMS error over two tuning numbers fill in, one cell at a time.](docs/images/gainmap.webp)

Each map has 128 by 128 gain sets at 6 m/s on 2 wind seeds. The other two numbers have their tuned
values. White cells in the animation are not yet shown. The axes of PD and of LQR or MPC are
different, so do not compare the areas of PD with the others.

![Share of gain sets that fly against speed, and gain sets where only one of LQR and MPC flies.](docs/images/stability.svg)

The share of stable sets depends on the ranges. The comparison of LQR and MPC is direct, because
both use the same 4096 weight sets.

## Why PD has a smaller error

The error comes from drag, which no controller models. Mean RMS error at 4 m/s over 30 seeds:

| case | geometric PD | LQR | linear MPC |
|---|---|---|---|
| drag and wind | 0.84 cm | 2.31 cm | 2.28 cm |
| drag, no wind | 0.56 cm | 1.72 cm | 1.71 cm |
| no drag | 0.03 cm | 0.06 cm | 0.06 cm |

PD sets its position and attitude loops independently. LQR derives both from one quadratic cost, and
its gains are a smaller family. A fifth LQR number (the body rate weight) does not decrease the
error floor in a search of 2048 sets. An integrator or a drag model can change this comparison. This
project does not test them.

## Simulation speed

`src/quadarena/native/core.h` holds one trajectory: model, controller, limiter and metrics. The
CUDA kernel and the C++ host build compile it. A separate NumPy version is the reference.

One run of 6 m/s (685 control steps) for each trajectory, RTX 5070 Laptop GPU and Core Ultra 9
285H. Other work loaded the machine (load 17 to 19 on 16 cores). Thus the CPU numbers are low and
only approximate.

| trajectories per second | NumPy | C++, 4 threads | CUDA |
|---|---|---|---|
| geometric PD | 36 | 2,200 | 510,000 |
| LQR | 56 | 2,000 | 530,000 |
| linear MPC | 1.2 | 41 | 940 |

MPC costs much more: each step does 20 ADMM iterations over 30 horizon steps. Against 100
iterations, 3 of 240 test runs change between success and failure. The GPU runs in single
precision. Against double precision, 1 of 240 test runs changes (PD).

## Tests

- Model: energy and angular momentum of free flight, closed-form fall with drag, motor lag, hover.
- Linear model: finite differences of the nonlinear model.
- Reference: finite differences of position, velocity, acceleration and attitude.
- Riccati solver: `scipy.linalg.solve_discrete_are`.
- MPC: the same problem solved by bounded least squares (BVLS).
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
