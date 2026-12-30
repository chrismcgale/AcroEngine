# AcroEngine

A batch quadrotor simulator and three controllers: geometric PD, LQR and linear MPC. It tunes
thousands of gain sets on a GPU, then tests the best sets on new wind. It is a separate engine,
so that other projects can use it. The Python package is `acro`.

![Three panels with 30 quadrotors each on a figure-eight track. A cross marks each quadrotor that
leaves the track.](docs/images/arena.webp)

*Peak reference speed 7.5 m/s, 30 wind seeds, real speed. Each controller has the gains that were
tuned for this speed.*

- One trajectory core for CUDA and C++, checked against a NumPy reference.
- The same tuning search for the three controllers.
- Figure-eight reference, rotor limits, motor lag, drag and gusts.
- A link to the FPV simulator Liftoff through a virtual radio.

## Results

Share of successful runs and median RMS position error. A run is successful if the drone stays
within 1 m of the reference. Gains are tuned for each speed and tested on 200 new wind seeds.

| peak speed | geometric PD | LQR | linear MPC |
|---|---|---|---|
| 6 m/s | 100.0 %, 1.5 cm | 100.0 %, 3.9 cm | 100.0 %, 3.8 cm |
| 7 m/s | 98.0 %, 4.9 cm | 100.0 %, 9.8 cm | 100.0 %, 9.4 cm |
| 7.25 m/s | 98.0 %, 18 cm | 99.5 %, 15 cm | 100.0 %, 15 cm |
| 7.5 m/s | 41.0 %, 49 cm | 94.0 %, 43 cm | 98.5 %, 26 cm |

PD has the smallest error at low speed, because the search found stiffer gains for it. Above
7.25 m/s the reference needs more than the 4 N rotor limit, and MPC is the most reliable.

One run at 6 m/s (747 control steps) is one trajectory. An RTX 5070 Laptop GPU does about 800,000
PD, 690,000 LQR or 960 MPC trajectories each second. The machine also had other work, so these
rates are approximate.

## Liftoff

![The view from the drone in Liftoff as it flies the figure-eight under program
control.](docs/images/liftoff.webp)

*Liftoff at real speed on a figure-eight: LQR at a peak of 5 m/s, then PD at 8 m/s. The text is
added.*

The controllers read the game telemetry and command thrust and body rate. They do not read the
camera image. On the race track "04 - Flop Shot" (12 arches, one lap in free flight) all three
went through every arch at speed limits of 6 to 15 m/s:

| speed limit | lap time | geometric PD | LQR | linear MPC |
|---|---|---|---|---|
| 6 m/s | 122 s | 5.2 cm | 6.8 cm | 6.5 cm |
| 9 m/s | 84 s | 9 cm | 14 cm | 14 cm |
| 12 m/s | 68 s | 17 cm | 26 cm | 26 cm |
| 15 m/s | 61 s | 34 cm | 42 cm | 42 cm |

The numbers are RMS position errors against the planned route. The gains are not tuned, so they do
not rank the methods. See [docs/liftoff.md](docs/liftoff.md).

## Run

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), g++ and, for the GPU, CUDA with
`nvcc`. The native code builds on first use.

```sh
uv sync --extra viz
export TMPDIR=$PWD/build; mkdir -p build      # if /tmp is small
uv run python tools/study.py                  # tune, test, gain maps (GPU)
uv run python tools/check.py                  # GPU
uv run python tools/bench.py                  # GPU
uv run python tools/figures.py && uv run python tools/animate.py
```

Without a GPU, `sim.run(..., backend="cpu")` runs small batches.

## Limits

- The vehicle numbers are assumed values for a small quadrotor. No hardware identified them.
- The batch simulator has no sensor noise and no delay, so it does not show if high gains are safe.
- No controller has an integrator, a preview of the reference or a model of drag.
- The results apply to this vehicle, track, wind and set of four tuning numbers.
- A second search with other candidates moves a success share by 4 points or less. PD at 7.5 m/s
  is the exception: 27 % against 41 %. A median error moves by up to 31 %.

## Tests

```sh
uv run pytest
```

The tests compare the model with energy, momentum and closed-form solutions, and the solvers with
SciPy. They also compare C++ and CUDA with NumPy, and this table with the stored results.

[Method and references](docs/method.md). Copyright 2026 Chris McGale,
[Apache License 2.0](LICENSE).
