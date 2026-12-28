---
name: quadarena
description: Run, debug and change the quadrotor controller arena (PD, LQR, MPC in batch simulation on NumPy, C++ and CUDA).
---

# quadarena

## Run
See the README section "Run". On a shared machine use `taskset -c 0-3` and
`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. Order: `study.py` (tune, test, maps), `check.py`,
`bench.py`, `figures.py`, `animate.py`. `check.py`, `figures.py` and `animate.py` read
`docs/results`.

## Debug
- `nvcc` fails with "Disk quota exceeded": set `TMPDIR` to a directory with space.
- A native change has no effect: the build compares the times of `core.h` and `kernel.cu` or
  `host.cpp` with the library in `build/`. Delete `build/` to force it.
- A backend test fails: compare `states` with `trace=True`. NumPy is the reference.

## Architecture
`src/quadarena`: `model.py`, `control.py`, `sim.py` (NumPy reference), `design.py` (gains, Riccati,
ADMM cache), `reference.py`, `wind.py`, `native/core.h` (C++ and CUDA trajectory).

## Gotchas
- A change of a model or controller equation goes into both NumPy and `core.h`.
- The priority limiter is for PD and LQR. MPC has box limits in its problem.
- Selection on 2 wind seeds gives fragile gains. Keep the second stage.
- Wind acts only through drag.
- Numbers in the README come from `docs/results`. Run the study again after a change.

## Changelog and decisions
- MPC uses the LQR cost as terminal cost, thus it equals LQR if no limit is active.
- No controller gets a preview, an integrator or a drag model: equal information.
