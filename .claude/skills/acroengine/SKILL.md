---
name: acroengine
description: Run, debug and change the quadrotor controller comparison (PD, LQR, MPC in batch simulation on NumPy, C++ and CUDA).
---

# AcroEngine

## Run
See the README section "Run". On a shared machine use `taskset -c 0-3` and
`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. Order: `study.py` (tune, test, maps), `check.py`,
`bench.py`, `figures.py`, `animate.py`. `check.py`, `figures.py` and `animate.py` read
`docs/results`.

Liftoff: see `docs/liftoff.md`. `python -m acro.liftoff --help`. Repeated flights and gate tracks:
`python tools/liftoff_campaign.py --help`. To stop a campaign, create the file `<out>/stop`.

Track files: the built-in tracks and races are XML text in `Liftoff_Data/resources.assets` and
`sharedassets15.assets` (from `<Track ` or `<Race ` to the end tag). Copy them to
`out/liftoff/tracks`. Do not commit game files. Load a track with "Level selection" in the pause
menu, in free flight. Then no result goes to a leaderboard.

## Debug
- Liftoff sends nothing: the file goes into the Proton prefix
  (`steamapps/compatdata/410340/pfx/.../LocalLow/LuGus Studios/Liftoff`). Reset the drone one time.
- `nvcc` fails with "Disk quota exceeded": set `TMPDIR` to a directory with space.
- A native change has no effect: the build compares the times of `core.h` and `kernel.cu` or
  `host.cpp` with the library in `build/`. Delete `build/` to force it.
- A backend test fails: compare `states` with `trace=True`. NumPy is the reference.

## Architecture
`src/acro`: `model.py`, `control.py`, `sim.py` (NumPy reference), `design.py` (gains, Riccati,
ADMM cache), `reference.py`, `wind.py`, `native/core.h` (C++ and CUDA trajectory).

## Gotchas
- Liftoff: a new radio reads as centred until a stick value changes, and the drone does not arm.
  `wait_for_start` moves the throttle by one step.
- Liftoff: a disconnected radio reads as mid throttle. Hold the radio and pause the game.
- Liftoff: telemetry has gaps of up to 0.34 s. A stale limit below 0.4 s stops good flights.
- Liftoff: the Steam launch option `PROTON_ENABLE_HIDRAW=0x1209/0x4f54` did not hide the
  virtual radio.
- Liftoff: a long full stick deflection on the ground turns the drone over and telemetry stops.
- Liftoff: telemetry stalls of 40 to 200 ms occur when the machine is busy. Before you blame a
  controller, look at the time steps in the log.
- Liftoff: a marker light beside an arch can make a loop in a route. Plot a new route before you
  fly it.
- Liftoff: the hover model in LQR and MPC has too little tilt margin at 8 m/s and above. Keep the
  schedule on the reference thrust.
- Liftoff safety: no command path without `VirtualRadio`. Do not remove the zero-throttle exits.
- Liftoff frames: Unity is left-handed (y up). `telemetry.UNITY_TO_WORLD` converts.
- `control.admm` and `design.riccati_cache` are shared by the batch-simulation MPC and the Liftoff MPC.
- A change of a model or controller equation goes into both NumPy and `core.h`.
- The priority limiter is for PD and LQR. MPC has box limits in its problem.
- Selection on 2 wind seeds gives fragile gains. Keep the second stage with 64 seeds. With 16 seeds
  the selected gains failed up to 8 % of new runs at low speed.
- A screen that drops every set with one failed seed lost all PD sets at 7.5 m/s. `study.rank`
  orders by successful runs, then error.
- Some gain sets are chaotic: single and double precision give different outcomes.
- `tests/test_results.py` fails if the README table or the stored gains do not agree with the code.
- Wind acts only through drag.
- Numbers in the README come from `docs/results`. Run the study again after a change.

## Changelog and decisions
- 2026-12-29: LQR and MPC gains are scheduled on the reference thrust, in the tilted frame. Rate
  limit 10 rad/s. The tilt limit follows the reference. Repeated flights to 10 m/s and full laps
  of the track "04 - Flop Shot" to 15 m/s (`race.py`, `tools/liftoff_campaign.py`).
- First Liftoff flights: identification from 100 s of excitation, PD, LQR and MPC on the
  figure-eight. Default stick curves are the measured ones.
- Liftoff link: thrust and body-rate pilots, stand-in simulator, identification. The virtual radio
  copies the Radiomaster Pocket identity so that Liftoff uses the radio profile that exists.
- Review: 16384 candidates over wider ranges, 256 sets x 64 seeds, 200 test seeds. The maximum error
  of a run that becomes NaN is now infinite (`fmax` dropped the NaN). NumPy command traces are zero
  after the end of a run, as in the native code.
- MPC uses the LQR cost as terminal cost, thus it equals LQR if no limit is active.
- No controller gets a preview, an integrator or a drag model: equal information.
