"""Short timing runs of the three backends on the same batch. Writes docs/results/bench.json."""

import time

import numpy as np
from common import candidates, machine, save_json

from quadarena import sim
from quadarena.native import binding
from quadarena.params import Quad

QUAD = Quad()
SPEED = 6.0
# Trajectories for each backend. The slow ones get a smaller batch of the same gain sets.
BATCHES = {
    "pd": {"numpy": 256, "cpu": 8192, "gpu": 65536},
    "lqr": {"numpy": 256, "cpu": 8192, "gpu": 65536},
    "mpc": {"numpy": 16, "cpu": 256, "gpu": 16384},
}
REPEATS = 3


def main():
    sc = sim.scenarios(QUAD, [SPEED], [0])
    record = {"speed": SPEED, "control_steps": int(sc.steps[0]), "cpu_threads": binding.CPU_THREADS,
              "machine_start": machine(), "methods": {}}  # fmt: skip
    for method in sim.METHODS:
        # Only gain sets that fly the whole run with margin in single and in double precision, so
        # each trajectory does the same work. Some gain sets are chaotic and the two differ.
        gains = sim.make_gains(QUAD, method, candidates(method, 2048))
        good = np.nonzero(sim.run(QUAD, gains, sc).max_err < 0.5)[0][:256]
        good = good[sim.run(QUAD, gains.take(good), sc, backend="cpu").max_err < 0.5]
        entry = {}
        for backend, batch in BATCHES[method].items():
            part = gains.take(good[np.arange(batch) % len(good)])
            seconds = []
            for _ in range(REPEATS if backend != "numpy" else 1):
                start = time.perf_counter()
                result = sim.run(QUAD, part, sc, backend=backend)
                seconds.append(time.perf_counter() - start)
            assert (result.fail_step < 0).all(), (method, backend, (result.fail_step >= 0).sum())
            median = float(np.median(seconds))
            entry[backend] = {
                "trajectories": batch,
                "seconds": [round(s, 4) for s in seconds],
                "trajectories_per_s": batch / median,
                "load": machine()["load"],
                "gpu": machine()["gpu"],
            }
            print(method, backend, batch, round(median, 3), f"{batch / median:.0f}/s", flush=True)
        record["methods"][method] = entry
    save_json("bench.json", record)


if __name__ == "__main__":
    main()
