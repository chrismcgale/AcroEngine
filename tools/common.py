"""Shared constants and helpers of the tools."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
IMAGES = ROOT / "docs" / "images"

# Ranges of the 4 tuning numbers of each method, sampled on a log scale.
NAMES = {
    "pd": ("position frequency [rad/s]", "position damping", "attitude frequency [rad/s]",
           "attitude damping"),
    "lqr": ("position weight", "velocity weight", "attitude weight", "thrust weight"),
}  # fmt: skip
NAMES["mpc"] = NAMES["lqr"]
RANGES = {
    "pd": ([0.25, 0.15, 2.5, 0.15], [80.0, 5.0, 200.0, 5.0]),
    "lqr": ([0.1, 0.01, 1e-5, 3e-4], [1e6, 1e4, 1e3, 300.0]),
}
RANGES["mpc"] = RANGES["lqr"]


def candidates(method: str, count: int, seed: int = 1) -> np.ndarray:
    """The same scrambled Sobol points for each method, mapped to its ranges."""
    unit = qmc.Sobol(4, scramble=True, seed=seed).random(count)
    low, high = np.log(RANGES[method])
    return np.exp(low + unit * (high - low))


def machine() -> dict:
    """Hardware and load at the time of a measurement."""
    query = "name,utilization.gpu,memory.used,clocks.sm,power.draw"
    try:
        gpu = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        gpu = ""
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return {"cpu": cpu, "gpu": gpu, "load": [round(v, 1) for v in os.getloadavg()]}


def save_json(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=1) + "\n")


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())
