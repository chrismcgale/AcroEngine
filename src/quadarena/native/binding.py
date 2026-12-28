"""Build the native libraries on first use and call them through ctypes."""

import ctypes as ct
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

from .. import design, reference
from ..params import CONTROL_DT, GRAVITY, SUBSTEPS

HERE = Path(__file__).parent
BUILD = HERE.parents[2] / "build"
SLICE = 4096  # trajectories in one kernel launch
CPU_THREADS = min(4, os.cpu_count() or 1)


class Config(ct.Structure):
    _fields_ = [
        ("mass", ct.c_double),
        ("inertia", ct.c_double * 3),
        ("arm", ct.c_double),
        ("yaw_coeff", ct.c_double),
        ("motor_tau", ct.c_double),
        ("drag", ct.c_double * 3),
        ("thrust_min", ct.c_double),
        ("thrust_max", ct.c_double),
        ("gravity", ct.c_double),
        ("control_dt", ct.c_double),
        ("fail_distance", ct.c_double),
        ("substeps", ct.c_int),
        ("method", ct.c_int),
        ("horizon", ct.c_int),
        ("iters", ct.c_int),
        ("ramp_steps", ct.c_int),
        ("trace", ct.c_int),
    ]


FIELDS = (
    "refs steps winds stride ref_index wind_index gains inverses rho a b "
    "rms max_err fail_step saturation states commands"
).split()


class Problem(ct.Structure):
    _fields_ = [("cfg", Config)] + [
        (name, ct.c_int if name == "stride" else ct.c_void_p) for name in FIELDS
    ]


@cache
def library(backend: str) -> ct.CDLL:
    source = HERE / ("kernel.cu" if backend == "gpu" else "host.cpp")
    out = BUILD / f"libquadarena_{backend}.so"
    newest = max(p.stat().st_mtime for p in (source, HERE / "core.h"))
    if not out.exists() or out.stat().st_mtime < newest:
        BUILD.mkdir(exist_ok=True)
        if backend == "gpu":
            command = [
                "nvcc",
                "-std=c++20",
                "-O3",
                "-arch=native",
                "-Xcompiler",
                "-fPIC",
                "-shared",
            ]
        else:
            command = ["g++", "-std=c++20", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared"]
            command += ["-Wall", "-Wextra"]
        env = {**os.environ, "TMPDIR": str(BUILD)}  # nvcc temporaries can exceed a small /tmp
        subprocess.run([*command, str(source), "-o", str(out)], check=True, env=env)
    lib = ct.CDLL(str(out))
    if backend == "gpu":
        lib.qa_device_name.restype = ct.c_char_p
    return lib


def device_name() -> str:
    return library("gpu").qa_device_name().decode()


def run(quad, gains, sc, ref_index, wind_index, backend, trace, iters, dtype=None):
    from ..sim import FAIL_DISTANCE, METHODS, Result

    real = np.dtype(dtype or (np.float32 if backend == "gpu" else np.float64))
    batch = len(gains)
    stride = sc.refs.shape[1]
    a, b = design.linear_model(quad)
    keep = []  # arrays must live until the call returns

    def pointer(array, kind=real):
        array = np.ascontiguousarray(array, dtype=kind)
        keep.append(array)
        return array.ctypes.data

    method = METHODS.index(gains.method)
    horizon = gains.arrays[0].shape[1] if gains.method == "mpc" else 0
    if horizon > 40:
        raise ValueError("the native code holds at most 40 horizon steps")
    cfg = Config(
        quad.mass, (ct.c_double * 3)(*quad.inertia), quad.arm, quad.yaw_coeff, quad.motor_tau,
        (ct.c_double * 3)(*quad.drag), quad.thrust_min, quad.thrust_max, GRAVITY, CONTROL_DT,
        FAIL_DISTANCE, SUBSTEPS, method, horizon, iters, int(round(reference.RAMP / CONTROL_DT)),
        int(trace),
    )  # fmt: skip
    rms = np.zeros(batch, real)
    max_err = np.zeros(batch, real)
    saturation = np.zeros(batch, real)
    fail = np.zeros(batch, np.int32)
    states = np.zeros((batch, stride, 17), real) if trace else None
    commands = np.zeros((batch, stride - 1, 4), real) if trace else None
    mpc = gains.method == "mpc"
    problem = Problem(
        cfg,
        pointer(sc.refs),
        pointer(sc.steps, np.int32),
        pointer(sc.winds),
        stride,
        pointer(ref_index, np.int32),
        pointer(wind_index, np.int32),
        pointer(gains.arrays[0]),
        pointer(gains.arrays[1]) if mpc else None,
        pointer(gains.arrays[2]) if mpc else None,
        pointer(a),
        pointer(b),
        rms.ctypes.data,
        max_err.ctypes.data,
        fail.ctypes.data,
        saturation.ctypes.data,
        states.ctypes.data if trace else None,
        commands.ctypes.data if trace else None,
    )
    suffix = "f32" if real == np.float32 else "f64"
    function = getattr(library(backend), f"qa_run_{suffix}")
    if backend == "gpu":
        status = function(ct.byref(problem), batch, len(sc.steps), len(sc.winds), SLICE)
        if status:
            raise RuntimeError(f"CUDA error {status}")
    else:
        function(ct.byref(problem), batch, CPU_THREADS)
    return Result(rms, max_err, fail, saturation, states, commands)
