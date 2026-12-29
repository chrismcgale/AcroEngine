"""The C++ and CUDA cores against the NumPy reference."""

import numpy as np
import pytest

from quadarena import sim
from quadarena.native import binding

# The second row of each method is aggressive: rotor limits act and some runs fail.
THETAS = {
    "pd": [[4.0, 0.9, 18, 0.8], [9.0, 0.7, 25, 0.7], [12.0, 0.5, 8, 0.4]],
    "lqr": [[20, 4, 3, 0.8], [3000, 5, 2, 0.05], [3000, 0.5, 0.1, 0.01]],
    "mpc": [[20, 4, 3, 0.8], [3000, 5, 2, 0.05], [3000, 0.5, 0.1, 0.01]],
}


def both(quad, method, backend, dtype):
    sc = sim.scenarios(quad, [3.0, 7.0], [0])
    thetas = np.array(THETAS[method], float)
    gains = sim.make_gains(quad, method, np.repeat(thetas, 2, axis=0))
    ref_index = np.tile([0, 1], len(thetas))
    zero = np.zeros(len(gains), int)
    oracle = sim.run(quad, gains, sc, ref_index, zero, backend="numpy", trace=True)
    native = binding.run(
        quad, gains, sc, ref_index, zero, backend, True, sim.design.ADMM_ITERS, dtype
    )
    return oracle, native


def check(oracle, native, atol, max_steps=None):
    np.testing.assert_array_equal(oracle.fail_step >= 0, native.fail_step >= 0)
    ok = oracle.fail_step < 0
    assert ok.any(), "no run succeeds, thus the comparison is empty"
    assert oracle.saturation.max() > 0, "no rotor limit is active"
    np.testing.assert_allclose(native.commands[ok], oracle.commands[ok], atol=atol * 100)
    np.testing.assert_allclose(native.max_err[ok], oracle.max_err[ok], atol=atol * 10)
    np.testing.assert_allclose(native.rms[ok], oracle.rms[ok], atol=atol)
    np.testing.assert_allclose(native.states[ok], oracle.states[ok], atol=atol * 100)
    np.testing.assert_allclose(native.saturation[ok], oracle.saturation[ok], atol=0.01)


def test_the_cases_include_failed_runs(quad):
    """The comparisons must cover both outcomes."""
    failed = []
    for method in sim.METHODS:
        oracle, _ = both(quad, method, "cpu", np.float64)
        failed.append((oracle.fail_step >= 0).any())
    assert any(failed)


@pytest.mark.parametrize("method", sim.METHODS)
def test_cpu_core_matches_numpy(quad, method):
    check(*both(quad, method, "cpu", np.float64), atol=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("method", sim.METHODS)
def test_gpu_double_matches_numpy(quad, method):
    check(*both(quad, method, "gpu", np.float64), atol=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("method", sim.METHODS)
def test_gpu_float_matches_numpy(quad, method):
    check(*both(quad, method, "gpu", np.float32), atol=1e-3)


@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_a_run_that_diverges_to_nan_has_an_infinite_maximum_error(quad, backend):
    sc = sim.scenarios(quad, [3.0], [0])
    gains = sim.make_gains(quad, "pd", np.array([[1e200, 1.0, 1e200, 1.0]]))
    with np.errstate(all="ignore"):
        result = sim.run(quad, gains, sc, backend=backend)
    assert result.fail_step[0] > 0
    assert result.max_err[0] == np.inf
