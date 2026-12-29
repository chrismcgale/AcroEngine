"""Controllers and limiter against properties and an independent QP solver."""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are
from scipy.optimize import lsq_linear

from quadarena import control, design, model, sim

THETA = np.array([20.0, 4.0, 3.0, 0.8])
PD = np.array([4.0, 0.9, 18.0, 0.8])


def test_limiter_keeps_the_bounds_and_leaves_feasible_commands(quad):
    rng = np.random.default_rng(0)
    f = rng.uniform(-6, 10, (20000, 4))
    out = control.limit(quad, f)
    assert out.min() >= quad.thrust_min - 1e-9 and out.max() <= quad.thrust_max + 1e-9
    feasible = rng.uniform(quad.thrust_min, quad.thrust_max, (1000, 4))
    np.testing.assert_allclose(control.limit(quad, feasible), feasible)


def test_limiter_drops_yaw_first(quad):
    mix = quad.mixer()
    wrench = np.array([7.0, 0.1, -0.1, 1.0])  # far too much yaw torque
    out = mix @ control.limit(quad, np.linalg.solve(mix, wrench))
    np.testing.assert_allclose(out[:3], wrench[:3])
    assert 0 < out[3] < wrench[3]


@pytest.mark.parametrize("method", sim.METHODS)
def test_hover_command_at_the_hover_state(quad, method):
    sc = sim.scenarios(quad, [3.0], [0])
    ref = sc.refs[:1, 0]
    x = sim.initial_state(quad, ref)
    gains = sim.make_gains(quad, method, (PD if method == "pd" else THETA)[None])
    if method == "pd":
        f = control.pd(quad, gains.arrays[0], x, ref)
    elif method == "lqr":
        f = control.lqr(quad, gains.arrays[0], x, ref)
    else:
        a, b = design.linear_model(quad)
        z = np.zeros((1, design.HORIZON, 4))
        f = control.mpc(quad, gains.arrays, a, b, x, ref, z, z.copy())
    np.testing.assert_allclose(f, quad.hover_thrust, atol=1e-9)


def condensed_qp(quad, theta, e0, low, high):
    """The MPC problem as one bounded least-squares problem, solved exactly (BVLS)."""
    a, b = design.linear_model(quad)
    q, r = design.weights(theta)
    terminal = solve_discrete_are(a, b, q, r)
    n = design.HORIZON
    columns = []
    for k in range(n):
        roots = np.linalg.cholesky(terminal if k == n - 1 else q).T
        row = [roots @ np.linalg.matrix_power(a, k - i) @ b if i <= k else 0 * b for i in range(n)]
        columns.append((np.hstack(row), -roots @ np.linalg.matrix_power(a, k + 1) @ e0))
    matrix = np.vstack([c[0] for c in columns] + [np.kron(np.eye(n), np.sqrt(r))])
    target = np.concatenate([c[1] for c in columns] + [np.zeros(4 * n)])
    bounds = (np.tile(low, n), np.tile(high, n))
    return lsq_linear(matrix, target, bounds, method="bvls", tol=1e-12).x.reshape(n, 4)


@pytest.mark.parametrize("offset", [0.05, 0.8])
def test_admm_reaches_the_qp_solution(quad, offset):
    """Small offset: no limit is active. Large offset: rotor limits are active."""
    sc = sim.scenarios(quad, [3.0], [0])
    ref = sc.refs[:1, 0]
    x = sim.initial_state(quad, ref)
    x[0, model.P] += [offset, -offset / 2, offset / 3]
    low = quad.thrust_min - ref[0, 21:25]
    high = quad.thrust_max - ref[0, 21:25]
    exact = condensed_qp(quad, THETA, control.error_state(x, ref)[0], low, high)
    active = np.isclose(exact[0], low) | np.isclose(exact[0], high)
    assert active.any() == (offset > 0.5)
    a, b = design.linear_model(quad)
    gains = sim.make_gains(quad, "mpc", THETA[None])
    z = np.zeros((1, design.HORIZON, 4))
    f = control.mpc(quad, gains.arrays, a, b, x, ref, z, z.copy(), iters=300)
    np.testing.assert_allclose(f[0] - ref[0, 21:25], exact[0], atol=2e-3)


def test_mpc_equals_lqr_without_active_limits(quad):
    sc = sim.scenarios(quad, [3.0], [0])
    results = {
        m: sim.run(quad, sim.make_gains(quad, m, THETA[None]), sc, backend="numpy", trace=True)
        for m in ("lqr", "mpc")
    }
    assert results["lqr"].saturation[0] == 0
    np.testing.assert_allclose(results["mpc"].states, results["lqr"].states, atol=1e-5)


@pytest.mark.parametrize("method", sim.METHODS)
def test_recovery_from_an_offset_and_a_tilt_in_the_nonlinear_model(quad, method):
    """A sign error in a feedback term makes this diverge."""
    sc = sim.scenarios(quad, [3.0], [0])
    ref = sc.refs[:1, 0]
    x = sim.initial_state(quad, ref)
    x[0, model.P] += [0.3, -0.2, 0.15]
    x[0, model.Q] = [np.cos(0.15), 0.6 * np.sin(0.15), -0.8 * np.sin(0.15), 0.0]
    gains = sim.make_gains(quad, method, (PD if method == "pd" else THETA)[None])
    a, b = design.linear_model(quad)
    z = np.zeros((1, design.HORIZON, 4))
    y = z.copy()
    for _ in range(600):
        if method == "pd":
            f = control.pd(quad, gains.arrays[0], x, ref)
        elif method == "lqr":
            f = control.lqr(quad, gains.arrays[0], x, ref)
        else:
            f = control.mpc(quad, gains.arrays, a, b, x, ref, z, y)
        x = model.step(quad, x, f, np.zeros((1, 3)))
    np.testing.assert_allclose(control.error_state(x, ref)[0], 0, atol=2e-2)


def test_lqr_stiffness_predicts_the_offset_in_a_steady_wind(quad):
    """The linear formula against the offset of the nonlinear closed loop."""
    sc = sim.scenarios(quad, [3.0], [0])
    ref = sc.refs[:1, 0]
    gains = sim.make_gains(quad, "lqr", THETA[None])
    wind = np.array([[1.0, -1.0, 0.0]])
    x = sim.initial_state(quad, ref)
    for _ in range(2000):
        x = model.step(quad, x, control.lqr(quad, gains.arrays[0], x, ref), wind)
    acceleration = np.array(quad.drag[:2]) * wind[0, :2] / quad.mass
    predicted = acceleration / design.position_stiffness(quad, gains.arrays[0][0])
    np.testing.assert_allclose(x[0, :2] - ref[0, :2], predicted, rtol=0.03)
