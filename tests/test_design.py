"""Reference, linear model and gains against finite differences and independent solvers."""

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from quadarena import design, model, reference, wind
from quadarena.params import CONTROL_DT, GRAVITY, Quad

THETA = np.array([20.0, 4.0, 3.0, 0.8])


def test_reference_derivatives_match_finite_differences():
    t = np.linspace(0.1, 8.0, 80)
    rate, h = 1.3, 1e-4
    low, mid, high = (reference.derivatives(t + d, rate) for d in (-h, 0.0, h))
    for order in range(3):
        np.testing.assert_allclose((high[order] - low[order]) / (2 * h), mid[order + 1], atol=1e-3)


def test_flatness_rates_and_thrust(quad):
    rate, h = 1.5, 1e-5
    t = np.linspace(3.1, 7.0, 40)
    rows = []
    for d in (-h, 0.0, h):
        _, _, a, j = reference.derivatives(t + d, rate)
        rows.append((a, *reference.flatness(quad, a, j)))
    a, rot, omega, thrust = rows[1]
    skew = np.einsum("nki,nkj->nij", rot, (rows[2][1] - rows[0][1]) / (2 * h))
    measured = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], -1)
    np.testing.assert_allclose(measured, omega, atol=1e-6)
    np.testing.assert_allclose(rot[:, :, 1] @ np.array([1.0, 0, 0]), 0, atol=1e-12)
    total = thrust.sum(-1)
    np.testing.assert_allclose(rot[:, :, 2] * total[:, None] / quad.mass - [0, 0, GRAVITY], a)


def test_table_starts_at_rest(quad):
    first = reference.table(quad, 5.0)[0]
    np.testing.assert_allclose(first[reference.VEL], 0, atol=1e-12)
    np.testing.assert_allclose(first[reference.ACC], 0, atol=1e-12)
    np.testing.assert_allclose(first[reference.THRUST], quad.hover_thrust)


def test_peak_speed(quad):
    speed = np.linalg.norm(reference.table(quad, 5.0)[:, reference.VEL], axis=-1)
    assert abs(speed.max() - 5.0) < 1e-3


def test_linear_model_matches_finite_differences_of_the_model():
    """Central differences of the nonlinear derivative, with instant motors and no drag."""
    quad = Quad(drag=(0.0, 0.0, 0.0))

    def f(e, du):
        angle = np.linalg.norm(e[6:9])
        axis = e[6:9] / angle if angle else np.zeros(3)
        quat = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])
        thrust = quad.hover_thrust + du
        x = np.concatenate([e[0:3], e[3:6], quat, e[9:12], thrust])
        dx = model.derivative(quad, x, thrust, np.zeros(3))
        # For small angles the quaternion vector part is half the attitude vector.
        return np.concatenate([dx[0:3], dx[3:6], 2 * dx[7:10], dx[10:13]])

    h = 1e-6
    a = np.stack([(f(h * d, 0 * d[:4]) - f(-h * d, 0 * d[:4])) / (2 * h) for d in np.eye(12)], 1)
    b = np.stack(
        [(f(np.zeros(12), h * d) - f(np.zeros(12), -h * d)) / (2 * h) for d in np.eye(4)], 1
    )
    ad, bd = design.linear_model(quad)
    augmented = np.block([[a, b], [np.zeros((4, 16))]])
    exact = expm(augmented * CONTROL_DT)
    np.testing.assert_allclose(ad, exact[:12, :12], atol=1e-7)
    np.testing.assert_allclose(bd, exact[:12, 12:], atol=1e-7)


def test_doubling_matches_the_scipy_riccati_solver(quad):
    a, b = design.linear_model(quad)
    low, high = np.log([1, 0.1, 1e-3, 3e-3]), np.log([1e5, 1000, 100, 30])
    thetas = np.exp(low + np.random.default_rng(0).random((60, 4)) * (high - low))
    gains, p = design.lqr(quad, thetas)
    q, r = design.weights(thetas)
    for i in range(len(thetas)):
        exact = solve_discrete_are(a, b, q[i], r[i])
        np.testing.assert_allclose(p[i], exact, rtol=1e-6, atol=1e-7 * np.abs(exact).max())
        assert np.max(np.abs(np.linalg.eigvals(a - b @ gains[i]))) < 1


def test_wind_statistics():
    series = wind.series(3, 400_000)
    gust = series - series.mean(0)
    np.testing.assert_allclose(gust.std(0), wind.GUST_STD, rtol=0.05)
    lag = int(wind.GUST_TAU / CONTROL_DT)
    corr = np.mean(gust[lag:] * gust[:-lag], 0) / gust.var(0)
    np.testing.assert_allclose(corr, np.exp(-1), atol=0.05)
    np.testing.assert_array_equal(series[:100], wind.series(3, 100))
