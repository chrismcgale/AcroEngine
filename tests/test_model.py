"""The model against conservation laws and closed-form solutions."""

from dataclasses import replace

import numpy as np

from quadarena import model
from quadarena.params import GRAVITY, Quad

FREE = replace(Quad(), drag=(0.0, 0.0, 0.0))


def tumbling_state():
    x = np.zeros((1, model.NX))
    x[0, model.V] = [1.0, -2.0, 3.0]
    x[0, model.Q] = [0.8, 0.2, -0.4, 0.4]
    x[0, model.Q] /= np.linalg.norm(x[0, model.Q])
    x[0, model.W] = [4.0, -6.0, 3.0]
    return x


def simulate(quad, x, seconds, command=0.0, wind=np.zeros((1, 3))):
    for _ in range(int(round(seconds / 0.01))):
        x = model.step(quad, x, np.full((1, 4), command), wind)
    return x


def energy(quad, x):
    kinetic = 0.5 * quad.mass * np.sum(x[:, model.V] ** 2)
    spin = 0.5 * np.sum(np.array(quad.inertia) * x[:, model.W] ** 2)
    return kinetic + spin + quad.mass * GRAVITY * x[0, 2]


def test_free_flight_conserves_energy_and_angular_momentum():
    x0 = tumbling_state()
    x1 = simulate(FREE, x0, 1.0)
    momentum = lambda x: model.rotation(x[:, model.Q])[0] @ (FREE.inertia * x[0, model.W])  # noqa: E731
    assert abs(energy(FREE, x1) - energy(FREE, x0)) < 1e-6 * abs(energy(FREE, x0))
    np.testing.assert_allclose(momentum(x1), momentum(x0), rtol=1e-6)


def test_free_fall_with_drag_matches_the_closed_form():
    quad = Quad()
    x = np.zeros((1, model.NX))
    x[0, 6] = 1.0
    t = 2.0
    out = simulate(quad, x, t)
    terminal = quad.mass * GRAVITY / quad.drag[2]
    exact = -terminal * (1 - np.exp(-quad.drag[2] * t / quad.mass))
    np.testing.assert_allclose(out[0, 5], exact, rtol=1e-8)


def test_still_air_drag_only_acts_on_air_speed():
    quad = Quad()
    x = np.zeros((1, model.NX))
    x[0, 6] = 1.0
    x[0, model.V] = [3.0, -1.0, 0.0]
    x[0, model.F] = quad.hover_thrust
    wind = x[:, model.V].copy()
    out = simulate(quad, x, 0.5, quad.hover_thrust, wind)
    np.testing.assert_allclose(out[0, model.V], wind[0], atol=1e-10)


def test_motor_lag_is_first_order():
    quad = Quad()
    x = np.zeros((1, model.NX))
    x[0, 6] = 1.0
    out = simulate(quad, x, 0.05, command=2.0)
    np.testing.assert_allclose(out[0, model.F], 2.0 * (1 - np.exp(-0.05 / quad.motor_tau)), 1e-5)


def test_hover_is_an_equilibrium():
    quad = Quad()
    x = np.zeros((1, model.NX))
    x[0, 6] = 1.0
    x[0, model.F] = quad.hover_thrust
    out = simulate(quad, x, 1.0, quad.hover_thrust)
    np.testing.assert_allclose(out, x, atol=1e-12)


def test_mixer_signs():
    """A positive roll torque needs more thrust on the left (body +y) rotors."""
    mix = Quad().mixer()
    left, right = [0, 3], [1, 2]
    assert np.all(mix[1, left] > 0) and np.all(mix[1, right] < 0)
    front = [0, 2]
    assert np.all(mix[2, front] < 0)


def test_mixer_is_the_torque_of_the_rotor_positions():
    """tau = sum r x f, with yaw reaction +k f for a clockwise rotor (z up)."""
    quad = Quad()
    a = quad.arm / np.sqrt(2)
    # front-left, rear-right, front-right, rear-left (x forward, y left)
    positions = np.array([[a, a, 0], [-a, -a, 0], [a, -a, 0], [-a, a, 0]])
    spin = np.array([1, 1, -1, -1])
    for i in range(4):
        torque = np.cross(positions[i], [0, 0, 1.0]) + [0, 0, spin[i] * quad.yaw_coeff]
        np.testing.assert_allclose(quad.mixer()[:, i], [1.0, *torque], atol=1e-15)
