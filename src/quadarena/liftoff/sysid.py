"""Identify stick curves, delays, body-rate response, thrust curve and drag from flight logs.

The body rate comes from the attitude differences, not from the gyro channels. The gyro channels
are only compared with it, which finds a wrong sign convention.
"""

import numpy as np
from scipy.signal import lfilter

from ..params import GRAVITY
from .model import RATE_POWERS, STICKS, THRUST_POWERS, Model
from .pilot import log_so3

DT = 0.01
DELAYS = np.arange(0.0, 0.101, 0.005)
TAUS = np.array([0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08,
                 0.1, 0.12, 0.15])


def segments(log) -> list[dict]:
    """Parts of a log without a reset or a gap, resampled to a uniform time step."""
    t = log["t"]
    cuts = [0] + [i for i in range(1, len(t)) if not 0 < t[i] - t[i - 1] < 0.1] + [len(t)]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if b - a < 100:
            continue
        time = t[a:b]
        grid = np.arange(time[0], time[-1], DT)

        def interp(x, time=time, grid=grid):
            flat = x.reshape(len(x), -1)
            res = np.stack([np.interp(grid, time, c) for c in flat.T], -1)
            return res.reshape(len(grid), *x.shape[1:])

        seg = {name: interp(log[name][a:b]) for name in ("p", "v", "w", "sticks")}
        # Attitude: nearest orthonormal matrix to the linear interpolation.
        u, _, vt = np.linalg.svd(interp(log["rot"][a:b]))
        seg["rot"] = u @ vt
        seg["t"] = grid
        out.append(seg)
    return out


def derived(seg, floor: float):
    """Body rate and specific force in the body frame from differences, and the airborne mask."""
    rot, n = seg["rot"], len(seg["t"])
    w = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    for k in range(1, n - 1):
        w[k] = log_so3(rot[k - 1].T @ rot[k + 1]) / (2 * DT)
        acc[k] = (seg["v"][k + 1] - seg["v"][k - 1]) / (2 * DT)
    spec = np.einsum("nji,nj->ni", rot, acc + np.array([0.0, 0.0, GRAVITY]))
    v_body = np.einsum("nji,nj->ni", rot, seg["v"])
    air = seg["p"][:, 2] > floor + 0.3
    # Remove impacts and the samples around the ground.
    bad = (np.linalg.norm(acc, axis=1) > 60.0) | ~air
    bad = np.convolve(bad.astype(float), np.ones(11), "same") > 0
    bad[[0, -1]] = True
    return w, spec, v_body, ~bad


def delayed_lag(x, delay: float, tau: float):
    """First-order lag of x(t - delay). x is (n,) on the uniform grid."""
    t = np.arange(len(x)) * DT
    shifted = np.interp(t - delay, t, x)
    a = np.exp(-DT / tau)
    # Exact for an input that changes linearly between samples, to second order.
    mid = 0.5 * (shifted + np.concatenate([shifted[:1], shifted[:-1]]))
    return lfilter([1 - a], [1, -a], mid, zi=[a * shifted[0]])[0]


def fit_response(parts, stick: int, powers, target: int, extra=None):
    """Grid over delay and lag; least squares for the polynomial (and the extra columns).

    parts = [(sticks, y, extra_columns, mask)]. Returns (rmse, delay, tau, coefficients, r2).
    """
    best = None
    ys = np.concatenate([y[:, target][m] for _, y, _, m in parts])
    for delay in DELAYS:
        for tau in TAUS:
            rows = []
            for sticks, _, ex, m in parts:
                u = sticks[:, stick]
                base = (u + 1) / 2 if extra else u
                cols = [delayed_lag(base**p, delay, tau) for p in powers]
                if extra:
                    cols += list(ex.T)
                rows.append(np.stack(cols, -1)[m])
            phi = np.concatenate(rows)
            k = np.linalg.lstsq(phi, ys, rcond=None)[0]
            rmse = float(np.sqrt(np.mean((phi @ k - ys) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(delay), float(tau), k)
    r2 = 1 - best[0] ** 2 / max(np.var(ys), 1e-12)
    return (*best, float(r2))


def stick_tables(logs, delay: float, base: Model):
    """Command to processed input, from the samples where the command was steady."""
    tables, report = list(base.tables), {}
    commands, inputs = [], []
    for log in logs:
        cmd, when, recv = log["cmd"], log["cmd_time"], log["recv"]
        ok = np.isfinite(cmd).all(1)
        if ok.sum() < 50:
            continue
        when, cmd = when[ok], cmd[ok]
        value = np.stack([np.interp(recv[ok] - delay, when, c) for c in cmd.T], -1)
        earlier = np.stack([np.interp(recv[ok] - delay - 0.06, when, c) for c in cmd.T], -1)
        later = np.stack([np.interp(recv[ok] - delay + 0.03, when, c) for c in cmd.T], -1)
        steady = (np.abs(value - earlier) < 0.004) & (np.abs(value - later) < 0.004)
        commands.append(np.where(steady, value, np.nan))
        inputs.append(log["sticks"][ok])
    if not commands:
        return tables, report
    commands, inputs = np.concatenate(commands), np.concatenate(inputs)
    for i, name in enumerate(STICKS):
        ok = np.isfinite(commands[:, i])
        x, y = commands[ok, i], inputs[ok, i]
        if ok.sum() < 50 or np.ptp(x) < 0.15:
            report[name] = "not excited, the table stays"
            continue
        if i == 0:
            # A throttle axis of a radio is linear; fit a line, clipped to the input range.
            k, c = np.polyfit(x, y, 1)
            tables[i] = [[-1.0, 1.0], [float(np.clip(c - k, -1, 1)), float(np.clip(c + k, -1, 1))]]
            report[name] = f"line {k:.3f} x + {c:.3f}"
            continue
        edges = np.linspace(-1, 1, 81)
        index = np.clip(np.digitize(x, edges) - 1, 0, 79)
        points = [(np.median(x[index == b]), np.median(y[index == b]))
                  for b in range(80) if (index == b).sum() >= 3]
        xs, ys = (np.array(a) for a in zip(*points, strict=True))
        sign = 1.0 if np.polyfit(xs, ys, 1)[0] >= 0 else -1.0
        ys = sign * np.maximum.accumulate(sign * ys)
        xs, ys = list(xs), list(ys)
        # Extend to full travel with the outer slope if the sweep did not get there.
        for end, at, near in ((-1.0, 0, 1), (1.0, -1, -2)):
            if abs(xs[at] - end) > 1e-3 and len(xs) > 2:
                slope = (ys[at] - ys[near]) / (xs[at] - xs[near])
                value = float(np.clip(ys[at] + slope * (end - xs[at]), -1, 1))
                xs.insert(0 if at == 0 else len(xs), end)
                ys.insert(0 if at == 0 else len(ys), value)
        tables[i] = [[float(a) for a in xs], [float(a) for a in ys]]
        report[name] = f"{len(xs)} points, input {ys[0]:.2f} to {ys[-1]:.2f}"
    return tables, report


def command_delay(logs, base: Model):
    """Delay from a command to the change of the processed input, by best line fit."""
    delays = np.arange(0.0, 0.151, 0.005)
    errors = np.zeros(len(delays))
    used = 0
    for log in logs:
        cmd, when, recv = log["cmd"], log["cmd_time"], log["recv"]
        ok = np.isfinite(cmd).all(1)
        if ok.sum() < 50:
            continue
        for i in range(4):
            y = log["sticks"][ok][:, i]
            if np.std(y) < 0.05:
                continue
            for j, d in enumerate(delays):
                x = np.interp(recv[ok] - d, when[ok], cmd[ok][:, i])
                # Odd cubic: covers the sign, the calibration and a small deadzone.
                phi = np.stack([np.ones_like(x), x, x**3], -1)
                errors[j] += np.sum((phi @ np.linalg.lstsq(phi, y, rcond=None)[0] - y) ** 2)
            used += 1
    return float(delays[np.argmin(errors)]) if used else None


def identify(logs, base: Model | None = None) -> tuple[Model, dict]:
    """Model from a list of logs (log.load). Channels without excitation keep the base values."""
    model = base or Model()
    model = Model(**{k: v for k, v in vars(model).items()})
    report = {}
    delay = command_delay(logs, model)
    if delay is not None:
        model.command_delay = delay
    model.tables, report["sticks"] = stick_tables(logs, model.command_delay, model)
    report["command_delay_s"] = model.command_delay

    parts, gyro, truth = [], [], []
    for log in logs:
        floor = float(np.percentile(log["p"][:, 2], 1))
        for seg in segments(log):
            w, spec, v_body, mask = derived(seg, floor)
            if mask.sum() > 100:
                parts.append((seg["sticks"], w, spec, v_body, mask))
                gyro.append(seg["w"][mask])
                truth.append(w[mask])
    if not parts:
        report["flight"] = "no airborne data"
        return model, report
    report["airborne_s"] = round(sum(int(p[4].sum()) for p in parts) * DT, 1)

    gyro, truth = np.concatenate(gyro), np.concatenate(truth)
    report["gyro_sign"] = [
        float(np.sign(gyro[:, i] @ truth[:, i])) if np.std(truth[:, i]) > 0.1 else 0.0
        for i in range(3)
    ]

    rate_fits = []
    for axis, name in enumerate(STICKS[1:]):
        data = [(s, w, None, m) for s, w, _, _, m in parts]
        if np.std(np.concatenate([s[m, axis + 1] for s, _, _, m in data])) < 0.04:
            report[name] = "not excited, the default stays"
            continue
        rmse, d, tau, k, r2 = fit_response(data, axis + 1, RATE_POWERS, axis)
        model.rate[axis] = [float(x) for x in k]
        rate_fits.append((d, tau))
        report[name] = dict(rmse_rad_s=round(rmse, 4), r2=round(r2, 4), delay_s=d, tau_s=tau,
                            rate_full_stick_rad_s=round(float(model.body_rate(axis, 1.0)), 2))
    if rate_fits:
        model.rate_delay = float(np.median([d for d, _ in rate_fits]))
        model.rate_tau = float(np.median([t for _, t in rate_fits]))

    # Thrust with the drag along body z: c = lag(poly(u)) - d1 v - d2 |v| v, then subtract.
    data = []
    for s, _, spec, v_body, m in parts:
        vz = v_body[:, 2]
        data.append((s, spec, np.stack([-vz, -np.abs(vz) * vz], -1), m))
    if np.std(np.concatenate([s[m, 0] for s, _, _, m in data])) > 0.02:
        rmse, d, tau, k, r2 = fit_response(data, 0, THRUST_POWERS, 2, extra=True)
        u = np.concatenate([(s[m, 0] + 1) / 2 for s, _, _, m in data])
        lo, hi = np.percentile(u, [1, 99])
        coeffs = k[:4]
        grid = np.linspace(0, 1, 101)
        poly = np.polynomial.polynomial.polyval(grid, coeffs)
        if np.any(np.diff(poly) <= 0) or not lo < hi:
            # The cubic is not monotone outside the data: fit a quadratic through the origin.
            rmse, d, tau, k2, r2 = fit_response(data, 0, (2,), 2, extra=True)
            coeffs = np.array([0.0, 0.0, k2[0], 0.0])
            k = np.concatenate([coeffs, k2[1:]])
        model.thrust = [float(x) for x in coeffs]
        model.thrust_delay, model.thrust_tau = d, tau
        model.drag_linear[2], model.drag_quad[2] = (float(max(x, 0.0)) for x in k[-2:])
        report["thrust"] = dict(rmse_m_s2=round(rmse, 4), r2=round(r2, 4), delay_s=d, tau_s=tau,
                                stick_range_used=[round(float(2 * lo - 1), 2),
                                                  round(float(2 * hi - 1), 2)],
                                max_m_s2=round(model.max_collective(), 1))
    else:
        report["thrust"] = "not excited, the default stays"

    for axis, name in ((0, "drag_x"), (1, "drag_y")):
        v = np.concatenate([p[3][p[4], axis] for p in parts])
        f = np.concatenate([p[2][p[4], axis] for p in parts])
        if np.percentile(np.abs(v), 95) < 1.0:
            report[name] = "speed too small, the default stays"
            continue
        phi = np.stack([-v, -np.abs(v) * v], -1)
        k = np.linalg.lstsq(phi, f, rcond=None)[0]
        if k[0] < 0:
            k = np.array([0.0, np.linalg.lstsq(phi[:, 1:], f, rcond=None)[0][0]])
        if k[1] < 0:
            k = np.array([np.linalg.lstsq(phi[:, :1], f, rcond=None)[0][0], 0.0])
        model.drag_linear[axis], model.drag_quad[axis] = (float(max(x, 0.0)) for x in k)
        report[name] = dict(linear=round(float(k[0]), 4), quad=round(float(k[1]), 4),
                            speed_95_m_s=round(float(np.percentile(np.abs(v), 95)), 1))
    return model, report
