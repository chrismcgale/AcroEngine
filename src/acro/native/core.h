// One closed-loop trajectory: model, controllers, limiter and metrics.
// The host build and the CUDA build both compile this file. The NumPy code in the package is the
// reference, and the tests compare the two.
#pragma once
#include <math.h>

#ifdef __CUDACC__
#define QA_FN __host__ __device__ inline
#else
#define QA_FN inline
#endif

namespace qa {

constexpr int kState = 17;
constexpr int kRef = 25;
constexpr int kError = 12;
constexpr int kMaxHorizon = 40;
constexpr int kMethodPd = 0, kMethodLqr = 1, kMethodMpc = 2;

struct Config {
    double mass, inertia[3], arm, yaw_coeff, motor_tau, drag[3], thrust_min, thrust_max;
    double gravity, control_dt, fail_distance;
    int substeps, method, horizon, iters, ramp_steps, trace;
};

// All pointers refer to the memory of the backend that runs the code.
template <class T>
struct Problem {
    Config cfg;
    const T* refs;      // (refs, stride, kRef)
    const int* steps;   // (refs)
    const T* winds;     // (winds, stride - 1, 3)
    int stride;         // rows of one reference table
    const int* ref_index;
    const int* wind_index;
    const T* gains;     // PD (B, 4), LQR (B, 48), MPC (B, N, 48)
    const T* inverses;  // MPC (B, N, 16)
    const T* rho;       // MPC (B)
    const T* a;         // (12, 12)
    const T* b;         // (12, 4)
    T* rms;
    T* max_err;
    int* fail_step;
    T* saturation;
    T* states;    // (B, stride, kState) if trace
    T* commands;  // (B, stride - 1, 4) if trace
};

template <class T>
struct Vehicle {
    T mass, inertia[3], arm_xy, yaw_coeff, motor_tau, drag[3], f_min, f_max, gravity;
};

template <class T>
QA_FN T clamp_value(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <class T>
QA_FN void cross(const T* a, const T* b, T* out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

// Row-major 3x3 from a unit quaternion w x y z.
template <class T>
QA_FN void rotation(const T* q, T* r) {
    const T w = q[0], x = q[1], y = q[2], z = q[3];
    r[0] = 1 - 2 * (y * y + z * z);
    r[1] = 2 * (x * y - w * z);
    r[2] = 2 * (x * z + w * y);
    r[3] = 2 * (x * y + w * z);
    r[4] = 1 - 2 * (x * x + z * z);
    r[5] = 2 * (y * z - w * x);
    r[6] = 2 * (x * z - w * y);
    r[7] = 2 * (y * z + w * x);
    r[8] = 1 - 2 * (x * x + y * y);
}

// out = a^T b
template <class T>
QA_FN void transpose_multiply(const T* a, const T* b, T* out) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
}

template <class T>
QA_FN void vee(const T* m, T* out) {
    out[0] = T(0.5) * (m[7] - m[5]);
    out[1] = T(0.5) * (m[2] - m[6]);
    out[2] = T(0.5) * (m[3] - m[1]);
}

// Wrench [thrust, torque] from rotor thrusts. Rotors: FL, RR, FR, RL.
template <class T>
QA_FN void wrench_of(const Vehicle<T>& veh, const T* f, T* w) {
    w[0] = f[0] + f[1] + f[2] + f[3];
    w[1] = veh.arm_xy * (f[0] - f[1] - f[2] + f[3]);
    w[2] = veh.arm_xy * (-f[0] + f[1] - f[2] + f[3]);
    w[3] = veh.yaw_coeff * (f[0] + f[1] - f[2] - f[3]);
}

// The rows of the mixer are orthogonal, so the inverse is a scaled transpose.
template <class T>
QA_FN void rotors_of(const Vehicle<T>& veh, const T* w, T* f) {
    const T c = w[0] / 4, x = w[1] / (4 * veh.arm_xy), y = w[2] / (4 * veh.arm_xy);
    const T z = w[3] / (4 * veh.yaw_coeff);
    f[0] = c + x - y + z;
    f[1] = c - x + y + z;
    f[2] = c - x - y - z;
    f[3] = c + x + y - z;
}

template <class T>
QA_FN T spread(const T* d) {
    T lo = d[0], hi = d[0];
    for (int i = 1; i < 4; ++i) {
        lo = fmin(lo, d[i]);
        hi = fmax(hi, d[i]);
    }
    return hi - lo;
}

// Priority: roll and pitch, then collective, with yaw reduced first.
template <class T>
QA_FN void limit(const Vehicle<T>& veh, T* f) {
    const T span = veh.f_max - veh.f_min;
    const T mean = (f[0] + f[1] + f[2] + f[3]) / 4;
    const T pattern[4] = {1, 1, -1, -1};
    T diff[4], yaw[4], tilt[4];
    for (int i = 0; i < 4; ++i) diff[i] = f[i] - mean;
    const T share_yaw = (diff[0] + diff[1] - diff[2] - diff[3]) / 4;
    for (int i = 0; i < 4; ++i) {
        yaw[i] = share_yaw * pattern[i];
        tilt[i] = diff[i] - yaw[i];
    }
    const T tilt_spread = spread(tilt);
    const T scale = fmin(T(1), span / fmax(tilt_spread, T(1e-12)));
    for (int i = 0; i < 4; ++i) {
        tilt[i] *= scale;
        diff[i] = tilt[i] + yaw[i];
    }
    const T full = spread(diff);
    T share = 1;
    if (!(full <= span))
        share = clamp_value((span - tilt_spread) / fmax(full - tilt_spread, T(1e-12)), T(0), T(1));
    T lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        diff[i] = tilt[i] + share * yaw[i];
        lo = i ? fmin(lo, diff[i]) : diff[i];
        hi = i ? fmax(hi, diff[i]) : diff[i];
    }
    const T base = fmin(fmax(mean, veh.f_min - lo), veh.f_max - hi);
    for (int i = 0; i < 4; ++i) f[i] = base + diff[i];
}

template <class T>
QA_FN void derivative(const Vehicle<T>& veh, const T* x, const T* cmd, const T* wind, T* dx) {
    const T *v = x + 3, *q = x + 6, *w = x + 10, *f = x + 13;
    T r[9], air[3], force[3], wrench[4];
    rotation(q, r);
    for (int i = 0; i < 3; ++i) air[i] = v[i] - wind[i];
    for (int i = 0; i < 3; ++i)
        force[i] = -veh.drag[i] * (r[i] * air[0] + r[3 + i] * air[1] + r[6 + i] * air[2]);
    wrench_of(veh, f, wrench);
    force[2] += wrench[0];
    for (int i = 0; i < 3; ++i) {
        dx[i] = v[i];
        dx[3 + i] = (r[3 * i] * force[0] + r[3 * i + 1] * force[1] + r[3 * i + 2] * force[2]) /
                    veh.mass;
    }
    dx[5] -= veh.gravity;
    const T half = T(0.5);
    dx[6] = half * (-q[1] * w[0] - q[2] * w[1] - q[3] * w[2]);
    dx[7] = half * (q[0] * w[0] + q[2] * w[2] - q[3] * w[1]);
    dx[8] = half * (q[0] * w[1] + q[3] * w[0] - q[1] * w[2]);
    dx[9] = half * (q[0] * w[2] + q[1] * w[1] - q[2] * w[0]);
    T momentum[3], gyro[3];
    for (int i = 0; i < 3; ++i) momentum[i] = veh.inertia[i] * w[i];
    cross(w, momentum, gyro);
    for (int i = 0; i < 3; ++i) dx[10 + i] = (wrench[1 + i] - gyro[i]) / veh.inertia[i];
    for (int i = 0; i < 4; ++i) dx[13 + i] = (cmd[i] - f[i]) / veh.motor_tau;
}

template <class T>
QA_FN void rk4(const Vehicle<T>& veh, T* x, const T* cmd, const T* wind, T dt) {
    T k[kState], tmp[kState], sum[kState];
    derivative(veh, x, cmd, wind, k);
    for (int i = 0; i < kState; ++i) {
        sum[i] = k[i];
        tmp[i] = x[i] + dt / 2 * k[i];
    }
    derivative(veh, tmp, cmd, wind, k);
    for (int i = 0; i < kState; ++i) {
        sum[i] += 2 * k[i];
        tmp[i] = x[i] + dt / 2 * k[i];
    }
    derivative(veh, tmp, cmd, wind, k);
    for (int i = 0; i < kState; ++i) {
        sum[i] += 2 * k[i];
        tmp[i] = x[i] + dt * k[i];
    }
    derivative(veh, tmp, cmd, wind, k);
    for (int i = 0; i < kState; ++i) x[i] += dt / 6 * (sum[i] + k[i]);
    const T norm = sqrt(x[6] * x[6] + x[7] * x[7] + x[8] * x[8] + x[9] * x[9]);
    for (int i = 6; i < 10; ++i) x[i] /= norm;
}

template <class T>
QA_FN void pd_control(const Vehicle<T>& veh, const T* g, const T* x, const T* ref, T* cmd) {
    const T *w = x + 10, *ref_rot = ref + 9, *ref_w = ref + 18;
    T r[9], acc[3];
    rotation(x + 6, r);
    for (int i = 0; i < 3; ++i)
        acc[i] = ref[6 + i] - g[0] * (x[i] - ref[i]) - g[1] * (x[3 + i] - ref[3 + i]);
    acc[2] += veh.gravity;
    const T thrust = veh.mass * (acc[0] * r[2] + acc[1] * r[5] + acc[2] * r[8]);
    const T norm = fmax(sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]), T(1e-9));
    const T zb[3] = {acc[0] / norm, acc[1] / norm, acc[2] / norm};
    const T ex[3] = {1, 0, 0};
    T yb[3], xb[3];
    cross(zb, ex, yb);
    const T n2 = fmax(sqrt(yb[0] * yb[0] + yb[1] * yb[1] + yb[2] * yb[2]), T(1e-9));
    for (int i = 0; i < 3; ++i) yb[i] /= n2;
    cross(yb, zb, xb);
    const T des[9] = {xb[0], yb[0], zb[0], xb[1], yb[1], zb[1], xb[2], yb[2], zb[2]};
    T rel[9], er[3], body[9], ew[3], momentum[3], gyro[3], wrench[4];
    transpose_multiply(des, r, rel);
    vee(rel, er);
    transpose_multiply(r, ref_rot, body);
    for (int i = 0; i < 3; ++i) {
        ew[i] = w[i] - (body[3 * i] * ref_w[0] + body[3 * i + 1] * ref_w[1] +
                        body[3 * i + 2] * ref_w[2]);
        momentum[i] = veh.inertia[i] * w[i];
    }
    cross(w, momentum, gyro);
    wrench[0] = thrust;
    for (int i = 0; i < 3; ++i)
        wrench[1 + i] = veh.inertia[i] * (-g[2] * er[i] - g[3] * ew[i]) + gyro[i];
    rotors_of(veh, wrench, cmd);
    limit(veh, cmd);
}

template <class T>
QA_FN void error_state(const T* x, const T* ref, T* e) {
    const T *ref_rot = ref + 9, *ref_w = ref + 18;
    T r[9], rel[9], att[3];
    rotation(x + 6, r);
    transpose_multiply(ref_rot, r, rel);
    const T angle = acos(clamp_value(T(0.5) * (rel[0] + rel[4] + rel[8] - 1), T(-1), T(1)));
    const T sine = sin(angle);
    const T scale = sine > T(1e-6) ? angle / sine : T(1);
    vee(rel, att);
    for (int i = 0; i < 3; ++i) {
        e[i] = x[i] - ref[i];
        e[3 + i] = x[3 + i] - ref[3 + i];
        e[6 + i] = scale * att[i];
        e[9 + i] = x[10 + i] - (rel[i] * ref_w[0] + rel[3 + i] * ref_w[1] + rel[6 + i] * ref_w[2]);
    }
}

// u = K e
template <class T>
QA_FN void gain_times(const T* k, const T* e, T* u) {
    for (int i = 0; i < 4; ++i) {
        T s = 0;
        for (int j = 0; j < kError; ++j) s += k[kError * i + j] * e[j];
        u[i] = s;
    }
}

// ADMM with a Riccati backward pass and a forward pass (TinyMPC). z and y hold the warm start.
template <class T>
QA_FN void mpc_control(const Problem<T>& pr, const Vehicle<T>& veh, int traj, const T* x,
                       const T* ref, T (*z)[4], T (*y)[4], T* cmd) {
    const int horizon = pr.cfg.horizon;
    const T* gains = pr.gains + static_cast<long>(traj) * horizon * 48;
    const T* inverses = pr.inverses + static_cast<long>(traj) * horizon * 16;
    const T rho = pr.rho[traj];
    T e0[kError], lo[4], hi[4], d[kMaxHorizon][4];
    error_state(x, ref, e0);
    for (int i = 0; i < 4; ++i) {
        lo[i] = veh.f_min - ref[21 + i];
        hi[i] = veh.f_max - ref[21 + i];
    }
    for (int it = 0; it < pr.cfg.iters; ++it) {
        T p[kError] = {}, next[kError];
        for (int k = horizon - 1; k >= 0; --k) {
            T g[4];
            for (int i = 0; i < 4; ++i) {
                T s = 0;
                for (int j = 0; j < kError; ++j) s += pr.b[4 * j + i] * p[j];
                g[i] = s - rho * (z[k][i] - y[k][i]);
            }
            const T* inv = inverses + 16 * k;
            for (int i = 0; i < 4; ++i)
                d[k][i] = inv[4 * i] * g[0] + inv[4 * i + 1] * g[1] + inv[4 * i + 2] * g[2] +
                          inv[4 * i + 3] * g[3];
            const T* gain = gains + 48 * k;
            for (int j = 0; j < kError; ++j) {
                T s = 0;
                for (int i = 0; i < kError; ++i) s += pr.a[kError * i + j] * p[i];
                for (int i = 0; i < 4; ++i) s -= gain[kError * i + j] * g[i];
                next[j] = s;
            }
            for (int j = 0; j < kError; ++j) p[j] = next[j];
        }
        T e[kError];
        for (int j = 0; j < kError; ++j) e[j] = e0[j];
        for (int k = 0; k < horizon; ++k) {
            T u[4];
            gain_times(gains + 48 * k, e, u);
            for (int i = 0; i < 4; ++i) {
                u[i] = -u[i] - d[k][i];
                z[k][i] = clamp_value(u[i] + y[k][i], lo[i], hi[i]);
                y[k][i] += u[i] - z[k][i];
            }
            for (int i = 0; i < kError; ++i) {
                T s = 0;
                for (int j = 0; j < kError; ++j) s += pr.a[kError * i + j] * e[j];
                for (int j = 0; j < 4; ++j) s += pr.b[4 * i + j] * u[j];
                next[i] = s;
            }
            for (int i = 0; i < kError; ++i) e[i] = next[i];
        }
    }
    for (int i = 0; i < 4; ++i) cmd[i] = ref[21 + i] + z[0][i];
}

template <class T>
QA_FN void run_one(const Problem<T>& pr, int traj) {
    const Config& c = pr.cfg;
    Vehicle<T> veh;
    veh.mass = T(c.mass);
    for (int i = 0; i < 3; ++i) {
        veh.inertia[i] = T(c.inertia[i]);
        veh.drag[i] = T(c.drag[i]);
    }
    veh.arm_xy = T(c.arm / sqrt(2.0));
    veh.yaw_coeff = T(c.yaw_coeff);
    veh.motor_tau = T(c.motor_tau);
    veh.f_min = T(c.thrust_min);
    veh.f_max = T(c.thrust_max);
    veh.gravity = T(c.gravity);
    const T dt = T(c.control_dt / c.substeps);

    const int ri = pr.ref_index[traj], steps = pr.steps[ri];
    const T* refs = pr.refs + static_cast<long>(ri) * pr.stride * kRef;
    const T* winds = pr.winds + static_cast<long>(pr.wind_index[traj]) * (pr.stride - 1) * 3;
    T x[kState] = {};
    for (int i = 0; i < 3; ++i) x[i] = refs[i];
    x[6] = 1;
    for (int i = 13; i < 17; ++i) x[i] = veh.mass * veh.gravity / 4;

    T z[kMaxHorizon][4] = {}, y[kMaxHorizon][4] = {};
    T square = 0, max_err = 0, saturated = 0;
    int count = 0, done = 0, fail = -1;
    T* states = c.trace ? pr.states + static_cast<long>(traj) * pr.stride * kState : nullptr;
    T* commands = c.trace ? pr.commands + static_cast<long>(traj) * (pr.stride - 1) * 4 : nullptr;
    if (states)
        for (int i = 0; i < kState; ++i) states[i] = x[i];

    int k = 0;
    for (; k < steps && fail < 0; ++k) {
        const T* ref = refs + static_cast<long>(k) * kRef;
        T cmd[4];
        if (c.method == kMethodPd) {
            pd_control(veh, pr.gains + 4 * traj, x, ref, cmd);
        } else if (c.method == kMethodLqr) {
            T e[kError], u[4];
            error_state(x, ref, e);
            gain_times(pr.gains + 48 * traj, e, u);
            for (int i = 0; i < 4; ++i) cmd[i] = ref[21 + i] - u[i];
            limit(veh, cmd);
        } else {
            mpc_control(pr, veh, traj, x, ref, z, y, cmd);
        }
        for (int s = 0; s < c.substeps; ++s) rk4(veh, x, cmd, winds + 3 * k, dt);

        const T* goal = refs + static_cast<long>(k + 1) * kRef;
        const T dx = x[0] - goal[0], dy = x[1] - goal[1], dz = x[2] - goal[2];
        const T err = sqrt(dx * dx + dy * dy + dz * dz);
        int on_limit = 0;
        for (int i = 0; i < 4; ++i)
            on_limit += cmd[i] <= veh.f_min + T(1e-4) || cmd[i] >= veh.f_max - T(1e-4);
        saturated += T(on_limit) / 4;
        ++done;
        max_err = fmax(max_err, isfinite(err) ? err : T(INFINITY));  // fmax drops NaN
        if (k + 1 >= c.ramp_steps) {
            square += err * err;
            ++count;
        }
        if (!(err <= T(c.fail_distance))) {
            fail = k + 1;
            for (int i = 0; i < kState; ++i)
                if (!isfinite(x[i])) x[i] = 0;
        }
        if (commands)
            for (int i = 0; i < 4; ++i) commands[4 * k + i] = cmd[i];
        if (states)
            for (int i = 0; i < kState; ++i) states[(k + 1) * kState + i] = x[i];
    }
    if (states)
        for (; k < pr.stride - 1; ++k)
            for (int i = 0; i < kState; ++i) states[(k + 1) * kState + i] = x[i];
    pr.rms[traj] = fail < 0 ? sqrt(square / T(count > 0 ? count : 1)) : T(INFINITY);
    pr.max_err[traj] = max_err;
    pr.fail_step[traj] = fail;
    pr.saturation[traj] = saturated / T(done > 0 ? done : 1);
}

}  // namespace qa
