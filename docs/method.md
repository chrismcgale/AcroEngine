# Method

## Model

![Block diagram: reference, controller, rotor limit, motor lag, rigid body with drag, wind and
full-state feedback.](images/loop.svg)

- Rigid body with a quaternion attitude, 0.75 kg, RK4 at 400 Hz.
- First-order rotor thrust lag of 33 ms. Rotor thrust from 0.05 N to 4 N.
- Linear rotor drag on the air speed. The wind has a 2 m/s mean and Gauss-Markov gusts, and it acts
  only through this drag.

The reference is a 6 m by 3 m figure-eight with a 1 m height change. It starts at rest and reaches
its speed in 3 s. A run is this ramp and one lap.

## Controllers

All three run at 100 Hz and read the full state and the present reference.

| method | law | four tuning numbers |
|---|---|---|
| geometric PD | SE(3) tracking [1], simplified | frequency and damping of position and attitude |
| LQR | linear model at hover, rotor thrust inputs [2] | weights: position, velocity, attitude, thrust |
| linear MPC | LQR cost and model, rotor limits, 0.3 s horizon [3, 4] | the same four weights |

The PD law takes the body rate reference from the track [6, 7], and it has no angular acceleration
term. PD and LQR commands go through a rotor limiter that keeps roll and pitch first and reduces yaw
first [5]. MPC has the limits in its problem. With no active limit, MPC and LQR give the same
command.

## Tuning

For each method and speed:

1. 16384 points of a Sobol sequence, on a log scale over fixed ranges, on 2 wind seeds.
2. The best 256 points on 64 wind seeds. The most successful set wins, then the smallest error.
3. A test of the winner on 200 other wind seeds.

Step 2 is necessary, because the best sets on 2 seeds often fail on new wind. The ranges are in
`tools/common.py`. Some LQR and MPC winners are near the low end of a weight range.

## Speed sweep

![Success share and median error against peak speed.](images/speed.svg)

Gains that are tuned at 6 m/s fail above this speed. At 6.5 m/s they succeed in 95 % of the runs for
PD, 52 % for LQR and 22 % for MPC.

![Top views of the flown paths for the three methods at 4, 6 and 7.5 m/s.](images/paths.png)

*The first 30 test seeds, with the gains for each speed. A cross marks a failure.*

## Gain sets that fly

![Maps of RMS error over two tuning numbers for each speed.](images/gainmap.webp)

*128 by 128 gain sets on 2 wind seeds. A set flies if both runs succeed. The other two numbers have
the values from the 6 m/s tuning. The PD axes differ from the LQR and MPC axes.*

![Share of gain sets that fly against speed, and sets where only one of LQR and MPC
flies.](images/stability.svg)

The share depends on the ranges. LQR and MPC use the same 16384 weight sets, so their comparison is
direct. MPC flies some sets that LQR cannot, mostly at 7 to 7.5 m/s. The opposite occurs mostly at
6 m/s.

## Source of the error

Mean RMS error at 4 m/s over 200 seeds:

| case | geometric PD | LQR | linear MPC |
|---|---|---|---|
| drag and wind | 0.76 cm | 2.22 cm | 2.23 cm |
| drag, no wind | 0.52 cm | 1.72 cm | 1.73 cm |
| no drag | 0.03 cm | 0.06 cm | 0.06 cm |

Most of the error comes from drag. The tuned PD gains are stiffer: 200 s⁻² against 53 to 56 s⁻² for
LQR. A steady force of 1 m/s² moves PD by 0.5 cm and LQR by 1.8 to 1.9 cm. A fifth LQR number, the
body rate weight, does not decrease the best error in 4096 sets.

## Simulation speed

`src/acro/native/core.h` has the model, controller, limiter and metrics of one trajectory. The CUDA
kernel and the C++ build compile it.

| trajectories each second | NumPy | C++, 4 threads | CUDA |
|---|---|---|---|
| geometric PD | 220 | 11,000 | 800,000 |
| LQR | 230 | 9,700 | 690,000 |
| linear MPC | 2.0 | 120 | 960 |

One run at 6 m/s (747 control steps), RTX 5070 Laptop GPU and Core Ultra 9 285H with other load (2
to 6 on 16 cores). MPC does 20 ADMM iterations over 30 horizon steps. With 100 iterations, 1 of 1600
test runs changes between success and failure. The GPU uses single precision. Against double
precision, none of 4800 test runs changes. Some gain sets near the stability limit do differ.

## References

1. T. Lee, M. Leok and N. H. McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)",
   IEEE CDC, 2010.
2. B. D. O. Anderson and J. B. Moore, *Optimal Control: Linear Quadratic Methods*, 1990.
3. S. Boyd et al., "Distributed optimization and statistical learning via the alternating direction
   method of multipliers", *Foundations and Trends in Machine Learning* 3(1), 2011.
4. K. Nguyen et al., "TinyMPC: model-predictive control on resource-constrained microcontrollers",
   IEEE ICRA, 2024.
5. M. Faessler, D. Falanga and D. Scaramuzza, "Thrust mixing, saturation, and body-rate control for
   accurate aggressive quadrotor flight", *IEEE RA-L* 2(2), 2017.
6. D. Mellinger and V. Kumar, "Minimum snap trajectory generation and control for quadrotors",
   IEEE ICRA, 2011.
7. M. Faessler, A. Franchi and D. Scaramuzza, "Differential flatness of quadrotor dynamics subject
   to rotor drag for accurate tracking of high-speed trajectories", *IEEE RA-L* 3(2), 2018.
8. B. D. O. Anderson, "Second-order convergent algorithms for the steady-state Riccati equation",
   *Int. J. Control* 28(2), 1978.
