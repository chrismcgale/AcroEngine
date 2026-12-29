"""Vehicle parameters. The values are assumed for a small quadrotor, not identified on hardware.

Frames: world z up; body x forward, y left, z up. Rotor order: front-left, rear-right,
front-right, rear-left. The first two turn clockwise seen from above (positive reaction torque).
"""

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81
CONTROL_DT = 0.01  # s, control period (100 Hz)
SUBSTEPS = 4  # RK4 steps in each control period


@dataclass(frozen=True)
class Quad:
    mass: float = 0.75  # kg
    inertia: tuple = (2.5e-3, 2.1e-3, 4.3e-3)  # kg m^2, diagonal
    arm: float = 0.12  # m, rotor to centre
    yaw_coeff: float = 0.016  # m, reaction torque / thrust
    motor_tau: float = 0.033  # s, first-order rotor thrust lag
    drag: tuple = (0.26, 0.28, 0.42)  # N s/m, linear rotor drag in the body frame
    thrust_min: float = 0.05  # N for each rotor
    thrust_max: float = 4.0  # N for each rotor

    @property
    def hover_thrust(self) -> float:
        return self.mass * GRAVITY / 4.0

    def mixer(self) -> np.ndarray:
        """Matrix M with [T, tau_x, tau_y, tau_z] = M f."""
        a = self.arm / np.sqrt(2.0)
        k = self.yaw_coeff
        return np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [a, -a, -a, a],
                [-a, a, -a, a],
                [k, k, -k, -k],
            ]
        )
