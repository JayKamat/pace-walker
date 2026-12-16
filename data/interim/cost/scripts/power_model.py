"""Electrical power of the HYPOTHETICAL heavy-lift Go1, joint by joint (PROTOTYPE, ESTIMATE).

The sim gives each joint's output torque tau (N·m) and speed w (rad/s). One RMD-X15-450-class
actuator per joint turns that into battery power in four parts:

  1. mechanical   tau·w                         what the leg does to the world
  2. gearbox      lost in the 20.25:1 planetary when driving (/eta_gear) or braking (x eta_gear)
  3. copper       3·R·(tau/Kt)^2                heat in the windings: paid for every N·m held,
                                                even standing still or braking (dominates legs)
  4. driver       the inverter's switching loss (/eta_drv)
plus a constant  base  for the computer, lidar and sensors.

Braking joints (tau·w < 0) give energy back only with ``regen``; by default it is burnt in the
driver's brake resistor, so the battery still pays the copper loss.

Sources (ESTIMATE, reseller copies of the MyActuator datasheet, not the maker's own sheet):
Kt 5.8 N·m/A (module, output side), phase resistance 0.08 ohm, rated 25 A rms = 145 N·m,
peak 69.2 A = 450 N·m, 72 V, 82.4 % rated efficiency (myactuator.pages.dev/products/rmd-x-series/
rmd-x15-p20-450; openelab.io/products/myactuator-rmd-x15-p20-actuator).
eta_gear 0.90, eta_drv 0.95 and base 150 W are ASSUMPTIONS (an NVIDIA Jetson AGX Orin runs at
15-60 W and a 3D lidar near 20 W; the rest covers IMU, radios and the drivers' idle draw).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PowerModel:
    kt_nm_per_a: float = 5.8  # ESTIMATE, datasheet copy
    r_phase_ohm: float = 0.08  # ESTIMATE, datasheet copy
    eta_gear: float = 0.90  # ASSUMPTION
    eta_drv: float = 0.95  # ASSUMPTION
    base_w: float = 150.0  # ASSUMPTION
    regen: bool = False  # True: braking joints charge the battery back

    @property
    def k_cu(self) -> float:
        """Copper loss per joint per (N·m)^2: 3 phases x R x (1/Kt)^2."""
        return 3.0 * self.r_phase_ohm / self.kt_nm_per_a**2

    def parts(self, tau: np.ndarray, w: np.ndarray) -> dict:
        """Power (W) summed over joints, by part. ``electric`` is what the battery supplies."""
        tau, w = np.asarray(tau, float), np.asarray(w, float)
        p = tau * w
        drive, brake = np.clip(p, 0, None), np.clip(-p, 0, None)
        cu = self.k_cu * tau**2
        gear_loss = drive * (1 / self.eta_gear - 1) + brake * (1 - self.eta_gear)
        back = brake * self.eta_gear * self.eta_drv if self.regen else 0.0
        joints = (drive / self.eta_gear + cu) / self.eta_drv - back
        electric = float(np.sum(joints)) + self.base_w
        return {
            "mech_pos": float(drive.sum()), "mech_neg": float(brake.sum()),
            "copper": float(cu.sum()), "gear_loss": float(np.sum(gear_loss)),
            "electric": electric, "base": self.base_w,
            "abs_mech": float(np.abs(p).sum()),  # the old |tau·w| metric, for comparison
        }  # fmt: skip


PARTS = ("mech_pos", "mech_neg", "copper", "gear_loss", "electric", "base", "abs_mech")


if __name__ == "__main__":  # quick check against the datasheet's rated point
    m = PowerModel()
    print(f"copper at rated 145 N·m: {m.k_cu * 145**2:.0f} W per joint")
    # rated speed is not in the copies; at 82.4 % efficiency the copper loss alone implies:
    cu = m.k_cu * 145**2
    print(f"implied rated speed if copper were all the loss: {cu * 0.824 / 0.176 / 145:.2f} rad/s")


class PowerLogger:
    """``follow_route_go1(on_step=PowerLogger())``: battery energy by part over a route run."""

    def __init__(self, model: PowerModel | None = None):
        self.model = model or PowerModel()
        self.regen = PowerModel(**{**self.model.__dict__, "regen": True})
        self.acc = dict.fromkeys(PARTS, 0.0) | {"regen_electric": 0.0}

    def __call__(self, env) -> None:
        tau, w = env.data.actuator_force[:12], env.data.qvel[env.vj][:12]
        for k, v in self.model.parts(tau, w).items():
            self.acc[k] += v * env.dt
        self.acc["regen_electric"] += self.regen.parts(tau, w)["electric"] * env.dt

    def result(self) -> dict:
        return {f"E_{k}": round(v, 1) for k, v in self.acc.items()}
