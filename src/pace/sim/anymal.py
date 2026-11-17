"""ANYbotics ANYmal C in MuJoCo with a payload box and PACE terrain (robot ``anymal_c``).

Concept: a heavier, industrial-class quadruped (45 kg, 80 N·m joints) next to the 12.7 kg
Go1, so PACE can show how payload, speed and cost per job change with robot size. The model is
MuJoCo Menagerie's (fetched at the same pinned commit as the Go1's). There is no ready-made
walking policy for it, so ``AnymalEnv`` gives it the same task as the Go1 (Playground's
joystick task: sensors, commands, rewards, randomisation) and a policy is trained from scratch
with PPO (``pace.train.go1_ppo``). Sensors the Go1 file declares are computed here from the
simulator state instead. Simulation only.
"""

from __future__ import annotations

import subprocess

import numpy as np

from pace.sim.go1 import (
    EXTERNAL,
    MENAGERIE_SHA,
    MENAGERIE_URL,
    SIM_DT,
    Go1Env,
    _sparse_clone,
    start_x,
    strip_visuals,
)
from pace.sim.heightfield import HeightTile

FEET_BODIES = ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK")
STANDING_QPOS = [0.0, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0,
                 0.0, 0.524, -0.785, 0.0, 0.524, -0.785,
                 0.0, -0.524, 0.785, 0.0, -0.524, 0.785]  # fmt: skip
PAYLOAD_SIZE_M = (0.20, 0.13, 0.07)  # half sizes: a box on its back sized to the body
PAYLOAD_POS_M = (0.0, 0.0, 0.20)


def fetch_anymal_assets(root=None):
    """Download (once) Menagerie's ANYmal C into ``data/external`` (BSD-3 licensed)."""
    from pathlib import Path

    men = Path(root or EXTERNAL) / "mujoco_menagerie"
    d = men / "anybotics_anymal_c"
    if not (d / "assets").exists():
        if not men.exists():
            _sparse_clone(MENAGERIE_URL, MENAGERIE_SHA, men, ["anybotics_anymal_c"])
        else:
            subprocess.run(["git", "-C", str(men), "sparse-checkout", "add", "anybotics_anymal_c"],
                           check=True, capture_output=True)  # fmt: skip
    return d


def build_anymal_model(payload_frac: float = 0.0, terrain: HeightTile | None = None,
                       start: str = "west", payload_body: bool = False,
                       visual: bool = True):  # fmt: skip
    """Compile ANYmal C on a flat floor or ``terrain`` (heightfield), plus a payload box."""
    import mujoco

    d = fetch_anymal_assets()
    # the full model: legs and body collide (the MJX file has feet only, so a falling body
    # sank through the ground and lying down never ended an episode)
    spec = mujoco.MjSpec.from_file(str(d / "scene.xml"))
    spec.add_key(name="standing", qpos=STANDING_QPOS)  # from the MJX file (same joints)
    spec.meshdir = spec.texturedir = str(d / "assets")
    robot_kg = sum(b.mass for b in spec.bodies)
    if not visual:
        strip_visuals(spec)
    if terrain is not None:
        span = max(float(terrain.z.max() - terrain.z.min()), 1e-3)
        n = terrain.z.shape[0]
        heights = ((terrain.z - terrain.z.min()) / span).ravel().tolist()
        h = spec.add_hfield(name="terrain", nrow=n, ncol=n, userdata=heights,
                            size=[terrain.half_m, terrain.half_m, span, 0.2])  # fmt: skip
        floor = spec.geom("floor")
        floor.type = mujoco.mjtGeom.mjGEOM_HFIELD
        floor.hfieldname = h.name
        x0 = start_x(terrain, start)
        floor.pos = [-x0, 0.0, float(terrain.z.min()) - float(terrain.height_at(x0, 0.0))]
    if payload_frac > 0 or payload_body:
        box = spec.body("base").add_body(name="payload", pos=list(PAYLOAD_POS_M))
        box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PAYLOAD_SIZE_M),
                     mass=max(payload_frac * robot_kg, 1e-6), contype=0, conaffinity=0,
                     rgba=[0.9, 0.45, 0.1, 1])  # fmt: skip
    m = spec.compile()
    m.opt.timestep = SIM_DT
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.6
    return m


class AnymalEnv(Go1Env):
    """``Go1Env``'s task and options on ANYmal C (same 48 observations, 12 actions)."""

    HOME_KEY = "standing"
    TRUNK_BODY = "base"
    MAX_FOOT_HEIGHT = 0.15  # longer legs than the Go1: a higher swing
    TORSO_JITTER_KG = 3.5  # Playground's +-1 kg on the Go1, scaled by body mass
    CAMERA_M = 2.6
    MIN_UPRIGHT = 0.5  # tipped past 60 degrees ends the episode
    MIN_BASE_HEIGHT_M = 0.25  # body this close to the ground ends it (lying down is a fall)

    def _fallen(self) -> bool:
        d = self.data
        height = float(d.qpos[2]) - self.ground_z(float(d.qpos[0]), float(d.qpos[1]))
        return self.upright() < self.MIN_UPRIGHT or height < self.MIN_BASE_HEIGHT_M

    def _build(self, payload_frac, terrain, start, payload_body):
        return build_anymal_model(payload_frac, terrain, start, payload_body, self.visual)

    def _setup_sensors(self, m) -> None:
        import mujoco

        sph = mujoco.mjtGeom.mjGEOM_SPHERE
        self.foot_geoms = np.array([
            next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id
                 and m.geom_type[g] == sph)
            for b in FEET_BODIES
        ])  # fmt: skip

    def _rot(self) -> np.ndarray:
        return self.data.xmat[self.trunk].reshape(3, 3)

    def sensor(self, name: str) -> np.ndarray:
        d, R = self.data, self._rot()
        if name == "gyro":
            return d.qvel[3:6].copy()  # free-joint angular velocity is in the body frame
        if name == "local_linvel":
            return R.T @ d.qvel[0:3]
        if name == "global_linvel":
            return d.qvel[0:3].copy()
        if name == "global_angvel":
            return R @ d.qvel[3:6]
        if name == "upvector":
            return R[:, 2].copy()
        raise KeyError(name)

    def gravity(self) -> np.ndarray:
        return self._rot().T @ np.array([0.0, 0.0, -1.0])

    def feet_pos(self) -> np.ndarray:
        return self.data.geom_xpos[self.foot_geoms]

    def contacts(self) -> np.ndarray:
        out = np.zeros(4, dtype=bool)
        for c in self.data.contact[: self.data.ncon]:
            for k, g in enumerate(self.foot_geoms):
                if {int(c.geom1), int(c.geom2)} == {int(g), self.floor}:
                    out[k] = True
        return out

    def feet_vel_xy(self) -> np.ndarray:
        import mujoco

        res = np.zeros(6)
        out = np.zeros((4, 2))
        for k, g in enumerate(self.foot_geoms):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, int(g), res, 0
            )
            out[k] = res[3:5]
        return out
