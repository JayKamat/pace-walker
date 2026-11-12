"""Per-control-step logger: torso state, env info, actions, joints, foot contacts.

Fields are explained in docs/engineering/DATA_DICTIONARY.md.
"""

from __future__ import annotations

import numpy as np

from pace.core.geometry import quat_to_rpy

FEET = ("fl_foot", "fr_foot", "rl_foot", "rr_foot")


class StepLogger:
    """Builds one flat dict per control step."""

    def __init__(self, env, **meta):
        import mujoco

        self._mj = mujoco
        self.u = env.unwrapped
        m = self.u.model
        self.meta = meta
        # joint names in actuator order, e.g. "fl_hip"
        self.joints = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0]))
            for i in range(m.nu)
        ]
        self.foot_ids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f): f.split("_")[0] for f in FEET
        }
        self._f6 = np.zeros(6)

    def _contacts(self) -> dict:
        m, d = self.u.model, self.u.data
        force = dict.fromkeys(self.foot_ids.values(), 0.0)
        other = 0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if 0 not in (b1, b2):  # only robot-ground contacts
                continue
            body = b2 if b1 == 0 else b1
            if body in self.foot_ids:
                self._mj.mj_contactForce(m, d, i, self._f6)
                force[self.foot_ids[body]] += abs(float(self._f6[0]))
            else:
                other += 1
        row = {}
        for leg, f in force.items():
            row[f"{leg}_contact_force"] = f
            row[f"{leg}_in_contact"] = f > 0.0
        for fid, leg in self.foot_ids.items():
            row[f"{leg}_foot_z"] = float(d.xpos[fid][2])
        row["non_foot_ground_contacts"] = other
        return row

    def row(self, step: int, action, reward, terminated, info: dict) -> dict:
        d = self.u.data
        roll, pitch, yaw = quat_to_rpy(d.qpos[3:7])
        r = {"step": step, "t": step * float(self.u.dt), **self.meta}
        r.update(
            torso_x=float(d.qpos[0]),
            torso_y=float(d.qpos[1]),
            torso_z=float(d.qpos[2]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            vel_x=float(d.qvel[0]),
            vel_y=float(d.qvel[1]),
            vel_z=float(d.qvel[2]),
            ang_vel_x=float(d.qvel[3]),
            ang_vel_y=float(d.qvel[4]),
            ang_vel_z=float(d.qvel[5]),
            reward=float(reward),
            terminated=bool(terminated),
        )
        r.update({f"info_{k}": float(v) for k, v in info.items()})
        for i, j in enumerate(self.joints):
            r[f"action_{j}"] = float(action[i])
            r[f"q_{j}"] = float(d.qpos[7 + i])
            r[f"qd_{j}"] = float(d.qvel[6 + i])
            r[f"force_{j}"] = float(d.actuator_force[i])
        r.update(self._contacts())
        return r
