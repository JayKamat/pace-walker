"""One 5 s clip of a candidate robot + its key facts. Each clip runs in its own process.
uv run python lineup_clip.py <name> <out.npz>
ARC-RL robots walk with their own hand-made gait; Menagerie models have no gait, so they
stand in their home pose while the camera circles them."""
import os, sys, json
os.environ["MUJOCO_GL"] = "glfw"
import numpy as np, mujoco
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MEN = ROOT / "data/external/mujoco_menagerie"
name, out = sys.argv[1], sys.argv[2]
W, H, STEPS = 480, 360, 100
MENAGERIE = {"spot": "boston_dynamics_spot", "go2": "unitree_go2", "go1": "unitree_go1", "anymal_c": "anybotics_anymal_c"}
frames = []

def facts(m, d, torso):
    fr = m.actuator_forcerange[:, 1]; jr = np.abs(m.jnt_actfrcrange[:, 1]); gear = m.actuator_gear[:, 0]
    motor = m.actuator_biastype[0] == 0  # plain torque motor: command x gear
    peak = float(fr.max()) if fr.max() > 0 else float(jr.max()) if jr.max() > 0 else (
        float((m.actuator_ctrlrange[:, 1] * gear).max()) if motor else None)
    return dict(mass_kg=float(m.body_mass.sum()), motors=int(m.nu), peak_nm=peak, height_m=float(d.xpos[torso][2]))

if name in MENAGERIE:
    m = mujoco.MjModel.from_xml_path(str(MEN / MENAGERIE[name] / "scene.xml")); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    torso = int(np.argmax(m.body_mass)); info = facts(m, d, torso); info["moves"] = "standing (no gait included)"
    R = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 2.2, -15
    n_sub = int(round(0.05 / m.opt.timestep))
    torque = m.actuator_biastype[0] == 0; q_home = d.qpos[7:7 + m.nu].copy()
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    for i in range(STEPS):
        cam.lookat[:] = d.xpos[torso]; cam.azimuth = 110 + 1.2 * i
        R.update_scene(d, cam); frames.append(R.render().copy())
        for _ in range(n_sub):
            if torque:  # torque motors: hold the home pose with a simple spring-damper
                d.ctrl[:] = np.clip(60 * (q_home - d.qpos[7:7 + m.nu]) - 3 * d.qvel[6:6 + m.nu], lo, hi)
            mujoco.mj_step(m, d)
    info["fell"] = bool(d.xpos[torso][2] < 0.5 * info["height_m"])
else:
    from pace.gait.cpg_check import _render_following_torso
    kw = dict(render_mode="rgb_array", width=W, height=H, default_camera_config={"distance": 2.6, "elevation": -15.0, "azimuth": 110.0})
    if name == "leaper_phys":
        from gaits import GaitEnv
        from pace.train.sac import SacWalker
        g = GaitEnv("leaper_phys", [0.0], "trot", **kw); g.reset(seed=0); env = g.env
        pol = SacWalker(env, ROOT / "runs/gaits_300000/trot_seed0/checkpoint.pt")
        step = lambda: g.step(pol.act()); moves = "trot generator + SAC (ours)"
    else:
        import gymnasium as gym
        from pace.sim.arcrl import register_envs, cpg_controller_class
        register_envs(); env = gym.make(f"{name.capitalize()}-v1", **kw); env.reset(seed=0)
        c = cpg_controller_class(name)(env, robot=name) if name != "leaper" else cpg_controller_class(name)(env, preset="medium")
        def step(): env.step(c.act()); c.step_phase()
        moves = "hand-made gait from ARC-RL"
    u = env.unwrapped; info = facts(u.model, u.data, 1); info["moves"] = moves
    x0 = float(u.data.qpos[0])
    for i in range(STEPS):
        frames.append(_render_following_torso(env)); step()
    info["walked_m"] = float(u.data.qpos[0]) - x0
np.savez_compressed(out, frames=np.array(frames), info=json.dumps(info)); print(name, info)
