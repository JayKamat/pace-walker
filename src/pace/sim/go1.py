"""Unitree Go1 in MuJoCo with a payload box and PACE terrain (robot ``go1``).

Concept: the Go1 is a real 12.7 kg quadruped with published masses and motor limits, so a
payload and the energy it costs are physically meaningful (unlike the scaled Leaper). Its model
comes from MuJoCo Menagerie and its walking task from MuJoCo Playground (Google DeepMind), both
fetched at pinned commits into ``data/external`` (``fetch_go1_assets``). ``Go1Env`` reproduces
Playground's Go1 joystick task (same sensors, action scaling, rewards and command sampling)
in plain CPU MuJoCo, and adds what PACE needs: a payload box of ``payload_frac`` x body mass
and a ``HeightTile`` (e.g. a Quincy lidar patch) as the ground.

Observation (48): body velocity (3), gyro (3), gravity in the body frame (3), joint angles
minus the standing pose (12), joint speeds (12), last action (12), command (3: forward m/s,
sideways m/s, turn rate rad/s). Action (12): joint targets = standing pose + 0.5 x action.
Control at 50 Hz (5 physics steps of 4 ms). Simulation only.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np

from pace.paths import DATA
from pace.sim.heightfield import HeightTile

EXTERNAL = DATA / "external"
PLAYGROUND_URL = "https://github.com/google-deepmind/mujoco_playground.git"
PLAYGROUND_SHA = "fa0f150cb82b350a6cbca8f4f56d25e2c9b3e93a"
MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_SHA = "1b86ece576591213e2b666ebf59508454200ca97"  # the commit Playground pins
GO1_TASK = "rss2025/mujoco_playground/_src/locomotion/go1/xmls"
GO1_ONNX = "rss2025/mujoco_playground/experimental/sim2sim/onnx/go1_policy.onnx"

CTRL_DT, SIM_DT = 0.02, 0.004
# Contact solver effort. Playground's GPU scenes use 1 Newton iteration for speed; on the CPU the
# solver stops early once converged, so MuJoCo's defaults cost no wall time here. With 1 iteration
# the heavy-lift robot at 75 kg fell in 9 of 100 job A walks, with these 1 of 100 (2026-11 check).
SOLVER_ITERATIONS, SOLVER_LS_ITERATIONS = 100, 50
ACTION_SCALE = 0.5
KP, KD = 35.0, 0.5
FEET = ("FR", "FL", "RR", "RL")
TRUNK = "trunk"
PAYLOAD_SIZE_M = (0.10, 0.07, 0.04)  # half sizes of the box strapped on the back
PAYLOAD_POS_M = (0.0, 0.0, 0.09)
START_MARGIN_M = 1.5
# Playground's Go1 joystick reward weights (multiplied by the control step, clipped at 0)
REWARD_SCALES = dict(
    tracking_lin_vel=1.0, tracking_ang_vel=0.5, lin_vel_z=-0.5, ang_vel_xy=-0.05,
    orientation=-5.0, dof_pos_limits=-1.0, pose=0.5, termination=-1.0, stand_still=-1.0,
    torques=-0.0002, action_rate=-0.01, energy=-0.001, feet_clearance=-2.0, feet_height=-0.2,
    feet_slip=-0.1, feet_air_time=0.1,
)  # fmt: skip
TRACKING_SIGMA, MAX_FOOT_HEIGHT = 0.25, 0.1
CMD_MAX = np.array([1.5, 0.8, 1.2])  # command amplitude: forward, sideways, turn
CMD_KEEP = np.array([0.9, 0.25, 0.5])  # chance a new command keeps that component non-zero
NOISE = dict(linvel=0.1, gyro=0.2, gravity=0.05, joint_pos=0.03, joint_vel=1.5)


def _sparse_clone(url: str, sha: str, dest: Path, paths: list[str]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    run = lambda *a, **k: subprocess.run(a, check=True, capture_output=True, **k)  # noqa: E731
    run("git", "clone", "--filter=blob:none", "--no-checkout", "--sparse", url, str(dest))
    run("git", "-C", str(dest), "sparse-checkout", "set", *paths)
    run("git", "-C", str(dest), "checkout", sha)


def fetch_go1_assets(root: Path | None = None) -> tuple[Path, Path]:
    """Download (once) the Playground Go1 task and the Menagerie Go1 model; returns
    (playground dir, menagerie Go1 dir). Both are Apache-2.0 / BSD-3 licensed."""
    root = Path(root or EXTERNAL)
    pg, men = root / "mujoco_playground", root / "mujoco_menagerie"
    if not (pg / GO1_TASK).exists():
        _sparse_clone(PLAYGROUND_URL, PLAYGROUND_SHA, pg,
                      [GO1_TASK, Path(GO1_ONNX).parent.as_posix()])  # fmt: skip
    if not (men / "unitree_go1" / "assets").exists():
        _sparse_clone(MENAGERIE_URL, MENAGERIE_SHA, men, ["unitree_go1"])
    # the Playground scene files reach the Go1 meshes through mujoco_playground/
    # mujoco_menagerie (its own checkout layout); point that at our copy so visual models load
    link = pg / GO1_TASK.split("/_src/")[0] / "mujoco_menagerie"
    if not link.exists() and link.parent.is_dir():
        link.symlink_to(os.path.relpath(men, link.parent), target_is_directory=True)
    return pg, men / "unitree_go1"


def pretrained_onnx() -> Path:
    """Playground's Go1 joystick policy, trained with PPO (flat and rough ground, +-1 kg)."""
    return fetch_go1_assets()[0] / GO1_ONNX


def body_mass_kg() -> float:
    return float(build_model().body_mass.sum())


def strip_visuals(spec) -> None:
    """Drop what only rendering needs (image textures and visual-only meshes) so a headless
    training env uses tens of MB instead of hundreds. Masses come from explicit inertials, so
    the physics is unchanged (checked by the caller)."""
    import mujoco

    for mat in spec.materials:
        mat.textures = [""] * len(mat.textures)
    for tex in list(spec.textures):
        spec.delete(tex)
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
    used = {g.meshname for g in spec.geoms}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)


def scale_spec(spec, s: float) -> None:
    """Scale the robot by ``s`` in length, the way animals and robots scale (dynamic
    similarity): lengths x s, masses x s^3, inertias x s^5, joint torques and stiffness x s^4,
    damping x s^4.5. Joint angles are unchanged. The ground is not scaled."""
    import numpy as np

    if s == 1.0:
        return
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.pos = np.asarray(b.pos) * s
        b.ipos = np.asarray(b.ipos) * s
        b.mass = b.mass * s**3
        b.inertia = np.asarray(b.inertia) * s**5
    for g in spec.geoms:
        if g.name == "floor":
            continue
        g.pos = np.asarray(g.pos) * s
        g.size = np.asarray(g.size) * s
        if not np.isnan(np.asarray(g.fromto)).any():
            g.fromto = np.asarray(g.fromto) * s
    for mesh in spec.meshes:
        mesh.scale = np.asarray(mesh.scale) * s
    for site in spec.sites:
        site.pos = np.asarray(site.pos) * s
        site.size = np.asarray(site.size) * s
    for j in spec.joints:
        j.pos = np.asarray(j.pos) * s
        j.armature = j.armature * s**5
        j.damping = j.damping * s**4.5
        j.frictionloss = j.frictionloss * s**4
    for a in spec.actuators:
        a.forcerange = np.asarray(a.forcerange) * s**4
    for k in spec.keys:
        q = np.asarray(k.qpos).copy()
        if q.size >= 3:
            q[2] *= s
            k.qpos = q


def start_x(terrain: HeightTile, start: str = "west") -> float:
    """Where on the patch (meters east of its centre) the robot starts: ``START_MARGIN_M`` in
    from the west edge (walks and routes), or the centre (training, commands in any direction)."""
    return 0.0 if start == "center" else -terrain.half_m + START_MARGIN_M


# where the load sits (Go1 units, scaled with the robot): (x, y, z, half sizes) per box, mass
# shared equally. "top": one box on the back (default); "panniers": two packs hanging low on the
# sides, like a pack animal's saddle bags; "top_front": the box 10 cm forward of the centre;
# "top_high": a tall stack, 20 cm up.
PAYLOAD_LAYOUTS = {
    "top": [((0.0, 0.0, 0.09), (0.10, 0.07, 0.04))],
    "panniers": [
        ((0.0, 0.09, -0.01), (0.10, 0.03, 0.05)),
        ((0.0, -0.09, -0.01), (0.10, 0.03, 0.05)),
    ],
    "top_front": [((0.10, 0.0, 0.09), (0.10, 0.07, 0.04))],
    "top_high": [((0.0, 0.0, 0.20), (0.10, 0.07, 0.04))],
    # one pod slung under the belly; "belly_gyro" puts the same pod on a two-axis gimbal whose
    # motors hold it level (HYPOTHETICAL gyro-stabilised pod, see Go1Env._gyro)
    "belly": [((0.0, 0.0, -0.15), (0.10, 0.07, 0.04))],
    "belly_gyro": [((0.0, 0.0, -0.15), (0.10, 0.07, 0.04))],
}
# lidar height scan (perception): ground heights on a grid around the robot, in its heading
# frame (Go1 units, scaled with the robot), refreshed at the lidar rate. Values are the trunk's
# height above each point minus its standing height (m / scale), clipped to +-SCAN_CLIP.
SCAN_X, SCAN_Y = np.linspace(-0.4, 0.8, 7), np.linspace(-0.3, 0.3, 5)
SCAN_N, SCAN_CLIP, SCAN_EVERY = SCAN_X.size * SCAN_Y.size, 1.0, 5  # 35 points, 10 Hz
# slip sense (proprioception): per foot, how fast it slides while in stance (leg kinematics +
# IMU), low-passed over SLIP_TAU_S, in m/s / robot scale; appended after the scan
SLIP_N, SLIP_TAU_S = 4, 0.2
# ground facts under each foot (RMA-style "extrinsics", pace.sim.ground): per foot its grip
# (Coulomb mu, as (mu - 0.6) / 0.3) and its softness (sinkage / 5 cm); FR, FL, RR, RL grips
# then sinkages. Written by pace.sim.ground.GroundEnv (true values, training) or by the
# adaptation module (pace.adapt, estimated from the last second of the robot's own sensing)
EXT_N = 8
# scan noise (training, HYPOTHETICAL lidar): per-point noise, per-episode bias, dropped points,
# and occluded chunks (a block of points missing for 0.2-1 s, as behind a rock)
SCAN_NOISE_M, SCAN_BIAS_M, SCAN_DROP, SCAN_CHUNK_P = 0.03, 0.05, 0.05, 0.02
# gyro pod gimbal: bandwidth (Hz), damping ratio, motor limit (N·m) — HYPOTHETICAL values
GYRO_HZ, GYRO_DAMPING, GYRO_MAX_NM = 8.0, 1.0, 300.0


def build_model(payload_frac: float = 0.0, terrain: HeightTile | None = None,
                start: str = "west", payload_body: bool = False, visual: bool = True,
                scale: float = 1.0, payload_layout: str = "top",
                cinematic: bool = False, chaos: bool = False,
                floor_picture: np.ndarray | None = None):  # fmt: skip
    """Compile the Go1 scene: flat floor, or ``terrain`` as a heightfield with the robot
    starting at ``start_x``; plus a payload box if ``payload_frac`` (or ``payload_body``, which
    always adds the box so its mass can be changed per episode). ``cinematic`` changes only the
    look (sky, sun, shadows; ``pace.sim.look.style_spec``), never the physics. ``chaos`` adds the
    obstacle slots of ``pace.sim.chaos`` (parked out of the way until a chaos run uses them).
    ``floor_picture`` (RGB, row 0 = south) paints the terrain instead, e.g. ground types."""
    import mujoco

    pg, men = fetch_go1_assets()
    xmls = pg / GO1_TASK
    scene = "scene_mjx_feetonly_flat_terrain.xml" if terrain is None else (
        "scene_mjx_feetonly_rough_terrain.xml")  # fmt: skip
    spec = mujoco.MjSpec.from_file(str(xmls / scene))
    spec.meshdir = str(men / "assets")
    for a in [*spec.textures, *spec.hfields]:  # scene files sit next to the scene
        if a.file.startswith("assets/"):
            a.file = str(xmls / a.file)
    scale_spec(spec, scale)
    robot_kg = sum(b.mass for b in spec.bodies)
    if not visual:
        strip_visuals(spec)
    if terrain is not None:
        h = spec.hfields[0]
        span = max(float(terrain.z.max() - terrain.z.min()), 1e-3)
        h.file = ""
        h.nrow = h.ncol = terrain.z.shape[0]
        h.size = [terrain.half_m, terrain.half_m, span, 0.2]
        h.userdata = ((terrain.z - terrain.z.min()) / span).ravel().tolist()
        x0 = start_x(terrain, start)
        z0 = float(terrain.height_at(x0, 0.0))
        spec.geom("floor").pos = [-x0, 0.0, float(terrain.z.min()) - z0]
        if visual:  # paint the lidar map (hillshade tinted by slope) onto the ground
            import tempfile

            from PIL import Image

            from pace.sim.heightfield import terrain_image

            png = Path(tempfile.mkdtemp(prefix="pace_tex_")) / "terrain.png"
            if floor_picture is not None:
                picture = floor_picture
            elif cinematic:
                from pace.sim.look import natural_image

                picture = natural_image(terrain)
            else:
                picture = terrain_image(terrain)
            Image.fromarray(picture[::-1]).save(png)  # image row 0 = north
            spec.add_texture(name="lidar", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
            spec.add_material(name="lidar", textures=["", "lidar"], texuniform=False,
                              texrepeat=[1, 1])  # fmt: skip
            spec.geom("floor").material = "lidar"
    if payload_frac > 0 or payload_body:
        # its own body: the trunk's inertia is given explicitly, so a geom added to the trunk
        # itself would not change its mass
        boxes = PAYLOAD_LAYOUTS[payload_layout]
        if payload_layout.endswith("_gyro"):  # the pod turns about its own centre on a gimbal
            ((pivot, _),) = boxes
            body = spec.body(TRUNK).add_body(name="payload", pos=[v * scale for v in pivot])
            for name, axis in (("pod_roll", [1, 0, 0]), ("pod_pitch", [0, 1, 0])):
                body.add_joint(
                    name=name,
                    type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=axis,
                    range=[-1.0, 1.0],
                    limited=True,
                    damping=0.1,
                )
            for k in spec.keys:  # the standing pose holds the pod level
                k.qpos = [*k.qpos, 0.0, 0.0]
                if len(k.qvel):
                    k.qvel = [*k.qvel, 0.0, 0.0]
            boxes = [((0.0, 0.0, 0.0), half) for _, half in boxes]
        else:
            body = spec.body(TRUNK).add_body(name="payload", pos=[0.0, 0.0, 0.0])
        for pos, half in boxes:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[v * scale for v in pos],
                          size=[v * scale for v in half],
                          mass=max(payload_frac * robot_kg, 1e-6) / len(boxes),
                          contype=0, conaffinity=0, rgba=[0.9, 0.45, 0.1, 1])  # fmt: skip
    if chaos:
        from pace.sim.chaos import add_obstacle_bodies

        add_obstacle_bodies(spec, scale)
    if cinematic and visual:
        from pace.sim.look import style_spec

        style_spec(spec, terrain is not None)
    m = spec.compile()
    m.opt.timestep = SIM_DT
    m.opt.ccd_iterations = 20
    m.opt.iterations, m.opt.ls_iterations = SOLVER_ITERATIONS, SOLVER_LS_ITERATIONS
    m.dof_damping[6:] = KD * scale**4.5
    m.actuator_gainprm[:, 0] = KP * scale**4
    m.actuator_biasprm[:, 1] = -KP * scale**4
    if cinematic:
        from pace.sim.look import style_model

        style_model(m, arrow_m=0.4 * scale)
    else:
        m.vis.headlight.ambient[:] = 0.45
        m.vis.headlight.diffuse[:] = 0.6
    return m


ROUTE_SPEED_MPS = 0.8  # forward command while following a route
ROUTE_TURN_GAIN, ROUTE_TURN_MAX = 2.0, 1.2  # turn rate = gain x heading error, rad/s
FALL_UPRIGHT = 0.3  # trunk tipped past ~70 degrees counts as a fall


def route_command(env, follower, speed: float = ROUTE_SPEED_MPS) -> tuple[float, float, float]:
    """Steering for a route: forward ``speed`` (slower while turning hard) and a turn rate
    toward the route follower's pure-pursuit point. Updates the follower's progress."""
    from pace.core.geometry import wrap_angle, yaw_of

    target = follower.target_yaw(env.data.qpos[:2])
    err = wrap_angle(target - yaw_of(env.data.qpos[3:7]))
    turn = float(np.clip(ROUTE_TURN_GAIN * err, -ROUTE_TURN_MAX, ROUTE_TURN_MAX))
    return (speed * max(0.2, float(np.cos(err))), 0.0, turn)


class Go1Env(gym.Env):
    """Playground's Go1 joystick task on PACE ground with a payload (CPU MuJoCo).

    ``command`` fixes the command (forward, sideways, turn); None samples it like Playground
    (a new one every ~5 s on average). ``randomize`` applies Playground's physics
    randomisation each reset (friction, link masses, +-1 kg, centre of mass, joint offsets).
    ``noise`` adds its sensor noise to the observation.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    HOME_KEY = "home"  # keyframe with the standing pose
    TRUNK_BODY = TRUNK
    MAX_FOOT_HEIGHT = MAX_FOOT_HEIGHT  # swing height the reward asks for (m)
    TORSO_JITTER_KG = 1.0  # randomisation: mass added to or taken from the torso
    CAMERA_M = 1.6  # render distance

    def _build(self, payload_frac, terrain, start, payload_body):
        return build_model(payload_frac, terrain, start, payload_body, self.visual, self.scale,
                           self.payload_layout, self.cinematic, self.chaos,
                           self.floor_picture)  # fmt: skip

    def _setup_sensors(self, m) -> None:
        self.imu = m.site("imu").id
        self.feet_sites = np.array([m.site(f).id for f in FEET])
        self._sens = {n: (m.sensor_adr[m.sensor(n).id], m.sensor_dim[m.sensor(n).id])
                      for n in ["gyro", "local_linvel", "global_linvel", "global_angvel",
                                "upvector", *[f"{f}_global_linvel" for f in FEET],
                                *[f"{f}_floor_found" for f in FEET]]}  # fmt: skip

    def __init__(self, payload_frac: float = 0.0, terrain: HeightTile | None = None,
                 command=None, randomize: bool = False, noise: bool = True,
                 max_steps: int = 1000, random_yaw: bool | None = None,
                 payload_range: tuple[float, float] | None = None, start: str = "west",
                 render_mode: str | None = None, width: int = 640, height: int = 360,
                 visual: bool = True, rest_start: bool = False,
                 knee_nm: float | None = None, scale: float = 1.0,
                 motor_peak_nm: float | None = None, motor_rated_nm: float | None = None,
                 thermal_tau_s: float = 30.0, payload_layout: str = "top",
                 fall_upright: float = 0.0, height_scan: bool = False,
                 scan_noise: bool | None = None, cinematic: bool = False,
                 chaos: bool = False, floor_picture: np.ndarray | None = None,
                 slip_obs: bool = False, ext_obs: bool = False):  # fmt: skip
        import mujoco

        self.ext_obs = bool(ext_obs)  # the walker gets the ground facts (EXT_N inputs)
        self.extrinsics = np.zeros(EXT_N)
        self.ext_override = False  # True: an estimator writes extrinsics, not the ground

        self.slip_obs = bool(slip_obs)  # the walker also feels its feet slip (SLIP_N inputs)
        self._slip = np.zeros(SLIP_N)
        self.speed_scale = 1.0  # a reflex may scale the command (pace.sim.ground.ReflexEnv)
        self.floor_picture = floor_picture  # paints the terrain (look only, pace.sim.ground)
        self.substep_hook = None  # called before every physics step (pace.sim.ground)
        self.chaos = bool(chaos)  # obstacle slots for chaos runs (pace.sim.chaos)
        self.cinematic = bool(cinematic)  # presentation look only (pace.sim.look)
        self.payload_layout = payload_layout
        # an episode ends when the trunk's up-vector z drops below this: 0 is Playground's
        # rule (upside down); FALL_UPRIGHT (0.3, ~70 deg) matches how route runs count a fall
        self.fall_upright = float(fall_upright)
        # perception: a lidar height scan appended to the 48 observations (see SCAN_*)
        self.height_scan = bool(height_scan)
        self.scan_noise = noise if scan_noise is None else bool(scan_noise)
        self._scan = np.zeros(SCAN_N)
        self.scan_world, self.scan_valid = np.zeros((SCAN_N, 3)), np.zeros(SCAN_N, dtype=bool)
        self._scan_bias, self._chunk, self._chunk_left = 0.0, None, 0

        # motor heat model: every joint may use ``motor_peak_nm`` in bursts, but once its
        # running RMS torque (time constant ``thermal_tau_s``) passes ``motor_rated_nm`` it is
        # held to the rated torque until it cools to 90 % of it
        self.motor_peak_nm, self.motor_rated_nm = motor_peak_nm, motor_rated_nm
        self.thermal_tau_s = thermal_tau_s

        self.scale = scale  # a geometrically scaled robot (hypothetical, see scale_spec)
        if scale != 1.0:
            self.MAX_FOOT_HEIGHT = type(self).MAX_FOOT_HEIGHT * scale
            self.TORSO_JITTER_KG = type(self).TORSO_JITTER_KG * scale**3
            self.CAMERA_M = type(self).CAMERA_M * scale

        self.rest_start = rest_start  # True: start at rest (walk table, routes)
        self.visual = visual  # False: no textures or visual meshes (training, evaluation)

        self.payload_frac, self.terrain, self.start = float(payload_frac), terrain, start
        self.payload_range = payload_range  # draw the load per episode (training)
        self.model = self._build(payload_frac, terrain, start, payload_range is not None)
        self.data = mujoco.MjData(self.model)
        self.dt = CTRL_DT
        self.n_sub = int(round(CTRL_DT / SIM_DT))
        self.fixed_command = None if command is None else np.asarray(command, float)
        self.randomize, self.noise, self.max_steps = randomize, noise, max_steps
        self.random_yaw = (terrain is None) if random_yaw is None else random_yaw
        self.render_mode, self._size = render_mode, (height, width)
        self._renderer = None
        m = self.model
        if motor_peak_nm is not None:
            m.actuator_forcerange[:] = np.array([-motor_peak_nm, motor_peak_nm])
        self.heat = np.zeros(m.nu)  # running mean of torque squared, per joint
        self.derated = np.zeros(m.nu, dtype=bool)
        if knee_nm is not None:  # stronger knee motors (e.g. the Go2's 45.43 N·m)
            for i in range(m.nu):
                if "calf" in m.actuator(i).name or "KFE" in m.actuator(i).name:
                    m.actuator_forcerange[i] = (-knee_nm, knee_nm)
        self.home = m.keyframe(self.HOME_KEY).qpos.copy()
        nj = m.nu  # the 12 leg joints; a gyro pod's gimbal joints come after them
        self.qj, self.vj = slice(7, 7 + nj), slice(6, 6 + nj)
        self.default_pose = self.home[self.qj].copy()
        lo, hi = m.jnt_range[1 : 1 + nj].T
        self.soft_lo, self.soft_hi = lo * 0.95, hi * 0.95
        self.trunk = m.body(self.TRUNK_BODY).id
        self.floor = m.geom("floor").id
        self._setup_sensors(m)
        self._nominal = dict(friction=m.geom_friction[self.floor, 0], mass=m.body_mass.copy(),
                             ipos=m.body_ipos[self.trunk].copy(), qpos0=m.qpos0.copy())  # fmt: skip
        self.payload_id = m.body("payload").id if self.payload_range or payload_frac > 0 else None
        self.robot_kg = float(m.body_mass.sum()) - (
            float(m.body_mass[self.payload_id]) if self.payload_id is not None else 0.0
        )
        self.gyro_dofs = self.gyro_jnts = None
        if self.payload_layout.endswith("_gyro"):
            self.gyro_jnts = [m.joint(n).id for n in ("pod_roll", "pod_pitch")]
            self.gyro_dofs = [int(m.jnt_dofadr[j]) for j in self.gyro_jnts]
            b = self.payload_id
            self._pod_inertia_per_kg = m.body_inertia[b] / m.body_mass[b]  # box: inertia ∝ mass
        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), np.float32)
        n_obs = (48 + (SCAN_N if self.height_scan else 0) + (SLIP_N if self.slip_obs else 0)
                 + (EXT_N if self.ext_obs else 0))  # fmt: skip
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.command = np.zeros(3)
        self.last_act = np.zeros(m.nu)

    # -- sensors --------------------------------------------------------------------------
    def sensor(self, name: str) -> np.ndarray:
        adr, dim = self._sens[name]
        return self.data.sensordata[adr : adr + dim]

    def feet_pos(self) -> np.ndarray:
        """(4, 3) world positions of the feet."""
        return self.data.site_xpos[self.feet_sites]

    def contacts(self) -> np.ndarray:
        return np.array([self.sensor(f"{f}_floor_found")[0] > 0 for f in FEET])

    def feet_vel_xy(self) -> np.ndarray:
        return np.stack([self.sensor(f"{f}_global_linvel")[:2] for f in FEET])

    def gravity(self) -> np.ndarray:
        return self.data.site_xmat[self.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def ground_z(self, x: float, y: float) -> float:
        """World height of the ground under (x, y)."""
        if self.terrain is None:
            return 0.0
        t = self.terrain
        x0 = start_x(t, self.start)
        return float(t.height_at(x + x0, y)) - float(t.height_at(x0, 0))

    def observation(self) -> np.ndarray:
        d, rng, k = self.data, self.np_random, float(self.noise)
        n = lambda v, s: v + (2 * rng.random(v.shape) - 1) * k * s  # noqa: E731
        return np.hstack([
            n(self.sensor("local_linvel"), NOISE["linvel"]), n(self.sensor("gyro"), NOISE["gyro"]),
            n(self.gravity(), NOISE["gravity"]),
            n(d.qpos[self.qj], NOISE["joint_pos"]) - self.default_pose,
            n(d.qvel[self.vj], NOISE["joint_vel"]), self.last_act, self.command * self.speed_scale,
            *([self._scan] if self.height_scan else []),
            *([n(self._slip, 0.05)] if self.slip_obs else []),
            *([self.extrinsics] if self.ext_obs else []),
        ]).astype(np.float32)  # fmt: skip

    def scan_points(self) -> np.ndarray:
        """(SCAN_N, 2) world x, y of the scan grid around the trunk, turned to its heading."""
        from pace.core.geometry import yaw_of

        yaw = yaw_of(self.data.qpos[3:7])
        gx, gy = np.meshgrid(SCAN_X * self.scale, SCAN_Y * self.scale)
        c, s_ = np.cos(yaw), np.sin(yaw)
        x, y = gx.ravel(), gy.ravel()
        return np.column_stack([c * x - s_ * y, s_ * x + c * y]) + self.data.qpos[:2]

    def _update_scan(self) -> None:
        if not self.height_scan:
            return
        p = self.scan_points()
        if self.terrain is None:
            ground = np.zeros(len(p))
        else:
            x0 = start_x(self.terrain, self.start)
            ground = self.terrain.height_at(p[:, 0] + x0, p[:, 1]) - self.terrain.height_at(x0, 0)
        stand = self.home[2]
        h = (self.data.qpos[2] - ground - stand) / self.scale
        if self.scan_noise:
            rng = self.np_random
            h = h + self._scan_bias + rng.normal(0.0, SCAN_NOISE_M, h.shape)
            h[rng.random(h.shape) < SCAN_DROP] = 0.0  # dropped returns read as "level"
            if self._chunk_left <= 0 and rng.random() < SCAN_CHUNK_P * SCAN_EVERY:
                r0, c0 = rng.integers(0, SCAN_Y.size - 1), rng.integers(0, SCAN_X.size - 2)
                self._chunk = (r0, c0, int(rng.integers(2, 4)), int(rng.integers(2, 5)))
                self._chunk_left = int(rng.integers(10, 51))
            if self._chunk_left > 0:
                r0, c0, nr, nc = self._chunk
                grid = h.reshape(SCAN_Y.size, SCAN_X.size)
                grid[r0 : r0 + nr, c0 : c0 + nc] = 0.0
                self._chunk_left -= SCAN_EVERY
        self._scan = np.clip(h, -SCAN_CLIP, SCAN_CLIP)
        # for drawing what the walker saw: where each return landed (world x, y, the ground
        # height the reading implies) and whether it was a real return or a dropped one (0)
        z_seen = self.data.qpos[2] - stand - self._scan * self.scale
        self.scan_world = np.column_stack([p, z_seen])
        self.scan_valid = self._scan != 0.0

    # -- episode --------------------------------------------------------------------------
    def _sample_command(self) -> np.ndarray:
        rng = self.np_random
        y = rng.uniform(-CMD_MAX, CMD_MAX)
        z = rng.random(3) < CMD_KEEP
        w = rng.random(3) < 0.5
        return self.command - w * (self.command - y * z)

    def _next_command_steps(self) -> int:
        return int(round(self.np_random.exponential() * 5.0 / CTRL_DT))

    def _randomize_physics(self) -> None:
        m, nom, rng = self.model, self._nominal, self.np_random
        m.geom_friction[self.floor, 0] = rng.uniform(0.4, 1.0)
        m.body_ipos[self.trunk] = nom["ipos"] + rng.uniform(-0.05, 0.05, 3)
        m.body_mass[:] = nom["mass"] * rng.uniform(0.9, 1.1, m.nbody)
        m.body_mass[self.trunk] += rng.uniform(-self.TORSO_JITTER_KG, self.TORSO_JITTER_KG)
        m.qpos0[self.qj] = nom["qpos0"][self.qj] + rng.uniform(-0.05, 0.05, m.nu)

    def set_command(self, command) -> None:
        """Steer: (forward m/s, sideways m/s, turn rad/s)."""
        self.command = np.asarray(command, dtype=float)

    def reset(self, *, seed=None, options=None):
        import mujoco

        super().reset(seed=seed)
        rng = self.np_random
        if self.randomize:
            self._randomize_physics()
        if self.motor_rated_nm is not None:  # motors start cool (training: at a random heat)
            self.heat[:] = 0.0
            if self.randomize:  # episodes are short, so also practise with already-hot motors
                self.heat[:] = rng.uniform(0.0, (1.1 * self.motor_rated_nm) ** 2)
            self.derated[:] = np.sqrt(self.heat) > self.motor_rated_nm
            self.model.actuator_forcerange[:] = np.array([-self.motor_peak_nm, self.motor_peak_nm])
        if self.payload_range is not None:
            self.payload_frac = float(rng.uniform(*self.payload_range))
            self.model.body_mass[self.payload_id] = self.payload_frac * self.robot_kg
            if self.gyro_dofs is not None:  # a pod on joints needs its true inertia
                self.model.body_inertia[self.payload_id] = (
                    self._pod_inertia_per_kg * self.model.body_mass[self.payload_id]
                )
        qpos, qvel = self.home.copy(), np.zeros(self.model.nv)
        if self.terrain is None:
            qpos[:2] += rng.uniform(-0.5, 0.5, 2)
        yaw = rng.uniform(-3.14, 3.14) if self.random_yaw else 0.0
        qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        qpos[2] += self.ground_z(qpos[0], qpos[1]) + (0.02 if self.terrain is not None else 0)
        if not self.rest_start:  # Playground starts episodes with a random push
            qvel[:6] = rng.uniform(-0.5, 0.5, 6)
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        self.data.ctrl[:] = qpos[self.qj]
        mujoco.mj_forward(self.model, self.data)
        if self.fixed_command is not None:
            self.command = self.fixed_command.copy()
        else:
            self.command = rng.uniform(-CMD_MAX, CMD_MAX)
        self._cmd_steps = self._next_command_steps()
        self.last_act = np.zeros(self.model.nu)
        self.last_last_act = np.zeros(self.model.nu)
        self.air_time, self.swing_peak = np.zeros(4), np.zeros(4)
        self.last_contact = np.zeros(4, dtype=bool)
        self.steps = 0
        self._slip[:] = 0.0
        self.speed_scale = 1.0
        if not self.ext_override:  # firm ground until a ground model says otherwise
            mu = float(self.model.geom_friction[self.floor, 0])
            self.extrinsics[:] = 0.0
            self.extrinsics[:4] = (mu - 0.6) / 0.3
        if self.height_scan:
            rng = self.np_random
            self._scan_bias = rng.uniform(-SCAN_BIAS_M, SCAN_BIAS_M) if self.scan_noise else 0.0
            self._chunk_left = 0
            self._update_scan()
        return self.observation(), self._info()

    def _update_heat(self) -> None:
        tau = self.data.actuator_force
        self.heat += CTRL_DT / self.thermal_tau_s * (tau**2 - self.heat)
        rms = np.sqrt(self.heat)
        self.derated = np.where(self.derated, rms > 0.9 * self.motor_rated_nm,
                                rms > self.motor_rated_nm)  # fmt: skip
        limit = np.where(self.derated, self.motor_rated_nm, self.motor_peak_nm)
        self.model.actuator_forcerange[:, 0], self.model.actuator_forcerange[:, 1] = -limit, limit

    def _fallen(self) -> bool:
        """Episode-ending fall: by default Playground's rule for the Go1 (upside down); with
        ``fall_upright`` set, any tilt past it (e.g. ``FALL_UPRIGHT``, the route-run rule)."""
        return bool(self.sensor("upvector")[2] < self.fall_upright)

    def place(self, x: float, y: float, yaw: float) -> None:
        """Stand the robot up at (x, y) facing ``yaw``, at rest (route runs: after a fall)."""
        import mujoco

        qpos = self.home.copy()
        qpos[:2] = x, y
        qpos[2] += self.ground_z(x, y) + 0.02
        qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qpos[:], self.data.qvel[:] = qpos, 0.0
        self.data.ctrl[:] = qpos[self.qj]
        mujoco.mj_forward(self.model, self.data)
        self.last_act = np.zeros(self.model.nu)
        self.last_last_act = np.zeros(self.model.nu)
        self.air_time, self.swing_peak = np.zeros(4), np.zeros(4)
        self.last_contact = np.zeros(4, dtype=bool)
        self._update_scan()

    def _gyro(self) -> None:
        """Gyro-stabilised pod: the gimbal motors push the pod's up axis back to vertical with a
        PD law tuned to ``GYRO_HZ`` for the pod's current inertia, limited to ``GYRO_MAX_NM``. The
        reaction torque acts on the trunk (it is a joint torque)."""
        d, m, b = self.data, self.model, self.payload_id
        up = d.xmat[b].reshape(3, 3)[:, 2]
        tilt = np.cross(up, [0.0, 0.0, 1.0])  # rotation (world) that levels the pod
        inertia = float(m.body_inertia[b].max())
        w = 2 * np.pi * GYRO_HZ
        torque = inertia * (w * w * tilt - 2 * GYRO_DAMPING * w * d.cvel[b][:3])
        for j, dof in zip(self.gyro_jnts, self.gyro_dofs, strict=True):
            d.qfrc_applied[dof] = float(np.clip(torque @ d.xaxis[j], -GYRO_MAX_NM, GYRO_MAX_NM))

    def upright(self) -> float:
        """Cosine of the trunk's tilt: 1 standing level, 0 on its side."""
        return float(self.sensor("upvector")[2])

    def _info(self) -> dict:
        return {"x_position": float(self.data.qpos[0]), "y_position": float(self.data.qpos[1])}

    def step(self, action):
        import mujoco

        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.data.ctrl[:] = self.default_pose + ACTION_SCALE * a
        for _ in range(self.n_sub):
            if self.gyro_dofs is not None:
                self._gyro()
            if self.substep_hook is not None:  # e.g. pace.sim.ground: per-foot ground contact
                self.substep_hook()
            mujoco.mj_step(self.model, self.data)
        if self.motor_rated_nm is not None:
            self._update_heat()
        self.steps += 1
        if self.height_scan and self.steps % SCAN_EVERY == 0:
            self._update_scan()
        contact = self.contacts()
        first_contact = (self.air_time > 0) & (contact | self.last_contact)
        if self.slip_obs:  # stance-foot speed, low-passed (0 for a foot in the air)
            v = np.linalg.norm(self.feet_vel_xy(), axis=1) * contact / self.scale
            self._slip += CTRL_DT / (SLIP_TAU_S + CTRL_DT) * (v - self._slip)
        self.air_time += CTRL_DT
        feet = self.feet_pos()
        feet_z = feet[:, 2] - np.array([self.ground_z(*p[:2]) for p in feet])
        self.swing_peak = np.maximum(self.swing_peak, feet_z)
        terminated = self._fallen()
        terms = self._rewards(a, contact, first_contact, feet_z, terminated)
        reward = float(np.clip(sum(REWARD_SCALES[k] * v for k, v in terms.items()) * CTRL_DT,
                               0.0, 1e4))  # fmt: skip
        self.last_last_act, self.last_act = self.last_act, a
        self._cmd_steps -= 1
        if self.fixed_command is None and self._cmd_steps <= 0:
            self.command = self._sample_command()
            self._cmd_steps = self._next_command_steps()
        self.air_time *= ~contact
        self.swing_peak *= ~contact
        self.last_contact = contact
        truncated = self.steps >= self.max_steps or self._off_patch()
        info = {**self._info(), **{f"reward_{k}": v for k, v in terms.items()}}
        return self.observation(), reward, terminated, truncated, info

    def _off_patch(self) -> bool:
        """Near the edge of the height patch: end the episode before the robot walks off it."""
        if self.terrain is None:
            return False
        x = float(self.data.qpos[0]) + start_x(self.terrain, self.start)
        lim = self.terrain.half_m - 0.5  # 1 m of slack behind the west-edge start
        return abs(x) > lim or abs(float(self.data.qpos[1])) > lim

    def _rewards(self, act, contact, first_contact, feet_z, done) -> dict:
        d, cmd = self.data, self.command * self.speed_scale
        moving = float(np.linalg.norm(cmd) > 0.01)
        q = d.qpos[self.qj]
        lin, gyro = self.sensor("local_linvel"), self.sensor("gyro")
        feet_v = self.feet_vel_xy()
        torque = d.actuator_force
        out = q - self.soft_hi
        under = self.soft_lo - q
        return dict(
            tracking_lin_vel=np.exp(-np.sum((cmd[:2] - lin[:2]) ** 2) / TRACKING_SIGMA),
            tracking_ang_vel=np.exp(-((cmd[2] - gyro[2]) ** 2) / TRACKING_SIGMA),
            lin_vel_z=self.sensor("global_linvel")[2] ** 2,
            ang_vel_xy=float(np.sum(self.sensor("global_angvel")[:2] ** 2)),
            orientation=float(np.sum(self.sensor("upvector")[:2] ** 2)),
            stand_still=float(np.sum(np.abs(q - self.default_pose))) * (1 - moving),
            termination=float(done),
            pose=float(np.exp(-np.sum((q - self.default_pose) ** 2 * np.tile([1, 1, 0.1], 4)))),
            # torque and power grow with size (x s^4 and x s^3.5 for a scaled robot): divide
            # them out so a scaled robot is judged like the Go1 the reward was designed for
            torques=float(np.sqrt(np.sum(torque**2)) + np.sum(np.abs(torque))) / self.scale**4,
            action_rate=float(np.sum((act - self.last_act) ** 2)),
            energy=float(np.sum(np.abs(d.qvel[self.vj]) * np.abs(torque))) / self.scale**3.5,
            feet_slip=float(np.sum(np.sum(feet_v**2, axis=1) * contact)) * moving,
            feet_clearance=float(np.sum(np.abs(feet_z - self.MAX_FOOT_HEIGHT)
                                        * np.sqrt(np.linalg.norm(feet_v, axis=1)))),
            feet_height=float(np.sum((self.swing_peak / self.MAX_FOOT_HEIGHT - 1) ** 2
                                     * first_contact)) * moving,
            feet_air_time=float(np.sum((self.air_time - 0.1) * first_contact)) * moving,
            dof_pos_limits=float(np.sum(np.clip(out, 0, None)) + np.sum(np.clip(under, 0, None))),
        )  # fmt: skip

    def render(self):
        import mujoco

        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self._size)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._cam.distance, self._cam.elevation, self._cam.azimuth = self.CAMERA_M, -15, 120
        self._cam.lookat[:] = self.data.xpos[self.trunk]
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
