"""Presentation look for MuJoCo scenes: sky, sun with soft shadows, materials, and overlays.

Concept: the same physics, drawn so a viewer can *see* why the robot stays up. ``style_spec``
changes only how the scene looks (sky, lights, haze, shadow quality, anti-aliasing, robot
materials); it never touches masses, contacts or motors, so a walker behaves exactly as in
the plain scene. ``draw_balance`` adds marker geoms to a rendered scene each frame: the
centre of mass and its drop line, the polygon spanned by the feet, the feet in contact, the
capture point (where a foot must land to stop; see ``pace.sim.balance``) and a fading trail
of footprints. Colours: green = balanced, amber = margin under 5 cm, red = capture point
outside the feet. Simulation only.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SKY_TOP, SKY_HORIZON = (0.32, 0.52, 0.78), (0.86, 0.90, 0.95)
SUN_DIR = (-0.45, 0.35, -1.0)
GREEN, AMBER, RED = (0.20, 0.85, 0.40, 0.9), (1.0, 0.72, 0.15, 0.9), (0.95, 0.25, 0.2, 0.95)
COM_RGBA = (1.0, 1.0, 1.0, 1.0)
CAPTURE_RGBA = (0.25, 0.75, 1.0, 0.95)
WARN_MARGIN_M = 0.05
TRAIL_LEN = 160


def style_spec(spec, terrain: bool, track_body: str = "trunk") -> None:
    """Make a ``mujoco.MjSpec`` look presentation-ready (call before ``compile``). The sun
    follows ``track_body`` so the robot always casts a sharp shadow."""
    import mujoco

    spec.add_texture(
        name="pace_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=list(SKY_TOP),
        rgb2=list(SKY_HORIZON),
        width=512,
        height=3072,
    )
    v = spec.visual
    v.quality.shadowsize = 8192
    v.quality.offsamples = 8
    v.headlight.ambient = [0.25, 0.25, 0.27]
    v.headlight.diffuse = [0.35, 0.35, 0.35]
    v.headlight.specular = [0.05, 0.05, 0.05]
    v.map.haze = 0.25
    v.rgba.haze = [*SKY_HORIZON, 1.0]
    v.map.fogstart, v.map.fogend = 25.0, 60.0
    v.rgba.fog = [*SKY_HORIZON, 1.0]
    v.map.shadowclip = 20.0
    v.map.shadowscale = 0.6
    v.scale.contactwidth = 0.08
    v.scale.contactheight = 0.01
    v.rgba.contactforce = [1.0, 0.88, 0.2, 0.9]
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    for light in list(spec.lights):  # the Playground scene's spotlight is replaced by a sun
        spec.delete(light)
    # the sun rides along with the robot (position only), so its shadow map, which covers
    # ``shadowclip`` meters around the light's axis, is always centred on the robot
    sun_dir = np.asarray(SUN_DIR, float) / np.linalg.norm(SUN_DIR)
    host = spec.body(track_body) if track_body else spec.worldbody
    sun = host.add_light(name="sun", dir=sun_dir.tolist(), pos=(-30.0 * sun_dir).tolist())
    sun.mode = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    sun.castshadow = True
    sun.diffuse = [0.85, 0.82, 0.76]
    sun.specular = [0.3, 0.3, 0.3]
    sun.ambient = [0.12, 0.13, 0.16]
    fill = spec.worldbody.add_light(name="fill", dir=[0.5, -0.4, -0.6], pos=[0, 0, 20])
    fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill.castshadow = False
    fill.diffuse = [0.18, 0.2, 0.25]
    for mat in spec.materials:
        if mat.name == "dark":  # the Go1's shell: satin graphite instead of flat grey
            mat.rgba = [0.16, 0.17, 0.19, 1.0]
            mat.specular, mat.shininess, mat.reflectance = 0.6, 0.7, 0.05
        elif mat.name == "groundplane" and not terrain:  # flat floor: soft grey tiles
            mat.reflectance = 0.0
            mat.textures = ["", "pace_tiles"] + [""] * 8
            mat.texrepeat = [1, 1]
    if not terrain:
        spec.add_texture(
            name="pace_tiles",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=[0.42, 0.44, 0.46],
            rgb2=[0.36, 0.38, 0.40],
            mark=mujoco.mjtMark.mjMARK_EDGE,
            markrgb=[0.55, 0.57, 0.6],
            width=512,
            height=512,
        )


def style_model(m, arrow_m: float = 0.4) -> None:
    """Post-compile look settings: contact force arrows about ``arrow_m`` long when a foot
    carries half the robot's weight (MuJoCo scales arrows by force / mean body mass)."""
    half_weight_n = 0.5 * float(m.body_mass.sum()) * 9.81
    m.vis.map.force = arrow_m * float(m.stat.meanmass) / max(half_weight_n, 1e-6)
    m.vis.scale.forcewidth = 0.05 * arrow_m / max(float(m.stat.meansize), 1e-6)


def natural_image(tile, size_px: int = 2048, seed: int = 0) -> np.ndarray:
    """An RGB ground texture for a ``HeightTile`` that reads as real ground: grass on gentle
    slopes, bare earth in between, granite on steep faces, a soft hillshade, fine grain and
    faint 1 m contour lines. Row 0 = south, as in ``z``. Look only; the lidar heights are
    unchanged."""
    from matplotlib.colors import LightSource

    step = max(1, tile.z.shape[0] // size_px)
    z = np.asarray(tile.z, dtype=float)[::step, ::step]
    cell = tile.cell_m * step
    gy, gx = np.gradient(z, cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    grass, earth, rock = (
        np.array(c) for c in ((0.40, 0.47, 0.28), (0.55, 0.48, 0.36), (0.58, 0.57, 0.55))
    )
    a = np.clip((slope - 6.0) / 10.0, 0, 1)[..., None]  # grass -> earth from 6 to 16 deg
    b = np.clip((slope - 18.0) / 12.0, 0, 1)[..., None]  # earth -> rock from 18 to 30 deg
    rgb = (1 - a) * grass + a * ((1 - b) * earth + b * rock)
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 0.05, z.shape)
    rgb = rgb * (1.0 + grain[..., None])
    shade = LightSource(315, 50).hillshade(z[::-1], vert_exag=1.5, dx=cell, dy=cell)[::-1]
    rgb = rgb * (0.7 + 0.45 * shade[..., None])
    frac = np.abs((z - np.floor(z)) - 0.5)  # 1 m contours: darken where z is near a whole meter
    rgb *= 1.0 - 0.12 * (frac > 0.47)[..., None]
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _add(scene, gtype, size, pos, rgba, mat=None) -> None:
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        gtype,
        np.asarray(size, float),
        np.asarray(pos, float),
        np.eye(3).ravel() if mat is None else np.asarray(mat, float).ravel(),
        np.asarray(rgba, np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _line(scene, a, b, rgba, width: float = 0.02) -> None:
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.asarray(rgba, np.float32),
    )
    mujoco.mjv_connector(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float)
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def margin_rgba(margin_m: float):
    if margin_m < 0:
        return RED
    return AMBER if margin_m < WARN_MARGIN_M else GREEN


class BalanceOverlay:
    """Draws the balance markers for one robot into a scene each frame (see module doc)."""

    def __init__(self, scale: float = 1.0):
        self.s = scale
        self.trail: deque = deque(maxlen=TRAIL_LEN)
        self._last_contact = np.zeros(4, bool)

    def reset(self) -> None:
        self.trail.clear()
        self._last_contact[:] = False

    def draw(self, scene, b, ground_z) -> None:
        """Add the markers for ``b`` (a ``pace.sim.balance.BalanceState``) to ``scene``.
        ``ground_z(x, y)`` gives the ground height for the drop line and markers."""
        import mujoco

        s = self.s
        lift = 0.015 * s
        gz = ground_z(*b.com[:2])
        rgba = margin_rgba(b.capture_margin_m)
        sphere, cyl = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER
        # centre of mass and its shadow on the ground
        # kept small and faint so they do not hide the robot (Jay, Dec 6)
        _add(scene, sphere, [0.018 * s, 0, 0], b.com, (*COM_RGBA[:3], 0.6))
        _line(scene, b.com, [*b.com[:2], gz + lift], (1, 1, 1, 0.18), 0.0018 * s)
        _add(scene, cyl, [0.03 * s, 0.002, 0], [*b.com[:2], gz + lift], (*rgba[:3], 0.6))
        # foot box (all four feet) and the feet in contact
        box = b.feet[[0, 1, 3, 2]]
        for i in range(4):
            p, q = box[i].copy(), box[(i + 1) % 4].copy()
            p[2] += lift
            q[2] += lift
            _line(scene, p, q, (*rgba[:3], 0.75), 0.009 * s)
        for k, f in enumerate(b.feet):
            if b.contact[k]:
                _add(
                    scene,
                    cyl,
                    [0.035 * s, 0.004, 0],
                    [f[0], f[1], f[2] + 0.5 * lift],
                    (1.0, 1.0, 1.0, 0.85),
                )
        # capture point and the arrow from the COM shadow to it
        cz = ground_z(*b.capture) + lift
        _add(scene, sphere, [0.016 * s, 0, 0], [*b.capture, cz], (*CAPTURE_RGBA[:3], 0.7))
        _line(scene, [*b.com[:2], gz + lift], [*b.capture, cz], (*CAPTURE_RGBA[:3], 0.4),
              0.0022 * s)  # fmt: skip
        # footprints: a dot where each foot lands
        new = b.contact & ~self._last_contact
        for k in np.flatnonzero(new):
            self.trail.append(b.feet[k].copy())
        self._last_contact = b.contact.copy()
        n = len(self.trail)
        for i, f in enumerate(self.trail):
            a = 0.15 + 0.5 * (i + 1) / max(n, 1)
            _add(
                scene,
                cyl,
                [0.018 * s, 0.002, 0],
                [f[0], f[1], f[2] + 0.4 * lift],
                (0.95, 0.95, 0.9, 0.6 * a),
            )


class FollowCamera:
    """A camera that trails the robot smoothly: it eases toward a point behind and to the side
    of the heading instead of snapping, so the shot does not shake with the trot."""

    def __init__(
        self, distance: float, elevation: float = -18.0, side_deg: float = 35.0, ease: float = 0.06
    ):
        import mujoco

        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = distance, elevation
        self.side, self.ease = side_deg, ease
        self._look = None
        self._az = None

    def update(self, target_xyz, yaw_rad: float, orbit_deg: float = 0.0):
        look = np.asarray(target_xyz, float)
        az = np.degrees(yaw_rad) + self.side + orbit_deg  # azimuth = view direction
        if self._look is None:
            self._look, self._az = look.copy(), az
        self._look += self.ease * 2.5 * (look - self._look)
        da = (az - self._az + 180.0) % 360.0 - 180.0
        self._az += self.ease * da
        self.cam.lookat[:] = self._look
        self.cam.azimuth = self._az
        return self.cam


INPUT_RGBA = (1.0, 1.0, 1.0, 0.95)  # the 35 real inputs: white nodes
INPUT_LINK_RGBA = (1.0, 1.0, 1.0, 0.5)
NET_NODE_RGBA = (0.88, 0.93, 1.0, 0.32)  # the scan grid continued around the robot
NET_LINK_RGBA = (0.88, 0.93, 1.0, 0.14)  # fine mesh draped on the ground
DROP_RGBA = (0.8, 0.82, 0.86, 0.35)


class SensorOverlay:
    """What the walker senses, drawn as one height network draped on the ground around it.

    The walker's height scan (``pace.sim.go1`` ``SCAN_*``) is a fixed 7 x 5 grid in the robot's
    heading frame (0.4 m behind to 0.8 m ahead, 0.3 m to each side, 0.2 m x 0.15 m spacing,
    x robot scale) whose ground heights come from a height map, as a lidar-built map would give
    them; points are not random and are not ray-cast. This overlay continues that grid around
    the robot (``reach_x`` behind/ahead, ``reach_y`` to each side) in the same pose:

    - **Faint mesh**: the ground itself, sampled ``sub`` times finer than the scan spacing and
      lifted ``lift_m`` (x scale) so it drapes continuously over the terrain without hiding in it.
    - **Faint nodes**: the scan-spacing points of that mesh (ILLUSTRATIVE context, not inputs).
    - **White nodes and links**: the 35 inputs on the same mesh, at the true ground (an ideal
      sensor); dropped returns (grey rings, read as level ground) still show. With
      ``show_error=True`` they sit at the height *the reading implies* instead, so the noise and
      per-episode bias the walker actually received show as offsets from the mesh.
    - **IMU**: short x/y/z axes at the ``imu`` site, where the gyro and velocity sensors sit.

    The whole network is placed from the scan itself and refreshes with it at 10 Hz, so the
    inputs and the mesh never drift apart.
    """

    def __init__(self, scale: float = 1.0, reach_x=(-1.2, 1.6), reach_y: float = 0.9,
                 sub: int = 3, lift_m: float = 0.008, show_error: bool = False):  # fmt: skip
        from pace.sim.go1 import SCAN_X, SCAN_Y

        self.s, self.sub = float(scale), int(sub)
        self.lift = lift_m * self.s
        self.show_error = show_error
        dx, dy = float(SCAN_X[1] - SCAN_X[0]), float(SCAN_Y[1] - SCAN_Y[0])
        nx0 = round((SCAN_X[0] - reach_x[0]) / dx)  # coarse cells behind the scan
        ny0 = round((SCAN_Y[0] + reach_y) / dy)
        nx = nx0 + round((reach_x[1] - SCAN_X[0]) / dx) + 1
        ny = ny0 + round((reach_y - SCAN_Y[0]) / dy) + 1
        k = self.sub
        self.fx = SCAN_X[0] + dx * (np.arange((nx - 1) * k + 1) / k - nx0)  # fine mesh axes
        self.fy = SCAN_Y[0] + dy * (np.arange((ny - 1) * k + 1) / k - ny0)
        self.ix0, self.iy0 = nx0 * k, ny0 * k  # first scan point in the fine mesh
        self._key = None
        self.mesh = np.zeros((self.fy.size, self.fx.size, 3))

    def reset(self) -> None:
        self._key = None

    def _rebuild(self, env, pts) -> None:
        """Mesh in the pose of this scan: its axes come from the scan grid itself."""
        from pace.sim.go1 import SCAN_X, SCAN_Y

        g = pts.reshape(SCAN_Y.size, SCAN_X.size, 3)[..., :2]
        ex = g[0, -1] - g[0, 0]
        ex /= max(float(np.linalg.norm(ex)), 1e-9)
        ey = np.array([-ex[1], ex[0]])
        origin = g[0, 0] - (SCAN_X[0] * ex + SCAN_Y[0] * ey) * self.s
        X, Y = np.meshgrid(self.fx * self.s, self.fy * self.s)
        xy = origin + X[..., None] * ex + Y[..., None] * ey
        z = np.vectorize(env.ground_z)(xy[..., 0], xy[..., 1]) + self.lift
        self.mesh = np.dstack([xy, z])

    def draw(self, scene, env) -> None:
        import mujoco

        s, k = self.s, self.sub
        m, d = env.model, env.data
        sphere, cyl = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER
        if getattr(env, "height_scan", False) and np.any(env.scan_world):
            from pace.sim.go1 import SCAN_X, SCAN_Y

            pts, ok = env.scan_world, env.scan_valid
            key = pts.tobytes()
            if key != self._key:
                self._rebuild(env, pts)
                self._key = key
            M = self.mesh
            ny, nx = M.shape[:2]
            for r in range(ny):  # fine mesh draped on the ground
                for c in range(nx):
                    if c + 1 < nx:
                        _line(scene, M[r, c], M[r, c + 1], NET_LINK_RGBA, 0.0014 * s)
                    if r + 1 < ny:
                        _line(scene, M[r, c], M[r + 1, c], NET_LINK_RGBA, 0.0014 * s)
            r0, c0 = self.iy0 % k, self.ix0 % k
            for r in range(r0, ny, k):  # nodes at the scan spacing
                for c in range(c0, nx, k):
                    rr, cc = (r - self.iy0) // k, (c - self.ix0) // k
                    if not (0 <= rr < SCAN_Y.size and 0 <= cc < SCAN_X.size):
                        _add(scene, sphere, [0.0055 * s, 0, 0], M[r, c], NET_NODE_RGBA)
            if self.show_error:  # where the walker's noisy reading put each point
                grid = pts.reshape(SCAN_Y.size, SCAN_X.size, 3)
            else:  # ideal reading: the scan points on the true-ground mesh
                grid = M[self.iy0 :: k, self.ix0 :: k][: SCAN_Y.size, : SCAN_X.size]
            okg = ok.reshape(SCAN_Y.size, SCAN_X.size)
            for r in range(SCAN_Y.size):  # the 35 inputs, linked to each other
                for c in range(SCAN_X.size):
                    if c + 1 < SCAN_X.size and okg[r, c] and okg[r, c + 1]:
                        _line(scene, grid[r, c], grid[r, c + 1], INPUT_LINK_RGBA, 0.0028 * s)
                    if r + 1 < SCAN_Y.size and okg[r, c] and okg[r + 1, c]:
                        _line(scene, grid[r, c], grid[r + 1, c], INPUT_LINK_RGBA, 0.0028 * s)
                    p = grid[r, c]
                    if okg[r, c]:
                        _add(scene, sphere, [0.009 * s, 0, 0], p, INPUT_RGBA)
                    else:  # dropped return: the walker read level ground here
                        g = env.ground_z(p[0], p[1])
                        _add(scene, cyl, [0.018 * s, 0.001, 0], [p[0], p[1], g + 0.006 * s],
                             DROP_RGBA)  # fmt: skip
        # IMU axes
        imu = m.site("imu").id
        o, rot = d.site_xpos[imu], d.site_xmat[imu].reshape(3, 3)
        for k_, col in enumerate(((1, 0.3, 0.3, 0.8), (0.3, 1, 0.3, 0.8), (0.3, 0.5, 1, 0.8))):
            _line(scene, o, o + rot[:, k_] * 0.07 * s, col, 0.004 * s)
