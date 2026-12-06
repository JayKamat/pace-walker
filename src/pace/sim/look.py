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


SCAN_RGBA = (1.0, 1.0, 1.0, 0.95)  # the 35 real inputs: white, highlighted on the network
GHOST_RGB = (0.92, 0.95, 1.0)  # past scans, fading
RAY_RGBA = (0.55, 0.88, 1.0, 0.09)
MESH_RGBA = (1.0, 1.0, 1.0, 0.35)
DROP_RGBA = (0.8, 0.82, 0.86, 0.35)


class SensorOverlay:
    """What the walker senses, drawn faintly around it.

    - **Height scan** (``pace.sim.go1`` ``SCAN_*``): the 35 points (7 along x 5 across, from
      0.4 m behind to 0.8 m ahead and 0.3 m to each side, x robot scale) where the scan read the
      ground, at the height *the reading implies*, so sensor noise, the per-episode bias, dropped
      returns (grey rings, read as level ground) and occluded chunks show up exactly as the
      walker received them. It refreshes at 10 Hz, as in training, so between updates it stays
      where it was taken.
    - **Rays** (off by default; :class:`LidarCloud` microdots replace them): faint lines from
      an *assumed* lidar on the head (the model's ``head`` site) to each return. The walker's
      scan samples ground height directly (no ray casting, no occlusion), so the rays show
      the geometry, not a modelled beam.
    - **Ghost nodes**: the last ``ghosts`` scans (0.1 s apart), fading with age. The network
      reads only the current scan; earlier ones reach it only through its own last action.
    - **IMU**: short x/y/z axes at the ``imu`` site, where the gyro and velocity sensors sit.
    """

    def __init__(self, scale: float = 1.0, rays: bool = False, mesh: bool = True, ghosts: int = 8):
        self.s, self.rays, self.mesh = scale, rays, mesh
        self.n_ghosts = ghosts
        self.ghosts: list[np.ndarray] = []  # earlier scans (valid points), newest last

    def _remember(self, pts, ok) -> None:
        cur = pts[ok]
        if not self.ghosts or not np.array_equal(self.ghosts[-1], cur):
            self.ghosts.append(cur.copy())
            del self.ghosts[: -(self.n_ghosts + 1)]

    def draw(self, scene, env) -> None:
        import mujoco

        s = self.s
        m, d = env.model, env.data
        if getattr(env, "height_scan", False) and np.any(env.scan_world):
            from pace.sim.go1 import SCAN_X, SCAN_Y

            pts, ok = env.scan_world, env.scan_valid
            head = d.site_xpos[m.site("head").id] + np.array([0.0, 0.0, 0.04 * s])
            grid = pts.reshape(SCAN_Y.size, SCAN_X.size, 3)
            okg = ok.reshape(SCAN_Y.size, SCAN_X.size)
            for r in range(SCAN_Y.size if self.mesh else 0):  # faint mesh between returns
                for c in range(SCAN_X.size):
                    if c + 1 < SCAN_X.size and okg[r, c] and okg[r, c + 1]:
                        _line(scene, grid[r, c], grid[r, c + 1], MESH_RGBA, 0.0025 * s)
                    if r + 1 < SCAN_Y.size and okg[r, c] and okg[r + 1, c]:
                        _line(scene, grid[r, c], grid[r + 1, c], MESH_RGBA, 0.0025 * s)
            sphere, cyl = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER
            self._remember(pts, ok)
            n = len(self.ghosts) - 1  # the last entry is the current scan
            for i, old in enumerate(self.ghosts[:-1]):  # ghost nodes: scans already used
                a = 0.08 + 0.32 * (i + 1) / max(n, 1)
                for p in old:
                    _add(scene, sphere, [0.006 * s, 0, 0], p, (*GHOST_RGB, a))
            for p, valid in zip(pts, ok, strict=True):
                if valid:
                    if self.rays:
                        _line(scene, head, p, RAY_RGBA, 0.0018 * s)
                    _add(scene, sphere, [0.009 * s, 0, 0], p, SCAN_RGBA)
                else:
                    g = env.ground_z(p[0], p[1])
                    _add(scene, cyl, [0.018 * s, 0.001, 0], [p[0], p[1], g + 0.006 * s], DROP_RGBA)
            if self.rays:
                _add(scene, sphere, [0.012 * s, 0, 0], head, (*SCAN_RGBA[:3], 0.8))
        # IMU axes
        imu = m.site("imu").id
        o, rot = d.site_xpos[imu], d.site_xmat[imu].reshape(3, 3)
        for k, col in enumerate(((1, 0.3, 0.3, 0.8), (0.3, 1, 0.3, 0.8), (0.3, 0.5, 1, 0.8))):
            _line(scene, o, o + rot[:, k] * 0.07 * s, col, 0.004 * s)


CLOUD_RGB = (1.0, 0.08, 0.68)  # vivid magenta: the complement of the green ground


class LidarCloud:
    """Microdot point cloud of an *assumed* mast-mounted 360 deg lidar, near the robot only.

    ILLUSTRATIVE. The sensor sits on a short mast above the trunk centre, clear of the payload
    (``mast_m`` x robot scale above the highest point of trunk or payload), so it sees all the
    way round; a head-mounted one would be blind behind the load. Rays leave it at ``n_az``
    azimuths all the way round
    and ``n_el`` elevations from ``el_deg[0]`` to ``el_deg[1]`` below horizontal; each one is
    cast with MuJoCo's ray test against the ground and the robot's own visible parts; only
    ground returns are drawn, so legs leave real shadows (gaps) in the cloud. Each return gets
    ``noise_m`` range noise and is kept only within ``radius_m`` (x robot scale) of the sensor.
    It refreshes at ``hz`` like a spinning sensor.
    The walker itself reads only the 35 height-scan points (:class:`SensorOverlay`); this
    cloud shows what a real lidar at that mount would see around it, not a policy input.
    """

    def __init__(self, scale: float = 1.0, radius_m: float = 1.6, n_az: int = 144,
                 n_el: int = 26, el_deg=(5.0, 75.0), hz: float = 10.0, mast_m: float = 0.08,
                 noise_m: float = 0.015, seed: int = 0):  # fmt: skip
        self.s = float(scale)
        self.radius = radius_m * self.s
        self.mast = mast_m * self.s
        self.hz, self.noise = hz, noise_m
        self.rng = np.random.default_rng(seed)
        self.shape = (n_el, n_az)
        az = np.radians(np.arange(n_az) * 360.0 / n_az)
        el = np.radians(np.linspace(el_deg[0], el_deg[1], n_el))
        a, e = np.meshgrid(az, el)
        self._dirs = np.column_stack(
            [(np.cos(e) * np.cos(a)).ravel(), (np.cos(e) * np.sin(a)).ravel(), -np.sin(e).ravel()]
        )
        self.points = np.zeros((0, 3))
        self.dist = np.zeros(0)
        self._t = -np.inf

    def reset(self) -> None:
        self.points, self.dist, self._t = np.zeros((0, 3)), np.zeros(0), -np.inf

    def scan(self, env) -> None:
        """Cast the rays now (world frame; the sensor spins with the trunk's yaw)."""
        import mujoco

        m, d = env.model, env.data
        head = self.mount(env)
        rot = d.xmat[env.trunk].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        dirs = self._dirs @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        n = len(dirs)
        geomid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        group = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # visible geoms, not collision proxies
        mujoco.mj_multiRay(m, d, head, dirs.ravel().copy(), group, 1, env.trunk, geomid, dist,
                           None, n, self.radius)  # fmt: skip
        hit = (geomid >= 0) & (dist > 0) & (dist <= self.radius)
        hit[hit] = m.geom_bodyid[geomid[hit]] == 0  # beams blocked by a leg leave a gap
        r = dist[hit] + self.rng.normal(0.0, self.noise, int(hit.sum()))
        self.points = head + dirs[hit] * r[:, None]
        self.dist = r
        self.grid = np.full((n, 3), np.nan)  # every beam, NaN where nothing was drawn
        self.grid[hit] = self.points
        self.grid = self.grid.reshape(*self.shape, 3)
        self.origin = head

    def mount(self, env) -> np.ndarray:
        """Sensor position: above the trunk centre, ``mast`` over the top of trunk or payload."""
        m, d = env.model, env.data
        bodies = {env.trunk}
        if getattr(env, "payload_id", None) is not None:
            bodies.add(env.payload_id)
        top = -np.inf
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in bodies and m.geom_group[g] <= 2:
                rz = d.geom_xmat[g].reshape(3, 3)[2]  # world z row of the geom's frame
                c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                top = max(top, float(d.geom_xpos[g, 2] + rz @ c + np.abs(rz) @ h))
        p = d.xpos[env.trunk].copy()
        p[2] = top + self.mast
        return p

    def draw(self, scene, env) -> None:
        import mujoco

        t = float(env.data.time)
        if t < self._t or t - self._t >= 1.0 / self.hz - 1e-9:
            self.scan(env)
            self._t = t
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        fade = np.clip(1.0 - self.dist / self.radius, 0.0, 1.0)
        size = [0.005 * self.s, 0, 0]
        for p, f in zip(self.points, fade, strict=True):
            if scene.ngeom >= scene.maxgeom - 50:  # leave room for the other markers
                break
            _add(scene, sphere, size, p, (*CLOUD_RGB, 0.35 + 0.6 * f))


NET_NODE_RGBA = (0.85, 0.92, 1.0, 0.22)
NET_LINK_RGBA = (0.85, 0.92, 1.0, 0.1)


class LidarNetwork(LidarCloud):
    """The same assumed 360 deg lidar as :class:`LidarCloud`, drawn as a sparse translucent
    network: a node per return on a coarse polar grid (``n_az`` x ``n_el`` beams) and faint links
    between neighbouring beams (same ring, or same direction one ring apart). Links are skipped
    across gaps or jumps longer than ``max_link`` (x robot scale), so leg and load shadows stay
    open. ILLUSTRATIVE: the walker's real inputs are the white nodes of :class:`SensorOverlay`.
    """

    def __init__(self, scale: float = 1.0, radius_m: float = 1.6, n_az: int = 40,
                 n_el: int = 9, el_deg=(8.0, 60.0), max_link: float = 0.35, **kw):  # fmt: skip
        super().__init__(scale, radius_m, n_az, n_el, el_deg, noise_m=0.0, **kw)
        self.max_link = max_link * self.s

    def draw(self, scene, env) -> None:
        import mujoco

        t = float(env.data.time)
        if t < self._t or t - self._t >= 1.0 / self.hz - 1e-9:
            self.scan(env)
            self._t = t
        g = self.grid
        n_el, n_az = self.shape
        s = self.s
        ok = ~np.isnan(g[..., 0])
        for e in range(n_el):
            for a in range(n_az):
                if not ok[e, a]:
                    continue
                for e2, a2 in ((e, (a + 1) % n_az), (e + 1, a)):
                    if e2 < n_el and ok[e2, a2]:
                        p, q = g[e, a], g[e2, a2]
                        if np.linalg.norm(p - q) <= self.max_link:
                            _line(scene, p, q, NET_LINK_RGBA, 0.0018 * s)
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        for p in g[ok]:
            _add(scene, sphere, [0.006 * s, 0, 0], p, NET_NODE_RGBA)
        _add(scene, sphere, [0.012 * s, 0, 0], self.origin, (0.85, 0.92, 1.0, 0.6))  # sensor
