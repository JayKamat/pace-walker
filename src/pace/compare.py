"""Side-by-side walker comparison videos: the same robot, load, stress and seed, one panel per
walker, so differences in balance can be judged by eye.

Concept: a fall rate says *how often*; a synced side-by-side shows *how*. Each scene is one
stress from ``pace.sim.stress`` (a shove, slippery ground, a sliding load, lag, noise or none),
applied identically to every walker: same robot, load, seed, command and stress timing. Each
panel uses the presentation look and balance markers (``pace.sim.look``) and shows the
walker's live capture-point margin and tilt, the moment it falls, and the fall rate that the
stress test measured for that walker under that stress (``pace stress`` summaries), so one
filmed walk is never mistaken for the whole result. Simulation only.

``pace compare`` writes ``data/interim/films/compare/compare.mp4`` and a fall-rate chart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pace.paths import INTERIM

OUT = INTERIM / "films" / "compare"
FPS = 25  # 2 control steps (40 ms) per frame: real time
BANNER_PX, FOOTER_PX = 92, 44
FALL_HOLD_S = 0.25  # simulated seconds shown after a fall before the panel freezes
COLORS = ((154, 163, 178), (224, 145, 42), (47, 111, 223))  # before, v1, v2 (fixed order)


@dataclass(frozen=True)
class Walker:
    label: str
    policy: str
    summary: str = ""  # a `pace stress` summary.json for this walker (fall rates)


@dataclass(frozen=True)
class Scene:
    title: str
    note: str
    stress_name: str  # the matching level in the stress test summaries
    seconds: float = 14.0


def default_scenes():
    """The stresses where the walkers differ most, plus a clean walk and one where all fail."""
    from pace.registry import GO1_HL_SCALE
    from pace.sim.stress import Stress

    s = GO1_HL_SCALE
    return [
        (Scene("No stress", "flat ground, 90 kg side packs, 0.8 m/s", "none", 10.0), Stress()),
        (
            Scene("Shove 3 m/s every 3 s", "a push in a random horizontal direction", "push 3 m/s"),
            Stress("push 3 m/s", push_mps=3.0),
        ),
        (
            Scene("Slippery ground", "friction 0.15 (wet rock, ice)", "friction 0.15"),
            Stress("friction 0.15", friction=0.15),
        ),
        (
            Scene(
                "Load slid 38 cm forward", "the side packs shift toward the head", "load 38 cm fwd"
            ),
            Stress("load 38 cm fwd", load_shift_m=(0.2 * s, 0.0, 0.0)),
        ),
        (
            Scene(
                "Load slid 28 cm sideways", "the side packs shift to one side", "load 28 cm side"
            ),
            Stress("load 28 cm side", load_shift_m=(0.0, 0.15 * s, 0.0)),
        ),
        (
            Scene("Control lag 80 ms", "motor commands arrive 4 steps late", "lag 80 ms"),
            Stress("lag 80 ms", lag_steps=4),
        ),
        (
            Scene("Sensor noise x8", "8 times the training sensor noise", "noise x8"),
            Stress("noise x8", noise_x=8.0),
        ),
    ]


def fall_counts(summary_path: str) -> dict:
    if not summary_path or not Path(summary_path).exists():
        return {}
    return {
        r["stress"]: (r["falls"], r["walks"]) for r in json.loads(Path(summary_path).read_text())
    }


class _Lane:
    """One walker in one scene: env, stress, walker, renderer and camera."""

    def __init__(self, walker: Walker, stress, load_kg: float, seed: int, size: tuple[int, int]):
        import mujoco

        from pace.demo import CARRIER_KG
        from pace.film import MAX_GEOM
        from pace.registry import ROBOTS, WALKERS
        from pace.sim.look import BalanceOverlay, FollowCamera, LidarNetwork, SensorOverlay
        from pace.sim.stress import StressedEnv

        self.walker = walker
        self.env, _ = ROBOTS.get("go1_hl")(
            load_frac=load_kg / CARRIER_KG,
            payload_layout="panniers",
            motor_rated_nm=174.0,
            height_scan=True,
            command=(0.8, 0.0, 0.0),
            noise=True,
            cinematic=True,
        )
        self.s_env = StressedEnv(self.env, stress, seed)
        self.policy = WALKERS.get("go1_ppo")(self.env, walker.policy)
        self.s_env.reset(seed=seed)
        w, h = size
        m = self.env.model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
        self.renderer = mujoco.Renderer(m, h, w, max_geom=MAX_GEOM)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
        self.cam = FollowCamera(distance=1.5 * float(self.env.CAMERA_M) * 0.95, elevation=-16.0)
        self.overlay = BalanceOverlay(float(self.env.scale))
        self.sensors = SensorOverlay(float(self.env.scale))
        self.cloud = LidarNetwork(float(self.env.scale))
        self.fell_at: float | None = None
        self.k = 0
        self.last_push = (np.zeros(3), -(10**9))

    def step(self, n: int) -> None:
        from pace.sim.go1 import FALL_UPRIGHT

        for _ in range(n):
            if self.fell_at is not None and self.k * self.env.dt > self.fell_at + FALL_HOLD_S:
                return  # freeze: only the feet collide, so a fallen trunk would sink
            self.s_env.step(self.policy.act())
            self.k += 1
            if self.s_env.pushing:
                self.last_push = (self.env.data.xfrc_applied[self.env.trunk, :3].copy(), self.k)
            if self.fell_at is None and self.env.upright() < FALL_UPRIGHT:
                self.fell_at = self.k * self.env.dt

    def frame(self):
        from pace.film import _push_arrow
        from pace.sim.balance import measure

        env, d = self.env, self.env.data
        b = measure(env)
        q = d.qpos
        yaw = float(np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)))
        self.renderer.update_scene(d, self.cam.update(b.com, yaw), self.opt)
        self.overlay.draw(self.renderer.scene, b, env.ground_z)
        self.sensors.draw(self.renderer.scene, env)
        self.cloud.draw(self.renderer.scene, env)
        if self.k - self.last_push[1] < int(0.6 / env.dt):
            _push_arrow(self.renderer.scene, d.xpos[env.trunk], self.last_push[0], env.scale)
        return self.renderer.render(), b

    def close(self) -> None:
        self.renderer.close()
        self.env.close()


def render_scene(job: tuple) -> str:
    """One scene, all walkers side by side, to its own mp4. ``job = (walkers, scene, stress,
    load_kg, seed, width, out)``."""
    import imageio
    from PIL import Image, ImageDraw

    from pace.film import _bold, _font
    from pace.sim.look import margin_rgba

    walkers, scene, stress, load_kg, seed, width, out = job
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    n = len(walkers)
    pw = width // n
    ph = int(pw * 1.0)
    lanes = [_Lane(w, stress, load_kg, seed, (pw, ph)) for w in walkers]
    counts = [fall_counts(w.summary).get(scene.stress_name) for w in walkers]
    k = width / 1920
    f_big, f, f_small = _bold(int(34 * k)), _font(int(22 * k)), _font(int(17 * k))
    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    steps = max(1, round(1 / FPS / lanes[0].env.dt))
    try:
        for i in range(int(scene.seconds * FPS)):
            canvas = Image.new("RGB", (pw * n, BANNER_PX + ph + FOOTER_PX), (14, 18, 26))
            d = ImageDraw.Draw(canvas, "RGBA")
            d.text((int(18 * k), int(12 * k)), scene.title, font=f_big, fill=(255, 255, 255))
            d.text((int(18 * k), int(56 * k)), scene.note, font=f, fill=(180, 188, 200))
            t = i / FPS
            clock = f"{t:4.1f} s"
            d.text(
                (pw * n - int(18 * k) - d.textlength(clock, font=f), int(20 * k)),
                clock,
                font=f,
                fill=(180, 188, 200),
            )
            for j, (lane, count) in enumerate(zip(lanes, counts, strict=True)):
                lane.step(steps)
                rgb, b = lane.frame()
                x0 = j * pw
                canvas.paste(Image.fromarray(rgb), (x0, BANNER_PX))
                # panel label
                d.rectangle(
                    [x0, BANNER_PX, x0 + pw, BANNER_PX + int(78 * k)], fill=(10, 14, 22, 170)
                )
                d.rectangle(
                    [x0, BANNER_PX, x0 + int(8 * k), BANNER_PX + int(78 * k)],
                    fill=COLORS[j % len(COLORS)],
                )
                d.text(
                    (x0 + int(18 * k), BANNER_PX + int(8 * k)),
                    lane.walker.label,
                    font=f,
                    fill=(255, 255, 255),
                )
                rate = "" if count is None else f"falls in stress test: {count[0]} / {count[1]}"
                d.text(
                    (x0 + int(18 * k), BANNER_PX + int(42 * k)),
                    rate,
                    font=f_small,
                    fill=(255, 210, 120),
                )
                # live numbers
                yb = BANNER_PX + ph - int(46 * k)
                d.rectangle([x0, yb, x0 + pw, BANNER_PX + ph], fill=(10, 14, 22, 170))
                if lane.fell_at is not None:
                    col = (240, 70, 50)
                else:
                    col = tuple(int(255 * c) for c in margin_rgba(b.capture_margin_m)[:3])
                live = (
                    f"FELL at {lane.fell_at:.1f} s"
                    if lane.fell_at is not None
                    else f"capture margin {100 * b.capture_margin_m:+.0f} cm   tilt "
                    f"{b.tilt_deg:.0f} deg"
                )
                d.text((x0 + int(18 * k), yb + int(10 * k)), live, font=f, fill=col)
                if j:
                    d.line([(x0, BANNER_PX), (x0, BANNER_PX + ph)], fill=(14, 18, 26), width=4)
            foot = (
                f"SIMULATION ONLY | HYPOTHETICAL ROBOT | PRELIMINARY | one filmed walk, seed "
                f"{seed}; same robot, {load_kg:g} kg, stress and seed in every panel"
            )
            d.text(
                (int(18 * k), BANNER_PX + ph + int(12 * k)),
                foot,
                font=f_small,
                fill=(150, 158, 172),
            )
            writer.append_data(np.asarray(canvas))
    finally:
        writer.close()
        for lane in lanes:
            lane.close()
    return str(out)


def plot_compare(summaries: list[tuple[str, str]], path, title: str) -> None:
    """Every stress level, fall counts of each walker side by side (one panel per stress)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pace.sim.stress import KIND_TITLES

    data = [(label, json.loads(Path(p).read_text())) for label, p in summaries]
    base = data[0][1]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharey=True)
    ink, muted = "#1f2430", "#6b7280"
    hexes = ["#{:02x}{:02x}{:02x}".format(*c) for c in COLORS]
    nw = len(data)
    width = 0.8 / nw
    for ax, (kind, (name, xlabel)) in zip(axes.ravel(), KIND_TITLES.items(), strict=False):
        names = ["none"] + [r["stress"] for r in base if r["kind"] == kind]
        pct = 100 if kind == "motors" else 1
        labels = ["none"] + [f"{round(pct * r['level'], 2):g}" for r in base if r["kind"] == kind]
        x = np.arange(len(names))
        for w, (label, rows) in enumerate(data):
            by = {r["stress"]: r for r in rows}
            v = [by[nm]["falls"] for nm in names]
            ax.bar(
                x + (w - (nw - 1) / 2) * width,
                v,
                width=width * 0.92,
                color=hexes[w],
                label=label,
                zorder=2,
            )
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(name, fontsize=11, color=ink, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=muted)
        ax.set_ylim(0, 32)
        ax.grid(axis="y", color="#e5e7eb", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    last = axes.ravel()[-1]
    last.axis("off")
    lines = []
    for label, rows in data:
        total = sum(r["falls"] for r in rows)
        walks = sum(r["walks"] for r in rows)
        combo = next((r for r in rows if r["kind"] == "combined"), None)
        extra = f", all at once {combo['falls']}/{combo['walks']}" if combo else ""
        lines.append(f"{label}: {total} of {walks} walks fell{extra}")
    last.text(
        0.0,
        0.75,
        "Totals over all stress levels",
        fontsize=11,
        color=ink,
        weight="bold",
        transform=last.transAxes,
    )
    for i, line in enumerate(lines):
        last.text(
            0.0,
            0.6 - 0.13 * i,
            line,
            fontsize=9.5,
            color=hexes[i],
            weight="bold",
            transform=last.transAxes,
        )
    for r in (0, 1):
        axes[r, 0].set_ylabel("walks that fall (of 30)", color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.935), ncol=nw, frameon=False
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=ink)
    note = "SIMULATION ONLY | HYPOTHETICAL ROBOT | PRELIMINARY | 30 walks of 20 s per bar, "
    note += "flat ground, 0.8 m/s"
    fig.text(0.01, 0.005, note, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(
    walkers: list[Walker],
    scenes=None,
    load_kg: float = 90.0,
    seed: int = 0,
    width: int = 1920,
    workers: int = 4,
    out_dir: Path = OUT,
    echo=print,
) -> Path:
    """Render every scene side by side, join them into ``compare.mp4`` and draw the chart."""
    import subprocess

    import imageio_ffmpeg

    from pace.parallel import map_jobs

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = scenes or default_scenes()
    jobs = [
        (walkers, sc, st, load_kg, seed, width, out_dir / f"scene_{i:02d}.mp4")
        for i, (sc, st) in enumerate(scenes)
    ]
    parts = map_jobs(render_scene, jobs, workers=workers)
    for p in parts:
        echo(f"  {p}")
    listing = out_dir / "scenes.txt"
    listing.write_text("".join(f"file '{Path(p).name}'\n" for p in parts))
    final = out_dir / "compare.mp4"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ff,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(final),
        ],
        check=True,
    )
    if all(w.summary for w in walkers):
        plot_compare(
            [(w.label, w.summary) for w in walkers],
            out_dir / "compare_falls.png",
            f"Falls under each stress: heavy carrier, {load_kg:g} kg",
        )
    return final
