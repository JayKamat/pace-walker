"""Build Leaper model variants without touching ARC-RL: physical scale, payload, terrain.

The stock model file is read from the ARC-RL checkout, edited in memory and written to a
temporary file that the environment loads. Three independent edits:

- ``PhysScale``: make the robot heavy and its motors finite, so a payload changes how it
  walks (the stock model weighs 0.22 kg with 150 N·m motors and very heavy joints).
- payload: a box strapped on top of the torso (it raises the centre of mass, like a real
  load would), instead of only adding mass at the torso centre.
- terrain: a ``HeightTile`` replaces the flat floor as a MuJoCo heightfield.

Concept: a physics model is only as useful as its scale. The stock Leaper is too light for a
load to matter, so ``leaper_phys`` (15 kg, 80 N·m) is what makes PACE's payload question
answerable: at 40 % load it walks 22 % slower and uses 26 % more energy per meter
(PRELIMINARY). Deck slides 17, 19, 22; docs/project/CONCEPTS.md#build.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from pace.sim.arcrl import arc_rl_path
from pace.sim.heightfield import START_MARGIN_M, HeightTile

STOCK_GEAR = 150.0
HFIELD_BASE_M = 0.2  # solid thickness below the lowest point
SPAWN_HEIGHT_M = 0.5  # torso height above the ground at reset (ARC-RL's value)
SPAWN_RADIUS_M = 0.6  # the feet land within this distance of the start point


@dataclass(frozen=True)
class PhysScale:
    """A physically scaled Leaper. Defaults are the ``leaper_phys`` robot."""

    mass_kg: float = 15.0  # whole robot without payload (stock: 0.22)
    motor_nm: float = 80.0  # peak torque of each motor (stock: 150)
    # Multipliers on the stock joint armature (1 and 2 kg·m²) and damping (1 and 10 N·m·s/rad).
    # Kept at 1: the trot's 20 Hz position control goes unstable when they are cut (see STATUS).
    armature: float = 1.0
    damping: float = 1.0

    def validate(self) -> None:
        if min(self.mass_kg, self.motor_nm, self.armature, self.damping) <= 0:
            raise ValueError("PhysScale values must all be > 0")


def stock_xml_path() -> Path:
    return arc_rl_path() / "src" / "models" / "leaper_v1.xml"


@lru_cache(maxsize=1)
def stock_mass_kg() -> float:
    import mujoco

    return float(mujoco.MjModel.from_xml_path(str(stock_xml_path())).body_mass.sum())


def _scale_attr(el, name: str, factor: float) -> None:
    el.set(name, f"{float(el.get(name)) * factor:g}")


def build_xml(
    scale: PhysScale | None = None,
    payload_kg: float = 0.0,
    terrain: HeightTile | None = None,
) -> str:
    """Return the edited model as an XML string (stock model + the requested edits)."""
    root = ET.parse(stock_xml_path()).getroot()
    if scale is not None:
        scale.validate()
        default = root.find("default")
        _scale_attr(default.find("geom"), "density", scale.mass_kg / stock_mass_kg())
        for joint in default.iter("joint"):
            _scale_attr(joint, "armature", scale.armature)
            _scale_attr(joint, "damping", scale.damping)
        for motor in root.find("actuator"):
            motor.set("gear", f"{scale.motor_nm:g}")
    torso = root.find("worldbody/body[@name='torso']")
    if payload_kg > 0:
        ET.SubElement(
            torso, "geom", name="payload", type="box", size="0.10 0.08 0.05", pos="0 0 0.21",
            mass=f"{payload_kg:.6g}", contype="0", conaffinity="0", rgba="0.9 0.45 0.1 1",
        )  # fmt: skip
    if terrain is not None:
        n = terrain.z.shape[0]
        zmin, zmax = float(terrain.z.min()), float(terrain.z.max())
        span = max(zmax - zmin, 1e-3)
        half = terrain.half_m
        ET.SubElement(
            root.find("asset"), "hfield", name="terrain", nrow=str(n), ncol=str(n),
            size=f"{half:.4f} {half:.4f} {span:.5f} {HFIELD_BASE_M}",
        )  # fmt: skip
        floor = root.find("worldbody/geom[@name='floor']")
        floor.set("type", "hfield")
        floor.set("hfield", "terrain")
        del floor.attrib["size"]
        # the robot always starts at the world origin: shift the patch so the origin is
        # START_MARGIN_M in from its back edge, at ground level
        x0, z0 = start_xy(terrain)[0], spawn_ground_z(terrain)
        floor.set("pos", f"{-x0:.4f} 0 {zmin - z0:.5f}")
    return ET.tostring(root, encoding="unicode")


def start_xy(terrain: HeightTile) -> tuple[float, float]:
    """Where on the patch (meters from its centre) the walk starts."""
    return (-terrain.half_m + START_MARGIN_M, 0.0)


def runway_m(terrain: HeightTile) -> float:
    """How far forward the robot can walk before it nears the far edge of the patch."""
    return terrain.size_m - 2 * START_MARGIN_M


def spawn_ground_z(terrain: HeightTile) -> float:
    """Highest ground under the robot's footprint at the start, so no foot spawns buried."""
    x0, y0 = start_xy(terrain)
    u = np.linspace(-SPAWN_RADIUS_M, SPAWN_RADIUS_M, 13)
    dx, dy = np.meshgrid(u, u)
    return float(np.max(terrain.height_at(x0 + dx, y0 + dy)))


def write_xml(xml: str) -> Path:
    """Write the model next to nothing else, in a fresh temp folder; returns the file path."""
    path = Path(tempfile.mkdtemp(prefix="pace_model_")) / "leaper.xml"
    path.write_text(xml)
    return path


def load_heights(model, terrain: HeightTile) -> None:
    """Copy the tile's heights into the compiled model's heightfield (values 0-1)."""
    zmin, zmax = float(terrain.z.min()), float(terrain.z.max())
    model.hfield_data[:] = ((terrain.z - zmin) / max(zmax - zmin, 1e-3)).ravel()
