"""Copy selected run plots into reports/ and label them as simulation-only results."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "reports/experiments/baseline_gait_payload/figures"

FIGURES = {
    "cadence_load_speed.png": ("cadence", "cadence_load_speed_by_robot.png"),
    "cadence_load_falls.png": ("cadence", "cadence_load_fall_heatmap.png"),
    "duty_hip_sweep.png": ("gait", "duty_stride_screen_refined.png"),
    "easy_terrain_speed.png": ("terrain", "terrain_speed_vs_load_confirmatory.png"),
    "easy_terrain_falls.png": ("terrain", "fall_rate_confirmatory.png"),
}


def label_image(source: Path, destination: Path) -> None:
    image = Image.open(source).convert("RGB")
    band_height = max(32, image.width // 45)
    canvas = Image.new("RGB", (image.width, image.height + band_height), "#20252b")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(14, image.width // 100))
    draw.text(
        (image.width // 2, image.height + band_height // 2),
        "SIMULATION ONLY - MuJoCo results, not physical robot measurements",
        fill="white",
        font=font,
        anchor="mm",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cadence_run", type=Path, help="run folder from run_cadence_load_sweep.py")
    parser.add_argument("gait_run", type=Path, help="run folder from run_gait_shape_screen.py")
    parser.add_argument(
        "terrain_confirmation_run", type=Path, help="run folder from run_easy_terrain_confirmation.py"
    )
    args = parser.parse_args()
    run_dirs = {
        "cadence": args.cadence_run,
        "gait": args.gait_run,
        "terrain": args.terrain_confirmation_run,
    }
    for output_name, (run_key, input_name) in FIGURES.items():
        source = run_dirs[run_key] / input_name
        if not source.is_absolute():
            source = ROOT / source
        if not source.exists():
            raise FileNotFoundError(source)
        label_image(source, DEST / output_name)
        print(f"Wrote {DEST / output_name}")


if __name__ == "__main__":
    main()
