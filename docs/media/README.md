# docs/media

Animated previews for the README, each a few seconds of a film from the final talk (simulation
only). The full HD films, the talk (PDF, PowerPoint, Keynote) and the report are assets of the
[final-submission release](https://github.com/JayKamat/pace-walker/releases/tag/final-submission).

| GIF | From film | Seconds |
|---|---|---|
| `six_stages.gif` | `PACE_film_1_six_stages.mp4` | 10–16 |
| `carrier_110kg.gif` | `PACE_film_4_heavy_carrier_lidar_110kg.mp4` | 3–9 |
| `obstacles.gif` | `PACE_film_2_obstacles_110kg.mp4` | 20–26 |
| `mixed_ground.gif` | `PACE_film_3_mixed_ground_jobA.mp4` | 22–28 |
| `trip_map.gif` | `PACE_film_6_trip_map_122m.mp4` | 30–36 |

Made with the ffmpeg that ships with the `imageio-ffmpeg` package (8 fps, 96 colours), for example:

```bash
FF=$(uv run python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -ss 3 -t 6 -i PACE_film_4_heavy_carrier_lidar_110kg.mp4 -filter_complex \
  "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  carrier_110kg.gif
```

The films themselves are rendered by `uv run pace film <demo>` and the study clip scripts
([docs/engineering/RUNNING.md](../engineering/RUNNING.md)).
