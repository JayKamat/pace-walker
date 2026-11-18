# Live demos

Double-click a `.command` file to play that slide's job A run live in a MuJoCo window. Everything
shown is simulation only, and the heavy carrier is a hypothetical robot.

| Launcher | Slide | What plays |
|---|---|---|
| `Slide 1 and 4 - Heavy carrier 110 kg` | 1, 4 | Lidar walker carrying 110 kg on the least-cost route |
| `Slide 5 - Leaper vs Go1` | 5 | Both robots at 40 % load, side by side |
| `Slide 6 - Motor heat limit` | 6 | 90 kg on today's motors and on cooled knees |
| `Slide 7 - Blind vs lidar` | 7 | Both walkers at 110 kg |
| `Slide 12 - Shortest vs least-cost route` | 12 | Both routes at 60 kg |
| `Robot lineup - every robot we tried` | Backup | All 13 robots; robots without a walker stand still and say so |
| `Gait win - Leaper stock vs terrain-aware` | Backup | The first trot against the slope-aware trot, 40 % load |
| `Gait win - Go1 original vs fine-tuned` | Backup | The original walker against our fine-tune, 40 % load |
| `Carrier 75 kg - original gait vs normal vs cooled` | Backup | Original gait, lidar walker on today's motors, lidar walker on cooled knees |
| `Carrier 90 kg - original gait vs normal vs cooled` | Backup | The same three at the load where only cooled knees cope |
| `PACE demo menu` | all | Pick any demo from a list |

Keys: Space pause, Up/Down speed, R replay, N new seed, C wide camera, F fullscreen, Esc quit.
Drag to turn the camera and scroll to zoom. Playback starts at 10x real time.

The launchers need the local `.venv`, `runs/` and `data/`. Check them with:

```bash
uv run pace demo --check
```
