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
| `PACE demo menu` | all | Pick any demo from a list |

Keys: Space pause, Up/Down speed, R replay, N new seed, C wide camera, F fullscreen, Esc quit.
Drag to turn the camera and scroll to zoom. Playback starts at 10x real time.

The launchers need the local `.venv`, `runs/` and `data/`. Check them with:

```bash
uv run pace demo --check
```
