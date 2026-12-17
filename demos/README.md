# Live demos

Double-click a launcher to play that slide's job A run live in a MuJoCo window: the `.command`
file on macOS, the `.bat` file of the same name on Windows. On any OS, `uv run pace demo <name>`
plays the same run (names in [docs/engineering/RUNNING.md](../docs/engineering/RUNNING.md#4-every-demo)). Everything
shown is simulation only, and the heavy carrier is a hypothetical robot.

| Launcher (`.command` / `.bat`) | Slide | What plays |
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
| `Balance view - Heavy carrier 110 kg` | 1, 4 | The 110 kg run with sky, shadows and the balance markers below |
| `Balance view - Carrier 90 kg today vs cooled` | 6 | The 90 kg ladder with the balance markers |
| `PACE demo menu` | all | Pick any demo from a list |

Keys: Space pause, Up/Down speed, R replay, N new seed, C wide camera, B balance markers,
L lidar scan, F fullscreen, Esc quit.
Drag to turn the camera and scroll to zoom. Playback starts at 10x real time.

The launchers need the local `.venv`, `runs/` and `data/`. Check them with:

```bash
uv run pace demo --check
```

## Balance markers and films

`pace demo <name> --cinematic` (and the "Balance view" launchers) draw, for the Go1-family
robots: a white ball at the centre of mass with a line to the ground, the box the four feet
span (green: balanced, amber: capture point within 5 cm of its edge, red: outside), white
rings under feet in contact, yellow contact force arrows, the blue capture point (where a foot
must land to stop; see `pace.sim.balance`) and fading footprints. B toggles them.

`pace film carrier --seconds 30` renders the same view to an mp4 with a HUD (load, speed,
joint power, tilt, capture margin, hottest motor, a top-down balance radar and a 10 s margin
chart): `data/interim/films/carrier.mp4`. `--push 1.2` shoves the robot sideways every 3 s;
`--orbit 4` circles the camera. Simulation only.

**Sensors (key L, on in films).** One height network is wrapped on the ground around the
robot. Its white nodes and links are the walker's 35-point height scan: a fixed 7 x 5 grid
that turns with the robot (0.2 m x 0.15 m spacing x robot scale, heights from a height map as a
lidar-built map would give them), drawn as an ideal sensor would read them, on the true ground
(the walker still gets its trained noise and bias; `SensorOverlay(show_error=True)` draws
those); dropped returns show as grey rings; it refreshes at 10 Hz like in training.
A faint mesh continues the same grid around the robot, sampled 3 times finer and draped on
the true ground, with faint nodes at the scan spacing (ILLUSTRATIVE context, not an input). Small x/y/z axes mark the IMU. In films, a panel
shows this step's network inputs (scan grid, IMU tilt and turn rate, command) and its 12
joint-target outputs.
