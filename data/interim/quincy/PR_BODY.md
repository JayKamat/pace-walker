<!-- claude-projects-attribution: {"github_login":"JayKamat"} -->
_Requested by **Jay** · [project thread](https://claude.ai/code/project/chan_018S4Ew392V6H1oJiq9BXe9m?thread=cmsg_018S4Ew392V6H1oJiq9BXe9m2X2hPvUMSNgsCdPMZE4KT6)_

Follows #19 (payload-aware Leaper on terrain tiles), which is already in `dev`.

## What changed
Real Quincy Quarries lidar ground in the simulator, a planned job on it, and two controller add-ons. All are opt-in flags on `pace play`, so the stock trot is unchanged by default.

- **`pace.sim.heightfield.grid_patch`**: cuts a square patch from a GeoTIFF-style height grid (row 0 = north), flips it north-up, can scale it in all three axes, and refines it for the feet.
- **`--terrain quincy`**: a 30 m patch of USGS 3DEP 1 m tile `USGS_1M_19_x33y468_MA_CentralEastern_2021_B21` (from `configs/sites.yaml`). A 600 m window is downloaded once to `data/raw/quincy/`. Each run saves a top-down map of the patch. *Hack:* this is a direct tile read until Henry's `terrain.lidar.read_window` / `site.load_site` land.
- **`--job A --route least_cost|shortest`**: the robot steers itself along a route on a 380 m lidar corridor (pure pursuit, 3 m look-ahead, same steering as live play). After a fall, or 20 s with no progress (a *stall*), it is stood up 1 m further along the route. Falls, stalls and the skipped ("assisted") meters are counted. *Hack:* routes come from a stand-in planner, the method from `prototypes/quincy_preview/plan_preview.py` (2 m cells, ILLUSTRATIVE slope-to-fall curve, λ = 100 m), until `pace.planner` lands.
- **`--balance`** (key 5): every fall measured on job A was a backflip. This reflex reads the torso tilt and shortens the front legs as the nose rises.
- **`--terrain-gait`**: picks one of five trot settings (steep/mild downhill, flat, mild/steep uphill) from the ground slope 0.5 m behind to 1.5 m ahead, read from the height map. The settings come from a CMA-ES search on made-up slopes with 0 and 40 % payload.
- **`configs/sites.yaml`**: proposed job A start and goal (UTM 19N).
- **Docs**: results and limits in `docs/project/STATUS.md`, ROADMAP notes, README commands.
- **Two-assistant sync**: `AGENTS.md` now sets one reading order for both assistants (rules → STATUS → newest handoff → issue), plus the seams between the halves and how stand-ins work. It also adds `docs/ai/handoffs/` and the first handoff, [`2026-11-12_jay_to_henry.md`](docs/ai/handoffs/2026-11-12_jay_to_henry.md), which is the place to start, Henry. WORKFLOW now says `main` moves only at milestones.

## Why
PACE argues that the least-cost route beats the shortest once falls are priced. This makes that visible on real terrain. It also showed the stock trot stalls on bumps and climbs, which is why the gait search runs per slope band.

## How I checked it
- [x] `uv run pytest` passes (68 passed, 8 xfailed)
- [x] `uv run ruff check . && uv run ruff format --check .` pass; `uv run pace doctor` says All good
- [x] New code has tests: `grid_patch`, `RouteFollower`, `grid_routes`, balance reflex, slope bands, `PlaySession` on a route, with balance

## Results (if any)
Simulation only, PRELIMINARY. Job A, `leaper_phys`, payload 0 / 20 / 40 %, 3 seeds each; means of 9 runs per row.

| route | trot | time to goal | falls | stalls | walked unaided |
|---|---|---|---|---|---|
| least cost (393 m) | stock | 30.2 min | 5.8 | 8.0 | 91 % |
| | balance reflex | 31.3 min | 0.3 | 17.4 | 89 % |
| | terrain-aware | 12.3 min | 1.0 | 1.9 | 98 % |
| shortest (360 m) | stock | 33.2 min | 32.0 | 30.6 | 65 % |
| | balance reflex | 35.9 min | 14.2 | 48.1 | 65 % |
| | terrain-aware | 15.7 min | 11.0 | 16.9 | 85 % |

Limits: one site, one job, a stand-in planner and fall curve, and gait settings tuned on made-up slopes. The 1 m lidar smooths out anything smaller than about a meter.

Videos, batches and the exact scripts stay local in `data/interim/quincy/`, which is not committed. Its README indexes every file; ask Jay for the folder.

Try it:
```bash
uv run pace play --robot leaper_phys --terrain quincy
uv run pace play --robot leaper_phys --job A --route least_cost --terrain-gait
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)
