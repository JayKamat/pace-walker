# Ground chaos: what the ground does to a foot, and how the walker adapts

Simulation only. HYPOTHETICAL robot (heavy carrier, `go1_hl_cool`) and ground models.
Code: `src/pace/sim/ground.py` (physics, layouts, slip reflex, looks), `src/pace/ground.py`
(trials, metrics, films), `pace ground` (CLI), `configs/experiments/go1_hl_cool_ground.yaml`
(training). Tests: `tests/unit/test_ground_models.py`, `tests/sim/test_ground.py`.

The lidar map gives the ground's *shape*. Until now every point of it was the same contact:
rubber on dirt, friction 0.6. Real ground under a 195 kg robot (85.5 kg body + 110 kg load)
is ice, a puddle, mud, sand, gravel or loose stones, often several of them within one stride.
Ground chaos gives each of the four feet, at every 4 ms physics step, the contact of the ground
it is standing on, so the robot slips, sinks, gets dragged and stumbles, and has to cope.

## 1. Ground types

| Ground | Friction µ (drawn per stance) | Sinkage model | Extra | Source of the numbers |
|---|---|---|---|---|
| Firm dirt | 0.6–0.9 (the floor's, randomised in training) | rigid | | baseline |
| Grass | 0.43–0.63 | loam, 1.5 cm layer | grass 15 cm snags swinging feet | µ measured on a robot foot, 0.53 ± 0.10 (Brandao et al. 2017) |
| Wet grass | 0.25–0.40 | loam, 2 cm layer | snag | estimate |
| Wet rock | 0.30–0.45 | rigid | | estimate |
| Moss / wet leaves | 0.15–0.30 | rigid | | estimate |
| Ice | 0.05–0.15 | rigid | | estimate |
| Snow | 0.20–0.35 | Bekker snow, 10 cm layer | buried-foot drag | Bekker values from Wong's tables (not re-checked); µ estimate |
| Mud | 0.25–0.40 | soft wet clay, 12 cm layer | drag, suction, creep 2 cm/s | estimate (clay softened) |
| Wet clay | 0.35–0.50 | Bekker clay | drag | Smith 2014 (via Dallas et al. 2019) |
| Dry sand | 0.45–0.60 | Bekker sand, 10 cm layer | drag | Guo 2016 (via Dallas et al. 2019) |
| Gravel | 0.45–0.70 | stiff, 2 cm layer | stones roll (12 % of touchdowns) | estimate |
| Loose rock / scree | 0.40–0.80 | rigid | stones roll (35 % of touchdowns) | estimate |
| Puddle | 0.25–0.40 | loam bed, 3 cm | 10 cm of water: quadratic drag | estimate; ρ = 1000 kg/m³, C_d = 1.2 |

## 2. The contact models

**Coulomb friction.** The foot can push sideways with at most `|f_t| ≤ µ f_n`. A new `µ` is
drawn uniformly from the ground's range at every touchdown (and whenever the foot crosses onto
another ground), so gravel or wet grass feel a little different every step. In MuJoCo each
foot gets a higher contact priority than the floor, so the foot's friction is the one used.

**Bekker pressure–sinkage.** Under a plate of width `b` at sinkage `z` soil pushes back with
pressure

    p(z) = (k_c / b + k_φ) z^n

(`k_c` cohesive modulus, `k_φ` frictional modulus, `n` sinkage exponent). The foot is a ball of
radius `r` (4.3 cm on the carrier): at sinkage `z` it touches a circle of radius
`a = √(2rz − z²)`, so `b = 2a`, `A = πa²` and the force is `F(z) = p(z) A(z)`; deeper than `r`
the lower leg is a cylinder (`a = r`). Soft ground is a layer `layer_m` deep on firm ground:
past it the force doubles every 5 mm (`HARDPAN_M`). For a standing foot `F(z) = W`, the foot's
share of the weight (`W = m g / 4`), gives the static sinkage. For the 110 kg carrier
(`W ≈ 478 N`): clay 1.9 cm, sandy loam (grass) 1.5–2 cm, sand 6.5 cm, mud 8.8 cm, snow 10 cm
(the whole layer).

**Plastic sinkage driven by the real force.** Soil does not spring back. At each physics step
a foot in stance is pushed to the Bekker sinkage of its *current* normal force `N` (read from
the MuJoCo contact):

    z ← min( max(z, min(z_B(N), z + v_yield Δt)) + v_creep Δt , layer + 5 mm )

`v_yield` = 0.5 m/s (how fast soil gives way), `v_creep` = 2 cm/s in mud (a loaded foot keeps
sinking). `z` never shrinks during a stance and resets once the real foot is back above the
surface. MuJoCo's contact stays stiff: the foot's contact sphere is moved up `z` inside the
leg, so the leg ends `z` below the surface. A heavier load presses harder and so sinks deeper
on its own; a trotting foot (two feet carrying the robot) sinks deeper than a standing one.

*Why not a soft MuJoCo contact?* We tried first: a soft contact (negative `solref`) settles at a
penetration `r ≈ c / k` that depends on the robot's accelerations rather than the force, so
the same stiffness gave 0.6–1.7 cm depending on the load, and dynamic sinkage overshot the
static target three times. The force-driven plastic model has no fitted constant.

**Janosi–Hanamoto shear.** Granular and soft soils only hold once they have been sheared:

    τ = τ_max (1 − e^(−j / K))

`j` is how far the foot has slid since touchdown, `K` the shear deformation modulus (sand
2.4 cm, loam 2.5 cm, clay 1 cm, gravel 0.8 cm). So on soil the foot's friction is
`µ_eff = µ (1 − e^(−j/K))`, at least `0.15 µ`: it slides back a little at every step until the
soil holds. On rigid ground `µ_eff = µ`.

**Drag.** A foot buried `δ` deep in mud, sand or snow is held back by `F = −c (δ / 1 cm) v`
(`c` per cm of depth: mud 400, sand 200, clay/snow 150 N·s/m, × robot scale²); mud adds
suction on the way up (`c_z += 800 N·s/m` per cm while `v_z > 0`). Water in a puddle adds
`F = −½ ρ C_d A |v| v` on the submerged leg (`A = 2r × wet depth`). Grass taller than the foot
snags a swinging foot with `F = −c_s v_xy` (`c_s` = 12 N·s/m × scale²). These forces are
explicit (applied before each physics step), and explicit damping is only stable for
`c < 2m/Δt`, so the total `c` is capped at `m/(2Δt)` for the lower leg's mass `m`
(1.3 kg, `Δt` = 4 ms: 164 N·s/m).

**Rolling stones.** On gravel and loose rock a stone may roll under a loaded foot
(probability 12 % / 35 % per touchdown). For 0.06–0.2 s the foot is on a ball bearing
(`µ = 0.05`) and is pushed sideways in a random direction with 15 % / 30 % of its share of the
weight.

## 3. Where each ground is: layouts and domain randomisation

`GroundMap` is a 25 cm grid of ground types over the world. Layouts: one type (`uniform`,
after 1 m of firm ground), **stripes** across the path (an edge every band), a left/right
**split** (left feet on one ground, right feet on another: the robot is pulled toward the
grippier side and yaws), a **course** of types one after another, and a **patchwork** of blobs
(a weighted Voronoi diagram: random centres, each with a random size `w ∈ [0.6, 3] m`, a cell
belongs to the centre minimising `d² / w²`). Slopes: tilted planes uphill, downhill and
across (`ramp_tile`), and the Quincy lidar patches.

**Domain randomisation** (`GroundRanges`): each training episode draws a fresh layout. With
probability 0.8 the ground is special; then a patchwork (60 %), a split (15 %) or stripes
(25 %, bands 0.5–3 m of 2–3 types), with 25 % of patchwork blobs firm; half the episodes start
on the special ground, half walk onto it. `µ` is drawn per stance on top. The policy never
sees the ground type: it has to read slip and sinkage from its own body (joint angles and
speeds, IMU) and the lidar height scan. Training mixes flat ground (40 %) and Quincy patches,
60–111 kg (0.7–1.3 × body mass), from the lidar walker, PPO as before (`pace.train.go1_ppo`).

## 4. The slip reflex

A reflex on top of any walker, using only what the robot can measure (leg kinematics + IMU):

    s = mean over feet in stance of |v_foot| / max(|v_body|, 0.3 m/s)     (slip ratio)
    s̄ ← s̄ + Δt / (τ + Δt) (s − s̄)                                         (τ = 0.4 s)
    speed command = 0.8 m/s × clip(1 − 1.5 max(0, s̄ − 0.15), 0.4, 1)

It slows the walk while the ground lets go, and speeds back up once the slip settles. Slower
steps load each foot for longer and more gently, which gives Janosi shear time to build grip.

## 4b. Ground adaptation module (RMA-style)

The walker does not know which ground it is on. Following RMA (Kumar, Fu, Pathak, Malik,
"RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021), the ground is summed up in
**extrinsics** `e` (`pace.sim.go1.EXT_N` = 8): per foot its grip `(mu - 0.6) / 0.3` (the
friction the foot has right now, shear ramp and rolling stones included) and its sinkage
`z / 5 cm`. In simulation `GroundEnv.extrinsics()` gives the true `e`.

* **Phase 1 (teacher)**: a walker with `e` as 8 more inputs (zero weights at start), fine-tuned
  on random ground layouts (`configs/experiments/go1_hl_cool_ground_rma.yaml`).
* **Phase 2 (adaptation module)**, `pace.train.adapt`: `ê = φ(o_{t-51..t})`, the robot's own
  48 proprioceptive inputs over the last 52 control steps (~1 s), projected 48 → 32 per step,
  three 1-D convolutions over time (kernel 8 stride 4, then 5, 5), linear → 8. Trained by
  mean squared error on walks over random layouts and ramps (`pace ground-adapt`).
* **Estimate-driven reflex**: the slip reflex (section 4) also slows for the estimate:
  `f -= g_mu max(0, mu_ok - mean(mû)) + g_z max(0, mean(ẑ) - z_ok)` with `g_mu = 2`,
  `mu_ok = 0.5`, `g_z = 10 /m`, `z_ok = 2 cm` (`pace.ground.ADAPT_REFLEX`), so it slows on
  slippery or soft ground before the feet slide.

## 4c. Knowing each terrain and walking around the bad ones (`pace.ground_nav`)

**Terrain table** (`pace ground-nav table`, `configs/ground_costs_110kg.json`): each ground
alone, 20 walks of 20 s at 110 kg, walker + estimate reflex. Per ground `k`: falls per meter
`lambda_k = (falls + 0.5) / meters walked` (so `P(no fall over d) = exp(-lambda_k d)`), mean
speed `v_k`, and a cost per meter in time-equivalent seconds

    c_k = 1 / v_k + C_fall * lambda_k,   C_fall = 300 s (a fall: stand up, check, re-plan)

**Camera ground classifier** (`pace ground-nav classifier`): a 3-layer CNN on 0.5 m ground
patches (24 px, ground-plane view) with random exposure (x0.7-1.3), white balance (±8 %),
blur and noise; trained on 36,000 patches from 24 random fields, tested on 6 others.

**What the robot knows**: per 0.25 m cell the summed class probabilities of every sighting
`n_k`; its cost is the expected cost `sum_k n_k c_k / sum_k n_k` (an unsure mud/clay patch is
priced between the two), unseen cells the median ground cost. The feet add their verdict: where
the adaptation module (4b) estimates grip < 0.3 or sinkage > 3 cm, a 1 m disc costs at least
15 s/m. Costs are inflated over the robot's half width (0.5 m, max filter).

**Route**: Dijkstra on the 8-connected grid, edge cost = mean cell cost × length, smoothed,
followed by pure pursuit (2.5 m look-ahead, turn rate ≤ 0.4 rad/s, slower in turns). Three ways
to know the ground: a **prior scan** (the whole field classified once before setting off), the
**live camera** (a 4 m, ±35° cone classified every 0.5 s, re-planned every 1 s, a new route
taken only if it costs < 85 % of the rest of the current one), or **both**.

## 5. Adaptation metrics

Per walk (20 s, 0.8 m/s, heading held, sensor noise on), per case and walker (20 seeds):

- **Fall rate** with a Wilson 95 % interval: `(p + z²/2n ± z √(p(1−p)/n + z²/4n²)) / (1 + z²/n)`.
- **Speed kept**: mean speed / the same walker's mean speed on firm ground.
- **Slip ratio**: mean stance-foot speed / body speed (0.09 on firm ground).
- **Sinkage**: mean (over stance time) and maximum foot depth.
- **Cost of transport**: `CoT = Σ|τ q̇| Δt / (m g d)`, motor work per meter per newton of weight.
- **Capture-point margin**: 5th percentile of the margin of `pace.sim.balance` (negative =
  the capture point left the feet).
- **Recovery time** (edge layouts): after the body crosses onto a new ground, seconds until its
  1 s mean forward speed is back to 80 % of what it was (0 if it never dipped).

## 6. Results (PRELIMINARY, simulation only)

110 kg, 20 walks of 20 s per case, 25 cases. Falls over all cases: walker as trained 48 %,
with the slip reflex 32 % (surfaces 34 → 18 %, edges 73 → 49 %), at 62 % of its firm-ground
speed instead of 82 % and a median cost of transport of 1.60 instead of 1.32. Training on
random ground (domain randomisation, three tries; the third with per-foot slip inputs and the reflex in the training loop) did not beat the reflex on the original walker (30 % vs 37-51 %, 10 seeds). The adaptation module (section 4b) estimates sinkage well (R² 0.88, mean error 0.8 cm) and
grip roughly (R² 0.46, mean error 0.14 in mu; grip only shows once a foot starts to slide).
A teacher walker given the true ground facts still fell more than the original walker with
the reflex (49 % vs 30 %, 10 seeds), so the fine-tuning, not missing information, is what
fails. The estimate-driven reflex on the original walker, 20 fresh seeds per case: falls
30.4 → 27.0 %, edges 41 → 30 %, at 0.37 instead of 0.45 m/s. Terrain-aware routes on 20 random mixed fields (34 × 16 m, 30 % firm, crossing 28 m,
110 kg): falls per crossing straight 3.05, prior-scan route 1.05, prior scan + live camera 1.2,
live camera alone 3.4; crossings without a fall 10 % / 65 % / 60 % / 30 %.
Prior-scan route, tuned for zero falls (SIMULATION ONLY, PRELIMINARY, 20 fresh fields, seeds
40-59, tuned on 10-19). Old route (classifier v1, estimate reflex): falls per crossing 1.20,
clean 45 %, 76 s, 69 kJ. New defaults (classifier v2, 3 looks per block in the scan, any ground
with a fall hazard above 0.01 per m kept out (+200 s/m), route may stray 7.5 m, no slip reflex
on a planned route): 1.10, 55 %, 49 s, 62 kJ. Most remaining falls come with the knee motors
near their heat limit: at 110 kg the knee runs at about 93 % of rated torque on firm ground
(90 kg 85 %, 70 kg 76 %), and standing still does not cool it. What-if with knee/hip rated
torque x1.15 (better cooling, `RATED_SCALE`): 0.35 falls, 70 % clean, 48 s, 58 kJ (x1.3 and
x1.5 the same). 100 kg with today's motors: 0.80. The 7 falls left at x1.15 are on mud, snow
or gravel the map knew about (no way round, or a cut corner), all while turning at the cap.
Camera classifier v2 (width 32, 48 training fields, 14 epochs): 90.6 % on 6 unseen fields
(v1 80 %); weakest clay 74 % (taken for mud, the safe direction).
 Full table,
run folders and the reading: `docs/project/STATUS.md`, section "Ground chaos". Figures:
`reports/figures/ground_headline_carrier110.png`, `ground_trials_carrier110.png`,
`ground_models.png`.

## References

- M. G. Bekker, *Introduction to Terrain-Vehicle Systems*, 1969 (pressure–sinkage).
- Z. Janosi and B. Hanamoto, "The analytical determination of drawbar pull as a function of
  slip for tracked vehicles in deformable soils", 1961 (shear–displacement).
- J. Y. Wong, *Theory of Ground Vehicles* (terramechanics parameter tables).
- J. Dallas, K. Jain, Z. Dong, M. P. Cole, P. Jayakumar, T. Ersal, "Online terrain estimation
  for autonomous vehicles on deformable terrains", arXiv 1908.00130, 2019 (sand from T. Guo's
  2016 dissertation; sandy loam and clay from W. C. Smith's 2014 dissertation).
- M. Brandao, Y. M. Shiguematsu, K. Hashimoto, A. Takanishi, "Material recognition CNNs and
  hierarchical planning for biped robot locomotion on slippery terrain", 2017,
  arXiv 1706.08685 (foot friction on grass, rock, asphalt).
- J. Tobin et al., "Domain randomization for transferring deep neural networks from
  simulation to the real world", IROS 2017.
- J. Pratt et al., "Capture point: a step toward humanoid push recovery", Humanoids 2006.
