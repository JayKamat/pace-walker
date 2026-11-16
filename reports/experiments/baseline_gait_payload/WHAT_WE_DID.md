# What we were testing

**These are computer simulations, not measurements from a physical robot.** We wanted a useful
starting point for understanding how a walking robot's pace, the extra weight carried on its
torso, and the ground under its feet affect how fast it moves and whether it falls.

## The basic question

Imagine asking a robot to walk across easy ground while carrying different amounts of extra
weight. We wanted to know:

- Does changing the robot's walking rhythm make it move faster?
- Does adding weight to its torso slow it down?
- Does the answer change when we alter its leg movement or give it a gentle slope or bumps?
- Does it stay upright while doing so?

We measured forward speed in meters per second and counted falls. We kept those results
separate: a robot that falls early may cover less ground, so its speed alone does not tell the
whole story.

## What we changed

### Walking rhythm

We changed how many times per second the robot repeats its leg cycle. This is called **cadence**
and is measured in hertz (Hz). For example, 1.5 Hz means one and a half gait cycles each second.
We tried nine cadences from 0.8 to 2.3 Hz. The other leg-motion settings stayed fixed during
this part, so we could see the effect of cadence by itself.

### Extra torso weight

We attached additional mass to the torso. The percentages mean a share of the robot's original
body mass: 0%, 10%, 20%, 30%, or 40%. We also call this **payload** in the experiment settings;
here, it means extra torso weight.

### Leg movement

After the cadence sweep, we varied two more settings:

- **Stance fraction:** how much of each leg cycle the foot spends on the ground. We tried 50%,
  60%, and 70%.
- **Hip swing:** how far the leg swings from the hip. We tried 20°, 30°, and 40°.

We tested each combination at several weight levels. This shows whether taking longer steps or
keeping the foot on the ground longer helps this particular simulated robot.

### Ground surface

We also compared level ground with a gentle 2° uphill slope. Some surfaces had small, smooth
bumps with an average height of 5 mm. These are simplified, computer-generated surfaces, not
measurements of a real trail.

## What we found

- **More frequent leg cycles did not always make the robot faster.** On the ordinary flat floor,
  the stock robot's fastest tested cadence was 1.5 Hz. At 2.1 Hz it moved more slowly. The
  slowest settings, 0.8 and 1.0 Hz, caused all 15 attempts at each tested weight to fall.
- **Extra torso mass generally reduced speed on the ordinary flat floor.** At 1.5 Hz, the stock
  robot's average speed while upright fell from about 0.735 m/s with no extra mass to 0.661 m/s
  with 40% extra mass. For the PhysScale robot it fell from about 0.678 m/s to 0.584 m/s.
  Neither robot fell in those particular 15-attempt groups.
- **The tested 60% stance fraction worked best overall.** A 70% stance fraction was usually much
  slower. Some 50% stance combinations fell often. A 40° hip swing helped the heavier robot a
  little in one flat-floor screen, but that advantage did not hold reliably across surfaces.
- **The gentle uphill surface slowed the PhysScale robot.** At the same 1.5 Hz gait, its average
  speed while upright fell from about 0.492 m/s to 0.395 m/s with no extra mass, comparing the
  smooth level heightfield with the smooth 2° uphill heightfield. At 40% extra mass, those
  speeds were about 0.451 m/s and 0.331 m/s.

The speed numbers above are averages over repeated simulator runs. In the terrain confirmation,
we used 15 different random starting conditions for each weight and surface combination. Error
bars in the speed plot show the range of uncertainty around each average; larger bars mean the
individual attempts varied more.

## A caveat about comparing the two robot models

The stock simulated robot weighs about 0.22 kg; the PhysScale model weighs 15 kg. So 40% extra
mass means about 0.088 kg for the stock robot and 6 kg for PhysScale. Those percentages are
useful for comparing weight changes **within** one model, but they are not the same added weight
in kilograms across the two models.

There is also a terrain-simulation caveat: the stock robot fell often on the computer-generated
flat heightfield, even though it did not fall on the ordinary flat-floor simulation in the
cadence experiment. Those are two different simulation setups. Treat the stock robot's
heightfield results as a limitation to investigate, rather than evidence that it would fall on
a real flat floor.

One early terrain batch accidentally ran both gait labels on the stock robot. We marked that
batch invalid and removed its saved walk data. The results described here come from the
corrected runs.

## Figures and reproducible settings

- [Cadence and torso mass: speed](figures/cadence_load_speed.png)
- [Cadence and torso mass: falls](figures/cadence_load_falls.png)
- [Stance fraction and hip swing](figures/duty_hip_sweep.png)
- [Easy terrain: speed and torso mass](figures/easy_terrain_speed.png)
- [Easy terrain: falls](figures/easy_terrain_falls.png)
- [Experiment scripts and run instructions](../../../experiments/baseline_gait_payload/README.md)

Each simulation batch tried many combinations, so the runs took several minutes. The scripts
save full records on the computer that runs them; those large records are not included in the
GitHub files. The checked-in scripts and settings let the team rerun the experiments.
