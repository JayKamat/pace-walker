# Data dictionary: stock Leaper gait (simulation only)

What the stock ARC-RL Leaper (`Leaper-v1`) and its built-in CPG trot produce, field by field.
Nothing here is modified from ARC-RL (submodule commit `abca8c8`).

Produce the per-step log with:

```bash
uv run pace gait-check --presets medium,fast --payloads 0 --seeds 1 --log-steps
```

This writes `runs/gait_check_<timestamp>/steps.parquet`: one row per 0.05 s control step per
episode. The observed min / mean / max below come from that exact command (medium + fast,
payload 0, seed 0, 1000 steps each = 2000 rows) on 2026-10-29.

## Timing and the robot

| Thing | Value |
|---|---|
| Physics step | 0.002 s (`implicitfast`, Newton solver) |
| Control step | 0.05 s (`frame_skip` = 25) |
| Episode limit | 1000 control steps = 50 s |
| Body mass | 0.222 kg total, torso 0.0707 kg (body index 1) |
| Motors | 12 torque motors, command ±1, gear 150 (so up to 150 N·m) |
| Joint order | fl, fr, rl, rr × hip, knee, ankle (same for actions, `qpos[7:19]`, `qvel[6:18]`) |

## Termination (a "fall")

`terminated = not healthy`, where healthy means every state value is finite **and** the torso
height `qpos[2]` is within **0.2 – 1.0 m**. Truncation happens at 1000 steps (gym `TimeLimit`).

## Reward terms (from `leaper_env_v1.py`)

`reward = forward + survive + gait_bonus − (ctrl + contact + smoothness + angular_vel + z_vel + posture + gait_penalty)`

| Term | Formula | Weight | Mean per step: medium | Mean per step: fast |
|---|---|---|---|---|
| forward | `w × max(0, 1 − |x_vel − 0.6| / 0.4)` | 1.5 | 0.865 | 0.810 |
| survive | `w` while healthy | 1.0 | 1.000 | 1.000 |
| gait_bonus | `w × gait_compliance` | 1.5 | 1.080 | 0.756 |
| ctrl | `w × Σ action²` | 0.1 | −0.054 | −0.082 |
| contact | `w × Σ clip(cfrc_ext, ±1)²` | 5e-4 | −0.001 | −0.001 |
| smoothness | `w × Σ (action − prev action)²` | 0.02 | −0.005 | −0.011 |
| angular_vel | `w × (qvel[3]² + qvel[4]²)` | 0.05 | −0.039 | −0.033 |
| z_vel | `w × qvel[2]²` | 0.02 | −0.002 | −0.002 |
| posture | `w × Σ (q − default q)²` | 0.001 | −0.001 | −0.001 |
| gait_penalty | `w × feet out of phase` | 0.1 | −0.112 | −0.198 |
| **total** | | | **2.731** | **2.237** |

The reward's gait clock is fixed at 1.2 Hz with duty 0.6 (the *medium* preset's values), and
its target speed is 0.6 m/s. So the reward favours *medium*: *fast* walks 18% further but
scores 18% less.

## Observation vector (163 values)

Built in `LeaperEnv._get_obs`: `qpos[2:]`, `qvel`, `clip(cfrc_ext[1:], ±1)`, then the gait phase.

| Index | Size | What | Units |
|---|---|---|---|
| 0 | 1 | torso height `qpos[2]` | m |
| 1–4 | 4 | torso orientation quaternion (w, x, y, z) | — |
| 5–16 | 12 | joint angles, fl/fr/rl/rr × hip/knee/ankle | rad |
| 17–19 | 3 | torso linear velocity (world frame) | m/s |
| 20–22 | 3 | torso angular velocity (body frame) | rad/s |
| 23–34 | 12 | joint velocities, same order | rad/s |
| 35–160 | 126 | external contact wrench `cfrc_ext` for bodies 1–21, 6 values each (3 torque, then 3 force), clipped to ±1 | clipped |
| 161–162 | 2 | sin, cos of the env's gait phase (1.2 Hz clock) | — |

Bodies for the contact block, in order: 1 torso; 2–6 fl aux/upper/middle/lower/foot;
7–11 fr; 12–16 rl; 17–21 rr. Body *b* occupies indices `35 + 6(b−1)` to `40 + 6(b−1)`.
The torso x, y position is left out of the observation.

## What the numbers say (medium / fast, payload 0, seed 0)

- **Height is steady:** torso z is 0.43 m on average (std about 0.02, range 0.395–0.496 m),
  far from the 0.2 m fall limit.
- **Small wobble, nose slightly down:** roll stays within ±8° (std 2.4–2.6°). Pitch averages
  +3.4° (medium) and +4.5° (fast), reaching up to 10.7°.
- **The front feet barely touch the ground.** In contact at the end of a step:
  front 11% (fl) and 11–12% (fr), rear 34–43% (rl, rr). The rear legs carry about two thirds of
  the weight. All four feet are off the ground in 17–20% of steps (a bouncing trot).
  The diagonal pairs (FL+RR, FR+RL) are rarely down together (5–8%), so it is not a clean trot.
  The env's own stance rule (foot below 0.08 m) gives higher shares: 35–42% front, 63–75% rear.
- **Gait compliance** averages 0.72 (medium) and 0.50 (fast). The fast preset is out of step
  with the reward's fixed 1.2 Hz clock.
- **Motors are lightly used:** |action| never goes above 0.78, so motors never saturate.
- **Snapshot caveat:** contacts and forces are sampled once per 0.05 s control step, not at
  every physics step.

## Fields in `steps.parquet`

| Field | Meaning | Units | Min | Mean | Max |
|---|---|---|---|---|---|
| `step` | Control step index within the episode (1-based) | count | 1 | 500.5 | 1000 |
| `t` | Sim time at the end of this step = step × 0.05 | s | 0.05 | 25.02 | 50 |
| `preset` | CPG preset: slow / medium / fast | — | — | — | — |
| `payload_frac` | Extra torso mass as a fraction of body mass | fraction | 0 | 0 | 0 |
| `seed` | Reset seed (randomises start pose and velocity) | — | 0 | 0 | 0 |
| `torso_x` | Torso (root) position, world x; forward is +x | m | -0.04976 | 16.41 | 36.33 |
| `torso_y` | Torso position, world y (sideways) | m | -1.434 | -0.3592 | 0.8583 |
| `torso_z` | Torso height above the floor plane | m | 0.395 | 0.4287 | 0.4963 |
| `roll` | Torso roll from the root quaternion (ZYX) | rad | -0.1127 | 0.009996 | 0.1346 |
| `pitch` | Torso pitch from the root quaternion (ZYX) | rad | -0.0684 | 0.06939 | 0.1869 |
| `yaw` | Torso heading (ZYX); 0 = facing +x | rad | -0.3247 | -0.04933 | 0.2419 |
| `vel_x` | Torso linear velocity x (qvel[0], world frame) | m/s | -0.3614 | 0.6726 | 1.175 |
| `vel_y` | Torso linear velocity y (qvel[1], world frame) | m/s | -1.228 | -0.00679 | 0.9756 |
| `vel_z` | Torso linear velocity z (qvel[2], world frame) | m/s | -0.9867 | -0.0002472 | 0.6705 |
| `ang_vel_x` | Torso angular velocity about x (qvel[3], body frame) | rad/s | -1.839 | -0.002298 | 1.696 |
| `ang_vel_y` | Torso angular velocity about y (qvel[4], body frame) | rad/s | -2 | -0.01889 | 3.649 |
| `ang_vel_z` | Torso angular velocity about z (qvel[5], body frame) | rad/s | -1.887 | -0.002788 | 1.498 |
| `reward` | Env reward for this step (sum of the reward_* terms) | reward units | 0.5095 | 2.484 | 3.951 |
| `terminated` | True if the torso left the healthy height range (a fall) | bool | 0 | 0 | 0 |
| `info_x_position` | info: qpos[0] (same as torso_x) | m | -0.04976 | 16.41 | 36.33 |
| `info_y_position` | info: qpos[1] (same as torso_y) | m | -1.434 | -0.3592 | 0.8583 |
| `info_distance_from_origin` | info: √(x² + y²) of the root | m | 0.005721 | 16.42 | 36.34 |
| `info_x_velocity` | info: torso x displacement this step / 0.05 s (drives reward_forward) | m/s | -0.3487 | 0.6697 | 1.154 |
| `info_y_velocity` | info: torso y displacement this step / 0.05 s | m/s | -1.211 | -0.006565 | 0.9588 |
| `info_reward_forward` | info: reward term `forward` = 1.5 × max(0, 1 − |x_velocity − 0.6| / 0.4) | reward units | 0 | 0.838 | 1.499 |
| `info_reward_survive` | info: reward term `survive` = 1.0 while healthy | reward units | 1 | 1 | 1 |
| `info_reward_gait_bonus` | info: reward term `gait_bonus` = 1.5 × gait_compliance | reward units | 0 | 0.9178 | 1.5 |
| `info_reward_ctrl` | info: reward term `ctrl` = −0.1 × Σ action² | reward units | -0.1913 | -0.06774 | -0.0008375 |
| `info_reward_contact` | info: reward term `contact` = −5e-4 × Σ clip(cfrc_ext, −1, 1)² | reward units | -0.007616 | -0.00115 | -0 |
| `info_reward_smoothness` | info: reward term `smoothness` = −0.02 × Σ (action − previous action)² | reward units | -0.03266 | -0.008411 | -2.001e-05 |
| `info_reward_angular_vel` | info: reward term `angular_vel` = −0.05 × (qvel[3]² + qvel[4]²) | reward units | -0.6704 | -0.03602 | -2.768e-05 |
| `info_reward_z_vel` | info: reward term `z_vel` = −0.02 × qvel[2]² | reward units | -0.01947 | -0.002196 | -2.679e-10 |
| `info_reward_posture` | info: reward term `posture` = −0.001 × Σ (joint angle − default)² | reward units | -0.001888 | -0.001395 | -4.184e-05 |
| `info_reward_gait_penalty` | info: reward term `gait_penalty` = −0.1 × number of feet out of phase | reward units | -0.4 | -0.1553 | -0 |
| `info_gait_compliance` | info: 1 − (feet out of phase / 4); a foot counts as stance when foot_z < 0.08 m | 0–1 | 0 | 0.6119 | 1 |
| `action_fl_hip` | fl hip motor command (clipped to ±1) | −1…1 | -0.2332 | -3.319e-05 | 0.2043 |
| `q_fl_hip` | fl hip joint angle | rad | -0.2748 | 0.0003798 | 0.2988 |
| `qd_fl_hip` | fl hip joint velocity | rad/s | -2.933 | -0.001831 | 2.274 |
| `force_fl_hip` | fl hip actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.2332 | -3.319e-05 | 0.2043 |
| `action_fl_knee` | fl knee motor command (clipped to ±1) | −1…1 | -0.5175 | -0.001245 | 0.5811 |
| `q_fl_knee` | fl knee joint angle | rad | -0.5263 | -0.2516 | 0.001541 |
| `qd_fl_knee` | fl knee joint velocity | rad/s | -2.995 | -0.01062 | 1.688 |
| `force_fl_knee` | fl knee actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.5175 | -0.001245 | 0.5811 |
| `action_fl_ankle` | fl ankle motor command (clipped to ±1) | −1…1 | -0.7749 | 0.0007486 | 0.6402 |
| `q_fl_ankle` | fl ankle joint angle | rad | 0.08118 | 0.5227 | 0.784 |
| `qd_fl_ankle` | fl ankle joint velocity | rad/s | -2.157 | 0.01409 | 3.138 |
| `force_fl_ankle` | fl ankle actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.7749 | 0.0007486 | 0.6402 |
| `action_fr_hip` | fr hip motor command (clipped to ±1) | −1…1 | -0.2038 | -0.0005111 | 0.233 |
| `q_fr_hip` | fr hip joint angle | rad | -0.2985 | 0.001158 | 0.2739 |
| `qd_fr_hip` | fr hip joint velocity | rad/s | -2.269 | -0.00166 | 2.931 |
| `force_fr_hip` | fr hip actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.2038 | -0.0005111 | 0.233 |
| `action_fr_knee` | fr knee motor command (clipped to ±1) | −1…1 | -0.5175 | -0.0002661 | 0.5811 |
| `q_fr_knee` | fr knee joint angle | rad | -0.5265 | -0.2534 | -0.03969 |
| `qd_fr_knee` | fr knee joint velocity | rad/s | -2.967 | -2.612e-05 | 1.69 |
| `force_fr_knee` | fr knee actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.5175 | -0.0002661 | 0.5811 |
| `action_fr_ankle` | fr ankle motor command (clipped to ±1) | −1…1 | -0.7752 | 7.057e-05 | 0.6403 |
| `q_fr_ankle` | fr ankle joint angle | rad | 0.07144 | 0.5234 | 0.784 |
| `qd_fr_ankle` | fr ankle joint velocity | rad/s | -2.156 | 0.007625 | 3.131 |
| `force_fr_ankle` | fr ankle actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.7752 | 7.057e-05 | 0.6403 |
| `action_rl_hip` | rl hip motor command (clipped to ±1) | −1…1 | -0.2336 | 0.0002432 | 0.2031 |
| `q_rl_hip` | rl hip joint angle | rad | -0.2734 | -0.001003 | 0.2989 |
| `qd_rl_hip` | rl hip joint velocity | rad/s | -2.926 | 0.00221 | 2.27 |
| `force_rl_hip` | rl hip actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.2336 | 0.0002432 | 0.2031 |
| `action_rl_knee` | rl knee motor command (clipped to ±1) | −1…1 | -0.5172 | 0.001041 | 0.5813 |
| `q_rl_knee` | rl knee joint angle | rad | -0.5265 | -0.2543 | 0.008334 |
| `qd_rl_knee` | rl knee joint velocity | rad/s | -2.961 | -0.002666 | 1.685 |
| `force_rl_knee` | rl knee actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.5172 | 0.001041 | 0.5813 |
| `action_rl_ankle` | rl ankle motor command (clipped to ±1) | −1…1 | -0.6892 | 0.0007426 | 0.7749 |
| `q_rl_ankle` | rl ankle joint angle | rad | -0.7183 | -0.3425 | -0.05607 |
| `qd_rl_ankle` | rl ankle joint velocity | rad/s | -3.951 | -0.001475 | 2.302 |
| `force_rl_ankle` | rl ankle actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.6892 | 0.0007426 | 0.7749 |
| `action_rr_hip` | rr hip motor command (clipped to ±1) | −1…1 | -0.2027 | 0.0002861 | 0.2336 |
| `q_rr_hip` | rr hip joint angle | rad | -0.2989 | 7.871e-05 | 0.2758 |
| `qd_rr_hip` | rr hip joint velocity | rad/s | -2.269 | -0.000496 | 2.923 |
| `force_rr_hip` | rr hip actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.2027 | 0.0002861 | 0.2336 |
| `action_rr_knee` | rr knee motor command (clipped to ±1) | −1…1 | -0.5172 | 9.316e-05 | 0.5813 |
| `q_rr_knee` | rr knee joint angle | rad | -0.5264 | -0.2533 | 0.001528 |
| `qd_rr_knee` | rr knee joint velocity | rad/s | -2.99 | -0.01081 | 1.658 |
| `force_rr_knee` | rr knee actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.5172 | 9.316e-05 | 0.5813 |
| `action_rr_ankle` | rr ankle motor command (clipped to ±1) | −1…1 | -0.6892 | -0.0004405 | 0.7749 |
| `q_rr_ankle` | rr ankle joint angle | rad | -0.7182 | -0.341 | -0.01462 |
| `qd_rr_ankle` | rr ankle joint velocity | rad/s | -3.988 | -0.01348 | 2.284 |
| `force_rr_ankle` | rr ankle actuator force (equals the action); torque = 150 × this | ×150 → N·m | -0.6892 | -0.0004405 | 0.7749 |
| `fl_contact_force` | fl foot normal ground force, summed, end of step | N | 0 | 0.3828 | 17.8 |
| `fl_in_contact` | fl foot touching the ground at the end of the step | bool | 0 | 0.1085 | 1 |
| `fr_contact_force` | fr foot normal ground force, summed, end of step | N | 0 | 0.3874 | 16.37 |
| `fr_in_contact` | fr foot touching the ground at the end of the step | bool | 0 | 0.113 | 1 |
| `rl_contact_force` | rl foot normal ground force, summed, end of step | N | 0 | 0.731 | 13.77 |
| `rl_in_contact` | rl foot touching the ground at the end of the step | bool | 0 | 0.357 | 1 |
| `rr_contact_force` | rr foot normal ground force, summed, end of step | N | 0 | 0.8154 | 14.34 |
| `rr_in_contact` | rr foot touching the ground at the end of the step | bool | 0 | 0.406 | 1 |
| `fl_foot_z` | fl foot body height; ≈0.05 when touching | m | 0.04917 | 0.1143 | 0.2709 |
| `fr_foot_z` | fr foot body height; ≈0.05 when touching | m | 0.05308 | 0.1036 | 0.2308 |
| `rl_foot_z` | rl foot body height; ≈0.05 when touching | m | 0.05373 | 0.08359 | 0.1832 |
| `rr_foot_z` | rr foot body height; ≈0.05 when touching | m | 0.05886 | 0.07875 | 0.1596 |
| `non_foot_ground_contacts` | Ground contacts by any body other than the 4 feet (knees, body scraping) | count | 0 | 0.016 | 1 |
