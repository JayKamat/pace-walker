import sys, time, numpy as np
sys.path.insert(0, sys.argv[1])
import gymnasium as gym, src.envs  # registers envs
from src.controllers.cpg_controller_leaper import ScriptedCPGControllerLeaper, J2IDX

def run(disable_leg=None, impulse=0.0, t_hit=300, steps=1000, seed=0):
    env = gym.make('Leaper-v1')
    env.reset(seed=seed)
    ctrl = ScriptedCPGControllerLeaper(env, preset='fast'); ctrl.reset()
    u = env.unwrapped
    fell_at = None; t0 = time.perf_counter()
    for t in range(steps):
        a = ctrl.act()
        if disable_leg and t >= t_hit:
            for j in ('hip','knee','ankle'): a[J2IDX[f"{disable_leg}_{j}"]] = 0.0
        if impulse and t == t_hit:
            u.data.qvel[1] += impulse  # lateral shove (m/s) on the torso
        _, _, term, trunc, info = env.step(a); ctrl.step_phase()
        if term and fell_at is None: fell_at = t; break
    dt = time.perf_counter() - t0
    up = u.data.xmat[1].reshape(3,3)[2,2] if u.data.xmat.shape[0]>1 else np.nan
    return dict(dist_m=round(info['x_position'],2), fell_at_step=fell_at, steps=t+1, ms_per_step=round(1000*dt/(t+1),3))

print('intact          ', run())
for leg in ['fl','fr','rl','rr']:
    print(f'leg {leg} disabled ', run(disable_leg=leg))
for imp in [1.0, 2.0, 4.0]:
    print(f'shove {imp} m/s    ', run(impulse=imp))
print('fl + shove 2    ', run(disable_leg='fl', impulse=2.0))
