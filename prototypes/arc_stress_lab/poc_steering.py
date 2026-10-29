import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
import gymnasium as gym, src.envs
from src.controllers.cpg_controller_leaper import ScriptedCPGControllerLeaper, HIP_SIGN, STANCE

class SteerableLeaper(ScriptedCPGControllerLeaper):
    """Scripted gait + one steering knob s in [-1, 1]: shorter strides on one side turn the robot."""
    s = 0.0
    def _leg_targets(self, leg, phi):
        h, k, a = super()._leg_targets(leg, phi)
        left = leg in ('fl', 'rl')
        scale = (1 - self.s) if left else (1 + self.s)
        return h * scale, k, a

def yaw(u):
    w, x, y, z = u.data.qpos[3:7]
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

def make(seed=0):
    env = gym.make('Leaper-v1', max_episode_steps=100000); env.reset(seed=seed)
    c = SteerableLeaper(env, preset='fast'); c.reset(); return env, c, env.unwrapped

# 1) constant steering -> turn rate
for s in [-0.6, -0.3, 0.0, 0.3, 0.6]:
    env, c, u = make(); c.s = s; y0 = yaw(u); fell = None; total = 0.0; prev = y0
    for t in range(1000):
        _, _, term, _, _ = env.step(c.act()); c.step_phase()
        cur = yaw(u); d = (cur - prev + math.pi) % (2*math.pi) - math.pi; total += d; prev = cur
        if term: fell = t; break
    print(f"steer {s:+.1f}: turned {math.degrees(total):+7.1f} deg over {t+1} steps ({u.dt*(t+1):.1f}s), fell={fell}, pos=({u.data.qpos[0]:.1f},{u.data.qpos[1]:.1f})")

# 2) waypoint following with a proportional heading controller
def follow(wps, k=1.2, max_steps=6000, radius=0.6):
    env, c, u = make(); i = 0; fell = None
    for t in range(max_steps):
        x, y = u.data.qpos[0], u.data.qpos[1]
        gx, gy = wps[i]
        if math.hypot(gx-x, gy-y) < radius:
            i += 1
            if i == len(wps): return dict(reached=i, of=len(wps), steps=t, secs=round(t*u.dt,1), fell=None)
            gx, gy = wps[i]
        err = (math.atan2(gy-y, gx-x) - yaw(u) + math.pi) % (2*math.pi) - math.pi
        c.s = float(np.clip(k*err, -0.7, 0.7))
        _, _, term, _, _ = env.step(c.act()); c.step_phase()
        if term: fell = t; break
    return dict(reached=i, of=len(wps), steps=t+1, secs=round((t+1)*u.dt,1), fell=fell)

print("square 4x4 m :", follow([(4,0),(4,4),(0,4),(0,0)]))
print("zigzag       :", follow([(3,2),(6,-2),(9,2),(12,-2)]))
print("u-turn       :", follow([(5,0),(5,3),(0,3)]))
