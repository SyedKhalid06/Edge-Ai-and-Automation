"""Two-fan drone environment, Gym-style API. Identical physics to the NumPy
benchmark so results are directly comparable to the previous module.

Action: 2-vector in [-1, 1] -> (target_tilt, base_offset).
Observation: 8-vector (normalized x,y,vx,vy,tilt,omega + goal delta).
Reward: potential-based progress + alive penalty + tilt/spin penalty.
Terminal: reached goal, crashed (obstacle/wall/flipped), or 200 steps."""
import math
import numpy as np
import physics as P


W = H = 100.0
START = (15.0, 20.0)
GOAL = (82.0, 74.0)
GOAL_R = 7.0
OBSTACLES = [(45, 42, 11), (64, 62, 10), (33, 66, 9)]
MAX_STEPS = 200
OBS_DIM = 8
ACT_DIM = 2


def _hit(x, y):
    if not (2 < x < W - 2 and 2 < y < H - 2):
        return True
    for ox, oy, r in OBSTACLES:
        if (x - ox) ** 2 + (y - oy) ** 2 < r * r:
            return True
    return False


def _pd_fans(s, target_th, base_off):
    base = P.HOVER + base_off - 0.05 * s[3]
    diff = 1.9 * (target_th - s[4]) - 1.05 * s[5]
    return base - diff, base + diff


class DroneEnv:
    """Gym-style env. Stateless across instances; safe to vectorize later."""

    obs_dim = OBS_DIM
    act_dim = ACT_DIM
    act_low = np.array([-1.0, -1.0], dtype=np.float32)
    act_high = np.array([1.0, 1.0], dtype=np.float32)

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.s = None
        self.step_count = 0

    def reset(self):
        self.s = P.new_state(*START)
        self.step_count = 0
        return self._obs()

    def _obs(self):
        x, y, vx, vy, th, om = self.s
        return np.array([
            (x - 50) / 50, (y - 50) / 50,
            vx / 10, vy / 10,
            th / 1.0, om / 4.0,
            (GOAL[0] - x) / 100, (GOAL[1] - y) / 100,
        ], dtype=np.float32)

    def step(self, action):
        a = np.clip(action, -1, 1)
        tth = 0.5 * float(a[0])
        boff = 0.35 * float(a[1]) + 0.05
        tL, tR = _pd_fans(self.s, tth, boff)
        prev_dist = math.hypot(self.s[0] - GOAL[0], self.s[1] - GOAL[1])
        self.s = P.step(self.s, tL, tR)
        self.step_count += 1
        new_dist = math.hypot(self.s[0] - GOAL[0], self.s[1] - GOAL[1])
        crashed = _hit(self.s[0], self.s[1]) or abs(self.s[4]) > 1.3
        reached = new_dist <= GOAL_R
        truncated = self.step_count >= MAX_STEPS
        if reached:
            reward, done = 150.0, True
        elif crashed:
            reward, done = -60.0, True
        else:
            prog = prev_dist - new_dist
            reward = 4.0 * prog - 0.6 - 2.0 * abs(self.s[4]) - 0.5 * abs(self.s[5])
            done = False
        info = {"reached": reached, "crashed": crashed,
                "dist": new_dist, "tilt": abs(self.s[4])}
        return self._obs(), reward, done or truncated, info

    @property
    def state(self):
        return tuple(self.s)


if __name__ == "__main__":
    env = DroneEnv()
    o = env.reset()
    print("reset obs shape:", o.shape, "first obs:", o)
    o, r, d, info = env.step(np.array([0.1, 0.1]))
    print("after 1 step:", "reward", r, "done", d, "info", info)
