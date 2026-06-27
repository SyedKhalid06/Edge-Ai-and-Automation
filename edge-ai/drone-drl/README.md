# Drone DRL — Two-Fan Drone Control with Deep RL

A 2D **two-fan drone** (a side-view quadcopter) that must learn to balance, lift off, dodge obstacles, and reach a goal — trained with continuous-control **deep reinforcement learning**. Three algorithms are implemented from scratch in PyTorch and share one environment, so you can compare them head-to-head: **DDPG**, **TD3**, and **SAC**.

## The setup

- **Physics** (`physics.py`) — a compact 2D rigid-body model. Two fans each produce thrust; unequal thrust creates torque → tilt → the thrust vector points sideways → the drone translates. Gravity always pulls down, so the agent must *actively balance*. Pure Python, no dependencies.
- **Environment** (`drone_env.py`) — a Gym-style API. 8-dim observation (position, velocity, tilt, angular velocity, goal delta), 2-dim continuous action, potential-based progress reward with tilt/spin penalties, obstacles, and a 200-step episode cap.
- **Agents** — `ddpg.py`, `td3.py`, `sac.py`, sharing network blocks in `nets.py` (deterministic + squashed-Gaussian actors, twin Q-critics, replay buffer, Polyak averaging).

## Algorithms (why all three)

| Algorithm | Idea | Note |
|-----------|------|------|
| **DDPG** | Deterministic actor-critic + target nets | the historical baseline; famously unstable |
| **TD3** | Twin critics, delayed actor, target smoothing | fixes DDPG's overestimation bias |
| **SAC** | Stochastic policy + entropy bonus, auto-tuned temperature | the modern continuous-control default |

All three are **resumable** — they checkpoint atomically every N steps and continue from the last completed step, so a Colab disconnect doesn't lose progress.

## Run it

```bash
pip install -r requirements.txt    # torch, numpy
```

Train (on Colab GPU or locally):

```bash
python train.py --algo sac --steps 1000000          # or --algo td3 / ddpg
python train.py --algo sac --steps 1000000          # re-run = auto-resume
python train.py --algo td3 --device cpu --steps 200000
```

Evaluate a trained checkpoint (100 deterministic rollouts, success rate + best trajectory):

```bash
python eval.py --algo sac --ckpt sac_ckpt.pt --rollouts 100
```

## Files

```
physics.py     two-fan rigid-body dynamics (no deps)
drone_env.py   Gym-style environment (reward, obstacles, termination)
nets.py        actors, critics, replay buffer, soft update
ddpg.py        DDPG trainer (resumable)
td3.py         TD3 trainer (resumable)
sac.py         SAC trainer with auto temperature (resumable)
train.py       unified launcher
eval.py        rollout evaluation + trajectory export
```

> Checkpoints (`*_ckpt.pt`) and eval JSON are gitignored — they're produced by running the code.
