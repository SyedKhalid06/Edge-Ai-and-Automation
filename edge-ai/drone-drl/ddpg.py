"""DDPG: Deep Deterministic Policy Gradient (Lillicrap et al., 2015).
Continuous-action actor-critic with target networks and a replay buffer.
Famous for instability — kept here as the historical baseline.

Supports resuming from a checkpoint: pass `resume_path` to a checkpoint saved
by an earlier run and training picks up from the last completed step. Inside
the loop a checkpoint is written every `ckpt_every` steps (and atomically)
so a Colab disconnect can be recovered without losing meaningful progress."""
import copy, time, os
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError("PyTorch required. Install or run on Colab.") from e

from nets import DeterministicActor, QCritic, ReplayBuffer, soft_update


def _atomic_save(obj, path):
    """Write to a tmp file then rename so a mid-write crash never corrupts."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(env, total_steps=1_000_000, start_random=10_000, batch_size=256,
          gamma=0.99, tau=0.005, actor_lr=1e-4, critic_lr=1e-3,
          action_noise=0.1, device="cuda", log_every=5_000,
          ckpt_every=25_000, save_path="ddpg_ckpt.pt",
          resume_path=None, seed=0):
    """Train DDPG. If `resume_path` points to an existing checkpoint, the run
    continues from the last completed step and only the remaining steps are
    executed. Returns the metrics dict and writes a checkpoint at `save_path`."""
    if resume_path is None:
        resume_path = save_path
    device = torch.device(device if (torch.cuda.is_available() or device == "cpu") else "cpu")

    actor = DeterministicActor(env.obs_dim, env.act_dim).to(device)
    actor_targ = copy.deepcopy(actor).requires_grad_(False)
    critic = QCritic(env.obs_dim, env.act_dim).to(device)
    critic_targ = copy.deepcopy(critic).requires_grad_(False)
    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=critic_lr)
    buf = ReplayBuffer(env.obs_dim, env.act_dim)

    start_step = 0
    metrics = {"step": [], "ep_return": [], "ep_reach": [],
               "critic_loss": [], "actor_loss": []}

    # ---------------- resume ----------------
    if os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device)
            actor.load_state_dict(ck["actor"])
            critic.load_state_dict(ck["critic"])
            if "actor_targ" in ck:
                actor_targ.load_state_dict(ck["actor_targ"])
                critic_targ.load_state_dict(ck["critic_targ"])
            else:
                actor_targ = copy.deepcopy(actor).requires_grad_(False)
                critic_targ = copy.deepcopy(critic).requires_grad_(False)
            if "opt_a" in ck:
                opt_a.load_state_dict(ck["opt_a"])
                opt_c.load_state_dict(ck["opt_c"])
            if "buffer" in ck:
                buf.load_state_dict(ck["buffer"])
            if "metrics" in ck:
                metrics = ck["metrics"]
            start_step = int(ck.get("step", 0))
            if start_step >= total_steps:
                print(f"[DDPG] checkpoint already at step {start_step} >= "
                      f"target {total_steps}. Nothing to do.")
                return metrics
            print(f"[DDPG] resumed from {resume_path} at step {start_step:,} "
                  f"(buffer {buf.n:,}). {total_steps-start_step:,} steps remain.")
        except Exception as e:
            print(f"[DDPG] could not load {resume_path} ({e}); starting fresh.")
            start_step = 0

    if start_step == 0:
        torch.manual_seed(seed); np.random.seed(seed)
        print(f"[DDPG] fresh run for {total_steps:,} steps on {device}.")

    o = env.reset(); ep_ret = 0.0; ep_reach = False
    t0 = time.time()

    for step in range(start_step, total_steps):
        # ----- act -----
        if step < start_random:
            a = np.random.uniform(-1, 1, env.act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                a_t = actor(torch.as_tensor(o, device=device).unsqueeze(0))
            a = a_t.cpu().numpy()[0]
            a = np.clip(a + np.random.normal(0, action_noise, env.act_dim), -1, 1).astype(np.float32)

        o2, r, done, info = env.step(a)
        buf.add(o, a, r, o2, float(done))
        ep_ret += r; ep_reach = ep_reach or info["reached"]
        o = o2 if not done else env.reset()
        if done:
            metrics["step"].append(step); metrics["ep_return"].append(ep_ret)
            metrics["ep_reach"].append(int(ep_reach))
            ep_ret = 0.0; ep_reach = False

        # ----- learn -----
        if buf.n >= batch_size and step >= start_random:
            ob, ac, rw, ob2, dn = buf.sample(batch_size, device)
            with torch.no_grad():
                a2 = actor_targ(ob2)
                q_t = critic_targ(ob2, a2)
                y = rw + gamma * (1 - dn) * q_t
            q = critic(ob, ac)
            loss_c = F.mse_loss(q, y)
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            loss_a = -critic(ob, actor(ob)).mean()
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()
            soft_update(actor_targ, actor, tau)
            soft_update(critic_targ, critic, tau)
            if step % log_every == 0:
                metrics["critic_loss"].append((step, float(loss_c.item())))
                metrics["actor_loss"].append((step, float(loss_a.item())))

        if step % log_every == 0 and step > start_step:
            recent = metrics["ep_return"][-20:] or [0]
            reach = metrics["ep_reach"][-20:] or [0]
            rate = sum(reach) / max(1, len(reach))
            print(f"[DDPG step {step:7d}] return(20)={np.mean(recent):7.1f}  "
                  f"reach_rate={rate*100:.0f}%  buf={buf.n}  "
                  f"elapsed={time.time()-t0:.0f}s")

        # ----- periodic checkpoint -----
        if ckpt_every and step > start_step and step % ckpt_every == 0:
            _atomic_save({"actor": actor.state_dict(),
                          "critic": critic.state_dict(),
                          "actor_targ": actor_targ.state_dict(),
                          "critic_targ": critic_targ.state_dict(),
                          "opt_a": opt_a.state_dict(),
                          "opt_c": opt_c.state_dict(),
                          "buffer": buf.state_dict(),
                          "metrics": metrics, "step": step + 1,
                          "config": dict(total_steps=total_steps, gamma=gamma,
                                         tau=tau, actor_lr=actor_lr,
                                         critic_lr=critic_lr,
                                         action_noise=action_noise, seed=seed)},
                         save_path)

    # final checkpoint
    _atomic_save({"actor": actor.state_dict(), "critic": critic.state_dict(),
                  "actor_targ": actor_targ.state_dict(),
                  "critic_targ": critic_targ.state_dict(),
                  "opt_a": opt_a.state_dict(), "opt_c": opt_c.state_dict(),
                  "buffer": buf.state_dict(),
                  "metrics": metrics, "step": total_steps,
                  "config": dict(total_steps=total_steps, gamma=gamma, tau=tau,
                                 actor_lr=actor_lr, critic_lr=critic_lr,
                                 action_noise=action_noise, seed=seed)},
                 save_path)
    print(f"DDPG done in {time.time()-t0:.0f}s. saved {save_path}")
    return metrics
