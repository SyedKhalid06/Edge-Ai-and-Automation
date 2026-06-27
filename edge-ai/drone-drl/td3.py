"""TD3: Twin Delayed DDPG (Fujimoto et al., 2018).

Three changes from DDPG, each curbing a known failure mode:
  1. Twin Q critics; target = min(Q1, Q2) (curbs overestimation bias)
  2. Delayed actor updates (every `policy_delay` critic updates)
  3. Target policy smoothing: noise added to next-action when bootstrapping

Resumable: pass `resume_path` to restart from an earlier checkpoint, or just
re-call train() with the same `save_path` — it will load and continue."""
import copy, time, os
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError("PyTorch required. Install or run on Colab.") from e
from nets import DeterministicActor, QCritic, ReplayBuffer, soft_update


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(env, total_steps=1_000_000, start_random=10_000, batch_size=256,
          gamma=0.99, tau=0.005, actor_lr=1e-4, critic_lr=1e-3,
          action_noise=0.1, target_noise=0.2, noise_clip=0.5,
          policy_delay=2, device="cuda", log_every=5_000,
          ckpt_every=25_000, save_path="td3_ckpt.pt",
          resume_path=None, seed=0):
    if resume_path is None:
        resume_path = save_path
    device = torch.device(device if (torch.cuda.is_available() or device == "cpu") else "cpu")

    actor = DeterministicActor(env.obs_dim, env.act_dim).to(device)
    actor_targ = copy.deepcopy(actor).requires_grad_(False)
    q1 = QCritic(env.obs_dim, env.act_dim).to(device)
    q2 = QCritic(env.obs_dim, env.act_dim).to(device)
    q1_targ = copy.deepcopy(q1).requires_grad_(False)
    q2_targ = copy.deepcopy(q2).requires_grad_(False)

    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    opt_c = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=critic_lr)
    buf = ReplayBuffer(env.obs_dim, env.act_dim)

    start_step = 0
    update_count = 0
    metrics = {"step": [], "ep_return": [], "ep_reach": [],
               "critic_loss": [], "actor_loss": []}

    if os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device)
            actor.load_state_dict(ck["actor"])
            q1.load_state_dict(ck["q1"]); q2.load_state_dict(ck["q2"])
            if "actor_targ" in ck:
                actor_targ.load_state_dict(ck["actor_targ"])
                q1_targ.load_state_dict(ck["q1_targ"])
                q2_targ.load_state_dict(ck["q2_targ"])
            else:
                actor_targ = copy.deepcopy(actor).requires_grad_(False)
                q1_targ = copy.deepcopy(q1).requires_grad_(False)
                q2_targ = copy.deepcopy(q2).requires_grad_(False)
            if "opt_a" in ck:
                opt_a.load_state_dict(ck["opt_a"])
                opt_c.load_state_dict(ck["opt_c"])
            if "buffer" in ck:
                buf.load_state_dict(ck["buffer"])
            if "metrics" in ck: metrics = ck["metrics"]
            update_count = int(ck.get("update_count", 0))
            start_step = int(ck.get("step", 0))
            if start_step >= total_steps:
                print(f"[TD3] checkpoint already at step {start_step} >= "
                      f"target {total_steps}. Nothing to do.")
                return metrics
            print(f"[TD3] resumed from {resume_path} at step {start_step:,} "
                  f"(buffer {buf.n:,}, updates {update_count:,}). "
                  f"{total_steps-start_step:,} steps remain.")
        except Exception as e:
            print(f"[TD3] could not load {resume_path} ({e}); starting fresh.")
            start_step = 0; update_count = 0

    if start_step == 0:
        torch.manual_seed(seed); np.random.seed(seed)
        print(f"[TD3] fresh run for {total_steps:,} steps on {device}.")

    o = env.reset(); ep_ret = 0.0; ep_reach = False
    t0 = time.time()

    for step in range(start_step, total_steps):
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

        if buf.n >= batch_size and step >= start_random:
            ob, ac, rw, ob2, dn = buf.sample(batch_size, device)
            with torch.no_grad():
                a2 = actor_targ(ob2)
                noise = torch.clamp(torch.randn_like(a2) * target_noise,
                                    -noise_clip, noise_clip)
                a2 = torch.clamp(a2 + noise, -1, 1)
                q1_t = q1_targ(ob2, a2)
                q2_t = q2_targ(ob2, a2)
                q_t = torch.min(q1_t, q2_t)
                y = rw + gamma * (1 - dn) * q_t
            loss_c = F.mse_loss(q1(ob, ac), y) + F.mse_loss(q2(ob, ac), y)
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            update_count += 1

            if update_count % policy_delay == 0:
                loss_a = -q1(ob, actor(ob)).mean()
                opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                soft_update(actor_targ, actor, tau)
                soft_update(q1_targ, q1, tau)
                soft_update(q2_targ, q2, tau)
                if step % log_every == 0:
                    metrics["actor_loss"].append((step, float(loss_a.item())))
            if step % log_every == 0:
                metrics["critic_loss"].append((step, float(loss_c.item())))

        if step % log_every == 0 and step > start_step:
            recent = metrics["ep_return"][-20:] or [0]
            reach = metrics["ep_reach"][-20:] or [0]
            rate = sum(reach) / max(1, len(reach))
            print(f"[TD3 step {step:7d}] return(20)={np.mean(recent):7.1f}  "
                  f"reach_rate={rate*100:.0f}%  buf={buf.n}  "
                  f"elapsed={time.time()-t0:.0f}s")

        if ckpt_every and step > start_step and step % ckpt_every == 0:
            _atomic_save({"actor": actor.state_dict(),
                          "q1": q1.state_dict(), "q2": q2.state_dict(),
                          "actor_targ": actor_targ.state_dict(),
                          "q1_targ": q1_targ.state_dict(),
                          "q2_targ": q2_targ.state_dict(),
                          "opt_a": opt_a.state_dict(),
                          "opt_c": opt_c.state_dict(),
                          "buffer": buf.state_dict(),
                          "metrics": metrics,
                          "update_count": update_count,
                          "step": step + 1,
                          "config": dict(total_steps=total_steps, gamma=gamma,
                                         tau=tau, actor_lr=actor_lr,
                                         critic_lr=critic_lr,
                                         action_noise=action_noise,
                                         target_noise=target_noise,
                                         policy_delay=policy_delay, seed=seed)},
                         save_path)

    _atomic_save({"actor": actor.state_dict(),
                  "q1": q1.state_dict(), "q2": q2.state_dict(),
                  "actor_targ": actor_targ.state_dict(),
                  "q1_targ": q1_targ.state_dict(),
                  "q2_targ": q2_targ.state_dict(),
                  "opt_a": opt_a.state_dict(), "opt_c": opt_c.state_dict(),
                  "buffer": buf.state_dict(), "metrics": metrics,
                  "update_count": update_count, "step": total_steps,
                  "config": dict(total_steps=total_steps, gamma=gamma, tau=tau,
                                 actor_lr=actor_lr, critic_lr=critic_lr,
                                 action_noise=action_noise,
                                 target_noise=target_noise,
                                 policy_delay=policy_delay, seed=seed)},
                 save_path)
    print(f"TD3 done in {time.time()-t0:.0f}s. saved {save_path}")
    return metrics
