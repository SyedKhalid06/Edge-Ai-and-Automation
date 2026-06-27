"""SAC: Soft Actor-Critic (Haarnoja et al., 2018, with automatic temperature
tuning from the 2019 follow-up). The modern default for continuous-control RL.

Key differences from TD3:
  - Stochastic policy (squashed Gaussian), trained with the reparameterization
    trick to maximize EXPECTED reward MINUS an entropy-weighted exploration
    bonus. Encourages exploration without manual action noise.
  - Twin critics like TD3, but the actor uses min(Q1, Q2) directly during
    its update -- not delayed.
  - Temperature alpha tuned automatically to match a target entropy.

Resumable: re-call with the same `save_path` to continue from the last
checkpoint. Periodic in-loop checkpoints survive Colab disconnects."""
import copy, time, os
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError as e:
    raise ImportError("PyTorch required. Install or run on Colab.") from e
from nets import SquashedGaussianActor, QCritic, ReplayBuffer, soft_update


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(env, total_steps=1_000_000, start_random=10_000, batch_size=256,
          gamma=0.99, tau=0.005, actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4,
          target_entropy=None, device="cuda", log_every=5_000,
          ckpt_every=25_000, save_path="sac_ckpt.pt",
          resume_path=None, seed=0):
    if resume_path is None:
        resume_path = save_path
    device = torch.device(device if (torch.cuda.is_available() or device == "cpu") else "cpu")
    target_entropy = target_entropy if target_entropy is not None else -float(env.act_dim)

    actor = SquashedGaussianActor(env.obs_dim, env.act_dim).to(device)
    q1 = QCritic(env.obs_dim, env.act_dim).to(device)
    q2 = QCritic(env.obs_dim, env.act_dim).to(device)
    q1_targ = copy.deepcopy(q1).requires_grad_(False)
    q2_targ = copy.deepcopy(q2).requires_grad_(False)

    log_alpha = torch.tensor(np.log(0.2), device=device, dtype=torch.float32,
                             requires_grad=True)

    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    opt_c = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=critic_lr)
    opt_alpha = torch.optim.Adam([log_alpha], lr=alpha_lr)
    buf = ReplayBuffer(env.obs_dim, env.act_dim)

    start_step = 0
    metrics = {"step": [], "ep_return": [], "ep_reach": [],
               "critic_loss": [], "actor_loss": [], "alpha": []}

    if os.path.exists(resume_path):
        try:
            ck = torch.load(resume_path, map_location=device)
            actor.load_state_dict(ck["actor"])
            q1.load_state_dict(ck["q1"]); q2.load_state_dict(ck["q2"])
            if "q1_targ" in ck:
                q1_targ.load_state_dict(ck["q1_targ"])
                q2_targ.load_state_dict(ck["q2_targ"])
            else:
                q1_targ = copy.deepcopy(q1).requires_grad_(False)
                q2_targ = copy.deepcopy(q2).requires_grad_(False)
            with torch.no_grad():
                log_alpha.copy_(ck["log_alpha"].to(device))
            if "opt_a" in ck:
                opt_a.load_state_dict(ck["opt_a"])
                opt_c.load_state_dict(ck["opt_c"])
                opt_alpha.load_state_dict(ck["opt_alpha"])
            if "buffer" in ck:
                buf.load_state_dict(ck["buffer"])
            if "metrics" in ck: metrics = ck["metrics"]
            start_step = int(ck.get("step", 0))
            if start_step >= total_steps:
                print(f"[SAC] checkpoint already at step {start_step} >= "
                      f"target {total_steps}. Nothing to do.")
                return metrics
            print(f"[SAC] resumed from {resume_path} at step {start_step:,} "
                  f"(buffer {buf.n:,}). {total_steps-start_step:,} steps remain.")
        except Exception as e:
            print(f"[SAC] could not load {resume_path} ({e}); starting fresh.")
            start_step = 0

    if start_step == 0:
        torch.manual_seed(seed); np.random.seed(seed)
        print(f"[SAC] fresh run for {total_steps:,} steps on {device}.")

    o = env.reset(); ep_ret = 0.0; ep_reach = False
    t0 = time.time()

    for step in range(start_step, total_steps):
        if step < start_random:
            a = np.random.uniform(-1, 1, env.act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _ = actor(torch.as_tensor(o, device=device).unsqueeze(0),
                               deterministic=False, with_logprob=False)
            a = a_t.cpu().numpy()[0]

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
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                a2, logp2 = actor(ob2)
                q_t = torch.min(q1_targ(ob2, a2), q2_targ(ob2, a2)) - alpha * logp2
                y = rw + gamma * (1 - dn) * q_t
            loss_c = F.mse_loss(q1(ob, ac), y) + F.mse_loss(q2(ob, ac), y)
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()

            a_pi, logp_pi = actor(ob)
            q_pi = torch.min(q1(ob, a_pi), q2(ob, a_pi))
            loss_a = (alpha * logp_pi - q_pi).mean()
            opt_a.zero_grad(); loss_a.backward(); opt_a.step()

            loss_alpha = -(log_alpha * (logp_pi.detach() + target_entropy)).mean()
            opt_alpha.zero_grad(); loss_alpha.backward(); opt_alpha.step()

            soft_update(q1_targ, q1, tau)
            soft_update(q2_targ, q2, tau)
            if step % log_every == 0:
                metrics["critic_loss"].append((step, float(loss_c.item())))
                metrics["actor_loss"].append((step, float(loss_a.item())))
                metrics["alpha"].append((step, float(log_alpha.exp().item())))

        if step % log_every == 0 and step > start_step:
            recent = metrics["ep_return"][-20:] or [0]
            reach = metrics["ep_reach"][-20:] or [0]
            rate = sum(reach) / max(1, len(reach))
            print(f"[SAC step {step:7d}] return(20)={np.mean(recent):7.1f}  "
                  f"reach_rate={rate*100:.0f}%  alpha={log_alpha.exp().item():.3f}  "
                  f"elapsed={time.time()-t0:.0f}s")

        if ckpt_every and step > start_step and step % ckpt_every == 0:
            _atomic_save({"actor": actor.state_dict(),
                          "q1": q1.state_dict(), "q2": q2.state_dict(),
                          "q1_targ": q1_targ.state_dict(),
                          "q2_targ": q2_targ.state_dict(),
                          "log_alpha": log_alpha.detach().cpu(),
                          "opt_a": opt_a.state_dict(),
                          "opt_c": opt_c.state_dict(),
                          "opt_alpha": opt_alpha.state_dict(),
                          "buffer": buf.state_dict(),
                          "metrics": metrics, "step": step + 1,
                          "config": dict(total_steps=total_steps, gamma=gamma,
                                         tau=tau, actor_lr=actor_lr,
                                         critic_lr=critic_lr, alpha_lr=alpha_lr,
                                         target_entropy=target_entropy,
                                         seed=seed)},
                         save_path)

    _atomic_save({"actor": actor.state_dict(),
                  "q1": q1.state_dict(), "q2": q2.state_dict(),
                  "q1_targ": q1_targ.state_dict(),
                  "q2_targ": q2_targ.state_dict(),
                  "log_alpha": log_alpha.detach().cpu(),
                  "opt_a": opt_a.state_dict(), "opt_c": opt_c.state_dict(),
                  "opt_alpha": opt_alpha.state_dict(),
                  "buffer": buf.state_dict(), "metrics": metrics,
                  "step": total_steps,
                  "config": dict(total_steps=total_steps, gamma=gamma, tau=tau,
                                 actor_lr=actor_lr, critic_lr=critic_lr,
                                 alpha_lr=alpha_lr,
                                 target_entropy=target_entropy, seed=seed)},
                 save_path)
    print(f"SAC done in {time.time()-t0:.0f}s. saved {save_path}")
    return metrics
