"""Evaluate a trained checkpoint: 100 rollouts, deterministic policy,
report success rate + mean return + best trajectory.

Usage:
  python eval.py --algo {ddpg,td3,sac} --ckpt path.pt [--rollouts 100]
"""
import argparse, json, math
import numpy as np
try: import torch
except ImportError as e: raise ImportError("PyTorch required") from e
from drone_env import DroneEnv, GOAL, GOAL_R
from nets import DeterministicActor, SquashedGaussianActor


def load_actor(algo, ckpt_path, env, device):
    ck = torch.load(ckpt_path, map_location=device)
    if algo == "sac":
        net = SquashedGaussianActor(env.obs_dim, env.act_dim).to(device)
    else:
        net = DeterministicActor(env.obs_dim, env.act_dim).to(device)
    net.load_state_dict(ck["actor"])
    net.eval()
    return net, ck


def act(net, algo, o, device):
    o_t = torch.as_tensor(o, device=device).unsqueeze(0)
    with torch.no_grad():
        if algo == "sac":
            a, _ = net(o_t, deterministic=True, with_logprob=False)
        else:
            a = net(o_t)
    return a.cpu().numpy()[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ddpg", "td3", "sac"], required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device=="cpu" else "cpu")
    env = DroneEnv()
    net, ck = load_actor(args.algo, args.ckpt, env, device)
    n_reach = 0; rets = []; trajs = []; steps_taken = []
    for i in range(args.rollouts):
        o = env.reset(); ep_ret = 0; reached = False; tr = [tuple(env.state)]
        for _ in range(200):
            a = act(net, args.algo, o, device)
            o, r, done, info = env.step(a)
            ep_ret += r; tr.append(tuple(env.state)); reached = reached or info["reached"]
            if done: break
        rets.append(ep_ret); trajs.append(tr); steps_taken.append(len(tr)-1)
        n_reach += int(reached)
    success_rate = n_reach / args.rollouts
    print(f"[{args.algo}] {args.rollouts} rollouts: success={n_reach}/{args.rollouts} "
          f"({success_rate*100:.0f}%)  mean_return={np.mean(rets):.1f}")
    # save best (shortest-successful) trajectory
    if n_reach > 0:
        success_idx = [i for i in range(args.rollouts)
                       if math.hypot(trajs[i][-1][0]-GOAL[0],trajs[i][-1][1]-GOAL[1])<=GOAL_R]
        best_i = min(success_idx, key=lambda i: steps_taken[i])
    else:
        dists = [math.hypot(t[-1][0]-GOAL[0],t[-1][1]-GOAL[1]) for t in trajs]
        best_i = int(np.argmin(dists))
    out = dict(algo=args.algo, success_rate=success_rate, mean_return=float(np.mean(rets)),
               n_rollouts=args.rollouts, best_traj=[[round(v,3) for v in p] for p in trajs[best_i]],
               best_steps=int(steps_taken[best_i]),
               best_reached=bool(math.hypot(trajs[best_i][-1][0]-GOAL[0],
                                           trajs[best_i][-1][1]-GOAL[1])<=GOAL_R),
               metrics=ck.get("metrics", {}))
    out_path = args.out or f"eval_{args.algo}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, default=lambda o: float(o) if hasattr(o,'item') else None)
    print(f"saved {out_path}")

if __name__ == "__main__":
    main()
