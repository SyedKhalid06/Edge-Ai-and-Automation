"""Unified launcher: trains DDPG, TD3, or SAC on the two-fan drone.

Usage:
  python train.py --algo {ddpg,td3,sac} --steps 1000000 [--device cuda] [--seed 0]
  python train.py --algo td3  --steps 1000000 --resume td3_ckpt.pt
  # `--resume` defaults to `--save` if a checkpoint exists there, so just
  # re-running the same command resumes automatically.
"""
import argparse
from drone_env import DroneEnv

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ddpg", "td3", "sac"], required=True)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=None,
                   help="checkpoint write path (default: <algo>_ckpt.pt)")
    p.add_argument("--resume", default=None,
                   help="checkpoint read path (default: same as --save). "
                        "Training picks up from the last completed step and "
                        "runs only the remaining steps.")
    p.add_argument("--ckpt-every", type=int, default=25_000,
                   help="in-loop checkpoint cadence; 0 disables")
    args = p.parse_args()
    env = DroneEnv(seed=args.seed)
    save_path = args.save or f"{args.algo}_ckpt.pt"
    resume_path = args.resume or save_path
    kw = dict(env=env, total_steps=args.steps, device=args.device,
              seed=args.seed, save_path=save_path, resume_path=resume_path,
              ckpt_every=args.ckpt_every)
    if args.algo == "ddpg":
        import ddpg; ddpg.train(**kw)
    elif args.algo == "td3":
        import td3; td3.train(**kw)
    else:
        import sac; sac.train(**kw)

if __name__ == "__main__":
    main()
