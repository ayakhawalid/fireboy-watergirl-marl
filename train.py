"""Train agents on the grid version and watch them learn live.

  python train.py                       shared PPO on level 1, live window
  python train.py --algo ippo           independent PPO (one network per hero)
  python train.py --algo mappo          MAPPO (centralised critic)
  python train.py --no-view             no window (a bit faster), prints progress
  python train.py --watch checkpoints/<run>/latest.pt   watch a trained policy

Logs go to runs/<run>/log.csv, checkpoints to checkpoints/<run>/latest.pt.
"""

import argparse
from dataclasses import fields

from marl.model import ALGOS
from marl.ppo import PPOConfig, train, watch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGOS, default="shared")
    ap.add_argument("--watch", metavar="CHECKPOINT", help="only watch a saved policy play")
    ap.add_argument("--resume", metavar="CHECKPOINT", help="continue training from a checkpoint")
    ap.add_argument("--no-view", action="store_true", help="train without the live window")
    defaults = PPOConfig()
    for f in fields(PPOConfig):
        if f.name == "algo":
            continue
        v = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=v, metavar="BOOL")
        else:
            ap.add_argument(flag, type=type(v), default=v)
    args = ap.parse_args()
    if args.watch:
        watch(args.watch, args.device)
        return
    cfg = PPOConfig(**{f.name: getattr(args, f.name) for f in fields(PPOConfig)})
    if isinstance(cfg.total_steps, float):
        cfg.total_steps = int(cfg.total_steps)
    train(cfg, view=not args.no_view, resume=args.resume)


if __name__ == "__main__":
    main()
