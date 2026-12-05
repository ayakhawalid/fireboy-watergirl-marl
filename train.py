"""Train agents on the grid version and watch them learn live.

  python train.py                       shared PPO on level 1, live window
  python train.py --algo ippo           independent PPO (one network per hero)
  python train.py --algo mappo          MAPPO (centralised critic)
  python train.py --no-view             no window (a bit faster), prints progress
  python train.py --watch checkpoints/<run>/latest.pt   watch a trained policy
  python train.py --test checkpoints/<run>/latest.pt    test it: wins and game length from the real start
                                        (add --level-file X.txt to watch/test it on another level)
  python train.py --level-file tut2_jumps.txt --init-from checkpoints/<lesson 1 run>/latest.pt
                                        next tutorial lesson, starting from the previous lesson's network
  python train.py --course              the whole tutorial course: lessons 1-6, then level 1; each lesson
                                        runs until a test of full games from the real start wins 90%, with
                                        wins at most 2x as long as the shortest solution; the next lesson
                                        continues from its network

Logs go to runs/<run>/log.csv, checkpoints to checkpoints/<run>/latest.pt.
"""

import argparse
import time
from dataclasses import fields, replace

from marl.model import ALGOS
from marl.ppo import PPOConfig, level_name, train, watch

COURSE = ["tut1_walk.txt", "tut2_jumps.txt", "tut3_fires.txt", "tut4_button.txt", "tut5_lever.txt",
          "tut6_elevator.txt", "01.txt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGOS, default="shared")
    ap.add_argument("--watch", metavar="CHECKPOINT", help="only watch a saved policy play")
    ap.add_argument("--greedy", action="store_true", help="watch: start with greedy actions (G switches)")
    ap.add_argument("--test", metavar="CHECKPOINT",
                    help="play full games from the real start with a saved policy and report wins and game length")
    ap.add_argument("--resume", metavar="CHECKPOINT", help="continue the same run from a checkpoint")
    ap.add_argument("--init-from", metavar="CHECKPOINT",
                    help="new run (e.g. next tutorial lesson) starting from a trained network")
    ap.add_argument("--no-view", action="store_true", help="train without the live window")
    ap.add_argument("--course", nargs="?", const=",".join(COURSE), metavar="FILES",
                    help="train through these level files in order (default: the tutorial lessons, then level 1)")
    ap.add_argument("--pass-rate", type=float, default=0.9, help="course: real-start win rate that passes a lesson")
    ap.add_argument("--lesson-steps", type=int, default=4_000_000, help="course: step limit per lesson")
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
        watch(args.watch, args.device, args.level_file, args.greedy)
        return
    if args.test:
        test_checkpoint(args.test, args.device, args.eval_games, args.level_file)
        return
    cfg = PPOConfig(**{f.name: getattr(args, f.name) for f in fields(PPOConfig)})
    if isinstance(cfg.total_steps, float):
        cfg.total_steps = int(cfg.total_steps)
    if args.course:
        run_course(cfg, args.course.split(","), args.pass_rate, args.lesson_steps, not args.no_view, args.init_from)
        return
    train(cfg, view=not args.no_view, resume=args.resume, init_from=args.init_from)


def test_checkpoint(path, device, n, level_file=""):
    from marl.ppo import evaluate, load_policy, shortest_solution

    cfg, level, policy = load_policy(path, device, level_file)
    dev = next(policy.parameters()).device
    best = shortest_solution(level, dev)
    print(f"{path}: {level_name(cfg)}, shortest solution {best} steps, {n} games from the real start")
    for greedy in (False, True):
        ev = evaluate(policy, level, cfg, dev, n, greedy=greedy)
        print(f"  {'greedy ' if greedy else 'sampled'}: win {ev['win_rate']:.0%}, won games take "
              f"{ev['win_len']:.0f} steps, died {ev['death_rate']:.0%}")


def run_course(cfg, files, pass_rate, lesson_steps, view, init_from=None):
    """Train lesson by lesson; each lesson starts from the previous lesson's network."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    prev = init_from
    for i, name in enumerate(files, 1):
        last = i == len(files)
        lesson = replace(cfg, level_file=name, run_name=f"course_{stamp}_{i}_{name[:-4]}",
                         total_steps=cfg.total_steps if last else lesson_steps,
                         stop_at_win=0.0 if last else pass_rate)
        print(f"\n=== lesson {i}/{len(files)}: {name} ===")
        prev = str(train(lesson, view=view, init_from=prev))


if __name__ == "__main__":
    main()
