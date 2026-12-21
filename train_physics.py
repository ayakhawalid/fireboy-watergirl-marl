"""Train agents on the PHYSICS version (plan task T10), with the same PPO code as the grid version.

  python train_physics.py --level-file tut1_walk.txt                      an easy level, from scratch
  python train_physics.py --level-file 01.txt --init-from checkpoints/FINAL_c_shared/latest.pt
                                                     level 1, starting from the grid network after the course
  python train_physics.py --test checkpoints/FINAL_c_shared/latest.pt --level-file 01.txt
                                                     test a network (grid- or physics-trained) on the physics version
  python train_physics.py --resume checkpoints/<run>/latest.pt --level-file 01.txt   continue a run

Options: every PPOConfig option of train.py (--algo, --lr, --total-steps, ...), plus
  --workers N   CPU processes that run the physics games (default: CPU cores - 1, at most 4)
  --threads N   PyTorch threads for the network update (default: all CPU threads)
  --ticks N     physics ticks per step (default 25: one step = walking one tile, as on the grid)

How it works: `fbwg.physenv.PhysicsGame` has the same interface as the grid game, so `marl.ppo.train`
runs on it unchanged; this script only swaps the grid game for the physics game (in `build` and in the
test `evaluate`). marl/ and train.py are not changed.

Differences from the grid training (the physics wrapper does not have them):
- no reverse curriculum, no random starts, no rehearsal, no exploration bonus;
- rewards: win, door, death, gem, first use of a lever or button, step cost and the shaping towards the
  doors; the grid's idle, reverse, jump, ride, board and box rewards are not paid.
Everything runs on the CPU (the game is plain Python; the network is small).

Logs go to runs/<run>/log.csv, checkpoints to checkpoints/<run>/latest.pt (run names start with "phys_").
"""

import argparse
import os
import time
from dataclasses import fields

import torch

import marl.ppo as ppo
from fbwg.grid import DYN_CHANNELS, N_ACTIONS, VEC_FEATURES, RewardConfig
from fbwg.physenv import PhysicsGame
from marl.model import ALGOS, MultiAgentPolicy

WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))
TICKS = 25

# Settings that differ from PPOConfig's defaults (all can be changed on the command line).
# Far fewer games than on the GPU (about 250 steps/s per CPU process), so smaller batches.
PHYS_DEFAULTS = dict(envs=64, rollout=64, minibatch=1024, total_steps=5_000_000, device="cpu",
                     curriculum=False, random_start=0.0, random_door=0.0, rehearse="", explore_bonus=0.0,
                     desync=True, save_every=10, eval_games=64)


class PhysicsTrainGame(PhysicsGame):
    """PhysicsGame plus the few things marl.ppo.train expects from a grid game."""

    n_levels = 1

    @property
    def H(self):
        return self.mirror.H

    @property
    def W(self):
        return self.mirror.W

    def reset(self, mask=None) -> None:
        idx = list(range(self.n)) if mask is None else mask.nonzero().squeeze(1).tolist()
        if not idx:
            return
        self.t[idx] = 0
        self.ep_return[idx] = 0
        self.ep_gems[idx] = 0
        m = self.mirror
        m.sw_used[idx] = False
        m.lv_used[idx] = False
        m.used_prev[idx] = 0
        self._write(idx, self._reset(idx))

    def static_obs(self, k: int = 0):
        return self.mirror.static_obs(k)


def reward_config(cfg) -> RewardConfig:
    return RewardConfig(shaping=cfg.shaping, gamma=cfg.gamma, death=cfg.death_penalty, door=cfg.door_reward,
                        first_use=cfg.first_use_reward, gem=cfg.gem_reward, step=cfg.step_penalty)


def build(cfg, device, n_envs):
    """Like marl.ppo.build, with physics games. For n_envs == 1 (load_policy), only the layout is needed."""
    level = ppo._load_level(cfg.level_file, cfg.level)
    workers = 0 if n_envs == 1 else min(WORKERS, n_envs)
    env = PhysicsTrainGame(cfg.level_file or "01.txt", n_envs, cfg.max_steps, TICKS, workers,
                           reward_config(cfg), seed=cfg.seed)
    static = env.static_obs()[None]
    policy = MultiAgentPolicy(cfg.algo, static, len(DYN_CHANNELS), len(VEC_FEATURES), N_ACTIONS,
                              cfg.hidden).to(device)
    if n_envs == 1:
        env.close()
    return level, env, policy


@torch.no_grad()
def evaluate(policy, level, cfg, device, n=64, greedy=False, random_start=0.0, random_door=0.0):
    """n complete physics games from the real start (as marl.ppo.evaluate does on the grid)."""
    env = PhysicsTrainGame(cfg.level_file or "01.txt", n, cfg.max_steps, TICKS, min(WORKERS, n),
                           reward_config(cfg), seed=12345)
    was_training = policy.training
    policy.eval()
    done = torch.zeros(n, dtype=torch.bool)
    won, died = torch.zeros_like(done), torch.zeros_like(done)
    length = torch.zeros(n, dtype=torch.long)
    gems = torch.zeros(n, dtype=torch.long)
    while not bool(done.all()):
        maps, vec = env.obs()
        a, _, _ = policy.act_env(maps.to(device), vec.to(device), greedy=greedy)
        _, d, info = env.step(a)
        new = d & ~done
        won |= new & info["won"]
        died |= new & (info["died_pink"] | info["died_dude"])
        length = torch.where(new, info["ep_len"], length)
        gems = torch.where(new, info["ep_gems"], gems)
        done |= d
    env.close()
    policy.train(was_training)
    wl = length[won].float()
    return {"win_rate": float(won.float().mean()), "death_rate": float(died.float().mean()),
            "win_len": float(wl.mean()) if wl.numel() else float("nan"),
            "mean_len": float(length.float().mean()),
            "gem_share": float(gems.float().mean()) / len(level.crystals) if level.crystals else float("nan")}


def use_physics() -> None:
    """Make marl.ppo build and test physics games instead of grid games."""
    ppo.build = build
    ppo.evaluate = evaluate


def main():
    global WORKERS, TICKS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGOS, default="shared")
    ap.add_argument("--test", metavar="CHECKPOINT", help="test a saved network on the physics version")
    ap.add_argument("--resume", metavar="CHECKPOINT", help="continue the same run from a checkpoint")
    ap.add_argument("--init-from", metavar="CHECKPOINT", help="new run starting from a trained network "
                                                             "(a grid network works: same inputs and actions)")
    ap.add_argument("--workers", type=int, default=WORKERS, help="CPU processes for the physics games")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                    help="PyTorch threads for the network update (the game workers are idle then)")
    ap.add_argument("--ticks", type=int, default=TICKS, help="physics ticks per step (25 = one tile)")
    defaults = ppo.PPOConfig(**PHYS_DEFAULTS)
    for f in fields(ppo.PPOConfig):
        if f.name == "algo":
            continue
        v = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=v, metavar="BOOL")
        else:
            ap.add_argument(flag, type=type(v), default=v)
    args = ap.parse_args()
    WORKERS, TICKS = max(1, args.workers), args.ticks
    use_physics()
    torch.set_num_threads(args.threads)
    if args.test:
        cfg, level, policy = ppo.load_policy(args.test, "cpu", args.level_file)
        print(f"{args.test}: {ppo.level_name(cfg)} on the PHYSICS version, {args.eval_games} games "
              f"from the real start, {WORKERS} workers")
        for greedy in (False, True):
            t0 = time.perf_counter()
            ev = evaluate(policy, level, cfg, torch.device("cpu"), args.eval_games, greedy=greedy)
            print(f"  {'greedy ' if greedy else 'sampled'}: win {ev['win_rate']:.0%}, won games take "
                  f"{ev['win_len']:.0f} steps, died {ev['death_rate']:.0%}  ({time.perf_counter() - t0:.0f}s)")
        return
    cfg = ppo.PPOConfig(**{f.name: getattr(args, f.name) for f in fields(ppo.PPOConfig)})
    cfg.total_steps = int(cfg.total_steps)
    if cfg.curriculum or cfg.rehearse or cfg.random_start or cfg.explore_bonus:
        raise SystemExit("the physics version has no reverse curriculum, rehearsal, random starts or "
                         "exploration bonus: leave --curriculum, --rehearse, --random-start, --explore-bonus off")
    if not cfg.run_name:
        tag = cfg.level_file[:-4] if cfg.level_file else f"level{cfg.level + 1}"
        cfg.run_name = f"phys_{cfg.algo}_{tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    ppo.train(cfg, view=False, resume=args.resume, init_from=args.init_from)


if __name__ == "__main__":
    main()
