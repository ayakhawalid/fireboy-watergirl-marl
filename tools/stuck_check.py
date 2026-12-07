"""Hop-in-place check: on F4L and level 1, where are the heroes after 150 steps, how many games are won,
and how often does a hero jump straight up (action 'jump') while standing at columns 3-7?
    python tools/stuck_check.py CHECKPOINT"""
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fbwg.grid import GridGame  # noqa: E402
from marl.ppo import load_policy  # noqa: E402

ck = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
for lf in ("tutf4_zigzag_left.txt", "01.txt"):
    cfg, level, policy = load_policy(ck, dev, lf)
    for greedy in (False, True):
        n = 64
        env = GridGame(level, n, torch.device(dev), cfg.max_steps, auto_reset=False)
        done = torch.zeros(n, dtype=torch.bool, device=env.dev)
        hop = live_left = 0
        where = collections.Counter()
        for t in range(cfg.max_steps):
            maps, vec = env.obs()
            with torch.no_grad():
                a, _, _ = policy.act_env(maps, vec, greedy=greedy)
            live = (~done)[:, None] & env.alive & ~env.at_door
            left = live & (env.pos[..., 1] >= 3) & (env.pos[..., 1] <= 7)
            hop += int((left & (a == 3)).sum())
            live_left += int(left.sum())
            if t == 150:
                where = collections.Counter(tuple(p) for p in env.pos.reshape(-1, 2).tolist())
            _, d, _ = env.step(a)
            done |= d
            if done.all():
                break
        wins = int(env.at_door.all(1).sum())
        top = ", ".join(f"{k}x{v}" for k, v in where.most_common(3)) or "all finished"
        print(f"{lf[:-4]:18s} {'greedy ' if greedy else 'sampled'} wins {wins:2d}/{n}  "
              f"straight-up jumps at cols 3-7: {hop / max(live_left, 1):4.0%}  heroes at step 150: {top}", flush=True)
