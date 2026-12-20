"""T05 check: a random agent plays many episodes of the physics environment (fbwg/physenv.py).

    python tools/physics_random.py                         # 1,000 episodes of level 1, 4 worker processes
    python tools/physics_random.py --episodes 50 --workers 0 --level 02.txt

Prints how the episodes ended and the speed (steps and physics ticks per second), and checks on the
way that every observation has the grid version's shape and contains no NaN.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fbwg.grid import GridGame  # noqa: E402
from fbwg.physenv import PhysicsGame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", default="01.txt")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ticks", type=int, default=25, help="physics ticks per step (25 = one tile of walking)")
    ap.add_argument("--max-steps", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(0)
    env = PhysicsGame(a.level, a.envs, a.max_steps, a.ticks, a.workers)
    gm, gv = GridGame(env.level, 1, "cpu", a.max_steps, auto_reset=False).obs()
    ended = {"won": 0, "died": 0, "timeout": 0}
    lengths, steps, t0 = [], 0, time.time()
    try:
        while sum(ended.values()) < a.episodes:
            maps, vec = env.obs()
            assert maps.shape[1:] == gm.shape[1:] and vec.shape[1:] == gv.shape[1:], "observation shape"
            assert not torch.isnan(vec).any(), "NaN in the observation"
            _, done, info = env.step(torch.randint(0, 6, (a.envs, 2)))
            steps += a.envs
            for i in done.nonzero().squeeze(1).tolist():
                kind = "won" if info["won"][i] else "timeout" if info["timeout"][i] else "died"
                ended[kind] += 1
                lengths.append(int(info["ep_len"][i]))
            n = sum(ended.values())
            if done.any() and n % 100 < int(done.sum()):
                el = time.time() - t0
                print(f"{n} episodes, {steps:,} steps, {steps / el:.0f} steps/s", flush=True)
    finally:
        env.close()
    el = time.time() - t0
    n = sum(ended.values())
    print(f"\n{a.level}: {n} episodes without errors in {el / 60:.1f} min "
          f"({a.envs} games, {a.workers} worker processes, {a.ticks} ticks per step)")
    print(f"ended: won {ended['won']}, died {ended['died']}, out of time {ended['timeout']}; "
          f"mean length {sum(lengths) / len(lengths):.0f} steps")
    print(f"speed: {steps / el:.0f} steps/s = {steps * a.ticks / el:,.0f} physics ticks/s "
          f"(the grid version on the GPU: about 2,000-4,500 steps/s per method during training)")


if __name__ == "__main__":
    main()
