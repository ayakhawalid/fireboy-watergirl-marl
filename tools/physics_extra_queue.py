"""E4 extra training on the physics version (laptop, after tools/physics_queue.py and the lesson tests).

    python -u tools/physics_extra_queue.py              run everything below, in order
    python -u tools/physics_extra_queue.py --list       show the runs and which are done

1. phys_l1a_<method>: each grid network after the course trained on physics `tutl1a_bottom` (the first
   piece of level 1), up to 3.5M steps (1.4 times the slowest grid seed's steps to 90%). Compare with E3 on the grid ("shaped, no curriculum": 90% wins after
   2.2M steps on average, 10M budget). Same rewards as E3's shaped runs where the physics version has them
   (shaping 0.05, first use 0.5, gems 0.5; no exploration bonus, box, ride or board rewards).
2. phys_elev_shared: the shared grid network trained on physics `tut6_elevator`, 3M steps: the lesson
   every method wins on the grid (100%) and loses on physics (0%, tools/physics_lesson_tests.py).
   Can physics training close a gap that large?

The plan's rule: a run that cannot finish by Thu 24 Dec 11:00 (at the speeds in SPS) is not started.
Same code, settings and test as tools/physics_queue.py; results are appended to
results/data/physics_results.csv. Safe to stop and start again.
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

import physics_queue as pq  # noqa: E402
import train_physics as tp  # noqa: E402

DEADLINE = datetime(2026, 12, 24, 11, 0)
# steps per second on the laptop (measured: shared 255-280, MAPPO 150-190), a little below to be safe
SPS = {"shared": 250, "mappo": 160, "ippo": 160}


def ck(name: str) -> Path:
    return ROOT / "checkpoints" / name / "latest.pt"


RUNS = [dict(name=f"phys_l1a_{a}", algo=a, level_file="tutl1a_bottom.txt", total_steps=3_500_000,
             init=pq.grid_net(a)) for a in pq.METHODS]
# The lesson tests (23 Dec) showed the elevator lesson at 100% on the grid and 0% on physics for all
# three methods, so it replaced the short course (whose level-1 pieces fail even on the grid).
RUNS += [
    dict(name="phys_elev_shared", algo="shared", level_file="tut6_elevator.txt", total_steps=3_000_000,
         init=pq.grid_net("shared")),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=tp.WORKERS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    if a.list:
        for r in RUNS:
            state, steps = pq.status(r)
            print(f"{r['name']:24s} {state:12s} {steps:>12,} of {r['total_steps']:,} steps  ({r['level_file']})")
        return
    tp.WORKERS = max(1, a.workers)
    tp.use_physics()
    torch.set_num_threads(a.threads)
    pq.log(f"=== extra physics training started: {tp.WORKERS} game workers ===")
    for r in RUNS:
        state, steps = pq.status(r)
        if state != "done":
            hours = ((r["total_steps"] - steps) / SPS[r["algo"]] + 600) / 3600  # + the test
            if datetime.now().timestamp() + hours * 3600 > DEADLINE.timestamp():
                pq.log(f"{r['name']}: SKIPPED, {hours:.1f} h would end after {DEADLINE:%a %d %b %H:%M}")
                continue
        pq.train(r)
    pq.log("=== extra physics training done ===")


if __name__ == "__main__":
    main()
