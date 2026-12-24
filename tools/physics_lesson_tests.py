"""E4 extra: which course skills carry over from the grid to the physics version (no training).

    python -u tools/physics_lesson_tests.py                 all methods, all lessons below
    python -u tools/physics_lesson_tests.py --games 8 --out <csv> --lessons tut1_walk.txt   quick check

Each of the three grid networks after the course (checkpoints/FINAL_c_<method>/latest.pt) plays a set of
the course's lessons from the real start, on the GRID version and on the PHYSICS version, with sampled
and greedy actions. The grid numbers are the baseline (the networks passed every lesson there).
Results: results/data/physics_lesson_tests.csv (one row per method, lesson, version, mode).
Safe to stop and start again: rows already in the CSV are skipped.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import marl.ppo as ppo  # noqa: E402
import train_physics as tp  # noqa: E402

OUT = ROOT / "results" / "data" / "physics_lesson_tests.csv"
LOG = ROOT / "results" / "logs" / "physics_queue.log"
METHODS = ["shared", "mappo", "ippo"]
# one or two lessons per skill, then the three pieces of level 1 (course lessons 43-45)
LESSONS = ["tut1_walk.txt", "tut2_jumps.txt", "tut3_fires.txt", "tut4_button.txt", "tut5_lever.txt",
           "tut6_elevator.txt", "tutb1_box_step.txt", "tutg1_gems_path.txt", "tuth1_hole_climb.txt",
           "tutl1a_bottom.txt", "tutl1b_lever.txt", "tutl1c_platforms.txt"]
GRID = (ppo.build, ppo.evaluate)
QUIET = False  # True for a quick check (--out elsewhere): nothing goes to the queue log


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    if not QUIET:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def use(version: str) -> None:
    if version == "physics":
        tp.use_physics()
    else:
        ppo.build, ppo.evaluate = GRID


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=64)  # as the course's rechecks
    ap.add_argument("--workers", type=int, default=tp.WORKERS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--lessons", nargs="*", default=LESSONS)
    a = ap.parse_args()
    global QUIET
    QUIET = a.out.resolve() != OUT.resolve()
    tp.WORKERS = max(1, a.workers)
    torch.set_num_threads(a.threads)
    have = set()
    if a.out.exists():
        with open(a.out, newline="") as f:
            have = {(r["algo"], r["level"], r["version"], r["mode"]) for r in csv.DictReader(f)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log(f"=== lesson tests started: {len(METHODS)} grid networks x {len(a.lessons)} lessons, "
        f"grid and physics, {a.games} games each ===")
    dev = torch.device("cpu")
    for algo in METHODS:
        ckpt = ROOT / "checkpoints" / f"FINAL_c_{algo}" / "latest.pt"
        if not ckpt.exists():
            log(f"lesson tests {algo}: SKIPPED, {ckpt} is missing")
            continue
        for lesson in a.lessons:
            for version in ("grid", "physics"):
                todo = [m for m in ("sampled", "greedy") if (algo, lesson, version, m) not in have]
                if not todo:
                    continue
                use(version)
                cfg, level, policy = ppo.load_policy(ckpt, "cpu", lesson)
                for mode in todo:
                    ev = ppo.evaluate(policy, level, cfg, dev, a.games, greedy=(mode == "greedy"))
                    wl = ev.get("win_len", float("nan"))
                    new = not a.out.exists()
                    with open(a.out, "a", newline="") as f:
                        w = csv.writer(f)
                        if new:
                            w.writerow(["algo", "level", "version", "mode", "games", "win_rate",
                                        "steps_per_won_game", "death_rate"])
                        w.writerow([algo, lesson, version, mode, a.games, round(ev["win_rate"], 4),
                                    "" if wl != wl else round(wl, 1), round(ev["death_rate"], 4)])
                    log(f"LESSON {algo} {lesson} {version} ({mode}): win {ev['win_rate']:.1%}, "
                        f"died {ev['death_rate']:.1%}")
    log("=== lesson tests done ===")


if __name__ == "__main__":
    main()
