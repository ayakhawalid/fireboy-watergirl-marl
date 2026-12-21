"""Physics training queue for a CPU-only machine (plan tasks T10 and E4 / T16).

    python -u tools/physics_queue.py              run everything below, in order
    python -u tools/physics_queue.py --list       show the runs and which are done
    python -u tools/physics_queue.py --workers 3  game processes (default: CPU cores - 1, at most 4)

Safe to stop (Ctrl+C, a crash, a restart) and start again: finished runs are skipped and an
unfinished run continues from its last checkpoint (saved every 10 updates).

The runs:
  1. zero-shot tests: the three grid networks after the course (checkpoints/FINAL_c_<method>/latest.pt),
     tested on physics level 1 without any physics training;
  2. phys_scratch_walk: shared PPO from scratch on tut1_walk (the "is it learning at all?" check);
  3. phys_ft_<method>_01: each grid network trained further on physics level 1, 10M steps each
     (shared PPO first: it is the fastest per update).
Settings: E1's PPO settings and the course's rewards for the main levels (shaping 0.05, first use of a
lever or button 0.5, gems 0.5), without what the physics version lacks (see train_physics.py).

Every finished run is tested on 128 games from the real start (sampled and greedy actions); the results
are appended to results/data/physics_results.csv. Output also goes to results/logs/physics_queue.log.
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

RESULTS = ROOT / "results" / "data" / "physics_results.csv"
LOG = ROOT / "results" / "logs" / "physics_queue.log"
TEST_GAMES = 128
METHODS = ["shared", "mappo", "ippo"]
REWARDS = dict(shaping=0.05, first_use_reward=0.5, gem_reward=0.5)


def grid_net(algo: str) -> Path:
    return ROOT / "checkpoints" / f"FINAL_c_{algo}" / "latest.pt"


RUNS = [dict(name="phys_scratch_walk", algo="shared", level_file="tut1_walk.txt", total_steps=2_000_000,
             init=None)]
RUNS += [dict(name=f"phys_ft_{a}_01", algo=a, level_file="01.txt", total_steps=10_000_000, init=grid_net(a))
         for a in METHODS]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done_tests() -> set:
    if not RESULTS.exists():
        return set()
    with open(RESULTS, newline="") as f:
        return {(r["run"], r["mode"]) for r in csv.DictReader(f)}


def save_test(run: str, algo: str, level_file: str, steps: int, mode: str, ev: dict) -> None:
    new = not RESULTS.exists()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "algo", "level", "physics_train_steps", "mode", "games", "win_rate",
                        "steps_per_won_game", "death_rate"])
        w.writerow([run, algo, level_file, steps, mode, TEST_GAMES, round(ev["win_rate"], 4),
                    "" if ev["win_len"] != ev["win_len"] else round(ev["win_len"], 1), round(ev["death_rate"], 4)])


def test(run: str, ckpt: Path, level_file: str, steps: int) -> None:
    have = done_tests()
    cfg, level, policy = ppo.load_policy(ckpt, "cpu", level_file)
    for greedy in (False, True):
        mode = "greedy" if greedy else "sampled"
        if (run, mode) in have:
            continue
        ev = tp.evaluate(policy, level, cfg, torch.device("cpu"), TEST_GAMES, greedy=greedy)
        save_test(run, cfg.algo, level_file, steps, mode, ev)
        log(f"TEST {run} on {level_file} ({mode}): win {ev['win_rate']:.1%}, won games take "
            f"{ev['win_len']:.0f} steps, died {ev['death_rate']:.1%}")


def status(r: dict) -> tuple[str, int]:
    ck = ROOT / "checkpoints" / r["name"] / "latest.pt"
    if not ck.exists():
        return "not started", 0
    steps = torch.load(ck, map_location="cpu", weights_only=False)["env_steps"]
    return ("done" if steps >= r["total_steps"] else "unfinished"), steps


def train(r: dict) -> None:
    state, steps = status(r)
    ck = ROOT / "checkpoints" / r["name"] / "latest.pt"
    if state != "done":
        cfg = ppo.PPOConfig(**{**tp.PHYS_DEFAULTS, **REWARDS, "algo": r["algo"], "level_file": r["level_file"],
                               "total_steps": r["total_steps"], "run_name": r["name"]})
        if state == "unfinished":
            log(f"{r['name']}: continuing from {steps:,} steps")
            ppo.train(cfg, view=False, resume=str(ck), log=log)
        else:
            src = r["init"]
            if src is not None and not Path(src).exists():
                log(f"{r['name']}: SKIPPED, {src} is missing (copy it from the training PC)")
                return
            log(f"{r['name']}: {r['algo']} on {r['level_file']}, {r['total_steps']:,} steps, "
                f"{'from ' + str(Path(src).relative_to(ROOT)) if src else 'from scratch'}")
            ppo.train(cfg, view=False, init_from=str(src) if src else None, log=log)
    test(r["name"], ck, r["level_file"], status(r)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the runs and their state, run nothing")
    ap.add_argument("--workers", type=int, default=tp.WORKERS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    if a.list:
        for algo in METHODS:
            print(f"zero-shot {algo:6s}: {'found' if grid_net(algo).exists() else 'MISSING'} {grid_net(algo)}")
        for r in RUNS:
            state, steps = status(r)
            print(f"{r['name']:20s} {state:12s} {steps:>12,} of {r['total_steps']:,} steps")
        return
    tp.WORKERS = max(1, a.workers)
    tp.use_physics()
    torch.set_num_threads(a.threads)
    log(f"=== physics queue started: {tp.WORKERS} game workers, {a.threads} threads ===")
    for algo in METHODS:  # 1. zero-shot
        if grid_net(algo).exists():
            test(f"zeroshot_{algo}_01", grid_net(algo), "01.txt", 0)
        else:
            log(f"zero-shot {algo}: SKIPPED, {grid_net(algo)} is missing (copy it from the training PC)")
    for r in RUNS:  # 2. and 3.
        train(r)
    log("=== physics queue done ===")


if __name__ == "__main__":
    main()
