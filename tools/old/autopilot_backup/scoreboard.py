"""One brain, every lesson: wins, steps and gems from the real start, sampled and greedy.
Run from the project folder: python scoreboard.py CHECKPOINT [CHECKPOINT ...]"""
import sys

import torch

sys.path.insert(0, ".")
from marl.ppo import evaluate, load_policy  # noqa: E402

LESSONS = ["tut0a_doors_middle.txt", "tut0b_two_floors.txt", "tut1_walk.txt", "tut2_jumps.txt", "tut3_fires.txt",
           "tut4_button.txt", "tut5_lever.txt", "tut6a0_walk_on.txt", "tut6a_board.txt", "tut6b_hold.txt",
           "tut6_elevator.txt", "tutg1_gems_path.txt", "tutg2_gems_jump.txt", "tutg3a_gem_one_back.txt",
           "tutg3b_gem_three_back.txt", "tutg3_gems_behind.txt", "tutg4_gems_fire.txt"]
N = 64
SHORTEST = {"tut0a_doors_middle.txt": 17, "tut0b_two_floors.txt": 20, "tut1_walk.txt": 21, "tut2_jumps.txt": 24,
            "tut3_fires.txt": 24, "tut4_button.txt": 29, "tut5_lever.txt": 22, "tut6a0_walk_on.txt": 28,
            "tut6a_board.txt": 31, "tut6b_hold.txt": 46, "tut6_elevator.txt": 60, "tutg1_gems_path.txt": 21,
            "tutg3a_gem_one_back.txt": 16, "tutg3b_gem_three_back.txt": 20, "tutg3_gems_behind.txt": 26}

for ck in sys.argv[1:]:
    print(f"\n{ck}")
    print(f"{'lesson':28s} {'shortest':>8s}   {'sampled win/steps/gems':>24s}   {'greedy win/steps/gems':>24s}")
    greedy_all = True
    for f in LESSONS:
        cfg, level, policy = load_policy(ck, "cpu", f)
        dev = torch.device("cpu")
        best = SHORTEST.get(f, "?")  # from the pass tests (the solver is slow on the CPU for elevator levels)
        cells = []
        for greedy in (False, True):
            ev = evaluate(policy, level, cfg, dev, N, greedy=greedy)
            gems = "" if ev["gem_share"] != ev["gem_share"] else f" {ev['gem_share']:.0%}g"
            steps = "-" if ev["win_len"] != ev["win_len"] else f"{ev['win_len']:.0f}"
            cells.append(f"{ev['win_rate']:>4.0%} {steps:>4s}{gems:>5s}")
            if greedy and ev["win_rate"] < 0.9:
                greedy_all = False
        print(f"{f[:-4]:28s} {best!s:>8s}   {cells[0]:>24s}   {cells[1]:>24s}", flush=True)
    print("greedy wins >= 90% on every lesson:", "YES" if greedy_all else "no")
