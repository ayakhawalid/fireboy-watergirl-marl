"""Autopilot 3 (2026-12-08): level 2, after autopilot2 beat level 1 (100% from the real start, 46 lessons OK).

Level 2 was unsolvable on the grid: its elevator (column 13, rows 14-16, button id 1) has to rise into the
floor above it to open the way left, and the grid stopped platforms at walls. The physics platforms ignore
tiles, so fbwg/grid.py now lets platforms move through walls too (only level 2 has such a platform; the
solver finds a 207-step route).

Same rules as autopilot2: every run continues where the last run of that lesson got to, ALL earlier lessons
are rechecked afterwards and repaired if below 90%. If level 2 does not pass, this stops and logs it, so the
level can be split into pieces (as level 1 was) after looking at where the agents get stuck.

Log: tools/autopilot2.log (shared). Run from the project folder: python -u tools/autopilot3.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import autopilot2 as a2  # noqa: E402  (also sets the speed flags and the shared log)

ap, ckpt, log = a2.ap, a2.ckpt, a2.log
PROJECT, BIG = a2.PROJECT, a2.BIG

START = ckpt("BEST_level1_consolidated")
DONE = a2.DONE + [f for _, f, _, _ in a2.PLAN if not f.startswith("CONSOLIDATE:")] + ["01.txt"]
# 11:10: level 1's pieces (L1a-L1c: the same map, doors moved) are dropped from rehearsal and rechecks now that
# level 1 itself passes. Kept, they and level 1 broke each other in greedy play round after round (a repair
# of one broke the other: greedy Pink circled L1c's door spot on level 1). They were scaffolding for level 1.
DONE = [f for f in DONE if not f.startswith("tutl1")]
# 2026-12-08 09:15: level 2 got stuck at the middle block (route steps 120-140): the heroes hopped under the
# hole in the top floor, 6 rows up (a jump rises 3), instead of jumping right onto the swing - the hole
# lessons' "hole above me -> jump" habit. From step 140 on: 95-100%; from 120 and earlier: 0%. Fix: a
# contrast lesson (an unreachable hole above the start, the way up is to the side) and its mirror, both
# started from level 2's brain; then level 2 continues where its curriculum was.
H3_FROM = ckpt("ap2_level2")
PLAN = [
    # ("h3_hole_too_high", ...), ("h3_hole_too_high_left", ...): DROPPED 09:40. H3 passed (0% -> 100%) but did
    # not help level 2's block, and it broke F4 mixed (100% -> 2%): "don't jump under a hole" fights the climbing
    # lessons. The pieces below start from level 2's brain from before H3 (H3_FROM).
    # 09:25: H3 passed (0% -> 100%) but level 2 from the block was still 0%. Cause found: the walking-distance
    # shaping counts each hero alone with platforms at rest, and alone neither can reach its door on level 2,
    # so in the middle of the level the shaping points nowhere. Level 2 in pieces (doors moved along the
    # solver's route, as for level 1), so the shaping has a reachable target in every piece:
    ("l2a_right", "tutl2a_right.txt", 6_000_000, BIG),
    ("l2b_gate", "tutl2b_gate.txt", 8_000_000, BIG),
    ("l2c_block", "tutl2c_block.txt", 10_000_000, BIG),
    ("l2d_stairs", "tutl2d_stairs.txt", 10_000_000, BIG),
    ("level2", "02.txt", 20_000_000, BIG),
]

_flags_for = a2.flags_for
a2.flags_for = lambda f: BIG if f[:1].isdigit() else _flags_for(f)  # real levels: long routes


def main() -> None:
    log("autopilot3 started (level 2)")
    done, prev = list(dict.fromkeys(DONE)), START
    if H3_FROM.exists() and not a2.passed_any("level2"):
        prev = H3_FROM  # the level-2 brain so far (it knows the first and last parts of level 2)
    for name, file, steps, flags in PLAN:
        run = a2.passed_any(name)
        ok = True
        if run:
            prev = ckpt(run)
            log(f"{name}: already passed ({prev})")
        else:
            prev, ok = a2.run_lesson(name, file, steps, flags, prev, done)
        if not ok:
            log(f"!!! {name} did not pass: stopping here to look at where the agents get stuck")
            log("=== AUTOPILOT3 STOPPED ===")
            return
        if file not in done:
            # 11:55: a later piece of a level replaces the earlier ones (its route starts with theirs), and the
            # level replaces all its pieces: kept, pieces of one map broke each other (L2c: L2b 100% -> 34%)
            if file.startswith("tutl2") or file == "02.txt":
                done = [f for f in done if not f.startswith("tutl2")]
            done.append(file)
        prev = a2.repaired_brain(name) or a2.repair(prev, done, name)

    dst = PROJECT / "checkpoints" / "BEST_level2"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prev, dst / "latest.pt")
    log(f"LEVEL 2 PASSED; brain saved at {dst / 'latest.pt'}")
    cons = ap.consolidate("level2_v1", "02.txt", prev, done)
    ap.scoreboard(cons, done, "after_level2")
    dst = PROJECT / "checkpoints" / "BEST_level2_consolidated"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cons, dst / "latest.pt")
    log(f"level 2 consolidated brain copied to {dst}")
    log("=== AUTOPILOT3 DONE ===")


if __name__ == "__main__":
    main()
