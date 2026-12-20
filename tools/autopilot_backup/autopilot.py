"""Autopilot: keeps the training going without supervision.

1. Waits for the running course (course_v19.sh) to end, finished or stopped.
2. Runs every remaining lesson in PLAN. A lesson that does not pass is retried (continuing from its own
   brain, with more steps and more exploration) up to MAX_TRIES times; after that the autopilot moves on
   with the best brain it has and notes it in the log.
3. After every passed lesson: rechecks the new brain on ALL earlier lessons (64 games, both modes).
4. When level 1 passes: copies that brain to checkpoints/BEST_level1/, consolidates on all lessons
   (low exploration, everything replayed) and writes a scoreboard.
5. Then level 2 (02.txt) the same way, then a final consolidation and scoreboard.

Log: autopilot.log next to this file. Run from anywhere: python autopilot.py
"""
from __future__ import annotations

import datetime
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]  # the repository folder
HERE = Path(__file__).resolve().parent
LOG = HERE / "autopilot.log"
V19_LOG = HERE / "course_v19.log"
PY = sys.executable
MAX_TRIES = 3

ALL_TUT = ["tut0a_doors_middle.txt", "tut0b_two_floors.txt", "tut1_walk.txt", "tut2_jumps.txt", "tut3_fires.txt",
           "tut4_button.txt", "tut5_lever.txt", "tut6a0_walk_on.txt", "tut6a_board.txt", "tut6b_hold.txt",
           "tut6_elevator.txt", "tutg1_gems_path.txt", "tutg2_gems_jump.txt", "tutg3a_gem_one_back.txt",
           "tutg3b_gem_three_back.txt", "tutg3_gems_behind.txt", "tutg4_gems_fire.txt",
           "tutz1_two_floors_zigzag.txt", "tutf2_zigzag_left.txt", "tutz2_three_floors_zigzag.txt"]
# always replayed during training (the elevator steps 6a0/6a/6b were fading without it)
KEY_REHEARSE = ["tut0b_two_floors.txt", "tut3_fires.txt", "tut4_button.txt", "tut5_lever.txt", "tut6a_board.txt",
                "tut6b_hold.txt", "tut6_elevator.txt", "tutg3_gems_behind.txt", "tutg4_gems_fire.txt"]

# box shaping from H1 on: the heroes pushed boxes towards the doors (a B0-B2 habit) instead of to where
# the level needs them (under level 1's ceiling hole); it pulls each box towards its solution spot
COMMON = ["--shaping", "0.02", "--first-use-reward", "0.5", "--gem-reward", "0.5", "--box-shaping", "0.1"]
FLOOR = ["--curriculum", "false", "--random-start", "0.8", "--random-door", "1.0", "--pass-random", "0.8"]
# 4-floor lessons: a stronger pull to the door and less reward for just visiting new tiles. With 0.02 /
# 0.1 the explore bonus drowned the door signal and the brain learned "on the top floor go left"
# (most random doors are below), ignoring a door 5 cells to its right.
FLOOR4 = FLOOR + ["--shaping", "0.05", "--explore-bonus", "0.03"]

# (v19 run name, level file, steps, flags). Names are reused for the autopilot's own runs as ap_<name>.
PLAN = [
    ("d2_down", "tutd2_down.txt", 6_000_000, COMMON + FLOOR),
    ("d2_down_left", "tutd2_down_left.txt", 6_000_000, COMMON + FLOOR),
    ("d3_down", "tutd3_down.txt", 6_000_000, COMMON + FLOOR),
    # climbing on both 3-floor layouts before descending on the mirrored one: D3-mirrored's random test
    # needs both directions, and with only descending learned it sat at ~40% (going up 0-25%)
    ("f3_right", "tutz2_three_floors_zigzag.txt", 6_000_000, COMMON + FLOOR),
    # same-side climbs first: they teach climbing from floor A on the RIGHT, which the mirrored
    # zigzag needs (it sat at 9% for floor A -> B: the brain only knew climbing from A on the left)
    ("f3_same", "tutf3_same_side.txt", 6_000_000, COMMON + FLOOR),
    ("f3_same_left", "tutf3_same_side_left.txt", 6_000_000, COMMON + FLOOR),
    ("f3_left", "tutf3_zigzag_left.txt", 6_000_000, COMMON + FLOOR),
    ("d3_down_left", "tutd3_down_left.txt", 6_000_000, COMMON + FLOOR),
    # same map as d3_down_left but climbing: training to go down there knocked it to 16% (rehearsed or not),
    # so refresh it while d3_down_left is replayed, before the 4-floor lessons
    ("f3_left_refresh", "tutf3_zigzag_left.txt", 4_000_000, COMMON + FLOOR),
    # the floor lessons wore down fire safety (fires: 67% won, 33% died); level 1's bottom floor is fire
    ("fires_refresh", "tut3_fires.txt", 3_000_000, COMMON),
    # repair before building on it: 3-floor zigzag fell to 9%, same-side-left 12%, 6a0 31% (sampled)
    ("mid_consolidate", "CONSOLIDATE:tutz2_three_floors_zigzag.txt", 3_000_000, []),
    ("f4_mixed", "tutf4_mixed.txt", 8_000_000, COMMON + FLOOR4),
    # the mirrored 4-floor lessons moved after level 2: f4_mixed_left sat at 0% from the real start for
    # 2.5M steps (Pink not reading her own door on that layout) and level 1 is not mirrored
    ("f4_zigzag", "tutz_zigzag_tower.txt", 6_000_000, COMMON + FLOOR4),
    # B1 alone failed: from the start they jumped OVER the box instead of pushing it. B0's low tunnel
    # leaves no room to jump, so pushing is the only way forward
    ("b0_push_tunnel", "tutb0_push_tunnel.txt", 4_000_000, COMMON),
    ("b1_box_step_v2", "tutb1_box_step.txt", 4_000_000, COMMON),
    ("b2_box_drop", "tutb2_box_drop.txt", 4_000_000, COMMON),
    # level 1 (first try) won 100% from 60 steps before the end but ~0% from 70+: the box section.
    # The heroes went to the hole without fetching the box. B3 is that section on its own.
    # B3 stuck: with the box already at the hole they pushed it back to the ledge (B1/B2 habit).
    # H1 teaches climbing through a ceiling hole from the box first.
    # H1 (box by the hole) stuck at 0% from the start even with box shaping: the box stays put now, but
    # the climb (jump-left from the step, rise, step right at the top) is too precise to stumble on. Drill it.
    # H0 alone: 0% from the start after 5.5M steps (wins only once on the top floor). Practise the climb
    # itself from the first step of every game, then H0 again (continuing from the H0 retry brain).
    ("h00_on_the_step", "tuth00_on_the_step.txt", 4_000_000, COMMON + ["--random-start", "0.3"]),
    ("h0_hole_drill_v2", "tuth0_hole_drill.txt", 4_000_000, COMMON + ["--random-start", "0.5"]),
    ("h1_hole_climb_v3", "tuth1_hole_climb.txt", 4_000_000, COMMON),
    ("b3_box_to_hole_v2", "tutb3_box_to_hole.txt", 6_000_000, COMMON),
    ("level1", "01.txt", 20_000_000, COMMON),
]
LEVEL2 = ("level2", "02.txt", 30_000_000, COMMON + ["--gem-reward", "0.5"])


def log(msg: str) -> None:
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M}] {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def training_running() -> bool:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "@(Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'bash.exe' -and $_.CommandLine -like '*course_v19.sh*') "
                          "-or ($_.Name -eq 'python.exe' -and $_.CommandLine -like '*train.py*' "
                          "-and $_.CommandLine -notlike '*--test*' -and $_.CommandLine -notlike '*--watch*') }).Count"],
                         capture_output=True, text=True)
    try:
        return int(out.stdout.strip() or 0) > 0
    except ValueError:
        return True


def passed_in(log_path: Path, run_name: str) -> bool:
    if not log_path.exists():
        return False
    seen = ok = False
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(f"=== {run_name} ("):
            seen, ok = True, False
        elif line.startswith("=== ") and " (" in line and " from " in line:
            seen = False  # another run's section: its PASSED line is not ours (a failed try 1 looked passed)
        elif seen and line.startswith("PASSED"):
            ok = True
    return ok


def ckpt(run_name: str) -> Path:
    return PROJECT / "checkpoints" / run_name / "latest.pt"


def train(run_name: str, file: str, steps: int, flags: list[str], init: Path, rehearse: list[str],
          extra: list[str] | None = None) -> bool:
    cmd = [PY, "-u", "train.py", "--level-file", file, "--init-from", str(init), "--stop-at-win", "0.9",
           "--total-steps", str(steps), "--run-name", run_name, "--rehearse", ",".join(rehearse),
           # half of the games replay earlier lessons: with 25% over ~19 lessons, old ones faded to 9-31%
           "--rehearse-share", "0.5"] + flags + (extra or [])
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"=== {run_name} ({file}) from {init} ===\n")
        f.flush()
        subprocess.run(cmd, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT)
    ok = passed_in(LOG, run_name)
    log(f"{run_name}: {'PASSED' if ok else 'did not pass'}")
    return ok


def test(brain: Path, file: str, tag: str) -> None:
    out = subprocess.run([PY, "train.py", "--test", str(brain), "--level-file", file, "--eval-games", "64"],
                         cwd=PROJECT, capture_output=True, text=True)
    with open(LOG, "a", encoding="utf-8") as f:
        for line in out.stdout.splitlines()[1:]:
            f.write(f"{tag} {file}: {line}\n")


def recheck(brain: Path, files: list[str]) -> None:
    for f in files:
        test(brain, f, "RECHECK")


def run_lesson(name: str, file: str, steps: int, flags: list[str], prev: Path, done: list[str]) -> tuple[Path, bool]:
    # ALL floor / down / box lessons: with only the last 4, the oldest zigzags faded (Z1 fell to 86% / 0% greedy)
    rehearse = list(dict.fromkeys(KEY_REHEARSE + [f for f in done if f.startswith(("tutz", "tutf", "tutd", "tutb"))]
                                  + (["01.txt"] if "01.txt" in done and file != "01.txt" else [])))
    test(prev, file, "PREVIEW")
    brain, ok = prev, False
    for attempt in range(1, MAX_TRIES + 1):
        run = f"ap_{name}" if attempt == 1 else f"ap_{name}_try{attempt}"
        extra = [] if attempt == 1 else ["--ent-coef", "0.02"]
        start = brain if attempt == 1 else (ckpt(f"ap_{name}" if attempt == 2 else f"ap_{name}_try{attempt - 1}"))
        if not start.exists():
            start = brain
        ok = train(run, file, int(steps * (1 + 0.5 * (attempt - 1))), flags, start, rehearse, extra)
        if ckpt(run).exists():
            brain = ckpt(run)
        if ok:
            break
    if not ok:
        log(f"!!! {name} did not pass after {MAX_TRIES} tries; continuing with its last brain {brain}")
    recheck(brain, done)
    return brain, ok


def consolidate(tag: str, main_file: str, init: Path, files: list[str]) -> Path:
    run = f"ap_consolidate_{tag}"
    others = [f for f in files if f != main_file]
    cmd = [PY, "-u", "train.py", "--level-file", main_file, "--init-from", str(init), "--rehearse", ",".join(others),
           "--rehearse-share", "0.75", "--ent-coef", "0.003", "--lr", "0.0001", "--total-steps", "3000000",
           "--stop-at-win", "0", "--run-name", run] + COMMON
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"=== {run} ({main_file}) from {init} ===\n")
        f.flush()
        subprocess.run(cmd, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT)
    return ckpt(run) if ckpt(run).exists() else init


def scoreboard(brain: Path, files: list[str], tag: str) -> None:
    log(f"SCOREBOARD {tag}: {brain}")
    for f in files:
        test(brain, f, f"SCORE[{tag}]")


def main() -> None:
    log("autopilot started; waiting for course v19 to end")
    while training_running():
        time.sleep(120)
    log("course v19 has ended; taking over")

    done = list(ALL_TUT)
    prev = ckpt("v18_f3_right")
    H0_BRAIN = ckpt("ap_h0_hole_drill_try2")
    for name, file, steps, flags in PLAN:
        if file.startswith("CONSOLIDATE:"):
            main_file = file.split(":", 1)[1]
            marker = f"consolidation {name} done"
            if marker in (LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""):
                prev = ckpt(f"ap_consolidate_{name}")
                log(f"{name}: already done ({prev})")
                continue
            prev = consolidate(name, main_file, prev, done)
            log(f"{marker} ({prev})")
            recheck(prev, done)
            continue
        if passed_in(V19_LOG, f"v19_{name}") and ckpt(f"v19_{name}").exists():
            prev = ckpt(f"v19_{name}")
            if file not in done:
                done.append(file)
            log(f"{name}: already passed in v19 ({prev})")
            continue
        if passed_in(LOG, f"ap_{name}") or any(passed_in(LOG, f"ap_{name}_try{k}") for k in range(2, MAX_TRIES + 1)):
            for run in [f"ap_{name}"] + [f"ap_{name}_try{k}" for k in range(2, MAX_TRIES + 1)]:
                if passed_in(LOG, run) and ckpt(run).exists():
                    prev = ckpt(run)
            if file not in done:
                done.append(file)
            log(f"{name}: already passed by the autopilot ({prev})")
            continue
        if name == "h00_on_the_step" and H0_BRAIN.exists():
            prev = H0_BRAIN
        prev, ok = run_lesson(name, file, steps, flags, prev, done)
        if file not in done:
            done.append(file)

    level1_ok = (passed_in(V19_LOG, "v19_level1") or passed_in(LOG, "ap_level1")
                 or any(passed_in(LOG, f"ap_level1_try{k}") for k in range(2, MAX_TRIES + 1)))
    backup = PROJECT / "checkpoints" / ("BEST_level1" if level1_ok else "BEST_level1_attempt")
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prev, backup / "latest.pt")
    log(f"LEVEL 1 {'PASSED' if level1_ok else 'NOT passed'}; brain saved at {backup / 'latest.pt'}")

    tut_files = [f for f in done if f != "01.txt"]
    cons = consolidate("level1", "01.txt", prev, tut_files + ["01.txt"])
    scoreboard(cons, done, "after_level1")
    (PROJECT / "checkpoints" / "BEST_level1_consolidated").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cons, PROJECT / "checkpoints" / "BEST_level1_consolidated" / "latest.pt")
    log("level 1 consolidated brain copied to checkpoints/BEST_level1_consolidated/")

    name, file, steps, flags = LEVEL2
    prev2, ok2 = run_lesson(name, file, steps, flags, cons, done)
    done.append(file)
    if ok2:
        backup = PROJECT / "checkpoints" / "BEST_level2"
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prev2, backup / "latest.pt")
        log(f"LEVEL 2 PASSED; backup at {backup / 'latest.pt'}")
    cons2 = consolidate("level2", "02.txt", prev2, done)
    scoreboard(cons2, done, "after_level2")
    # extra practice afterwards: the mirrored 4-floor lessons (rechecks guard the levels)
    prev3 = cons2
    for name, file, steps, flags in [("f4_mixed_left", "tutf4_mixed_left.txt", 6_000_000, COMMON + FLOOR4),
                                     ("f4_zig_left", "tutf4_zigzag_left.txt", 6_000_000, COMMON + FLOOR4)]:
        if not (passed_in(LOG, f"ap_{name}") or any(passed_in(LOG, f"ap_{name}_try{k}") for k in range(2, MAX_TRIES + 1))):
            prev3, _ = run_lesson(name, file, steps, flags, prev3, done)
            done.append(file)
    log("=== AUTOPILOT DONE ===")


if __name__ == "__main__":
    main()
