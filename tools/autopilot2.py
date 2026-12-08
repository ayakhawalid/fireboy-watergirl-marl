"""Autopilot 2 (2026-12-07): F4L, then level 1 built up in pieces, then the box section and level 1.

Diagnosis (tools/stuck_check.py, every saved brain tested on F4L and level 1):
  * F4L (mirrored 4-floor tower) was never trained: the first autopilot put it after level 2. The brain
    does not carry the right-hand tower over to its mirror image; where it does not know what to do it
    hops in place (a habit that grew from the 4-floor lessons on, strongest after the box lessons).
  * Level 1's start was never practised: its training starts games along the solver's route from the
    end backwards and stalled at the box section (60 of 248 steps), so from the real start it was 0%.
Fix, built up like the other lessons:
  1. F4L itself;
  2. level 1 in pieces (same map, doors moved along the route): L1a step 63, L1b step 93, L1c step 162;
  3. a consolidation over every lesson (scoreboard + hop check);
  4. the hole climb with the hole elsewhere (H00-H1 always had it at columns 3-4), then B3;
  5. level 1 with games starting up to 100 steps before the end (the pieces cover the rest).
After every lesson ALL earlier lessons are rechecked, and any that dropped below 90% (sampled or greedy) are
repaired right away (a refresh lesson, or a consolidation for greedy-only failures) before going on:
F4L broke the fire and jump lessons (it stopped the hopping by making the brain jump less overall).
Hole and level-1-piece lessons are rehearsed too.

Log: tools/autopilot2.log. Run from the project folder: python tools/autopilot2.py
"""
from __future__ import annotations

import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "autopilot_backup"))
import autopilot as ap  # noqa: E402  (train / test / recheck / consolidate helpers)

ap.LOG = HERE / "autopilot2.log"

# Speed (2026-12-07): the GPU was ~13% busy, one CPU core at 99% (the game sends many tiny GPU jobs per
# lesson). More games per job: 1024x32 -> 602 steps/s, 2048x16 -> 1120, 4096x8 -> 1736, 8192x8 -> 2200.
# 4096 games x 8 steps keeps 32,768 steps per update (as before), so learning per step is unchanged.
# Then (23:30) the batched engine (all lessons in ONE GridGame, fbwg/grid.py): 4096x8 -> ~4,200 steps/s.
SPEED = ["--envs", "4096", "--rollout", "8"]
_train = ap.train
ap.train = lambda run, file, steps, flags, init, rehearse, extra=None: _train(run, file, steps, flags + SPEED, init,
                                                                             rehearse, extra)
ap.COMMON = ap.COMMON + SPEED  # consolidations
LOG = ap.LOG
PROJECT, ckpt, passed_in, MAX_TRIES = ap.PROJECT, ap.ckpt, ap.passed_in, ap.MAX_TRIES
COMMON, FLOOR4 = ap.COMMON, ap.FLOOR4

START = ckpt("ap_h1_hole_climb_v3")
DONE = ap.ALL_TUT + [
    "tutf3_zigzag_left.txt", "tutf3_same_side.txt", "tutf3_same_side_left.txt", "tutd2_down.txt",
    "tutd2_down_left.txt", "tutd3_down.txt", "tutd3_down_left.txt", "tutf4_mixed.txt", "tutf4_mixed_left.txt",
    "tutz_zigzag_tower.txt", "tutb0_push_tunnel.txt", "tutb1_box_step.txt", "tutb2_box_drop.txt",
    "tuth00_on_the_step.txt", "tuth0_hole_drill.txt", "tuth1_hole_climb.txt"]
HOLE = COMMON + ["--random-start", "0.5"]
BIG = COMMON + ["--shaping", "0.05", "--explore-bonus", "0.03"]  # long routes: as for the 4-floor lessons
PLAN = [
    ("f4_zig_left", "tutf4_zigzag_left.txt", 6_000_000, COMMON + FLOOR4),
    ("l1a_bottom", "tutl1a_bottom.txt", 6_000_000, BIG),
    ("l1b_lever", "tutl1b_lever.txt", 8_000_000, BIG),
    ("l1c_platforms", "tutl1c_platforms.txt", 10_000_000, BIG),
    ("fix_consolidate", "CONSOLIDATE:tutl1c_platforms.txt", 0, []),
    ("h2_hole_right", "tuth2_hole_right.txt", 3_000_000, HOLE),
    ("h2_hole_middle", "tuth2_hole_middle.txt", 3_000_000, HOLE),
    ("h2_hole_low", "tuth2_hole_low.txt", 3_000_000, HOLE),
    ("h2_hole_low_right", "tuth2_hole_low_right.txt", 3_000_000, HOLE),
    ("b3_box_to_hole", "tutb3_box_to_hole.txt", 6_000_000, COMMON),
    ("level1", "01.txt", 20_000_000, BIG + ["--curriculum-start", "100"]),
]


def log(msg: str) -> None:
    ap.log(msg)


def passed_any(name: str) -> str | None:
    for run in [f"ap2_{name}"] + [f"ap2_{name}_try{k}" for k in range(2, MAX_TRIES + 1)]:
        if passed_in(LOG, run) and ckpt(run).exists():
            return run
    return None


def run_lesson(name: str, file: str, steps: int, flags: list[str], prev: Path, done: list[str]) -> tuple[Path, bool]:
    rehearse = list(dict.fromkeys(ap.KEY_REHEARSE + [f for f in done if f.startswith(("tutz", "tutf", "tutd", "tutb", "tuth", "tutl"))]
                                  + (["01.txt"] if "01.txt" in done and file != "01.txt" else [])))
    rehearse = [f for f in rehearse if f != file]
    ap.test(prev, file, "PREVIEW")
    brain, ok = prev, False
    for attempt in range(1, MAX_TRIES + 1):
        run = f"ap2_{name}" if attempt == 1 else f"ap2_{name}_try{attempt}"
        extra = [] if attempt == 1 else ["--ent-coef", "0.02"]
        # carry on where the last run of this lesson got to (a failed try or a pause), instead of
        # walking the reverse curriculum back from 10 steps again: L1c needed 10M steps to reach 74%
        last = last_progress(name)
        if last:
            src, window = last
            extra += ["--curriculum-start", str(max(10, window - 10))]
            if src.stat().st_mtime > brain.stat().st_mtime:  # the given brain is older: use the newer one
                keep = PROJECT / "checkpoints" / f"{src.parent.name}_resume" / "latest.pt"
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, keep)
                brain = keep
                log(f"{run}: continuing from {src.parent.name} (curriculum had reached {window} steps)")
            else:  # e.g. a fix lesson was trained on top of that run's brain: keep it, keep the curriculum
                log(f"{run}: from {brain.parent.name}, curriculum from {window} steps (as {src.parent.name})")
        ok = ap.train(run, file, int(steps * (1 + 0.5 * (attempt - 1))), flags, brain, rehearse, extra)
        if ckpt(run).exists():
            brain = ckpt(run)
        if ok:
            break
    if not ok:
        log(f"!!! {name} did not pass after {MAX_TRIES} tries; continuing with its last brain {brain}")
    return brain, ok


def last_progress(name: str) -> tuple[Path, int] | None:
    """(checkpoint, curriculum window) of the latest run of this lesson that got anywhere, if any."""
    best, cur_run, window = None, None, 0
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("=== "):
            run = line[4:].split(" (", 1)[0]
            cur_run = run if run == f"ap2_{name}" or run.startswith(f"ap2_{name}_try") else None
            window = 0
        elif cur_run and "games now start up to " in line:
            window = int(line.split("games now start up to ", 1)[1].split()[0])
            if ckpt(cur_run).exists() and window > 10:
                best = (ckpt(cur_run), window)
    return best


def flags_for(file: str) -> list[str]:
    """The flags a lesson was first trained with (for repairs)."""
    if file.startswith(("tutf4", "tutz_zigzag_tower")):
        return COMMON + FLOOR4
    if file.startswith(("tutz", "tutf", "tutd")):
        return COMMON + ap.FLOOR
    if file.startswith("tuth"):
        return HOLE
    if file.startswith("tutl") or file == "01.txt":
        return BIG
    return COMMON


def check_all(brain: Path, files: list[str], tag: str) -> dict[str, tuple[float, float]]:
    """64 games per lesson from the real start, sampled and greedy; logged, and returned as win rates."""
    res = {}
    for f in files:
        out = subprocess.run([sys.executable, "train.py", "--test", str(brain), "--level-file", f, "--eval-games", "64"],
                             cwd=PROJECT, capture_output=True, text=True).stdout
        rates = {m.group(1): int(m.group(2)) / 100 for m in re.finditer(r"(sampled|greedy)\s*:\s*win (\d+)%", out)}
        res[f] = (rates.get("sampled", 0.0), rates.get("greedy", 0.0))
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{tag} {f}: sampled {res[f][0]:.0%}  greedy {res[f][1]:.0%}\n")
    return res


REPAIR_STEPS = 3_000_000
REPAIR_ROUNDS = 3


def repair(prev: Path, done: list[str], after: str) -> Path:
    """After a lesson: recheck EVERY earlier lesson; any below 90% (sampled) gets a refresh lesson right
    away (trained like it was first, rehearsing all the others); if only greedy play is broken, a
    consolidation. Repeats up to REPAIR_ROUNDS times, then moves on and says so in the log."""
    for rnd in range(1, REPAIR_ROUNDS + 1):
        res = check_all(prev, done, f"RECHECK[{after} r{rnd}]")
        bad_s = [f for f, (sv, g) in res.items() if sv < 0.9]
        bad_g = [f for f, (sv, g) in res.items() if g < 0.9]
        if not bad_s and not bad_g:
            log(f"REPAIR {after}: all {len(done)} earlier lessons OK (>= 90% sampled and greedy)")
            log(f"REPAIR {after} -> brain {prev}")
            return prev
        log(f"REPAIR {after} round {rnd}: broken sampled {bad_s or '-'}; broken greedy {bad_g or '-'}")
        if bad_s:
            for f in bad_s:
                name = f"fix_{after}_{Path(f).stem}_r{rnd}"
                run = passed_any(name)
                if run:
                    prev = ckpt(run)
                    continue
                prev, ok = run_lesson(name, f, REPAIR_STEPS, flags_for(f), prev, done)
        else:
            tag = f"fix_{after}_r{rnd}"
            marker = f"consolidation {tag} done"
            if marker in LOG.read_text(encoding="utf-8", errors="replace"):
                prev = ckpt(f"ap_consolidate_{tag}")
            else:
                prev = ap.consolidate(tag, bad_g[0], prev, done)
                log(f"{marker} ({prev})")
    log(f"!!! REPAIR {after}: still broken after {REPAIR_ROUNDS} rounds; moving on (see the RECHECK lines)")
    log(f"REPAIR {after} -> brain {prev}")
    return prev


def repaired_brain(after: str) -> Path | None:
    """The brain a finished repair() ended with (so a restart does not redo it)."""
    found = None
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        if f"REPAIR {after} -> brain " in line:
            found = Path(line.split(" -> brain ", 1)[1].strip())
    return found


def stuck_report(brain: Path, tag: str) -> None:
    """Where the heroes are on level 1 and F4L after 150 steps (the hop-in-place check)."""
    out = subprocess.run([sys.executable, str(HERE / "stuck_check.py"), str(brain)], cwd=PROJECT,
                         capture_output=True, text=True)
    with open(LOG, "a", encoding="utf-8") as f:
        for line in out.stdout.splitlines():
            f.write(f"STUCK[{tag}] {line}\n")


def main() -> None:
    log("autopilot2 started")
    done, prev = list(DONE), START
    stuck_report(prev, "before")
    for name, file, steps, flags in PLAN:
        if file.startswith("CONSOLIDATE:"):
            marker = f"consolidation {name} done"
            if marker in LOG.read_text(encoding="utf-8", errors="replace"):
                prev = ckpt(f"ap_consolidate_{name}")
                continue
            prev = ap.consolidate(name, file.split(":", 1)[1], prev, done)
            log(f"{marker} ({prev})")
            ap.scoreboard(prev, done + ["01.txt"], name)
            stuck_report(prev, name)
            prev = repaired_brain(name) or repair(prev, done, name)
            continue
        run = passed_any(name)
        ok = True
        if run:
            prev = ckpt(run)
            log(f"{name}: already passed ({prev})")
        else:
            prev, ok = run_lesson(name, file, steps, flags, prev, done)
            if name.startswith(("f4_", "l1", "b3")):
                stuck_report(prev, name)
        if ok and file not in done:
            done.append(file)
        # every earlier lesson must still work before going on (F4L broke the fire and jump lessons)
        prev = repaired_brain(name) or repair(prev, done, name)
        if not ok and file not in done:
            done.append(file)

    level1_ok = passed_any("level1") is not None
    backup = PROJECT / "checkpoints" / ("BEST_level1" if level1_ok else "BEST_level1_attempt2")
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prev, backup / "latest.pt")
    log(f"LEVEL 1 {'PASSED' if level1_ok else 'NOT passed'}; brain saved at {backup / 'latest.pt'}")
    if level1_ok:
        cons = ap.consolidate("level1_v2", "01.txt", prev, done)
        ap.scoreboard(cons, done, "after_level1")
        dst = PROJECT / "checkpoints" / "BEST_level1_consolidated"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cons, dst / "latest.pt")
        log(f"level 1 consolidated brain copied to {dst}")
    log("=== AUTOPILOT2 DONE ===")


if __name__ == "__main__":
    main()
