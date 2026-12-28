"""The whole training course, from an untrained network to level 2, for one method (plan task T23).

    python -u tools/course.py --algo ippo            the full course (about 2 days)
    python -u tools/course.py --algo ippo --trial    a short check that everything starts (a few minutes)
    python -u tools/course.py --algo ippo --seed 2   the same course with another seed (plan task T30)

Every method (shared / ippo / mappo) goes through exactly the same course: the same lessons in the same
order, the same step limits, rehearsal, rechecks and repairs, and the same reward settings. Only --algo
differs. The course is the one shared PPO went through in the end (tools/old/autopilot_backup/autopilot.py,
tools/old/autopilot2.py, tools/old/autopilot3.py), written down once, with fixed rules:

  * Each lesson trains until a test of 256 games from the real start wins 90% (train.py --stop-at-win).
    The training games also replay every earlier lesson (half of the games).
  * A lesson that does not pass gets up to 2 more tries, each from the last try's network, with 50% more
    steps, a little more exploration, and the reverse curriculum continuing where the last try got to.
    If it still does not pass, the course goes on without it (that is a result for the report).
  * After every lesson, ALL earlier lessons are rechecked (64 games, sampled and greedy). Any below 90%
    sampled gets a refresh lesson; if only greedy play is broken, a consolidation (low exploration,
    every lesson replayed). Up to 3 rounds, then the course goes on.
  * Level pieces (tutl1*, tutl2*: the level's map with the doors moved along the solver's route) replace
    the earlier pieces of the same level, and the level replaces all its pieces (kept, pieces of one map
    broke each other in greedy play).

Sample efficiency: every training run's steps are counted (lessons, tries, refreshes, consolidations).
runs/course_<algo>_summary.csv has one line per lesson: steps used for it (its repairs included), the
running total, and whether it passed. Rechecks and tests are not training and are not counted.

The course can be stopped at any time and started again with the same command: finished runs are
remembered in runs/course_<algo>_state.json, and an interrupted run continues from its last checkpoint.
Log: runs/course_<algo>.log (the git commit and every setting are at the top).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
PY = sys.executable

# ----------------------------------------------------------------------------------------------- course
SPEED = ["--envs", "4096", "--rollout", "8"]
BASE = ["--shaping", "0.02", "--first-use-reward", "0.5", "--gem-reward", "0.5", "--box-shaping", "0.1",
        "--rehearse-share", "0.5", "--stop-at-win", "0.9"] + SPEED
# floor lessons: random starts and moved doors, and a second test from random spots (no memorised route)
FLOOR = BASE + ["--curriculum", "false", "--random-start", "0.8", "--random-door", "1.0", "--pass-random", "0.8"]
# 4 floors: a stronger pull to the door and less reward for visiting new tiles
FLOOR4 = FLOOR + ["--shaping", "0.05", "--explore-bonus", "0.03"]
ELEV = BASE + ["--ent-coef", "0.03"]  # buttons / elevators: more exploration to find the handoff
GEM = BASE + ["--ent-coef", "0.03", "--gem-reward", "3.0", "--collect-gems", "true", "--random-start", "0.5"]
HOLE = BASE + ["--random-start", "0.5"]
H00 = BASE + ["--random-start", "0.3"]
BIG = BASE + ["--shaping", "0.05", "--explore-bonus", "0.03"]  # long routes (level pieces, levels)
LEVEL = BIG + ["--curriculum-start", "100"]  # the pieces cover the start; the curriculum the end

M = 1_000_000
COURSE = [  # (level file, step limit of the first try, flags)
    ("tut0a_doors_middle.txt", 8 * M, FLOOR),
    ("tut0b_two_floors.txt", 8 * M, FLOOR),
    ("tut1_walk.txt", 4 * M, BASE),
    ("tut2_jumps.txt", 4 * M, BASE),
    ("tut3_fires.txt", 4 * M, BASE),
    ("tut4_button.txt", 4 * M, BASE),
    ("tut5_lever.txt", 4 * M, BASE),
    ("tut6a0_walk_on.txt", 6 * M, ELEV),
    ("tut6a_board.txt", 6 * M, ELEV),
    ("tut6b_hold.txt", 6 * M, ELEV),
    ("tut6_elevator.txt", 10 * M, ELEV),
    ("tutg1_gems_path.txt", 4 * M, GEM),
    ("tutg2_gems_jump.txt", 4 * M, GEM),
    ("tutg3a_gem_one_back.txt", 4 * M, GEM),
    ("tutg3b_gem_three_back.txt", 4 * M, GEM),
    ("tutg3_gems_behind.txt", 4 * M, GEM),
    ("tutg4_gems_fire.txt", 4 * M, GEM),
    ("tutz1_two_floors_zigzag.txt", 6 * M, FLOOR),
    ("tutf2_zigzag_left.txt", 6 * M, FLOOR),
    ("tutz2_three_floors_zigzag.txt", 6 * M, FLOOR),
    ("tutd2_down.txt", 6 * M, FLOOR),
    ("tutd2_down_left.txt", 6 * M, FLOOR),
    ("tutd3_down.txt", 6 * M, FLOOR),
    ("tutf3_same_side.txt", 6 * M, FLOOR),
    ("tutf3_same_side_left.txt", 6 * M, FLOOR),
    ("tutf3_zigzag_left.txt", 6 * M, FLOOR),
    ("tutd3_down_left.txt", 6 * M, FLOOR),
    ("tutf4_mixed.txt", 8 * M, FLOOR4),
    ("tutf4_mixed_left.txt", 8 * M, FLOOR4),
    ("tutz_zigzag_tower.txt", 6 * M, FLOOR4),
    ("tutf4_zigzag_left.txt", 6 * M, FLOOR4),
    ("tutb0_push_tunnel.txt", 4 * M, BASE),
    ("tutb1_box_step.txt", 4 * M, BASE),
    ("tutb2_box_drop.txt", 4 * M, BASE),
    ("tuth00_on_the_step.txt", 4 * M, H00),
    ("tuth0_hole_drill.txt", 4 * M, HOLE),
    ("tuth1_hole_climb.txt", 4 * M, BASE),
    ("tutl1a_bottom.txt", 6 * M, BIG),
    ("tutl1b_lever.txt", 8 * M, BIG),
    ("tutl1c_platforms.txt", 10 * M, BIG),
    ("tuth2_hole_right.txt", 3 * M, HOLE),
    ("tuth2_hole_middle.txt", 3 * M, HOLE),
    ("tuth2_hole_low.txt", 3 * M, HOLE),
    ("tuth2_hole_low_right.txt", 3 * M, HOLE),
    ("tutb3_box_to_hole.txt", 6 * M, BASE),
    ("01.txt", 20 * M, LEVEL),
    ("tutl2a_right.txt", 6 * M, BIG),
    ("tutl2b_gate.txt", 8 * M, BIG),
    ("tutl2c_block.txt", 10 * M, BIG),
    ("tutl2d_stairs.txt", 10 * M, BIG),
    ("02.txt", 20 * M, LEVEL),
]
PIECES = {"tutl1": "01.txt", "tutl2": "02.txt"}  # piece prefix -> its level

MAX_TRIES = 3
RETRY_ENT = 0.02  # exploration on tries 2 and 3 (at least this much)
REPAIR_STEPS = 3 * M
REPAIR_ROUNDS = 3
PASS = 0.9  # recheck: sampled and greedy win rate every earlier lesson must keep
CHECK_GAMES = 64
CONSOLIDATE = ["--rehearse-share", "0.75", "--ent-coef", "0.003", "--lr", "0.0001", "--stop-at-win", "0",
               "--shaping", "0.02", "--first-use-reward", "0.5", "--gem-reward", "0.5", "--box-shaping", "0.1"] + SPEED
CONSOLIDATE_STEPS = 3 * M
FINAL_GAMES = 256


# ------------------------------------------------------------------------------------------- the runner
class Course:
    def __init__(self, algo: str, tag: str, view: bool, scale: float, n_lessons: int, trial: bool, seed: int = 1,
                 lr: float | None = None):
        self.algo, self.view, self.scale, self.trial, self.seed, self.lr = algo, view, scale, trial, seed, lr
        self.prefix = f"c{tag}_{algo}" if tag else f"c_{algo}"
        name = f"course{tag}_{algo}" if tag else f"course_{algo}"
        self.log_path = PROJECT / "runs" / f"{name}.log"
        self.state_path = PROJECT / "runs" / f"{name}_state.json"
        self.summary_path = PROJECT / "runs" / f"{name}_summary.csv"
        self.runs_path = PROJECT / "runs" / f"{name}_runs.csv"
        self.course = COURSE[:n_lessons] if n_lessons else COURSE
        self.flags = {f: fl for f, _, fl in COURSE}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"runs": {}, "checks": {}}
        self.order: list[str] = []  # finished training runs in course order (replayed on a restart)
        self.rows: list[dict] = []  # summary lines

    # ---- bookkeeping
    def log(self, msg: str) -> None:
        line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def total(self) -> int:
        return sum(self.state["runs"][r]["steps"] for r in self.order)

    def header(self) -> None:
        def git(*a):
            return subprocess.run(["git", *a], cwd=PROJECT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stdout.strip()
        commit, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
        code = commit + ("+" + hashlib.sha1(git("diff", "HEAD").encode()).hexdigest()[:10] if dirty else "")
        code += "/course.py " + hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]  # may be uncommitted
        old = self.state.get("code")
        self.state.setdefault("code", code)
        self.save()
        self.log(f"=== course started: algo {self.algo}, seed {self.seed}, runs {self.prefix}_*, "
                 f"python {sys.version.split()[0]}")
        self.log(f"code: {code}" + (" (WITH UNCOMMITTED CHANGES)" if dirty else ""))
        if old and old != code:
            self.log(f"!!! the code changed since this course started (was {old}): the methods are only comparable "
                     f"if they ran the same code")
        self.log(f"rules: max tries {MAX_TRIES} (x1.5 steps each, ent >= {RETRY_ENT}), recheck {CHECK_GAMES} games "
                 f">= {PASS:.0%} sampled and greedy, repair {REPAIR_ROUNDS} rounds ({REPAIR_STEPS:,} steps per "
                 f"refresh), consolidation {CONSOLIDATE_STEPS:,} steps: {' '.join(CONSOLIDATE)}, "
                 f"step scale {self.scale}, trial {self.trial}, lesson lr {self.lr or 'as train.py'}")
        for i, (f, steps, flags) in enumerate(self.course, 1):
            self.log(f"lesson {i:2d} {f} {int(steps * self.scale):,} steps: {' '.join(flags)}")

    # ---- one training run (memoised by its name)
    def train(self, run: str, file: str, steps: int, flags: list[str], init: Path | None, rehearse: list[str],
              extra: list[str] | None = None) -> dict:
        if run in self.state["runs"]:
            if run not in self.order:
                self.order.append(run)
            return self.state["runs"][run]
        ckpt = PROJECT / "checkpoints" / run / "latest.pt"
        out = PROJECT / "runs" / run / "course_stdout.txt"
        cmd = [PY, "-u", "train.py", "--algo", self.algo, "--level-file", file, "--run-name", run,
               "--total-steps", str(max(1, int(steps * self.scale))),
               "--rehearse", ",".join(f for f in rehearse if f != file)] + flags + (extra or [])
        if self.lr is not None and flags is not CONSOLIDATE:
            cmd += ["--lr", str(self.lr)]  # follow-up to E2: one learning rate for every lesson (not consolidation)
        if self.seed != 1:
            cmd += ["--seed", str(self.seed)]  # seed 1 is train.py's default: the E1 courses ran with it
        if not self.view:
            cmd.append("--no-view")
        if ckpt.exists() and out.exists():
            cmd += ["--resume", str(ckpt)]  # interrupted: carry on (counters, optimiser, curriculum)
            self.log(f"{run}: continuing the interrupted run from its last checkpoint")
        elif ckpt.exists():
            raise SystemExit(f"{ckpt} exists but this course did not make it; use another --tag")
        elif init is not None:
            cmd += ["--init-from", str(init)]
        out.parent.mkdir(parents=True, exist_ok=True)
        self.log(f"{run}: {file}, up to {int(steps * self.scale):,} steps, from {init.parent.name if init else 'scratch'}")
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"### {datetime.datetime.now():%Y-%m-%d %H:%M} {' '.join(cmd)}\n")
            f.flush()
            code = subprocess.run(cmd, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT).returncode
        text = out.read_text(encoding="utf-8", errors="replace")
        if code != 0 or not ckpt.exists():
            self.log(f"!!! {run} crashed (exit code {code}); last lines of {out}:")
            for line in text.splitlines()[-15:]:
                self.log("    " + line)
            raise SystemExit(1)
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        res = {"file": file, "steps": int(ck["env_steps"]), "passed": "PASSED after" in text,
               "ckpt": str(ckpt.relative_to(PROJECT)), "window": int(ck.get("curriculum_window", 0))}
        tests = [ln for ln in text.splitlines() if ln.startswith("TEST (")]
        res["last_test"] = tests[-1] if tests else ""
        self.state["runs"][run] = res
        self.save()
        self.order.append(run)
        with open(self.runs_path, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["run", "file", "steps", "total_steps", "passed"])
            w.writerow([run, file, res["steps"], self.total(), res["passed"]])
        self.log(f"{run}: {'PASSED' if res['passed'] else 'did not pass'} after {res['steps']:,} steps "
                 f"(course total {self.total():,})" + (f"; {res['last_test']}" if res["last_test"] else ""))
        return res

    def lesson(self, run: str, file: str, steps: int, flags: list[str], brain: Path | None,
               done: list[str]) -> tuple[Path | None, bool]:
        """Up to MAX_TRIES tries; each continues from the last try's network and curriculum."""
        ok = False
        for attempt in range(1, (1 if self.trial else MAX_TRIES) + 1):
            name = run if attempt == 1 else f"{run}_try{attempt}"
            extra: list[str] = []
            if attempt > 1:
                ent = float(flags[flags.index("--ent-coef") + 1]) if "--ent-coef" in flags else 0.0
                extra = ["--ent-coef", str(max(ent, RETRY_ENT))]
                window = self.state["runs"][prev_name]["window"]
                if window > 10:
                    extra += ["--curriculum-start", str(max(10, window - 10))]
            res = self.train(name, file, int(steps * (1 + 0.5 * (attempt - 1))), flags, brain, done, extra)
            brain, ok, prev_name = PROJECT / res["ckpt"], res["passed"], name
            if ok:
                break
        return brain, ok

    def consolidate(self, run: str, main_file: str, brain: Path, done: list[str]) -> Path:
        res = self.train(run, main_file, CONSOLIDATE_STEPS, CONSOLIDATE, brain, done)
        return PROJECT / res["ckpt"]

    # ---- rechecks (in this process; seeded, memoised)
    def check_all(self, brain: Path, files: list[str], tag: str) -> dict[str, tuple[float, float]]:
        key = f"{tag}|{brain.parent.name}"
        if key in self.state["checks"]:
            return {f: tuple(v) for f, v in self.state["checks"][key].items()}
        import torch

        from marl.ppo import PPOConfig, build, evaluate, load_weights, pick_device
        ck = torch.load(brain, map_location="cpu", weights_only=False)
        dev = pick_device("auto")
        res = {}
        for f in files:
            cfg = PPOConfig(**{**ck["config"], "level_file": f, "rehearse": "", "box_shaping": 0.0})
            level, _, pol = build(cfg, dev, 1)
            load_weights(pol, ck, cfg, pol.static)
            pol.eval()
            torch.manual_seed(0)
            s = evaluate(pol, level, cfg, dev, CHECK_GAMES)["win_rate"]
            g = evaluate(pol, level, cfg, dev, CHECK_GAMES, greedy=True)["win_rate"]
            res[f] = (s, g)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(f"RECHECK[{tag}] {f}: sampled {s:.0%}  greedy {g:.0%}\n")
        self.state["checks"][key] = res
        self.save()
        return res

    def repair(self, brain: Path, done: list[str], after: str) -> Path:
        for rnd in range(1, REPAIR_ROUNDS + 1):
            res = self.check_all(brain, done, f"{after} r{rnd}")
            bad_s = [f for f, (s, g) in res.items() if s < PASS]
            bad_g = [f for f, (s, g) in res.items() if g < PASS]
            if not bad_s and not bad_g:
                self.log(f"recheck after {after}: all {len(done)} lessons OK")
                return brain
            self.log(f"recheck after {after} round {rnd}: broken sampled {bad_s or '-'}; broken greedy {bad_g or '-'}")
            if self.trial:
                return brain
            if bad_s:
                for f in bad_s:
                    brain, _ = self.lesson(f"{self.prefix}_fix_{after}_{Path(f).stem}_r{rnd}", f, REPAIR_STEPS,
                                           self.flags[f], brain, done)
            else:
                brain = self.consolidate(f"{self.prefix}_cons_{after}_r{rnd}", bad_g[0], brain, done)
        self.log(f"!!! recheck after {after}: still broken after {REPAIR_ROUNDS} rounds; going on")
        return brain

    # ---- the course
    def run(self) -> None:
        self.header()
        brain: Path | None = None
        done: list[str] = []
        milestones = {}
        for i, (file, steps, flags) in enumerate(self.course, 1):
            stem = Path(file).stem
            before = self.total()
            brain, ok = self.lesson(f"{self.prefix}_{i:02d}_{stem}", file, steps, flags, brain, done)
            lesson_steps = self.total() - before
            if ok or self.trial:
                for prefix, level in PIECES.items():
                    if file.startswith(prefix) or file == level:  # a piece replaces earlier pieces of its level
                        done = [f for f in done if not f.startswith(prefix)]
                done.append(file)
            else:
                self.log(f"!!! {file} did not pass after {MAX_TRIES} tries; going on without it")
            brain = self.repair(brain, done, stem)
            row = {"lesson": i, "file": file, "passed": ok, "steps_lesson": lesson_steps,
                   "steps_with_repairs": self.total() - before, "total_steps": self.total()}
            self.rows.append(row)
            self.write_summary()
            if ok and file in ("01.txt", "02.txt"):
                milestones[file] = self.total()
                self.log(f"*** {file} PASSED: total training steps so far {self.total():,}")
        final = PROJECT / "checkpoints" / f"FINAL_{self.prefix}"
        final.mkdir(parents=True, exist_ok=True)
        shutil.copy2(brain, final / "latest.pt")
        self.log(f"final network copied to {(final / 'latest.pt').relative_to(PROJECT) if (final / 'latest.pt').is_relative_to(PROJECT) else final / 'latest.pt'}")
        self.final_test(final / "latest.pt", milestones)
        self.log("=== course done ===")

    def write_summary(self) -> None:
        with open(self.summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)

    def final_test(self, brain: Path, milestones: dict[str, int]) -> None:
        """FINAL_GAMES games from the real start on each level, sampled and greedy (as train.py --test,
        without its shortest-solution search, which takes very long on level 2)."""
        import torch

        from marl.ppo import PPOConfig, build, evaluate, load_weights, pick_device
        ck = torch.load(brain, map_location="cpu", weights_only=False)
        dev = pick_device("auto")
        with open(self.summary_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([])
            w.writerow(["final test", "level", "mode", "win_rate", "steps_per_won_game", "death_rate",
                        "total_steps_until_passed"])
            for lv in ("01.txt", "02.txt"):
                cfg = PPOConfig(**{**ck["config"], "level_file": lv, "rehearse": "", "box_shaping": 0.0})
                level, _, pol = build(cfg, dev, 1)
                load_weights(pol, ck, cfg, pol.static)
                pol.eval()
                torch.manual_seed(0)
                for greedy in (False, True):
                    ev = evaluate(pol, level, cfg, dev, FINAL_GAMES, greedy=greedy)
                    mode = "greedy" if greedy else "sampled"
                    self.log(f"FINAL TEST {lv} {mode}: win {ev['win_rate']:.1%}, won games take "
                             f"{ev['win_len']:.0f} steps, died {ev['death_rate']:.1%}")
                    w.writerow(["final test", lv, mode, round(ev["win_rate"], 4), round(ev["win_len"], 1),
                                round(ev["death_rate"], 4), milestones.get(lv, "not passed")])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["shared", "ippo", "mappo"], required=True)
    p.add_argument("--tag", default="", help="a name for a separate course (its own runs, log and state)")
    p.add_argument("--seed", type=int, default=1,
                   help="training seed for every run of the course (default 1, as in E1). Another seed needs its "
                        "own --tag; without one, the tag becomes s<seed> (runs c_s2_<algo>_*, log course_s2_<algo>.log)")
    p.add_argument("--lr", type=float, default=None,
                   help="learning rate for every lesson run (consolidation keeps its own); default: train.py's. "
                        "Needs its own --tag (E2 follow-up: --seed 2 --lr 6e-4 --tag _s2_lr6e4)")
    p.add_argument("--no-view", action="store_true", help="no live window")
    p.add_argument("--trial", action="store_true",
                   help="short check: the first 2 lessons at 2%% of their steps, one try, one recheck")
    a = p.parse_args()
    if a.trial:
        Course(a.algo, a.tag or "trial", not a.no_view, 0.02, 2, True, a.seed, a.lr).run()
    else:
        tag = a.tag or (f"_s{a.seed}" if a.seed != 1 else "")
        Course(a.algo, tag, not a.no_view, 1.0, 0, False, a.seed, a.lr).run()


if __name__ == "__main__":
    main()
