# 3-Week Plan (1 – 21 December 2026)

**Team:** Boshra, Aya, Firas, Mohamed
**Course:** Reinforcement Learning, University of Haifa (Prof. Teddy Lazebnik)
**Final submission:** Thursday 31 December 2026 (report, code, presentation). Decided on 8 Dec; the
dates in the week tables below were planned for 21 December and are now early targets.

This plan replaces the 7-week timeline in `PROJECT_PLAN.md` §6. Everything else in
`PROJECT_PLAN.md` (goal, formal definition, methods, experiments) still applies.

**Main target: the physics version. Backup: the grid version** (the lecturer
approved the grid version, so it is always a safe result).

---

## Decision (8 Dec): how we train the 3 methods for E1

**All training runs on JCS's PC, the same way shared PPO was trained.** That means the
same lessons, rehearsal, recheck and repair (90% rule), reverse curriculum on the big
levels, and level 1 in pieces.

**Why on one PC:** it is the only team computer with an NVIDIA GPU. On Aya's laptop
(Intel graphics only) a test run reached about 180 steps per second on the CPU, against
about 4,200 on the GPU. That is about 23 times slower: a 2-day run would take about 6 weeks.

**Fair comparison rule:** all three methods go through **the same final course, with the
same code (same git commit) and the same settings**. Only `--algo` differs. This includes the
lesson order, step limits, number of repair rounds and reward settings. No method gets extra
tuning or extra repairs. If a method still fails, that is a result for the report.

The existing shared PPO run does **not** count as the same course. It changed while it
ran: lessons were added, bugs were fixed, and platforms were allowed to move through walls
for level 2.

| Task | Owner | What | Done when | Target |
|---|---|---|---|---|
| T23 | **JCS** | **One course script** for the whole course, from lesson 1 to level 2, starting from an untrained network (no start checkpoint). It takes `--algo shared/ippo/mappo`, has no hard-coded folder path (now `c:/Users/lovel/...` in `tools/autopilot_backup/autopilot.py`), keeps the recheck/repair rules, and writes the git commit and all settings at the top of its log. It also **counts training steps for sample efficiency** (see below) | A short trial run starts correctly for all three methods | 9 Dec |
| T24 | **JCS** | **IPPO**: the full course with the T23 script | Final test done (see below) | 9–11 Dec |
| T25 | **JCS** | **MAPPO**: the full course with the T23 script | Final test done | 11–13 Dec |
| T26 | **JCS** | **Shared PPO again**, with the T23 script. It runs **last**: if time runs out, we use the existing run and write in the report that it was trained with an earlier version of the course | Final test done | 13–15 Dec |

IPPO and MAPPO have two networks, so they may be slower. Expect the dates to slip by 1–2 days.

**For every method:**
- **Final test:** `python train.py --test <checkpoint> --level-file 01.txt --eval-games 256`, and
  the same for `02.txt`. Games start from the real start; report sampled and greedy win rate,
  steps per won game and death rate.
- **Sample efficiency** (a metric promised to the lecturer: how much training a method needs). The T23
  script keeps a running total of training steps over **every** run of the course, including repairs
  and consolidations. In one summary file per method (for example `runs/course_<algo>_summary.csv`), it
  writes one line per lesson or level: name, steps used for it (repairs included), running total
  so far, and whether it passed. The key numbers for the report are **total steps until level 1 is
  passed** and **total steps until level 2 is passed**.
- **Keep** `runs/*/log.csv` of every lesson (for the learning curves) and the final checkpoints.
- **Share** the final checkpoints with the team (zip or GitHub release), for the demo videos.

**Keep the old shared PPO run** (`BEST_level1_consolidated`, `BEST_level2_consolidated`). With T26
it gives two shared PPO runs, which shows how much results vary between runs. Each method is
otherwise trained once (one seed); that goes into the report's limitations.

**Report (honesty):** the reverse curriculum starts training games at points along the solver's
route. The report must say this, and that every final test starts from the real start with no help.

---

## Where we start (already done, 30 Nov – 1 Dec)

| Task | What | Status |
|---|---|---|
| T01 | Grid version of the game, many copies at once on the GPU (`fbwg/grid.py`), 14 tests | ✅ done |
| T02 | Game changes in both versions: held buttons (work only while a hero stands on them), boxes tip over edges and roll one tile, jump = 3.5 tiles, platforms move 3 tiles | ✅ done |
| T03 | Level editor (in the game menu) and a solver that checks a level can be finished; **level 1 is now truly cooperative**: the solver shows neither hero can finish alone, and both together can (248 grid steps) | ✅ done |
| T04 | First training code: shared PPO, IPPO and MAPPO on the grid version, with a live training window (`train.py`) | ✅ done |

---

## Week 1 (1 – 7 Dec): environments and first learning

| Task | Owner | What | Done when |
|---|---|---|---|
| T05 | **Mohamed** | Physics RL environment: a wrapper around `fbwg/world.py` with the same interface as the grid game (`reset`, `step`, observations, team reward). Two action modes: small steps (keys held 8 ticks) and tile-sized macro-actions (walk one tile, jump). Several copies in parallel on the CPU | A random agent plays 1,000 physics episodes without errors; speed measured (steps per second) |
| T06 ✅ done | **Aya** | First real training on the grid: shared PPO on level 1 for about 1 hour; tune the reward shaping until the win rate goes above 0 | Learning curve goes up; first wins on the grid |
| T07 | **Aya** | Experiment tools: config files (`experiments/configs/*.yaml`), a run script with fixed seeds, an evaluation script (100 greedy episodes: success rate, return, length, deaths) | One command trains and evaluates a config |
| T08 | **Boshra** | Levels in the level editor: (a) a "solo" version of level 1 that each hero can finish alone (for E6); (b) **tutorial lessons**, one game skill each, same 25×29 size as level 1 (see the list below). Check every level with F7 in the editor or `python -m fbwg.solver` | Solo level + 6 lessons saved; solver confirms solo = one hero can finish, each lesson = solvable |

**Tutorial lessons (T08 b).** Train them in order, each lesson starting from the previous lesson's network
(`python train.py --level-file tut2_jumps.txt --init-from checkpoints/<lesson 1 run>/latest.pt`), then level 1:

| File | Skill |
|---|---|
| `tut1_walk.txt` | Walk to your own door (flat floor, nothing else) |
| `tut2_jumps.txt` | Jump over gaps and climb ledges of 1–3 tiles |
| `tut3_fires.txt` | Walk through your own fire colour, jump over the other colour and over green |
| `tut4_button.txt` | Hold a button so your partner can pass |
| `tut5_lever.txt` | Pull a lever to move a platform |
| `tut6_elevator.txt` | The elevator handoff: one holds the button, the other rides, then the other way round |

This complements the reverse curriculum on level 1 (which teaches that level's route): the lessons teach
skills that should carry over to new levels, which E6 and the report can test.
| T09 | **Firas** | Plot script: turns `runs/*/log.csv` from several seeds into learning-curve figures (mean ± std) | `python plot.py runs/<names>` saves a figure |

**End of week 1 check (Sun 7 Dec):** physics environment runs; at least one method wins sometimes on the grid.

---

## Week 2 (8 – 14 Dec): main experiments

| Task | Owner | What | Done when |
|---|---|---|---|
| T10 | **Mohamed** | First physics training with the PPO code (macro-actions first, then small steps) on the easy level, then on level 1 | Win rate > 0 on the physics version **or** a clear explanation of why not |
| T11 | **Aya** | **E1:** shared PPO vs IPPO vs MAPPO on cooperative level 1, 3 seeds each, same number of steps | E1 table and learning-curve plot |
| T12 | **Aya** | **E6:** solo level vs cooperative level with all 3 methods; behaviour analysis (who presses which button, where heroes die) | E6 table and short analysis |
| T13 | **Mohamed** | **E3:** reward shaping and curriculum ablation (sparse vs shaped; with vs without the easy level first), best method from E1 | E3 table and plot |
| T14 | **Firas** | Video recording: a script that saves an episode of a trained agent as a video (grid and physics) | Videos of the E1 agents saved |
| T15 | **Boshra** | Heatmaps: from evaluation episodes, draw where each hero spends time and where it dies, on top of the level picture | One heatmap per method for E1 |

**Decision on Thu 11 Dec (whole team, 15 minutes):** is the physics version learning?
- **Yes:** E1 is repeated on physics in week 3 (main result), grid stays as comparison.
- **No:** grid is the main result (approved by the lecturer); physics is reported in E4 as "harder, and why".

---

## Week 3 (15 – 21 Dec): comparison, tuning, report

| Task | Owner | What | Done when |
|---|---|---|---|
| T16 | **Mohamed** | **E4:** physics vs grid on the same level with the best method (and, if time allows, a grid-trained agent playing the physics version through macro-actions) | E4 table and plot |
| T17 | **Aya** | **E2:** small hyperparameter search (about 8 settings per method, short runs, 2 seeds), then the best setting with 3 seeds; same budget for every method | E2 table, sensitivity plot for learning rate and entropy |
| T18 | **Firas** | Final figures for the report from the finished runs (with T09's script), saved in `report/figures/` | All figures listed in the report exist |
| T19 | **Boshra** | Presentation slides (15 min) from the report outline, with the demo videos from T14 | Slides ready for the rehearsal |
| T20 | **Everyone** | Report (8–20 pages): sections as below (15–19 Dec); Aya edits the whole text | Full draft on Fri 19 Dec |
| T21 | **Everyone** | Rehearsal of the presentation on Sat 20 Dec | One rehearsal done |
| T22 | **Mohamed + Aya** | Final check: tests pass, results reproducible from configs, models attached to a GitHub release; submit | Submitted on Sun 21 Dec |

**Dropped because of the time limit:** E5 (generalisation to new levels). It goes into "future work" in the report.

---

## Report sections and owners

| Section | Owner |
|---|---|
| Overview, methods (PPO, IPPO, shared PPO, MAPPO), E1, E2, E6, discussion, conclusion; final edit of the whole report | Aya |
| Problem formulation (Markov game, observations, actions, reward), environments (physics and grid), E3, E4, reproducibility | Mohamed |
| Real-world relevance, related work | Boshra |
| Figure captions, the "experimental setup" table (steps, seeds, hardware) | Firas |

---

## Lecturer updates

After each task is finished, a short email draft for Prof. Lazebnik is written to
`emails/` (one file per task, named after the task, for example `emails/T05_physics_env.md`).
**Drafts are never sent automatically.** A team member reads the draft, edits it, and
sends it by hand if the team wants to. See `CLAUDE.md` for the rule agents follow.

## Git

Agents in this repository cannot commit, push or open pull requests (blocked in
`.claude/settings.json`). People commit and push by hand, following `PROJECT_PLAN.md` §10.
