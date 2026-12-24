# Plan until submission (20 – 26 December 2026)

**Team:** Boshra, Aya, Firas, Mohamed · **Course:** Reinforcement Learning, University of Haifa
(Prof. Teddy Lazebnik) · **Submit: Sat 26 Dec** (deadline Thu 31 Dec, so 27–31 Dec are spare): report
(8–20 pages), code, presentation.

**Where we are (Sun 20 Dec):** all grid experiments are done, including both E6 seeds; the GPU is free. Every report section has a draft except E4 and the conclusion, and
the drafts are cut to fit 20 pages (`python tools/build_report.py` builds `report/report_draft.md`
and counts the words). The physics version is **low priority**: the grid results are the main results.
All numbers: `results/RESULTS.md`.

**Who works when:** Aya 3 hours a day; Boshra and Firas Fri 25 and Sat 26 Dec only; Mohamed every day.
Everyone works with an AI agent.

---

## Day by day

| Day | Mohamed | Aya (3 h) | Boshra and Firas | End of the day |
|---|---|---|---|---|
| **Sun 20 Dec** | – | – | – | Report cut to about 20 pages ✅ |
| **Mon 21 Dec** | ✅ E6 with both seeds: table, figure, section (T12b). ✅ Connect training to the physics version (T10: `train_physics.py`, `tools/physics_queue.py`) | Read the whole cut report draft; mark what is wrong or unclear | – | E6 final; physics training ready for the laptop |
| **Tue 22 Dec** | Review your own sections: problem formulation, training course, E3, reproducibility | Review E1, E2, E6, behaviour, discussion; write the conclusion | – | Every section reviewed by its owner |
| **Wed 23 Dec** | Put the sections into one document; check every number against the CSV files | Edit the whole report: same terms everywhere, no repeats | – | **Full draft**, sent to everyone |
| **Thu 24 Dec** | E4 section or second E1 seed into the report (from the GPU queue); GitHub release with the networks and `runs.zip` | ✅ Last edit with Mohamed's results (both E1 seeds and E4; the text fits 20 pages); ✅ the main results for the slides: the slides are updated in `slides/slides_draft.pptx` (what changed and what is still open: `slides/slide_changes_24_dec.md`) | – | Report text final except small fixes |
| **Fri 25 Dec** | **Fact-check the whole report on his PC (T33, see below)**; help with the slides and the demo clips | **Slides with Boshra in a Zoom meeting** (T19) | **Boshra:** slides (T19), together with Aya in a Zoom meeting: work on `slides/slides_draft.pptx` (updated 24 Dec with both E1 seeds, E6 and E4), not on older copies; the open points are at the end of `slides/slide_changes_24_dec.md`; one person edits and pushes the .pptx at a time. Review related work, methods, limitations. **Firas:** final figures and captions (T18); follow the README on a fresh copy of the repository (T31) | Slides done. **Rehearsal in the evening, everyone (T21)** |
| **Sat 26 Dec** | Final check: tests pass, numbers match, PDF and page count (T22) | Last read of the PDF | **Boshra:** fixes from the rehearsal. **Firas:** fixes from the README test | Repository sorted and clean (T32, see the end of this plan). **Submitted** |

---

## GPU queue

One GPU (JCS's PC), one run at a time. Runs on their own; Mohamed starts each one. **Last results at noon
Thu 24 Dec**: a run that cannot finish by then is not started, and what is missing goes to "future work".

| # | Run | Uses | When | Status |
|---|---|---|---|---|
| 1 | **E6 seed 2** (6 runs × 20M steps): `python experiments/run.py e6` | GPU + 1 CPU core | Sun 20, 12:52 – Sun 20, evening | ✅ done |
| 2 | **Physics training + E4** (T10, T16), on the **laptop** (CPU): zero-shot test of the 3 grid networks, `tut1_walk` from scratch, then each grid network trained further on physics level 1. `python -u tools/physics_queue.py --workers 3`; setup: `PHYSICS_LAPTOP.md` | laptop CPU | Mon 21 Dec 18:24 – Wed 23 Dec 13:38 (2 h 40 min lost to standby) | ✅ done. 128 test games each: zero-shot 0% wins for all 3 methods (sampled: 98–100% die); `tut1_walk` from scratch 100% in 2M steps; level 1 after 10M physics steps 0% wins and 0% deaths for all 3 (they collect 2 gems, then wait). Results: `results/data/physics_results.csv` |
| 2b | **E4 extra on the laptop** (after #2; `tools/laptop_autopilot.ps1` runs it): the 3 grid networks on 12 lessons, grid vs physics, no training (`tools/physics_lesson_tests.py`); then E3's grid setup ("shaped, no curriculum", `tutl1a_bottom`) repeated on physics for all 3 methods, 3.5M steps each, then shared PPO on physics `tut6_elevator`, 3M steps (`tools/physics_extra_queue.py`; skips any run that cannot end by Thu 11:00) | laptop CPU | Wed 23 Dec 13:39 – Thu 24 Dec 06:46 | ✅ done. Lesson tests (`results/data/physics_lesson_tests.csv`): walk, jumps, gems carry over 100%; elevator 0% on physics for all 3 (100% on the grid); hole climb, fires, button only partly. Training (`results/data/physics_results.csv`, 128 test games): `tutl1a_bottom` 100% wins (sampled and greedy) for all 3 methods, 90% after 25k–29k steps; `tut6_elevator` (shared) 100% after 45k steps. Not the same as E3's 2.2M: these networks already knew the lessons on the grid, so this measures how fast grid skills adapt to physics |
| 3 | **Second E1 seed** for all 3 methods (T30): `python -u tools/course.py --algo <method> --seed 2 --no-view` (the `--seed` option is ready). | GPU | about 3.4 days (82 h in E1: shared 26 h, MAPPO 25 h, IPPO 31.5 h), started Sun 20 Dec 23:35, order shared → MAPPO → IPPO; paused 00:17–01:57 Mon 21; ended Wed 23 Dec 22:39. Whole course: shared 164.3M, MAPPO 146.6M, IPPO 298.6M steps (IPPO skipped tutl2d_stairs, passed level 2 on try 3). Logs: `runs/course_s2_<method>.log` | ✅ done |

---

## Report sections

About 8,000 words of text plus figures and tables = 20 pages. Every draft is in `report/sections/`.

| Section | Owner | Words | Status |
|---|---|---|---|
| Overview | Aya + Mohamed | 400 | draft, cut |
| Related work | Boshra | 550 | draft, cut |
| Problem formulation and environments | Mohamed | 800 | draft, cut |
| Methods | Boshra | 600 | draft, cut |
| Training course | Mohamed | 500 | draft, cut |
| Setup table | Firas | table | draft |
| E1 (method comparison) | Aya | 800 | draft, cut |
| E2 (settings), E3 (shaping and curriculum) | Aya, Mohamed | 1,100 | drafts, cut |
| E6 (solo vs cooperative) and behaviour | Aya | 1,000 | drafts; E6 has both seeds |
| E4 (physics) | Mohamed | 400 | draft by an agent (24 Dec); table and figure: `python tools/e4_report.py` |
| Discussion and conclusion | Aya | 800 | discussion drafted; conclusion Tue 22 Dec |
| Limitations, reproducibility | Boshra, Mohamed | 650 | drafts, cut |

---

## Fact-check the report on Mohamed's PC (T33)

On 24 Dec, Aya's reading found several sentences that did not match the code or the data. They are fixed, but
there may be more. Mohamed's PC has all the runs, networks and logs, and the faster GPU, so he checks the whole
report there on Fri 25 Dec, before the final check (T22).

Found on 24 Dec (all fixed):

- "Up to 3 tries, each with 1.5 times the steps": the tries get 1, 1.5 and 2 times the steps
  (`lesson()` in `tools/course.py`).
- "E4 trains with E1's PPO settings": E4 used 64 games × 64 steps per update and minibatches of 1,024
  (`PHYS_DEFAULTS` in `train_physics.py`).
- "The E1 curves rise once the reverse curriculum reaches the real start": in 5 of 6 runs they rise before it
  does (`win_rate_full` and `curriculum` in `runs/c_*/log.csv`).
- After E4 moved before E6, one figure reference kept its old number.

How to check:

- **Every number and every claim about how the code works:** go section by section through
  `report/report_draft.pdf` and find each one's source: `results/data/`, `runs/*/log.csv`, `experiments/configs/`
  or the code (`tools/course.py`, `marl/`, `fbwg/`, `train_physics.py`).
- **Run again what makes the tables and figures**, and compare with the report: for example `python plot.py --e1`,
  `python tools/e4_report.py`, `python tools/e6_report.py`, `python tools/count_gems.py`, and the final tests of
  both E1 seeds (`python train.py --test checkpoints/FINAL_c_<algo>/latest.pt --level-file 01.txt --eval-games 256`,
  also `02.txt` and the seed 2 networks). Table 12 (Section 10) lists the other commands.
- **Fix wrong sentences in `report/sections/`** and keep the main text within 20 pages
  (`python tools/build_report.py`, then `python tools/report_pdf.py`). Questions that need a person go to
  `HUMAN_INPUT.md`.
- **Pull first, and tell the team which sections you edit**, so nobody edits the same file.

---

## Last task: sort and clean the repository (T32)

The repository has many files and folders scattered around. Do this before the final check (T22), because moving
files can break the README commands, the tests and the report build. Who does it: to decide.

- **The root folder** has 20 files. Keep there only what a reader needs first: `README.md`, the requirements, the
  programs people run (`play.py`, `play_grid.py`, `play_windows.bat`, `edit.py`, `train.py`, `train_physics.py`,
  `plot.py`), `CLAUDE.md`, `.gitignore` and the licence. Move the team's planning files (`PROJECT_PLAN.md`,
  `PLAN_3_WEEKS.md`, `HANDOFF.md`, `HUMAN_INPUT.md`, `PHYSICS_LAPTOP.md`, `December_Plan.pdf`, `final_project.pdf`)
  into one folder, for example `docs/`.
- **`tools/`** has 31 files. Keep the tools the README and the report use; delete one-off scripts and logs that
  nobody needs (for example `tools/autopilot2.log`), or move them to `tools/old/`.
- **Before moving or deleting a file**, search for its name (`git grep -n <name>`) and update every place that
  uses it: the README, `CLAUDE.md`, `.claude/` (settings and hook), `tools/build_report.py`, the report sections.
- **Use `git mv`** to move files, so git keeps their history.
- **After the clean-up**, run `python tests/test_world.py`, `python tests/test_grid.py`,
  `python tools/build_report.py`, `python tools/report_pdf.py` and the README's first commands. Then commit.

---

## Done

T01–T09, T11, T13, T15, T17, T23–T29 and E6 seed 1 (T12). What each one produced: `results/RESULTS.md`
and `README.md`. Highlights:

- **E1:** all three methods finish the 51-lesson course; MAPPO needs the fewest steps (178M), shared PPO the
  most (332M); one seed each.
- **E2:** a learning rate of 6e-4 is best for all three methods (9 of 9 final runs at 100%).
- **E3:** without shaping and without the reverse curriculum, nothing is learned; either one alone is enough.
- **E6 (2 seeds, T12 + T12b):** only 1 of 6 runs learned cooperative level 1 in 20M steps (shared PPO, seed 2);
  shared PPO and MAPPO learned the solo version with both seeds; IPPO failed both levels.
- **Behaviour (T15):** shared PPO has fixed roles; shared PPO and MAPPO skip the unneeded buttons of level 2.
- **Physics (T05):** `fbwg/physenv.py` works with the grid networks unchanged; 257 steps/s on the CPU.

Agents cannot commit or push (`CLAUDE.md`). People commit and push by hand.
