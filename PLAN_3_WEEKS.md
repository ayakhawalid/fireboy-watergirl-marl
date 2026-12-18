# Project Plan for December (1 – 31 December 2026)

**Team:** Boshra, Aya, Firas, Mohamed
**Course:** Reinforcement Learning, University of Haifa (Prof. Teddy Lazebnik)
**Final submission:** Thursday 31 December 2026 (report, code, presentation). Decided on 8 Dec.
**Work split again on 13 Dec**, after the training finished: see "Re-split" below.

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
| T23 ✅ done | **JCS** | **One course script** for the whole course, from lesson 1 to level 2, starting from an untrained network (no start checkpoint). It takes `--algo shared/ippo/mappo`, has no hard-coded folder path (now `c:/Users/lovel/...` in `tools/autopilot_backup/autopilot.py`), keeps the recheck/repair rules, and writes the git commit and all settings at the top of its log. It also **counts training steps for sample efficiency** (see below) | A short trial run starts correctly for all three methods. Done 8 Dec: `tools/course.py` (trials passed for all three; IPPO made ~4x faster, see `marl/model.py`) | 9 Dec |
| T24 ✅ done | **JCS** | **IPPO**: the full course with the T23 script | Final test done (see below). Done 10 Dec: all 51 lessons passed; level 1 after 181.5M steps, level 2 after 221.3M; final test 100%/100% (level 1) and 99%/100% (level 2), sampled/greedy | 9–11 Dec |
| T25 ✅ done | **JCS** | **MAPPO**: the full course with the T23 script | Final test done (see below). Done 11 Dec: all 51 lessons passed; level 1 after 159.9M steps, level 2 after 178.4M (IPPO: 181.5M / 221.3M); final test 98%/100% (level 1) and 95%/100% (level 2), sampled/greedy; 4 retries, 35 repair runs (IPPO: 7, 52) | 11–13 Dec |
| T26 ✅ done | **JCS** | **Shared PPO again**, with the T23 script. It runs **last**: if time runs out, we use the existing run and write in the report that it was trained with an earlier version of the course | Final test done. Done 12 Dec: level 1 after 161.6M steps, level 2 after 331.6M (MAPPO 159.9M / 178.4M, IPPO 181.5M / 221.3M); final test 100%/100% (level 1) and 99%/100% (level 2), sampled/greedy; 12 retries, 55 repair runs; 2 lessons not passed after 3 tries (`tutl2c_block`, `tutl2d_stairs`) | 13–15 Dec |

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

## Re-split (13 Dec): who does what until 31 Dec

The training of the three methods is finished (T23–T26), so the remaining work is split again.
**This section replaces the old week tables and the old report split.** Task numbers are unchanged;
T27–T31 are new. JCS = Mohamed.

| Person | Load | Main responsibility |
|---|---|---|
| **Mohamed** | heaviest | Physics version, every training run on the GPU PC, the programming part of Aya's tasks, E3, E4, code and reproducibility, half of the report |
| **Aya** | 11 days, 3 hours per day | Experiment design and analysis (E1, E2, E6), behaviour analysis, half of the report and its final edit |
| **Boshra** | light, Fri–Sat only | Solo level, related work |
| **Firas** | light, Fri–Sat only | Plot script, final figures, captions and setup table |

**Working in parallel:** Aya works 3 hours per day, so Mohamed does the programming part of Aya's tasks
at the same time. Aya's tasks and due dates stay the same. Aya's laptop is too slow to train, so all
training runs on Mohamed's GPU PC. Watching finished networks works on the laptop with `--device cpu`.

### Already done

| Task | What |
|---|---|
| T01–T04 | Grid version, game changes, level editor and solver, training code |
| T06 | First real training on level 1 |
| T08 (b) | Tutorial lessons (grew into the 51-lesson course) |
| T14 (grid part) | `tools/record_video.py`; videos of all three final networks in `videos/FINAL_c_<algo>/` |
| T23–T26 | Course script, and the full course for IPPO, MAPPO and shared PPO. All numbers: `results/RESULTS.md` |

### Open tasks

Sorted by due date, so the task numbers are not in order.

| Task | Owner | What | Done when | Due |
|---|---|---|---|---|
| T27 ✅ done | **Mohamed** | **Share the results.** Commit and push the open changes by hand (`tools/course.py`, `marl/model.py`, `results/`, videos). Send a zip with what git ignores: the `FINAL_c_*` checkpoints and `runs/c_*/log.csv` (about 8 MB of logs) | Aya and Firas can open everything on their own PCs. Done 14 Dec: code, results and videos are on GitHub; zip sent with the 3 final networks and 315 training logs (37 MB) | Mon 14 Dec, morning |
| T07 ✅ done | **Aya + Mohamed** | Experiment tools: one config file per experiment (`experiments/configs/*.yaml`) and `experiments/run.py`, which starts `train.py` with those settings for each seed, then tests each network and writes one results CSV. Aya writes the settings files, Mohamed writes the script | One command trains and tests a config. Done 14 Dec: `python experiments/run.py e3` (trial passed for all 4 E3 variants; the 12 E3 runs started the same evening) | Mon 14 Dec |
| T05 | **Mohamed** | Physics RL environment: a wrapper around `fbwg/world.py` with the same interface as the grid game. Tile-sized macro-actions first, then small steps (keys held 8 ticks). Several copies in parallel on the CPU | A random agent plays 1,000 episodes without errors; speed measured | Thu 17 Dec |
| T09 ✅ done | **Firas** | Plot script: turns `runs/*/log.csv` into learning curves (mean ± std when there are several seeds) | `python plot.py runs/<names>` saves a figure. Done: `python plot.py "runs/e3_*" --out e3` gives mean ± std over seeds, `python plot.py --e1` the three E1 figures; checked on all 315 course logs (mean ± std only on made-up logs so far) | Fri 18 – Sat 19 Dec |
| T08 (a) ✅ done | **Boshra** | A "solo" version of level 1 that each hero can finish alone (for E6), made in the level editor | F7 in the editor shows it is solvable, and someone has finished it with each hero alone | Fri 18 – Sat 19 Dec |
| T11 | **Aya** | **E1:** shared PPO vs IPPO vs MAPPO. The runs exist (T24–T26, one seed); what is left is the table, learning curves, steps-per-lesson figure and text | E1 section of the report written | Sun 20 Dec |
| T29 | **Mohamed** | Check with the solver whether level 2 can be finished without its last 2 buttons (MAPPO and shared PPO seem to skip them). Do not change the level: the results were made on it | A clear yes or no in `results/RESULTS.md` | Sun 20 Dec |
| T13 | **Mohamed** | **E3:** reward shaping and curriculum ablation (4 variants, 3 seeds) | E3 table and plot | Sun 20 Dec |
| T15 | **Aya + Mohamed** | Heatmaps: where each hero spends time and where it dies, drawn over the level. Mohamed writes the script that plays 256 games per network and records positions, deaths and button presses; Aya makes the heatmaps and tables from it | One heatmap per method for level 1 and level 2 | Mon 21 Dec |
| T10 | **Mohamed** | First physics training with the PPO code: an easy level, then level 1 | Win rate > 0 **or** a clear explanation of why not | Tue 22 Dec |
| T17 | **Aya** | **E2:** hyperparameter search, same budget for every method. Aya chooses the settings and writes it up; Mohamed runs it and makes the plot | E2 table; sensitivity plot for learning rate and entropy | Wed 23 Dec |
| T12 | **Aya** | **E6:** solo vs cooperative level with all 3 methods. Behaviour analysis: who presses which button, for how long, and how often a button is skipped (from the T15 recordings) | E6 table; behaviour table over 256 games per method | Wed 23 Dec |
| T28 | **Mohamed** | Run the GPU queue (below) and give Aya the results after each block | All planned runs finished and shared | Sat 26 Dec |
| T16 | **Mohamed** | **E4:** physics vs grid on the same level. Also try a grid-trained network on the physics version through macro-actions | E4 table and plot, or the explanation from T10 | Sat 26 Dec |
| T30 | **Mohamed** | **Second seed for E1** (only if chosen at the 22 Dec decision). Needs a `--seed` option in `tools/course.py`, because all runs so far use the default seed | Second seed added to the E1 table | Sat 26 Dec |
| T18 | **Firas** | Final figures from the finished runs, same style everywhere, in `report/figures/`. Figures for results that arrive later (E4 or the second seed) are made by Mohamed with the same script | All figures on Aya's list exist | Fri 25 – Sat 26 Dec |
| T19 | **Free for all** | Slides for the 15-minute presentation, with the demo videos. One shared file with no fixed owner: anyone can add or improve slides at any time. Leave a marked space for results that are not in yet; Mohamed and Aya fill it in | Slides ready for the rehearsal | Sat 26 Dec |
| T21 | **Everyone** | Rehearsal of the presentation, on a Saturday so that everyone can join | One full rehearsal, timed | Sat 26 Dec, evening |
| T31 | **Mohamed** | Code clean-up: README with one command per result, exact package versions, no personal folder paths | Someone else can follow the README on their PC | Mon 28 Dec |
| T20 | **Everyone** | Report (8–20 pages), split below. Boshra and Firas finish their parts on their weekends; Aya and Mohamed put it together | Full draft Sun 27 Dec, final text Wed 30 Dec | Wed 30 Dec |
| T22 | **Mohamed + Aya** | Final check: tests pass, numbers in the report match the CSV files, networks attached to a GitHub release; submit | Submitted | Wed 30 Dec (deadline Thu 31 Dec) |

### Aya: day by day

11 working days of **3 hours each**: 3 days in the first week, then 4 and 4. The "In parallel" column
shows what the others do at the same time. A day can move within its week, except where someone is
waiting (marked **hand-off**).

**Week 1 (14–19 Dec): tools and E1, 3 days**

| Day | Aya (3 h) | In parallel | Finished at the end of the day |
|---|---|---|---|
| **Mon 14 Dec** | 1. Read `results/RESULTS.md` and watch the three final networks on both levels <br> 2. Write the settings file for E3 (T07) | **Mohamed:** shares the results in the morning (T27), writes `experiments/run.py` (T07) | T07 works. **Hand-off:** E3 settings; Mohamed starts E3 tonight |
| **Wed 16 Dec** | 1. Choose the 8 E2 settings: learning rate and entropy first, then clip range and rollout length <br> 2. Write the E2 settings files, the same 8 for all 3 methods <br> 3. Make the E1 table from `results/data/` | **Mohamed:** physics environment (T05); starts the E2 runs | **Hand-off:** E2 settings. E1 table done |
| **Thu 17 Dec** | 1. Figure: total steps per lesson for the 3 methods <br> 2. Write the E1 section (about 1.5 pages), and say clearly that it is one seed <br> 3. Write the E6 settings file, with the level name `01_solo.txt` | **Mohamed:** finishes T05 | E1 text written (learning curves follow on Sunday). **Hand-off:** E6 settings |

**Week 2 (20–26 Dec): analysis and first report text, 4 days**

| Day | Aya (3 h) | In parallel | Finished at the end of the day |
|---|---|---|---|
| **Sun 20 Dec** | 1. E2 search table <br> 2. Add the E1 learning curves with Firas's finished script (T09) | **Mohamed:** recording script for T15, E3 table and plot (T13), solver check (T29), starts the physics training (T10) | T11 done; E2 search table |
| **Mon 21 Dec** | 1. Make the heatmaps (T15) <br> 2. Behaviour table: MAPPO's long waits on buttons in levels 1 and 2, and who skips the last 2 buttons of level 2 | **Mohamed:** records all 3 networks on both levels in the morning; physics training (T10) | T15 done; behaviour table with real numbers |
| **Wed 23 Dec** | 1. E2 final table and E6 table <br> 2. Write the E2 and E6 sections (about 1 page each) | **Mohamed:** E2 sensitivity plot in the morning; T16 or T30; problem formulation | T12 and T17 done |
| **Thu 24 Dec** | 1. Write the methods section (about 2.5 pages); notes are in `PROJECT_PLAN.md` §4 <br> 2. Send Firas the list of figures, and put the main results where everyone can use them for the slides | **Mohamed:** first draft of the overview; training course section | Methods and overview drafted. **Hand-off:** figure list to Firas (starts on Friday), main results to everyone |

**Sat 26 Dec, evening:** rehearsal with everyone (T21), about 1 hour.

**Week 3 (27–31 Dec): finish the report, 4 days**

| Day | Aya (3 h) | In parallel | Finished at the end of the day |
|---|---|---|---|
| **Sun 27 Dec** | Write the discussion (what the differences mean, comparison with existing work) and the conclusion | **Mohamed:** puts everyone's sections into one document; limitations, reproducibility | **Full draft**, sent to everyone |
| **Mon 28 Dec** | Edit the first half of the report: same terms everywhere, no repeats | **Mohamed:** checks every number against the CSV files; last results into the slides; code clean-up (T31) | First half edited; slides final |
| **Tue 29 Dec** | Edit the second half and add Mohamed's comments | **Mohamed:** checks figures, captions, references, format and page count; GitHub release | Report text final except small fixes |
| **Wed 30 Dec** | Last read of the PDF, then submit together (T22) | **Mohamed:** runs the tests and follows the README from a fresh copy | **Submitted**; Thu 31 Dec is spare |

### Boshra and Firas: Fridays and Saturdays only

Both work only on Fridays and Saturdays, so each task gets one weekend (2 days). There are two
weekends before the deadline, and everything they own is finished by Sat 26 Dec.

| Weekend | Boshra | Firas |
|---|---|---|
| **Fri 18 – Sat 19 Dec** | **Friday:** the solo version of level 1, saved as `levels/01_solo.txt` (T08 a). Send it to Mohamed by Saturday evening at the latest, because training on it starts that night <br> **Saturday:** write real-world relevance and related work (about 1.5 pages; notes are in `PROJECT_PLAN.md` §1 and §11) | **Friday:** the plot script for one run (T09) <br> **Saturday:** several runs in one figure (mean ± std), then send it to Aya and Mohamed, who use it on Sunday |
| **Fri 25 – Sat 26 Dec** | **Friday and Saturday:** no fixed task; a good time to work on the shared slides (T19) <br> **Saturday evening:** rehearsal with everyone (T21) | **Friday:** final figures from Aya's list (T18) <br> **Saturday:** experimental setup table and figure captions <br> **Saturday evening:** rehearsal with everyone (T21) |

### Mohamed: week by week

| Dates | Own tasks | In parallel with Aya | Report and slides |
|---|---|---|---|
| **14–19 Dec** | T27 on Monday morning; T05 until Thursday; start E3, E2 and E6 from the queue | `experiments/run.py` on Monday (T07) | – |
| **20–26 Dec** | T13 and T29 on Sunday; T10 until Tuesday; the 22 Dec decision; then T16 or T30 | Recording script on Sunday, recordings on Monday (T15); E2 plot on Wednesday (T17) | Problem formulation, environments, training course, E3, E4; first draft of the overview |
| **27–31 Dec** | T31, GitHub release; no new runs | Number, figure and format checks while Aya edits | Full draft on Sunday; limitations, reproducibility; last results into the slides; T22 |

### GPU queue (one PC, one run at a time)

The times are estimates from the measured speeds (about 4,500 steps per second for shared PPO, 2,500 for
IPPO, 2,240 for MAPPO) and do not include start-up and tests.

| Order | Runs | Size | Time | When |
|---|---|---|---|---|
| 1 | **E3:** with/without shaping × with/without reverse curriculum, 3 seeds. Shared PPO (the fastest to train), lesson `tutl1a_bottom`, starting from the lesson 37 network | 12 runs × 10M steps | about 8 h | Mon 14 – Tue 15 Dec |
| 2 | **E2 search:** 8 settings × 3 methods × 2 seeds on `tut4_button`, each starting from that method's lesson 5 network | 48 runs × 4M steps | about 19 h | Wed 16 – Thu 17 Dec |
| 3 | **E2 final:** the best setting of each method, 3 seeds | 9 runs × 8M steps | about 7 h | Fri 18 Dec |
| 4 | **E6:** solo level and cooperative level 1 × 3 methods, all starting from the lesson 37 network, which has not seen level 1. The cooperative runs go first; the solo runs start when Boshra's level is ready | 6 runs × 20M steps | about 12 h | Sat 19 – Sun 20 Dec |
| 5 | **Physics training** (T10) | until the decision | about 2 days | Sun 20 – Tue 22 Dec |
| 6 | **T16 or T30**, see the decision below | – | up to 3.5 days | Wed 23 – Sat 26 Dec |

Run 3 starts as soon as run 2 ends, so the rule for choosing the best setting is fixed now: highest final win rate
(mean of the 2 seeds); if equal, the fewest steps. E2 does not change E1: the three courses keep the settings they were trained with.

**Decision on Tue 22 Dec (Mohamed and Aya, 15 minutes):** is the physics version learning?

- **Yes:** the GPU goes to E4 (T16), which becomes the second main result next to E1 on the grid.
- **No:** the GPU goes to the second seed for E1 (T30, about 3.5 days for all three methods).
  E4 is then written as "harder, and why".

**No new results after Sat 26 Dec.** What is not finished by then goes into "future work".
If time gets short, drop in this order: T30, the small-step physics actions, the E6 runs for IPPO.

**Dropped because of the time limit:** E5 (generalisation to new levels). It goes into "future work" in the report.

---

## Report sections and owners

| Section | Owner | Pages (about) | Draft due |
|---|---|---|---|
| Overview | Aya + Mohamed | 1 | 24 Dec |
| Real-world relevance, related work | Boshra | 1.5 | 19 Dec |
| Problem formulation (Markov game, observations, actions, reward) and environments (grid and physics) | Mohamed | 3 | 23 Dec |
| Methods (PPO, shared PPO, IPPO, MAPPO) and why we chose them | Aya | 2.5 | 24 Dec |
| Training course (lessons, rehearsal, repairs, reverse curriculum) | Mohamed | 1.5 | 24 Dec |
| Experimental setup table (steps, seeds, hardware), figure captions | Firas | 0.5 | 26 Dec |
| E1, E2, E6 and behaviour analysis | Aya | 4 | 20 Dec (E1), 23 Dec (the rest) |
| E3, E4 | Mohamed | 2 | 26 Dec |
| Discussion and conclusion | Aya | 1.5 | 27 Dec |
| Limitations, reproducibility | Mohamed | 1 | 27 Dec |
| Final edit of the whole report | Aya | – | 28–29 Dec |

---

## Lecturer updates

After each task is finished, a short email draft for Prof. Lazebnik is written to
`emails/` (one file per task, named after the task, for example `emails/T05_physics_env.md`).
**Drafts are never sent automatically.** A team member reads the draft, edits it, and
sends it by hand if the team wants to. See `CLAUDE.md` for the rule agents follow.

## Git

Agents in this repository cannot commit, push or open pull requests (blocked in
`.claude/settings.json`). People commit and push by hand, following `PROJECT_PLAN.md` §10.
