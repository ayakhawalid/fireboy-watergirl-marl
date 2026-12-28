# Results: shared PPO vs IPPO vs MAPPO (grid version, full training course)

Written 12 Dec 2026, after the third method finished. This file sums up the method comparison
(plan tasks T23–T26) so that anyone on the team can pick it up later for the report or slides.

`runs/` is not in git (see `.gitignore`), so the data and logs are copied into this folder. The
networks are **not** in git either: `.gitignore` also skips `results/checkpoints/`, so share them by
zip or GitHub release (plan task T27).

| Path | What |
|---|---|
| `results/data/course_<algo>_summary.csv` | One line per lesson: passed or not, steps for the lesson, steps with its repairs, running total. At the bottom: the final test |
| `results/data/course_<algo>_runs.csv` | Every single training run (lessons, retries, repairs, consolidations) with its steps |
| `results/logs/course_<algo>.log` | The full course log: settings, every run, every test, host notes |
| `results/checkpoints/FINAL_c_<algo>/latest.pt` | The final network of each method (also in `checkpoints/FINAL_c_<algo>/`) |
| `results/data/e3_results.csv` | E3 (section 7): one line per run and test (win rate, steps per won game, deaths, steps to 90%) |
| `results/data/e3_curves/<run>.csv` | E3: the learning curve of each of the 12 runs (copy of `runs/<run>/log.csv`) |
| `results/logs/e3_queue.log` | E3: the log of the whole queue (`experiments/run.py e3`) |
| `videos/FINAL_c_<algo>/` | Level 1 and level 2 played by each final network (greedy), from `tools/record_video.py` |

To watch an agent live: `python tools/showcase.py checkpoints/FINAL_c_mappo/latest.pt --levels 01.txt,02.txt`
(add `--greedy` for greedy moves). To redo a final test:
`python train.py --test checkpoints/FINAL_c_mappo/latest.pt --level-file 01.txt --eval-games 256`.

---

## 1. Setup (the same for all three methods)

- **Game:** grid version (`fbwg/grid.py`), 4,096 games at once on one GTX 1660 (6 GB).
- **Script:** `tools/course.py --algo <shared|ippo|mappo>`, from an untrained network. Same code for
  all three (`course.py` id `5f3bb2d5a4`, same `marl/model.py`); only `--algo` differs.
  - The logged diff id differs per course (`f2d9785e3d`, `4e89b46f47`, `d94da73314`) only because
    `docs/PLAN_3_WEEKS.md` was edited between courses (noted in the shared log).
- **Course:** 51 lessons in a fixed order (tutorials, then level 1 = lesson 46, then level 2 pieces
  and level 2 = lesson 51). Level 1 and 2 use the reverse curriculum (games start at points along the
  solver's route); **every test starts from the real start**.
- **Rules:**
  - A lesson passes at ≥ 90% wins (sampled and greedy) and ≤ 2× the shortest route.
  - Up to 3 tries per lesson, with 1×, 1.5× and 2× the steps.
  - After each lesson, all earlier lessons are rechecked (64 games, 90% rule).
  - Broken lessons get repair runs (3,000,000 steps each, up to 3 rounds), then a consolidation run.
  - A lesson that fails 3 tries is skipped ("going on without it"); a lesson still broken after
    3 repair rounds is left as it is ("still broken ... going on").
- **Main settings:** `--envs 4096 --rollout 8 --shaping 0.02 --first-use-reward 0.5 --gem-reward 0.5
  --box-shaping 0.1 --rehearse-share 0.5`; consolidation `--rehearse-share 0.75 --ent-coef 0.003 --lr 0.0001`.
  Full settings for every lesson are at the top of each log.
- **Sample efficiency** = every training step, counted over every run (retries, repairs and
  consolidations included).
- **One seed per method.**

---

## 2. Main numbers

### Steps needed (sample efficiency)

The totals include the repairs and consolidation right after the level, so they are a little higher
than the "course total" printed in the level's own PASSED line.

| | MAPPO | IPPO | Shared PPO |
|---|---|---|---|
| Steps until level 1 passed | **159.9M** | 181.5M | 161.6M |
| Steps until level 2 passed | **178.4M** | 221.3M | 331.6M |
| Steps on level 1 itself (lesson 46, with repairs) | 22.8M (needed a 2nd try) | 8.7M | **4.9M** |
| Steps on level 2 itself (lesson 51, with repairs) | **4.2M** | 7.9M | 63.1M (needed 3 tries) |

### Final test (256 games from the real start)

| Level | Mode | | MAPPO | IPPO | Shared PPO |
|---|---|---|---|---|---|
| 1 | sampled | win | 98.4% | **100%** | **100%** |
| 1 | sampled | steps per won game | 194.7 | 182.5 | **175.3** |
| 1 | sampled | died | 0.4% | 0% | 0% |
| 1 | greedy | win | 100% | 100% | 100% |
| 1 | greedy | steps per won game | **302** | 181 | **172** |
| 2 | sampled | win | 95.3% | **99.2%** | **99.2%** |
| 2 | sampled | steps per won game | 187.6 | 162.2 | **145.2** |
| 2 | sampled | died | 4.7% | 0.8% | 0.8% |
| 2 | greedy | win | 100% | 100% | 100% |
| 2 | greedy | steps per won game | 161 | 143 | **141** |

- **Shortest route used by the pass rule:**
  - Level 1: 248 steps. The solver counts the two heroes walking one after the other, so the agents
    can beat it by moving at the same time.
  - Level 2: 111 steps.
- MAPPO's greedy level 1 game (302 steps) is far longer than the others' (172–181). This matches the
  long stall seen on the level 1 button (section 4).

### How the course went

| | MAPPO | IPPO | Shared PPO |
|---|---|---|---|
| Lessons passed | **51 / 51** | **51 / 51** | 49 / 51 |
| Extra tries (try 2 / try 3) | **4** | 7 | 12 |
| Repair runs (refresh + consolidation) | **35** (29 + 6) | 52 (41 + 11) | 55 (46 + 9) |
| Lessons left "still broken after 3 repair rounds" | **0** | 2 | 3 |
| Wall-clock time | 25.1 h | 31.5 h | 25.8 h (incl. a 34 min pause) |
| Speed (steps/s, roughly) | ~2,240 | ~2,500 | ~4,500 |

The wall-clock times include slowdowns when games were played on the PC, so they are not a fair speed
measure. The steps/s figures are the fair one: shared PPO is about 2× faster per step because it has
one network.

---

## 3. Differences in training, per method

### MAPPO (one shared actor + centralised critic)

- Fewest steps to both levels, fewest retries and repairs, and the only method that never left a
  lesson broken.
- Slow start: lesson 2 (`tut0b_two_floors`) took 15.3M steps and a 2nd try (the others: ~2.5M).
  It made this up later.
- **Level 1 was its hardest lesson:** it needed a 2nd try (22.8M steps).
- **Level 2 was easy for it:** its level 2 pieces cost only 1.9–4.9M each, and level 2 itself 4.2M.
- **Retries:** `tut0b_two_floors`, `tut4_button`, `tutb2_box_drop`, `01`.
- **Weakest final test:** 95% on level 2 sampled, with a 4.7% death rate (highest of the three).

### IPPO (two separate networks)

- Most steps to level 1 (181.5M), second to level 2 (221.3M). Strongest final test, together with
  shared PPO.
- Spent many steps on the level 1 pieces: `tutl1a_bottom` cost 16.2M and needed 3 tries.
- Spent many steps on the level 2 pieces too: `tutl2c_block` 13.1M, and `tutl2d_stairs` 15.6M with a 2nd try.
- **Retries:** `tut4_button`, `tut6b_hold`, `tuth00_on_the_step`, `tutl1a_bottom` (×2),
  `tutl2d_stairs`, plus one repair try.
- **Still broken after repairs:** after `tuth2_hole_right` and after `tuth2_hole_low_right`.

### Shared PPO (one network for both heroes)

- Close to MAPPO up to level 1 (161.6M), and needed the fewest steps on level 1 itself (4.9M).
- `tutl1c_platforms` (the last level 1 piece) cost 26.4M with 3 tries.
- **Level 2 went badly:**
  - `tutl2c_block` and `tutl2d_stairs` failed 3 tries each and were skipped (45M + 49M steps).
  - Level 2 itself failed try 1 (20M steps) and try 2 (30M), and passed in try 3 (63.1M in total).
  - So it reached level 2 only after 331.6M steps, but then played it best: 99.2% sampled, and the
    shortest games (145 sampled, 141 greedy).
- **Retries:** `tut4_button`, `tutb0_push_tunnel`, `tutl1c_platforms` (×2), `tutl2c_block` (×2),
  `tutl2d_stairs` (×2), `02` (×2), plus repair tries.
- **Still broken after repairs:** after `tutb1_box_step`, `tuth2_hole_middle` and `tutl2b_gate`.
  - `tutb1_box_step` broke 9 older lessons at once: the zigzag/fire lessons `tutz2`, `tutd2`/`tutd3`
    left, `tutf3`, `tutf4`.

### Forgetting (which old lessons broke while learning new ones)

Each repair run is named `fix_<new lesson>_<broken old lesson>` in `course_<algo>_runs.csv`.

- **All three methods kept forgetting the elevator lessons** (`tut6a0_walk_on`, `tut6a_board`,
  `tut6b_hold`, `tut6_elevator`). They broke again after gem, hole and box lessons. This is the most
  common repair for every method.
- **`tutl1c_platforms`** (level 1 platforms) broke after the `tuth2_hole_*` lessons for all three methods.
- **IPPO** also forgot the fire/zigzag lessons (`tutf3`, `tutf4`) often.
- **Shared PPO** needed the most repairs. Its box and hole lessons (`tutb1_box_step`,
  `tuth2_hole_middle`, `tuth2_hole_low_right`) each broke many older lessons at once.
- **Gem lessons broke the elevator lessons for every method:** `tutg4` for IPPO, `tutg1` for MAPPO,
  and `tutg3a`/`tutg3` for shared PPO.

---

## 4. Behaviour seen by watching the agents (by eye, not measured)

These come from watching the final networks play (`tools/showcase.py`, sampled moves). They are not
counted over many games yet; a heatmap or event count (plan task T15) could measure them.

**Level 2, the last 2 buttons:**
- **MAPPO and shared PPO skip the last 2 buttons entirely.** The heroes never stand on them and still
  finish. They found a route that does not need them.
- **IPPO does stand on the last 2 buttons**, as the level designer intended.
- This may explain part of why shared PPO's level 2 games are the shortest (145 / 141 steps).
- Worth checking with the solver whether the level can be finished without those buttons. If yes,
  that is a level design gap, not an agent mistake.
- **Checked 18 Dec (plan task T29): yes, the last 2 buttons are not needed.** `python tools/check_level2_buttons.py`
  solves level 2 (both heroes acting at once) three times:
  - all 4 buttons: solvable in 111 steps;
  - without the last 2 buttons (row 3, they move the horizontal platform near the doors): solvable,
    also in **111 steps**, so the shortest solution never uses them;
  - without the first 2 buttons (row 16, the vertical platform): **not solvable**, so that pair is
    the real cooperation in level 2.
  - So skipping the last 2 buttons is the shortest way to win, not an agent mistake: MAPPO and shared
    PPO found it, and IPPO took a longer route. The level file is not changed (the results were made on it).
    For the report: level 2's forced cooperation is the first pair of buttons only.

**Level 1, the button (MAPPO):**
- After the second hero has passed the platform, the hero on the button "glitches" for 100+ steps:
  it stays around the button instead of moving on.
- This fits MAPPO's greedy level 1 game taking 302 steps, against 172–181 for the others, and its
  sampled games being the longest (194.7 steps).

**Level 2, the first set of buttons (MAPPO):**
- The hero keeps standing on the second button until the other hero has nearly passed the entire
  next layer, long after it is needed.
- MAPPO's level 2 games are also the longest (187.6 sampled, against 162 and 145).

**General:**
- All three win both levels from the real start with greedy moves.
- MAPPO's sampled play dies most on level 2 (4.7%).

*(Add more observations here as people watch the videos.)*

---

## 5. Host notes (things that happened during training)

These are logged as `NOTE (host)` lines. None of them changed code or rules.

- **MAPPO lesson 37** slowed to ~126 steps/s. It was restarted before its first checkpoint, so
  425,984 steps were not counted.
- **MAPPO level 2** slowed down because Rocket League was running. It was restarted with no steps lost.
- **Shared PPO:**
  - Restarted with `--no-view` (no windows).
  - Paused for 34 minutes during `tutl1c_platforms`.
  - GPU memory filled up within runs three times (down to ~1,000–2,300 steps/s). It was fixed by
    restarting with `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`, which affects
    memory handling only.
  - After a restart, steps after the last checkpoint (saved every 20 updates) were not counted; a few
    updates at most.

---

## 6. Points for the report

- **One seed per method**, so the differences may partly be chance. Two shared PPO runs exist: this
  one and the older one (`BEST_level1_consolidated`, `BEST_level2_consolidated`, trained with an
  earlier version of the course). They give a rough idea of run-to-run variation.
- **Sample efficiency:** MAPPO first on both levels. Shared PPO lost about 90M steps on the two
  level 2 pieces it could not pass.
- **Final quality:** IPPO and shared PPO are slightly better than MAPPO in sampled play; all three are
  at 100% greedy.
- **Honesty:** the reverse curriculum starts training games along the solver's route. All final tests
  start from the real start with no help.
- **Open question:** run extra seeds on a shorter part of the course, or state one seed as a limitation?

---

## 7. E3: reward shaping and reverse curriculum (ablation)

Run 14 Dec 2026, 18:16 to 00:43 (6.5 h, about 31 min per run including the test), with
`python experiments/run.py e3` (settings: `experiments/configs/e3.yaml`, code `4131fd4`). Plan task T13;
the table and plot for the report are still to do.

### Setup

- **Method:** shared PPO only (the fastest to train).
- **Lesson:** `tutl1a_bottom` (the first piece of level 1; shortest solution 63 steps).
- **Start network:** `c_shared_37_tuth1_hole_climb`, the network shared PPO had just before this lesson in
  its course. It already knows the basic lessons, but has not seen this one.
- **Budget:** 10M steps per run, never stopped early. 3 seeds per variant, 12 runs in total.
- **Same in every run:** no rehearsal of earlier lessons and no random starts. The base rewards are kept:
  win +10, death −1 and the small costs for wasted time.
- **The 4 variants:**
  - **Shaped:** the course's rewards for this lesson: walk-distance shaping 0.05, exploration bonus 0.03,
    first use 0.5, gems 0.5, box shaping 0.1, ride 2.0, board 1.0.
  - **Sparse:** all of these set to 0.
  - **Curriculum on or off:** games start along the solver's route, or always at the real start.
- **Test:** 256 games from the real start, sampled and greedy.
- **"Steps to 90%"** comes from the learning curve: the first point where the real-start win rate of the
  training games, averaged over 5 updates, reaches 90%.

### Results (3 seeds each)

| Variant | Final test win (sampled and greedy) | Steps to 90%, per seed | Mean ± std | First real-start win, per seed | Steps per won game |
|---|---|---|---|---|---|
| Shaped + curriculum | 100% (all seeds) | 1.64M, 1.77M, 1.28M | **1.56M ± 0.25M** | 0.75M, 0.29M, 0.56M | 35, 35, 35 |
| Sparse + curriculum | 100% (all seeds) | 0.88M, 2.75M, 1.74M | 1.79M ± 0.94M | 0.20M, 2.49M, 0.79M | 33, 34, 33 |
| Shaped, no curriculum | 100% (all seeds) | 1.87M, 2.49M, 2.33M | 2.23M ± 0.32M | 0.46M, 1.74M, 1.31M | 33, 36, 35 |
| Sparse, no curriculum | **0% (all seeds)** | never | – | never | – |

### What it shows

- **At least one of the two aids is needed.**
  - With neither, no seed won a single game in 10M steps, not even in training.
  - No hero died either: every test game ran out of time, so the heroes never found their doors.
- **Either aid alone is enough on this lesson**, and the final networks are equally good: 100%, with
  33–36 steps per won game (the solver's route is 63 steps for the two heroes one after the other).
  - Both aids show the agent where the goal is: shaping through the reward, the curriculum through starts
    near the doors. After the first wins, the win reward takes over.
- **Both together are the fastest and the most stable** (1.56M ± 0.25M).
  - The curriculum alone is the most variable (0.88M to 2.75M).
  - With 3 seeds, the difference between "both" and "curriculum only" is not clear.
  - Shaping alone is the slowest of the three that learn (2.23M).

### Limits (for the report)

- **Short lesson:** 63 steps, against 248 for level 1. During the course, the long levels needed both aids
  and also had to be split into pieces. E3 does not show whether either aid alone is enough there.
- **Pre-trained network:** the start network had learned 37 lessons with shaping and the curriculum, so some
  of what shaping teaches is already in it. From an untrained network the gaps would likely be larger.
- **Generous budget:** 10M steps is about 5 times what the learning variants needed. With a tighter budget,
  the speed differences would become differences in win rate.
- **Possible follow-up** (not planned; it competes with E2 for the GPU): the same 4 variants on level 1
  from the lesson 45 network, 12 runs × 20M steps, about 15 h.

## 8. E2 follow-up: the whole course with learning rate 6e-4 (seed 2, 25–28 Dec)

`python tools/course.py --algo <method> --seed 2 --lr 6e-4 --tag _s2_lr6e4`: the same course as E1, with the
best E2 learning rate in every lesson (not in consolidation). One run per method. Files:
`results/data/course_s2_lr6e4_<method>_{runs,summary}.csv`.

| Method | Steps, course settings (seed 2) | Steps, lr 6e-4 | Lessons passed | Level 1 sampled / greedy | Level 2 sampled / greedy |
|---|---|---|---|---|---|
| Shared PPO | 164.3M | **124.5M** (−24%) | 51 / 51 | 98.4% / 100% | 100% / 100% |
| IPPO | 298.6M | **253.1M** (−15%) | 49 / 51 | 98.4% / 100% | 97.7% / 100% |
| MAPPO | **146.6M** | 191.5M (+31%) | 51 / 51 | 98.0% / 100% | 100% / 100% |

- The higher learning rate helped shared PPO and IPPO but slowed MAPPO down, so the method ranking in E1
  depends on the settings. With one seed each this is a hint, not a result.
- IPPO failed `tutl2d_stairs` again (also with the course settings) and `tut6b_hold`; it passed level 2 on its
  first try (52.7M steps and 3 tries with the course settings).
- In the report: the last paragraph of E2, and one sentence each in the discussion, limitations and conclusion.
