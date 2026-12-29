# Fireboy and Watergirl – Multi-Agent Reinforcement Learning Project

A Python (pygame) port of the Java game
[dylanroman03/FireAndWater-Game](https://github.com/dylanroman03/FireAndWater-Game),
which we use as the environment for a cooperative multi-agent RL project.

The port keeps the original levels, graphics, sounds, physics and objects
(fires, gems, doors, levers, buttons, moving platforms, boxes, swings).
The game logic (`fbwg/world.py`) does not depend on pygame, so it can run
headless and much faster than real time for training.

## Where to find things

| | |
|---|---|
| **Report** | [report/report.pdf](report/report.pdf) |
| **Presentation** | [slides/presentation.pptx](slides/presentation.pptx) |
| **Demo videos** of the trained agents | [videos/](videos/) (`FINAL_c_<method>/01.mp4` is level 1, `02.mp4` level 2) |
| **All results in detail** | [results/RESULTS.md](results/RESULTS.md) |
| **Trained networks and training logs** | [GitHub release v1.0](https://github.com/ayakhawalid/fireboy-watergirl-marl/releases/tag/v1.0) |
| **How to run the code** | [the game](#run-the-game), [training](#grid-version-level-editor-and-training), [every result of the report](#reproduce-the-results) |

## Run the game

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python play.py
```

On Windows you can also double-click `play_windows.bat`.

Options: `--mute`, `--level 1` (start on level 2), `--debug` (show hitboxes).

## Controls

| | Left | Right | Jump |
|---|---|---|---|
| Pink | A | D | W |
| Dude | ← | → | ↑ |

In a level: `Esc` back to the menu, `R` restart, `F3` show hitboxes.

Each hero must reach its own door (the key above it has the hero's colour).
Pink dies in blue fire, Dude dies in purple fire, both die in green fire.
Pink collects purple gems, Dude collects blue gems.

## Differences from the Java version

- **Both heroes play at the same time** (the Java game lets you pick one).
  The level is won when both reached their doors, and lost if either dies.
- Menus are in English, and the character/name selection screen was removed.
- The level editor is in the main menu ("Level editor").

The physics was checked against the original Java code: for over 100 random
input sequences on both levels, the hero positions matched the Java game
exactly, tick by tick. Since then these things were changed on purpose (partly
so that the physics version lines up with the grid version):

- the jump is 3.5 tiles high instead of 3.66 (jump speed 3.52 instead of 3.6)
- moving platforms travel 3 tiles (90 px) per unit instead of 100 px
- buttons are held: a button works exactly while a hero stands on it (the
  original moved its platform 4 s after a touch and back 8 s later)
- a box tips over an edge once its centre is past it, then falls on a
  45-degree line away from the edge (the grid version does the same, one
  cell sideways per cell down); boxes ride platforms and cannot leave the screen

## Grid version, level editor and training

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build (or plain `pip install torch`)
python play_grid.py                # play the grid version (same keys); --solution plays a found solution
python edit.py                     # level editor: paint tiles, F5/F6 test-play, F7 check solvable, Ctrl+S save
python train.py                    # train shared PPO on level 1 and watch it live
python train.py --algo ippo        # or: --algo mappo; --no-view for no window
python train.py --watch checkpoints/<run>/latest.pt   # watch a trained policy
python experiments/run.py e3 --list   # experiments: train and test every run of experiments/configs/e3.yaml
python -m fbwg.solver --level 0    # check that a level can be finished in the grid version
                                   # (fast with the GPU build; with the CPU build over 15 minutes)
```

The grid version (`fbwg/grid.py`) keeps many copies of a level in PyTorch
tensors and steps them all at once on the GPU. One step is the time to walk
one tile in the physics version (1/8 s). The rules are listed at the top of
`fbwg/grid.py`. Training logs go to `runs/<run>/log.csv`, checkpoints to
`checkpoints/<run>/latest.pt`.

## Reproduce the results

All results use the grid version on one GPU (we used a GTX 1660, 6 GB), with Python 3.12.10 and
the exact package versions in `requirements-exact.txt` (PyTorch 2.14.1 with CUDA 12.6). The trained networks are not in git: get the
`checkpoints/FINAL_c_<algo>/` folders (and, for E2, E3 and E6, the lesson networks they start from)
from the GitHub release (https://github.com/ayakhawalid/fireboy-watergirl-marl/releases/tag/v1.0) and put them
under `checkpoints/`. The physics networks and logs (from the laptop runs) are in `physics_results_for_training_PC.zip`
in the same release. The training logs (`runs/<run>/log.csv`) are not
in git either: the figures need them, so get `runs.zip` from the same release and unzip it in the
project folder. Without them, the commands that only test or list still work, and the figure scripts
skip the learning curves. Every run writes its settings at the top of
its log, and every experiment reads its settings from `experiments/configs/<name>.yaml`.

| Result | Command | Time on our GPU |
|---|---|---|
| E1: the full training course, one method | `python -u tools/course.py --algo shared` (or `ippo`, `mappo`) | 14–35 hours each |
| E1: final test of a trained network | `python train.py --test checkpoints/FINAL_c_mappo/latest.pt --level-file 01.txt --eval-games 256` (and `02.txt`) | 1 minute |
| E1: the figures | `python plot.py --e1` | 1 minute |
| E1: steps spent on each lesson (Figure 1) and its table | `python tools/e1_steps_per_lesson.py` | seconds |
| E2: hyperparameter search | `python experiments/run.py e2` | about 19 h |
| E2: final runs of the best setting | `python experiments/run.py e2_final` | about 7 h |
| E2: table and figures | `python tools/e2_report.py` | 1 minute |
| E3: shaping and curriculum ablation | `python experiments/run.py e3` | about 6.5 h |
| E3: the figure | `python plot.py "results/data/e3_curves/*.csv" --out e3 --title "E3: shared PPO, first piece of level 1" --label "e3_shaped_curriculum_shared=Shaping + curriculum" --label "e3_shaped_no_curriculum_shared=Shaping only" --label "e3_sparse_curriculum_shared=Curriculum only" --label "e3_sparse_no_curriculum_shared=Neither"` (the copies of the logs in git; `"runs/e3_*"` reads the run folders instead) | 1 minute |
| E4: grid networks on the physics version, and training there | `python -u tools/physics_queue.py`, then `python -u tools/physics_lesson_tests.py` and `python -u tools/physics_extra_queue.py` | about 2.5 days (laptop CPU) |
| E4: tables and figure | `python tools/e4_report.py` | 1 minute |
| E6: solo vs cooperative level | `python experiments/run.py e6` | about 12 h |
| E6: table and figure | `python tools/e6_report.py` | 1 minute |
| Level 2 without its last 2 buttons | `python tools/check_level2_buttons.py` | about 20 minutes |
| Recordings for heatmaps and behaviour | `python tools/record_games.py` | a few minutes |
| Heatmaps and behaviour table | `python tools/heatmaps.py` | 1 minute |
| Gem counts for the behaviour section | `python tools/count_gems.py` | about 7 minutes (CPU) |
| The whole report in one file | `python tools/build_report.py` | seconds |
| The report as a PDF in the course's format (after the line above; needs Edge or Chrome) | `python tools/report_pdf.py` | seconds |
| Physics RL environment check: a random agent plays 1,000 episodes | `python tools/physics_random.py` | about 15 minutes (CPU) |
| Demo videos | `python tools/record_video.py checkpoints/FINAL_c_mappo/latest.pt --levels 01,02 --gif` | a few minutes |

`python experiments/run.py <name> --list` shows the runs of an experiment and which are done; a stopped
queue continues where it left off. Figures go to `report/figures/`, experiment results to
`results/data/`, and `results/RESULTS.md` explains every number.

## Code structure

```
fbwg/
  config.py    constants, tile codes, asset paths
  level.py     level file loader
  geometry.py  rectangle / polygon helpers (Java float semantics)
  world.py     game logic, no pygame (use this for RL)
  assets.py    images, fonts, sounds
  render.py    draws a World with pygame
  app.py       window, menus, main loop
  grid.py      grid version, batched on the GPU (PyTorch)
  gridrender.py, gridplay.py   block drawing and keyboard play of the grid version
  solver.py    search that checks a grid level can be finished
  editor.py    level editor
marl/          PPO for the three methods (shared PPO, IPPO, MAPPO) and the live window
experiments/   run.py and one settings file per experiment (configs/*.yaml)
levels/        01.txt, 02.txt (from the original game) and your own levels
res/           graphics, font and sounds (from the original game)
tests/         headless tests: python tests/test_world.py, python tests/test_grid.py
tools/         course.py (the training course) and the scripts behind the report's tables, figures and videos
train.py       training and testing on the grid version; train_physics.py: on the physics version
plot.py        learning curves from runs/*/log.csv
results/       RESULTS.md, result tables (data/) and logs (logs/)
report/        the report (report.pdf, built from sections/), its tables and figures
slides/        the presentation (presentation.pptx)
videos/        the trained agents playing levels 1 and 2
docs/          the assignment and the team's planning notes
```

### Using the game logic directly

```python
from fbwg.world import World

world = World(level_index=0)
# inputs per hero: (left, right, jump); one update = 1/200 s
events = world.step({"pink": (False, True, False), "dude": (False, False, True)}, ticks=8)
print(world.players["pink"].hitbox.x, world.level_won, world.game_over, events)
```

## Credits

- Original game, levels and code structure: Dylan Buitrago and Kevin Gonzalez,
  [FireAndWater-Game](https://github.com/dylanroman03/FireAndWater-Game), MIT license
  (see `THIRD_PARTY_LICENSE_FireAndWater-Game.txt`).
- Graphics and sounds come from that repository; some of them come from
  free asset packs (for example "PGS Fantasy RPG Music Pack"). Check the
  original packs' licenses before publishing this project publicly.
- Python port: Boshra, Aya, Firas and Mohamed (RL course, University of Haifa).
