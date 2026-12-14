# Fireboy and Watergirl – Multi-Agent Reinforcement Learning Project

A Python (pygame) port of the Java game
[dylanroman03/FireAndWater-Game](https://github.com/dylanroman03/FireAndWater-Game),
which we use as the environment for a cooperative multi-agent RL project.

The port keeps the original levels, graphics, sounds, physics and objects
(fires, gems, doors, levers, buttons, moving platforms, boxes, swings).
The game logic (`fbwg/world.py`) does not depend on pygame, so it can run
headless and much faster than real time for training.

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
```

The grid version (`fbwg/grid.py`) keeps many copies of a level in PyTorch
tensors and steps them all at once on the GPU. One step is the time to walk
one tile in the physics version (1/8 s). The rules are listed at the top of
`fbwg/grid.py`. Training logs go to `runs/<run>/log.csv`, checkpoints to
`checkpoints/<run>/latest.pt`.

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
