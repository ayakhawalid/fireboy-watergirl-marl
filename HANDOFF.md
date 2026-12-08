# Handoff: continue training the grid agents

> **Update 2026-12-08 (team decision, from Aya):** levels 1 and 2 are beaten with shared PPO. The next
> training work is the 3-method comparison, all on this PC: tasks **T23–T26** in the section
> "Decision (8 Dec)" of `PLAN_3_WEEKS.md`. Read that section first. Order: course script, then IPPO, then
> MAPPO, then shared PPO again, all with the same course and settings. Submission is now 31 Dec 2026.

**To the next agent:** the user wants you to **continue the training**. It was paused by the user on
2026-12-07 at 21:18. Read this file, then `CLAUDE.md`, then resume with the command in "How to resume".
Report what you see to the user before changing the plan.

## Goal

Train the grid agents (shared PPO, `fbwg/grid.py` + `marl/`) to beat **level 1** (`levels/01.txt`) from the
real start, then back up that brain, then work towards **level 2** (`levels/02.txt`, a level from the real
game). The method is to build up through small lessons (`levels/tut*.txt`, made by
`tools/make_tutorials.py`), one skill at a time.

## How to resume

Start the queue detached, from the project folder (PowerShell), so it survives the session:

```powershell
Start-Process -FilePath python -ArgumentList "-u","tools/autopilot2.py" -WorkingDirectory "c:\Users\lovel\Desktop\fireboy-watergirl-marl" -WindowStyle Hidden -RedirectStandardError "c:\Users\lovel\Desktop\fireboy-watergirl-marl\tools\autopilot2.err"
```

- `tools/autopilot2.py` reads its own log, `tools/autopilot2.log`. It skips lessons that already passed
  and repairs that already finished, so starting it again continues where it stopped.
- Do not delete or edit old lines of that log: the skipping depends on them.
- On restart it will:
  1. run a short hop check (about 2 minutes);
  2. skip F4L and its repair, and skip L1a;
  3. redo the **repair after L1a**. It rechecks all 38 lessons (about 8 minutes), then reruns the
     consolidation `ap_consolidate_fix_l1a_bottom_r1` (3M steps, about 1.5 hours). That consolidation was
     killed 8 minutes in.
- Each training run opens a live window (swarm view: every dot is one hero in one of the 1,024 training
  games). The user likes to watch it. Close windows that are no longer used.
- Check that it is running: look at `tools/autopilot2.log` (lines `it ...`, `PASSED`, `REPAIR`,
  `RECHECK[...]`) and `tools/autopilot2.err`.
- To pause again: stop the `python.exe` processes whose command line contains `autopilot2`, `train.py` or
  `spawn_main` (PowerShell `Get-CimInstance Win32_Process`). Add a line to the log saying where it stopped.

## What autopilot2 does (PLAN in `tools/autopilot2.py`)

The start brain is `checkpoints/ap_h1_hole_climb_v3`. Status of each step:

| step | lesson | status |
|---|---|---|
| 1 | F4L: `tutf4_zigzag_left` | **PASSED** (720k steps) |
| | repair after F4L | **done**: tut3 fires and G4 retrained; all 37 lessons ≥ 90% (brain `ap2_fix_f4_zig_left_tutg4_gems_fire_r1`) |
| 2 | L1a: `tutl1a_bottom` (level 1 map, doors at route step 63: across the bottom, over the fires, up the stairs) | **PASSED** on try 2 (try 1 stalled with the curriculum at 79%) |
| | repair after L1a | **in progress**: only tut6 elevator is broken, and only greedy (0%; sampled 100%), so it runs a consolidation |
| 3 | L1b: `tutl1b_lever` (doors at route step 92) | not started |
| 4 | L1c: `tutl1c_platforms` (doors at route step 162, before the box) | not started |
| 5 | consolidation over all lessons, scoreboard and hop check | not started |
| 6 | hole climbs with the hole in other places: `tuth2_hole_right/middle/low/low_right` | not started |
| 7 | B3: `tutb3_box_to_hole` | not started |
| 8 | level 1: `01.txt`, with `--curriculum-start 100` | not started |

If level 1 passes, the queue backs up to `checkpoints/BEST_level1` and runs a consolidation. Then T06 is
done: follow CLAUDE.md rule 3 (mark it done in `PLAN_3_WEEKS.md` and write the lecturer email **draft** in
`emails/`). Level 2 is not in autopilot2 yet. Add it after level 1, built up the same way (in pieces).

**Repair rule** (added because the user insists every earlier lesson keeps working). After every lesson:
1. Recheck ALL earlier lessons: 64 games, sampled and greedy.
2. Any lesson below 90% sampled gets a refresh lesson. If only greedy play is broken, run a consolidation.
3. Up to 3 rounds. Then move on and log `!!! REPAIR ... still broken`.

If you see that line, tell the user and build an easier step.

## Diagnosis so far (why level 1 was not beaten)

- **The start of level 1 was never practised.** Level 1 training starts games along the solver's route from
  the end backwards. It stalled at the box section (60 of 248 steps), so it was always 0% from the real
  start. That is why the route is now trained in pieces (L1a/L1b/L1c: same map, doors moved along the
  route).
- **Hopping in place under a ceiling** is the brain's fallback wherever it has not been trained. It grew
  from the 4-floor lessons on.
- **F4L was never trained before.** Training it stopped the hopping, but made the brain jump less overall,
  which broke the fire and jump lessons. Repaired.
- `tools/stuck_check.py CHECKPOINT` shows wins, how often heroes jump straight up, and where the heroes
  are after 150 steps, on F4L and level 1.
- **A bug was fixed in `marl/ppo.py` `build()`.** The rehearsal split used `chunk()`, which could return
  fewer groups than lessons, so the last rehearsed lesson was silently dropped. It now uses
  `tensor_split`; there is a test in `tests/test_training.py`.

## Useful tools

- `python tools/showcase.py CHECKPOINT [--start tutf4_zigzag_left] [--greedy]`: ONE window that plays
  every lesson and level in turn with one brain and moves on by itself. The user wants one window, not one
  window per level.
- `python train.py --test CHECKPOINT --level-file X.txt --eval-games 64`: wins from the real start.
- `python tools/make_tutorials.py`: rebuilds and solver-checks all lessons.
- Tests: `python tests/test_grid.py`, `python tests/test_world.py`, `python tests/test_training.py`. Run
  them after changing game rules or training code.
- Key brains:
  - `checkpoints/BEST_all_27_lessons`: 100% on 27 lessons, from before the 4-floor lessons.
  - `checkpoints/ap2_l1a_bottom_try2`: latest; passed L1a.
- History: `tools/autopilot_backup/autopilot.log` (the 16-hour run), `tools/autopilot2.log` (this run).

## Rules from the user (also in CLAUDE.md and memory)

- **Never commit, push or open PRs. Never send emails**; only write drafts. Leave changes for the user to
  commit.
- Do not bring up task T05 or remind the user of the week-1 plan order.
- If agents struggle, simplify and build up through easier lessons. After learning something, recheck the
  brain on ALL earlier lessons ("very important"). If rewards or penalties change, recheck every lesson.
- A navigation "compass" input is cheating; navigation must be learned from the map.
- The user wants straight answers about what happened, with numbers.
