# Needs a person

Things the agents cannot do or should not decide alone. Agents add an item when they leave
something for a person, and remove it once a person has done it (see CLAUDE.md rule 3).
Ask your agent "what needs human input?" to get this list.

## Before submission (Sat 26 Dec)

- **Commit and push** everything in the working tree. Agents may not commit or push.
  E6 seed 2 is done, so `results/logs/e6_queue.log` and `results/data/e6_results.csv` can go in too.
  E1 seed 2 is done too, so `results/logs/e1_seed2_queue.log` and `results/data/course_s2_*.csv` (copied from `runs/`) can go in.
- **Start the physics training on the laptop** (steps in `PHYSICS_LAPTOP.md`): commit and push
  `train_physics.py`, `tools/physics_queue.py` and `PHYSICS_LAPTOP.md` first, copy
  `physics_laptop_checkpoints.zip` from this PC's Desktop to the laptop, then start the queue. Bring the
  results back by Thu 24 Dec noon.
- **Review the report sections an agent wrote** (`report/sections/`): overview, E2, E6, behaviour,
  discussion, limitations, reproducibility, and the cuts made on 20 Dec. Check the numbers against the
  tables and rewrite in your own words where needed; the report is graded as the team's work.
- **Answer the `CHECK` notes** in the drafts. Only the team knows these facts:
  - limitations: where levels 1 and 2 come from. The git history shows that level 2 is the original from the
    ported game and level 1 has 9 tiles changed (1 Dec, commit a849bdb): a blue gem moved up 2 rows with 6 floor
    tiles added under it in the top-left corner, and a button moved one tile left. Only Mohamed knows why.
- **Look at the slides** in a browser (E2 slide, and the demo slide with 3 level-2 clips). Check that the
  clips play.
- **Make the GitHub release** with `runs.zip` and the checkpoints; the README points to it.
- **Turn sleep back on** on JCS's PC after the last GPU run:
  `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.
