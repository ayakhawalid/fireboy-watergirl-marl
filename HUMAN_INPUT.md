# Needs a person

Things the agents cannot do or should not decide alone. Agents add an item when they leave
something for a person, and remove it once a person has done it (see CLAUDE.md rule 3).
Ask your agent "what needs human input?" to get this list.

## Before submission (Tue 29 Dec)

- **Commit and push** everything in the working tree. Agents may not commit or push.
  Leave out `results/logs/e6_queue.log` until E6 seed 2 is done (about 01:00–02:00 Mon 21 Dec).
- **Review the report sections an agent wrote** (`report/sections/`): overview, E2, E6, behaviour,
  discussion, limitations, reproducibility, and the cuts made on 20 Dec. Check the numbers against the
  tables and rewrite in your own words where needed; the report is graded as the team's work.
- **Answer the `CHECK` notes** in the drafts. Only the team knows these facts:
  - overview: which method and how many steps the first training on level 1 (T06) used;
  - limitations: where levels 1 and 2 come from (made by us, or taken from the real game?).
- **Decide on GPU time after E6 seed 2**: E4 on the physics version (T16) or a second E1 seed (T30).
- **Look at the slides** in a browser (E2 slide, and the demo slide with 3 level-2 clips). Check that the
  clips play.
- **Make the GitHub release** with `runs.zip` and the checkpoints; the README points to it.
- **Turn sleep back on** on JCS's PC after the last GPU run:
  `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.
