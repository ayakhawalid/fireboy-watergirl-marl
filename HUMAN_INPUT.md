# Needs a person

Things the agents cannot do or should not decide alone. Agents add an item when they leave
something for a person, and remove it once a person has done it (see CLAUDE.md rule 3).
Ask your agent "what needs human input?" to get this list.

## Before submission (Sat 26 Dec)

- **Commit and push** everything in the working tree. Agents may not commit or push.
  E6 seed 2 is done, so `results/logs/e6_queue.log` and `results/data/e6_results.csv` can go in too.
  E1 seed 2 is done too, so `results/logs/e1_seed2_queue.log` and `results/data/course_s2_*.csv` (copied from `runs/`) can go in.
  New on 24 Dec: the report PDF (`report/report_draft.pdf`) and the gem counts (`tools/count_gems.py`,
  `results/data/t15/gems.txt`). New on 25 Dec: the slides, the redrawn figures with the scripts that make
  them (`plot.py`, `tools/e4_report.py`, `tools/t15_heatmaps.py` and the new `tools/e1_steps_per_lesson.py`),
  the README and `requirements.txt`.
- **Put the physics networks in the GitHub release** (`checkpoints/` and `runs/` are not in git): the
  laptop's `checkpoints/phys_*` and `runs/phys_*`, also in `physics_results_for_training_PC.zip` on its Desktop.
- **Review the E4 section** (Mohamed): `report/sections/E4_draft.md`, its table and figure, and the E4
  sentences an agent put into the overview, problem formulation, discussion and limitations on 24 Dec. It
  uses the laptop's extra runs (plan row 2b: the lesson tests and the runs on piece 1 of level 1 and the
  elevator), which an agent added on 22 Dec; keep them or cut them. Answer its `CHECK` note. Since 24 Dec it is the
  shorter text from Aya's 20-page version; its numbers were checked on Mohamed's PC.
- **Review the report sections an agent wrote** (`report/sections/`): overview, E2, E6, behaviour,
  discussion, limitations, reproducibility, and the cuts made on 20 Dec. Check the numbers against the
  tables and rewrite in your own words where needed; the report is graded as the team's work.
- **Answer the `CHECK` notes** in the drafts: E4 (the 25k steps are not comparable with E3's 2.2M, see above)
  and E6 (2 seeds is still few).
- **The slides** (`slides/slides_draft.pptx`): the numbers were updated on 24 Dec (both E1 seeds, E6, E4), and
  on 25 Dec Aya put them in the report's order, added the demo clips and the redrawn E3 and E4 figures. Two
  points are open, at the end of `slides/slide_changes_24_dec.md`: a sentence on slide 10 (E2), and the time
  (17 slides in 15 minutes) at the rehearsal. Only one person edits and pushes the .pptx at a time.
- **Make the GitHub release** with `runs.zip` and the checkpoints; the README points to it.
- **Turn sleep back on** on JCS's PC after the last GPU run:
  `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.
