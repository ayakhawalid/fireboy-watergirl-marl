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
  Also new on 24 Dec: the `--lr` option in `tools/course.py`, for the E2 follow-up run (shared PPO, seed 2,
  learning rate 6e-4, whole course). DONE 25 Dec 05:20: 124.5M steps (seed 2 with the course settings: 164.3M),
  all 51 lessons, final test level 1 98.4% / level 2 100% sampled. Its files: `results/data/course_s2_lr6e4_shared_*.csv`.
  Add 1-2 sentences at the end of E2 (Aya must cut a line to make room).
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
- **Fact-check (T33), two wording points** (Aya's sections; numbers otherwise all match):
  `limitations_draft.md` says "about 1–1.5 days of GPU per course", and Table 12 says "1–2 days each"; the six
  courses took 14–35 h (shared PPO seed 2: 13.9 h; IPPO seed 2: 35.3 h).
- **Run the two README commands that need the networks** (final test, demo video) once the GPU is free: on
  26 Dec the final test's solver step took over 30 minutes while a training run shared the GPU.
- **Turn sleep back on** on JCS's PC after the last GPU run:
  `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.
