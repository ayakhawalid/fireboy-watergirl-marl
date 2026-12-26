# Needs a person

Things the agents cannot do or should not decide alone. Agents add an item when they leave
something for a person, and remove it once a person has done it (see CLAUDE.md rule 3).
Ask your agent "what needs human input?" to get this list.

## Before submission (Sat 26 Dec)

- **Commit and push** the working tree (the last commit was 805434b on 26 Dec; agents may not commit or push).
  The E2 sentences on the lr 6e-4 runs (shared PPO: 124.5M steps against 164.3M) are optional: Aya must cut a line to make room.
- **Review the E4 section** (Mohamed): `report/sections/E4_draft.md`, its table and figure, and the E4
  sentences an agent put into the overview, problem formulation, discussion and limitations on 24 Dec. It
  uses the laptop's extra runs (plan row 2b: the lesson tests and the runs on piece 1 of level 1 and the
  elevator), which an agent added on 22 Dec; keep them or cut them. Since 24 Dec it is the
  shorter text from Aya's 20-page version; its numbers were checked on Mohamed's PC.
- **Review the report sections an agent wrote** (`report/sections/`): overview, E2, E6, behaviour,
  discussion, limitations, reproducibility, and the cuts made on 20 Dec. Check the numbers against the
  tables and rewrite in your own words where needed; the report is graded as the team's work.
- **The slides** (`slides/slides_draft.pptx`): the numbers were updated on 24 Dec (both E1 seeds, E6, E4), and
  on 25 Dec Aya put them in the report's order, added the demo clips and the redrawn E3 and E4 figures. Two
  points were open: the sentence on slide 10 (E2) was fixed on 26 Dec; check the time
  (17 slides in 15 minutes) at the rehearsal. Only one person edits and pushes the .pptx at a time.
- **Run the two README commands that need the networks** (final test, demo video) once the GPU is free: on
  26 Dec the final test's solver step took over 30 minutes while a training run shared the GPU.
- **Turn sleep back on** on JCS's PC after the last GPU run:
  `powercfg /change standby-timeout-ac 30` and `powercfg /change hibernate-timeout-ac 30`.
