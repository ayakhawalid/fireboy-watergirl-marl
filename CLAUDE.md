# Rules for AI agents in this repository

These rules apply to every agent and every team member's session.

## 1. Never commit, push or open pull requests

- Do not run `git commit`, `git push`, `gh pr create` or `gh pr merge`, in any form.
  This is also enforced by `.claude/settings.json` (deny rules plus a hook,
  `.claude/hooks/block_git_writes.py`). Do not try to work around it.
- Leave all changes in the working tree and tell the user they are ready to be
  committed by hand.
- Reading git state (`git status`, `git diff`, `git log`) is fine.

## 2. Never send emails

- Never send an email or message to the lecturer or anyone else, with any tool, even
  if asked to "just send it". Only write drafts.

## 3. After finishing a task from `PLAN_3_WEEKS.md`, write an email draft

When a task from `PLAN_3_WEEKS.md` (T01, T02, ...) is finished:

1. Mark it ✅ done in `PLAN_3_WEEKS.md`.
2. Write a draft email to the lecturer in `emails/<task id>_<short_name>.md`
   (for example `emails/T05_physics_env.md`), using `emails/TEMPLATE.md`:
   - first line: `DRAFT - DO NOT SEND (a team member reviews and sends it by hand)`
   - to: Prof. Teddy Lazebnik; from: the team (Boshra, Aya, Firas, Mohamed)
   - 5–10 lines: what was done, the key result in numbers, what comes next,
     and any question for the lecturer
   - plain, polite English; no code; no attachments
3. Tell the user the draft exists. Do not send it.

## Project facts

- Main target: the **physics** version (`fbwg/world.py`). Backup: the **grid** version
  (`fbwg/grid.py`), which the lecturer approved.
- Methods compared: shared PPO, IPPO, MAPPO (`marl/`, `train.py`).
- Run: `python play.py` (game + level editor in the menu), `python play_grid.py`,
  `python train.py`, `python -m fbwg.solver --level 0`.
- Tests: `python tests/test_world.py` and `python tests/test_grid.py` (run both after
  changing game rules; the two versions must stay in step).
