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

- Never send an email or message to the lecturer or anyone else, with any tool. The team
  does not email the lecturer about tasks, so do not write email drafts either.

## 3. After finishing a task from `docs/PLAN_3_WEEKS.md`

1. Mark it ✅ done in `docs/PLAN_3_WEEKS.md`.
2. If anything about it still needs a person (a review, a decision, an upload, a commit),
   add it to `docs/HUMAN_INPUT.md`, not to the plan. Remove items from `docs/HUMAN_INPUT.md` once a
   person has done them. The plan is for the team's own work.

## Project facts

- Main target: the **physics** version (`fbwg/world.py`). Backup: the **grid** version
  (`fbwg/grid.py`), which the lecturer approved.
- Methods compared: shared PPO, IPPO, MAPPO (`marl/`, `train.py`).
- Run: `python play.py` (game + level editor in the menu), `python play_grid.py`,
  `python train.py`, `python -m fbwg.solver --level 0`.
- Tests: `python tests/test_world.py` and `python tests/test_grid.py` (run both after
  changing game rules; the two versions must stay in step).
