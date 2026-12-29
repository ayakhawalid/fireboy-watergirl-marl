# Slides: what changed

`slides/slides_draft.pptx` is the final deck ("Two Heroes", 22 slides). It replaced Mohamed's 17-slide draft on
29 Dec; the changes made to that draft (24–26 Dec) are in the git history of this file.

**Working on the file:** only one person edits and pushes the .pptx at a time. Git cannot merge two versions
of it.

## Checked on 29 Dec (Aya, with an agent)

Every number on the slides and in their speaker notes was checked against the report (`report/report_draft.md`,
29 Dec version) and the result files, and the clip details in slide 15's notes (steps 86–103 of the greedy
level 1 game of the final shared PPO network, won in 172 steps) by playing that game again. All matched,
except two points, now fixed. The new sentences are only suggestions, so change anything you want.

- **Slide 5:** the formula is now the loss our code minimises (`marl/ppo.py`), with our numbers, instead of the
  general one from the PPO paper:

  $$L(\theta) = -L^{\mathrm{CLIP}}(\theta) + 0.5\cdot\mathbb{E}_t\left[\tfrac12\left(V_\theta(s_t)-G_t\right)^2\right] - 0.01\cdot\mathbb{E}_t\left[H(\pi_\theta)\right]$$

  $$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),0.8,1.2)\hat A_t\right)\right]$$

  with $G_t = \hat A_t + V(s_t)$, the critic's target. The label says "Same PPO loss", and the notes explain it.
- **The whole course with learning rate 6e-4** (end of E2 in the report: shared PPO 124.5M steps, IPPO 253.1M,
  MAPPO 191.5M) was missing; the slides still said the course was not trained again. Fixed in the text of
  slides 19 and 21, and in the notes of slides 9, 12, 19, 20 and 21.

**Spoken lines that changed:** slides 5 and 19 (Aya) and slide 12 (Mohamed).

## Still open

- **Time:** the speaker notes plan 8:55 in total (Mohamed 4:05, Aya 4:50). Check it at the rehearsal.
