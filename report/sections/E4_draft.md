## E4: the physics version vs the grid version

<!-- Draft (plan tasks T10, T16), written 24 Dec by an AI agent on the laptop that ran the physics training.
     Numbers from results/data/physics_results.csv, physics_lesson_tests.csv and physics_curves/; table and
     figure from `python tools/e4_report.py`. HUMAN REVIEW: agent-written; owner Mohamed.
     The lesson tests and the runs on "piece 1" and the elevator (plan row 2b) were added by the agent to
     use the laptop's spare time: the team decides whether they stay (HUMAN_INPUT.md). -->

**Question.** How much harder is the physics version than the grid version of the same levels?

**Setup.** The three grid networks after the course (E1) play the physics version unchanged (same observations
and actions). We test them, then train them further there with E1's PPO settings on a laptop CPU (180–270
steps per second). The physics version has none of the course's help: no reverse curriculum, rehearsal,
random starts or exploration bonus; the rewards are the course's level-1 rewards. Tests use 128 games from the
real start (64 per lesson in the lesson tests).

**Results.**

The full results are in the E4 table (`report/tables/E4_table.md`, placed after this section).

![E4](../figures/e4.png)

- **Level 1 does not carry over, and physics training does not fix it.** All three networks win 0% of level 1
  (with sampled actions they die in 98–100% of the games), and still 0% after 10M physics steps, now with no
  deaths: each collects the same two gems and waits until the 500-step limit.
- **Skills carry over unevenly** (figure, left). Walking, jumping and gems carry over completely; levers,
  boxes, buttons and fires partly; holes mostly fail and elevators fail completely (0% against 100% on the grid).
- **Single lessons are relearned quickly** (figure, right). On the first piece of level 1, all three methods
  reach 90% wins after 25,000–29,000 steps and win every test game; shared PPO relearns the elevator in
  45,000 steps. Each run on piece 1 collapsed once briefly (0.5–1M steps) and recovered.
- **Training from scratch works:** shared PPO learns the walking lesson to 100% in 2M steps.

**What this shows.** The grid skills are close to what the physics version needs, but not exact: one lesson at
a time, physics training closes the gap in tens of thousands of steps. On the whole of level 1 the networks
never see the win reward, and PPO settles on the safe "collect two gems and wait" behaviour. Our likely
explanation is that small errors add up along the long route, so a game almost never gets far enough to be
won. Training directly on level 1 failed on the grid too (training course), so this points to the course's
tools, above all the reverse curriculum, as what the physics version would need; it does not have them yet.
<!-- CHECK: the 25k steps are not comparable with E3's 2.2M: these networks already knew the lessons on the grid,
     E3's network had never seen piece 1. One seed per run. -->
