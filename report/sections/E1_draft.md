# E1: Shared PPO, IPPO and MAPPO on the full course (DRAFT)

<!-- About 1.5 pages. Figure and table numbers are placeholders until the report's order is fixed.
     Figures: X = report/figures/e1_progress.png, Y = e1_steps_per_lesson.png,
     V = e1_level1.png, W = e1_level2.png (made with `python plot.py --e1`). -->

## Setup

We trained each of the three methods once (one seed) on the same 51-lesson course. The course
has 42 small practice lessons, three pieces of level 1, level 1 itself (lesson 46), four
pieces of level 2, and level 2 itself (lesson 51). A lesson counts as passed when the agent wins
at least 90% of test games from the real start of the level. A lesson that is not passed gets up
to two more tries. After each lesson, the earlier lessons are checked again, and any lesson that
has been forgotten is trained again ("repair"). All three methods used the same rewards and the
same help in the same lessons: reward shaping in all 51 lessons, and the reverse curriculum in 35
of them, including both main levels. We count every training step, including extra tries and
repairs. The final agents were tested on 256 games per level from the real start, with actions
sampled from the policy. The main results are in Table 1.

## Sample efficiency

MAPPO needed the fewest training steps to finish the course: it passed level 2 after 178.4M
steps, against 221.3M for IPPO and 331.6M for shared PPO (Figure X). Up to level 1 the methods
were closer: MAPPO and shared PPO passed level 1 after about 160M steps, and IPPO after 181.5M.

Figure Y shows where the steps went. Each method had a different weak spot:

- **Shared PPO** spent most of its extra steps at the end of the course. It did not pass two
  pieces of level 2 (lessons 49 and 50, 94.4M steps together) and then needed 63.1M steps on
  level 2 itself. These three lessons alone took almost half (48%) of its total budget.
- **MAPPO** found level 1 the hardest (22.8M steps, against 8.7M for IPPO and 4.9M for shared
  PPO), but learned level 2 in only 4.2M steps.
- **IPPO** had no single large cost; its extra steps were spread over many lessons.

The course itself went most smoothly for MAPPO: it passed all 51 lessons with 4 extra tries and
35 repairs, against 7 and 52 for IPPO, and 12 and 55 for shared PPO, which passed 49 of the 51
lessons.

## Learning curves on the two main levels

Figures V and W show the win rate from the real start while each method trained on level 1 and
level 2 (the level's own training runs only; repairs are not included, so the totals are slightly
lower than in Figure Y). Because of the reverse curriculum, training games first start close to
the doors and move back towards the real start as the agents improve. The win rate from the real
start therefore stays near zero for most of the training and then rises quickly once the training
games start from the real start too. The curves show when that point was reached, not a slow
improvement.

On level 1 (Figure V), shared PPO reached it first, after about 2.5M steps, and passed the 90% test
after 4.9M. IPPO stayed at zero for longer but then rose almost straight to 90%, after 8.7M steps.
MAPPO needed two tries (22.8M steps): its first try ended without passing, with only short
spikes of a few percent, and the second try rose quickly near the end.

On level 2 (Figure W), MAPPO and IPPO each passed in one try, after 3.2M and 5.1M steps. Shared PPO
needed three tries and 60.1M steps; the win rate from the real start stayed at zero until the
last few hundred thousand steps. Together with its two failed pieces of level 2 (lessons 49 and
50), this is where shared PPO lost most of its budget.

## Final performance

All three agents learned to win both main levels, but shared PPO and IPPO were slightly stronger
at the end. Both won 100% of the games on level 1 and 99.2% on level 2. MAPPO won 98.4% and 95.3%.
All 12 games that MAPPO lost on level 2 ended with a death, not with running out of time. Shared
PPO also finished fastest, with 175.3 steps per won game on level 1 and 145.2 on level 2, against
194.7 and 187.6 for MAPPO.

When the agents always choose their most likely action (greedy play), the game is fully
deterministic, so this is a single game per level rather than a sample. All three agents win
this game on both levels. MAPPO takes 302 steps on level 1, against 181 for IPPO and 172 for
shared PPO.

## Behaviour (observed, not yet measured)

Watching the agents shows two patterns that the numbers above do not capture. First, the agents
learned to finish, not to collect everything. All three leave one coin on level 1 because it lies
away from the doors, and shared PPO and MAPPO skip the last two buttons on level 2, together with
the coins they would reach. This fits the rewards: a coin is worth 0.5, while each step of delay
reduces the discounted win reward of 10 by about 0.1. Second, MAPPO often keeps waiting at a button
long after its partner has passed, which is consistent with its longer games. These observations
come from a small number of watched games; the behaviour analysis over 256 games per method is
reported in Section Z.

## Computation

Shared PPO ran about twice as fast per second (4,500 steps/s, against 2,500 for IPPO and 2,240 for
MAPPO), because it trains one network. We compare the methods by training steps, not by
wall-clock time.

## Limitations

Each method was trained only once, with one seed. Training with PPO varies from run to run, so
some of the differences above may be due to chance rather than to the method. This applies
especially to the size of the gaps, for example shared PPO's cost on level 2. The results should
be read as one run per method, not as a ranking. In addition, the course gives a lot of help (the
reverse curriculum and the reward shaping; see E3), and the results may differ with less help.

## Summary

MAPPO needed the fewest training steps to learn both levels and had the smoothest course, which
fits the idea that a centralised critic helps with credit assignment in cooperative tasks.
Shared PPO and IPPO played slightly better at the end: they won more often and finished faster.
With one seed per method, these differences are suggestive, not conclusive.
