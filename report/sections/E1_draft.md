# E1: Shared PPO, IPPO and MAPPO on the full course (DRAFT)

<!-- About 1.5 pages. Cut on 20 Dec (agent); the longer version is in git history. Figure and table numbers
     are placeholders. Figures: X = report/figures/e1_progress.png, Y = e1_steps_per_lesson.png,
     V = e1_level1.png, W = e1_level2.png (`python plot.py --e1`). -->

## Setup

Each method was trained once (one seed) on the same 51-lesson course: 42 small practice lessons, three
pieces of level 1, level 1 itself, four pieces of level 2, and level 2 itself. A lesson is passed at 90%
wins from the real start; a failed lesson gets up to two more tries, and forgotten lessons are trained
again ("repair"). All methods got the same rewards and the same help: shaping in all 51 lessons and the
reverse curriculum in 35, including both main levels. We count every training step, including tries and
repairs. The final agents were tested on 256 games per level from the real start (Table 1).

## Sample efficiency

MAPPO needed the fewest steps to finish the course: it passed level 2 after 178.4M steps, against 221.3M
for IPPO and 331.6M for shared PPO (Figure X). Up to level 1 the methods were closer (about 160M for MAPPO
and shared PPO, 181.5M for IPPO). Each method had a different weak spot (Figure Y):

- **Shared PPO** failed two pieces of level 2 (94.4M steps together) and then needed 63.1M steps on level 2;
  these three lessons took 48% of its budget.
- **MAPPO** found level 1 the hardest (22.8M steps, against 8.7M for IPPO and 4.9M for shared PPO) but
  learned level 2 in 4.2M.
- **IPPO** had no single large cost.

MAPPO also had the smoothest course: all 51 lessons passed with 4 extra tries and 35 repairs, against 7 and
52 for IPPO, and 12 and 55 for shared PPO, which passed 49 of the 51 lessons.

## Learning curves on the main levels

Figures V and W show the win rate from the real start during training on level 1 and level 2. Because of
the reverse curriculum, it stays near zero for most of the training and then rises quickly once training
games start from the real start too; the curves show when that point was reached. On level 1, shared PPO
got there first and passed after 4.9M steps, IPPO after 8.7M, and MAPPO needed two tries (22.8M). On level
2, MAPPO and IPPO passed in one try (3.2M and 5.1M steps); shared PPO needed three tries and 60.1M steps.

## Final performance

All three agents win both main levels. Shared PPO and IPPO were slightly stronger at the end: 100% on level
1 and 99.2% on level 2, against 98.4% and 95.3% for MAPPO, whose 12 lost games on level 2 all ended in a
death. Shared PPO also finished fastest: 175.3 steps per won game on level 1 and 145.2 on level 2, against
194.7 and 187.6 for MAPPO. With greedy actions, all three win both levels. Shared PPO trains about twice as
fast per second (4,500 steps/s, against 2,500 for IPPO and 2,240 for MAPPO) because it has one network; we
compare methods by training steps, not by time.

## Summary

MAPPO learned both levels with the fewest steps and had the smoothest course, which fits the idea that a
centralised critic helps with credit assignment. Shared PPO and IPPO played slightly better at the end.
With one seed per method, these differences are suggestive, not conclusive (see Limitations).
