# E3: Reward shaping and reverse curriculum (ablation) (DRAFT)

<!-- About 1 page. Figure: report/figures/e3.png (`python plot.py runs/e3_<variant>_shared_s<n> ... --out e3`).
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv. -->

## Question and setup

Our training course uses two kinds of help: reward shaping (extra rewards that point the agents
towards useful events, such as getting closer to the doors, exploring new tiles and using a
button for the first time) and a reverse curriculum (training games start along the solver's
route, first close to the doors and then further back). E3 asks how much each kind of help
contributes.

We trained shared PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63
steps), in four variants: with and without shaping, and with and without the curriculum. In the
variants without shaping, all shaping rewards are set to 0; the base rewards stay (win +10,
death -1, small costs for wasted time). Every run starts from the network shared PPO had just
before this lesson in its course, trains for 10M steps without stopping early, and is tested on
256 games from the real start. Each variant was run with 3 seeds (12 runs). "Steps to 90%" is the
first point at which the win rate of the training games from the real start, averaged over 5
updates, reaches 90%.

## Results

| Variant | Final test win rate | Steps to 90% (mean ± std) | Steps per won game |
|---|---|---|---|
| Shaping + curriculum | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

Without either kind of help, no seed won a single game in 10M steps, not even during training.
No hero died either: every test game ran out of time, so the heroes never found their doors.
With either kind of help alone, all seeds learned the lesson, and the final agents are as good as
with both (100% wins, 33–36 steps per won game). Both kinds of help show the agents where the goal
is, shaping through the reward and the curriculum through starts near the doors; once the agents
win, the win reward takes over.

Using both together was the fastest and the most stable (Figure E3). The curriculum alone varied
the most between seeds (0.88M to 2.75M steps), and with 3 seeds the difference between "both" and
"curriculum only" is not clear. Shaping alone was the slowest of the three variants that learned.

## Limitations

- **Short lesson.** The lesson is 63 steps long, against 248 for level 1. In the course, the long
  levels needed both kinds of help and also had to be split into pieces; E3 does not show
  whether either kind of help alone would be enough there.
- **Pre-trained network.** The start network had already learned 37 lessons with both kinds of
  help, so some of what shaping teaches is already in it. From an untrained network, the gaps
  would probably be larger.
- **Generous budget.** 10M steps is about 5 times what the learning variants needed. With a tighter
  budget, the differences in speed would become differences in win rate.

## Summary

At least one kind of help is necessary: without both, the agents never found the goal. Either
one alone is enough on this short lesson, and both together learn fastest and most reliably,
which supports the design of our training course.
