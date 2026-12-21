# E3: Reward shaping and reverse curriculum (ablation) (DRAFT)

<!-- About 0.75 page. Cut on 20 Dec (agent); the longer version is in git history. Figure: report/figures/e3.png.
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv. -->

**Question and setup.** The course uses two kinds of help: reward shaping (extra rewards for getting closer
to the doors, exploring and first use of a button) and the reverse curriculum. E3 asks how much each
contributes. We trained shared PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63
steps), with and without each kind of help. Without shaping, all shaping rewards are 0 and the base rewards
stay. Every run starts from shared PPO's network just before this lesson, trains for 10M steps and is tested
on 256 games from the real start; 3 seeds per variant (12 runs).

| Variant | Test win rate | Steps to 90% (mean ± std) | Steps per won game |
|---|---|---|---|
| Shaping + curriculum | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

**Results.** Without either kind of help, no seed won a single game in 10M steps, not even in training; every
test game ran out of time without a death, so the heroes never found their doors. With either kind of help
alone, all seeds learned the lesson and the final agents are as good as with both. Both kinds of help show
the agents where the goal is; once they win, the win reward takes over. Both together was fastest and most
stable (Figure E3); the curriculum alone varied most between seeds (0.88M to 2.75M steps), so with 3 seeds
its difference from "both" is not clear.

**Limitations.** The lesson is short (63 steps, against 248 for level 1); in the course the long levels needed
both kinds of help and also had to be split into pieces. The start network had already learned 37 lessons
with both kinds of help, so from scratch the gaps would probably be larger.
