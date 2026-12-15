# Table 1. E1: shared PPO vs IPPO vs MAPPO (grid version, full 51-lesson course, one seed each)

| | MAPPO | IPPO | Shared PPO |
|---|---|---|---|
| **A. Sample efficiency** (training steps, all runs counted) | | | |
| Until level 1 passed | **159.9M** | 181.5M | 161.6M |
| Until level 2 passed (whole course) | **178.4M** | 221.3M | 331.6M |
| On level 1 itself (lesson 46, with repairs) | 22.8M | 8.7M | **4.9M** |
| On level 2 itself (lesson 51, with repairs) | **4.2M** | 7.9M | 63.1M |
| **B. Course** | | | |
| Lessons passed | **51 / 51** | **51 / 51** | 49 / 51 ¹ |
| Extra tries (lessons and repairs) | **4** | 7 | 12 |
| Repair runs (refresh + consolidation) | **35** | 52 | 55 |
| **C. Final test** (256 games from the real start, sampled moves) | | | |
| Level 1: won | 98.4% (252) | **100% (256)** | **100% (256)** |
| Level 1: lost (died / out of time) | 1 / 3 | **0 / 0** | **0 / 0** |
| Level 1: steps per won game | 194.7 | 182.5 | **175.3** |
| Level 2: won | 95.3% (244) | **99.2% (254)** | **99.2% (254)** |
| Level 2: lost (died / out of time) | 12 / 0 | **2 / 0** | **2 / 0** |
| Level 2: steps per won game | 187.6 | 162.2 | **145.2** |
| **D. Greedy game** (most likely move, the same game every time) | | | |
| Level 1: won, steps | yes, 302 | yes, 181 | yes, **172** |
| Level 2: won, steps | yes, 161 | yes, 143 | yes, **141** |
| **E. Compute** | | | |
| Training speed on one GTX 1660 (steps per second, about) | 2,240 | 2,500 | **4,500** |

Bold = best in the row. M = million steps.

¹ Shared PPO did not pass two pieces of level 2 (`tutl2c_block`, `tutl2d_stairs`; 3 tries each) and went on
without them. It still passed level 2 itself, after 3 tries.

**Notes for the report text**
- One seed per method, so the differences may partly be chance.
- Same course, same rewards and same helpers for all three methods; only the method differs.
- Training used the reverse curriculum (games starting along the solver's route) in 35 of the 51 lessons,
  including both levels. Every test game starts from the real start, with no help.
- The greedy game (D) is one fixed game per level, so it shows only that the agent's best-move route wins;
  the sampled test (C) gives the real win rates.

Source: `results/data/course_<method>_summary.csv` and `course_<method>_runs.csv`
(the same numbers as `results/RESULTS.md`, section 2).
