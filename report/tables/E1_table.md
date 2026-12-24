# Table 1. E1: shared PPO vs IPPO vs MAPPO (grid version, full 51-lesson course, two seeds)

<!-- Made 24 Dec from both seeds' result files; replaces the one-seed table. The report uses the short
     Table 5 in sections/E1_draft.md; this is the full version. -->

| | MAPPO seed 1 | MAPPO seed 2 | IPPO seed 1 | IPPO seed 2 | Shared PPO seed 1 | Shared PPO seed 2 |
|---|---|---|---|---|---|---|
| **A. Sample efficiency** (training steps, all runs counted) | | | | | | |
| Until level 1 passed | **159.9M** | **125.4M** | 181.5M | 182.4M | 161.6M | 143.0M |
| Until level 2 passed (whole course) | **178.4M** | **146.6M** | 221.3M | 298.6M | 331.6M | 164.3M |
| On level 1 itself (lesson 46, with repairs) | 22.8M | 5.7M | 8.7M | 6.2M | **4.9M** | **2.4M** |
| On level 2 itself (lesson 51, with repairs) | **4.2M** | 8.3M | 7.9M | 52.7M | 63.1M | **4.6M** |
| **B. Course** | | | | | | |
| Lessons passed | **51 / 51** | **51 / 51** | **51 / 51** | 50 / 51 ² | 49 / 51 ¹ | 50 / 51 ¹ |
| Extra tries (lessons and repairs) | **4** | **2** | 7 | 7 | 12 | 5 |
| Repair runs (refresh + consolidation) | **35** | 42 | 52 | 60 | 55 | **33** |
| **C. Final test** (256 games from the real start, sampled moves, final network) | | | | | | |
| Level 1: won | 98.4% (252) | **98.8% (253)** | **100% (256)** | 89.1% (228) | **100% (256)** | 93.4% (239) |
| Level 1: lost (died / out of time) | 1 / 3 | **2 / 1** | **0 / 0** | 22 / 6 | **0 / 0** | 13 / 4 |
| Level 1: steps per won game | 194.7 | **170.6** | 182.5 | 198.4 | **175.3** | 174.4 |
| Level 2: won | 95.3% (244) | **99.6% (255)** | **99.2% (254)** | **99.6% (255)** | **99.2% (254)** | 98.8% (253) |
| Level 2: lost (died / out of time) | 12 / 0 | **1 / 0** | **2 / 0** | **1 / 0** | **2 / 0** | 3 / 0 |
| Level 2: steps per won game | 187.6 | 195.4 | 162.2 | 142.9 | **145.2** | **136.6** |
| **D. Greedy game** (most likely move, the same game every time) | | | | | | |
| Level 1: won, steps | yes, 302 | yes, **169** | yes, 181 | yes, 185 | yes, **172** | yes, 172 |
| Level 2: won, steps | yes, 161 | yes, 213 | yes, 143 | yes, 138 | yes, **141** | yes, **136** |
| **E. Compute** | | | | | | |
| Training speed on one GTX 1660 (steps per second, about; both seeds) | 2,400–2,650 | | 2,500–2,900 | | **5,000–5,100** | |

Bold = best in the row for that seed. M = million steps.

¹ Shared PPO did not pass two pieces of level 2 in seed 1 (`tutl2c_block`, `tutl2d_stairs`) and one small
lesson in seed 2 (`tutb2_box_drop`, lesson 34), after 3 tries each, and went on without them.
² IPPO did not pass one piece of level 2 in seed 2 (`tutl2d_stairs`, 3 tries, 46.7M steps). It then passed
level 2 on its third try.

**What held in both seeds**
- MAPPO needed the fewest steps, both until level 1 and for the whole course, passed all 51 lessons, and
  needed the fewest extra tries.
- IPPO needed the most steps until level 1 (181.5M and 182.4M).
- Shared PPO had the shortest won games on level 2, and MAPPO the longest.
- All six final agents win both levels in the greedy game.

**What changed between the seeds**
- The order of IPPO and shared PPO for the whole course (seed 1: IPPO second; seed 2: shared PPO second).
- Which method had one very expensive level-2 part: shared PPO in seed 1 (lessons 49–51: 157.5M, 47% of its
  training), IPPO in seed 2 (lessons 50–51: 99.4M, 33%).
- Which method won most at the end: shared PPO and IPPO in seed 1, MAPPO in seed 2.

**Notes for the report text**
- Same course, same rewards and same helpers for all three methods; only the method and the seed differ.
- The final test uses the network after level 2. In seed 2, shared PPO and IPPO had won 100% and 99% of
  level 1 when they passed it (lesson 46), but only 93.4% and 89.1% at the end, so they lost part of level 1
  while learning level 2. MAPPO kept it in both seeds (98% and 100% when passed, 98.4% and 98.8% at the end).
- Training used the reverse curriculum in 35 of the 51 lessons, including both levels. Every test game starts
  from the real start, with no help.
- The greedy game (D) is one fixed game per level, so it shows only that the agent's best-move route wins;
  the sampled test (C) gives the real win rates.
- The behaviour recordings (Section 7.6) and the gem counts use the seed 1 networks.

Source: seed 1 `results/data/course_<method>_summary.csv` and `course_<method>_runs.csv`; seed 2
`results/data/course_s2_<method>_summary.csv` and `course_s2_<method>_runs.csv`; the level 1 test results at
lesson 46 from `results/logs/course_<method>.log` (seed 1) and `results/logs/e1_seed2_queue.log` (seed 2).
