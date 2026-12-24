<!-- About 1.5 pages. Cut on 20 Dec (agent); the longer version is in git history. Figure 1 =
     report/figures/e1_steps_per_lesson.png, Figure 2 = e1_level1.png and e1_level2.png (`python plot.py --e1`),
     both seed 1 only (seed 2 would need the runs/c_s2_* logs). Table 5 is the short version of
     report/tables/E1_table.md.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in
     `python tools/report_pdf.py`; the earlier text is in git history. -->

## 7. Results

### 7.1 E1: shared PPO, IPPO and MAPPO on the full course

Each method went through the course twice (seeds 1 and 2), with the same rewards and the same help: shaping
in all 51 lessons and the reverse curriculum in 35. Table 5 gives the results of both seeds.

**Sample efficiency.** MAPPO needed the fewest steps to finish the course in both seeds: 178.4M and 146.6M,
against 221.3M and 298.6M for IPPO and 331.6M and 164.3M for shared PPO. So MAPPO was first both times, but
the order of IPPO and shared PPO changed with the seed. The largest costs came from level 2 and its pieces,
which were very expensive for one method in each seed (Figure 1 shows seed 1):

- **Seed 1, shared PPO** failed two pieces of level 2 (94.4M steps together) and then needed 63.1M steps on
  level 2; these three lessons took 47% of its training.
- **Seed 2, IPPO** failed one piece of level 2 (46.7M steps) and then needed three tries and 52.7M steps on
  level 2.

MAPPO never needed more than 8.3M steps on level 2. Its hardest lesson in seed 1 was level 1 (two tries,
22.8M steps), but in seed 2 it passed level 1 in 5.7M. MAPPO was also the only method that passed all 51
lessons in both seeds, with the fewest extra tries (4 and 2, against 7 and 7 for IPPO and 12 and 5 for
shared PPO).

**Learning curves.** On both main levels, the win rate from the real start stays near zero for most of the
training and then rises quickly, before the training starts reach the real start: the course lets the
level's pieces teach the start and the curriculum the end (Figure 2).

**Final performance.** All six final agents win both main levels: 89–100% of the sampled test games, and
the greedy game. Which method won most changed with the seed. In seed 1, shared PPO and IPPO won 100% on
level 1 and 99.2% on level 2, against 98.4% and 95.3% for MAPPO. In seed 2, MAPPO won most on level 1
(98.8%, against 93.4% for shared PPO and 89.1% for IPPO): shared PPO and IPPO had won 99–100% of level 1
when they passed it, so they lost some of it while learning level 2, while MAPPO kept it in both seeds.
Shared PPO finished level 2 fastest in both seeds (145.2 and 136.6 steps per won game) and MAPPO slowest
(187.6 and 195.4). Shared PPO trains about twice as
fast per second as IPPO and MAPPO (one network body instead of two); we compare methods by training steps,
not by time.

<p class="cap">Table 5. E1 results, seed 1 / seed 2. Bold = best in the row for that seed; M = million
steps.</p>

<div class="num" markdown="1">

| | MAPPO | IPPO | Shared PPO |
|---|---|---|---|
| Steps until level 1 passed | **159.9M** / **125.4M** | 181.5M / 182.4M | 161.6M / 143.0M |
| Steps until level 2 passed | **178.4M** / **146.6M** | 221.3M / 298.6M | 331.6M / 164.3M |
| Steps on level 1 itself | 22.8M / 5.7M | 8.7M / 6.2M | **4.9M** / **2.4M** |
| Steps on level 2 itself | **4.2M** / 8.3M | 7.9M / 52.7M | 63.1M / **4.6M** |
| Lessons passed, of 51 ¹ | **51** / **51** | **51** / 50 | 49 / 50 |
| Extra tries | **4** / **2** | 7 / 7 | 12 / 5 |
| Repair runs | **35** / 42 | 52 / 60 | 55 / **33** |
| Level 1: won | 98.4% / **98.8%** | **100%** / 89.1% | **100%** / 93.4% |
| Level 1: steps per win | 194.7 / **170.6** | 182.5 / 198.4 | **175.3** / 174.4 |
| Level 2: won | 95.3% / **99.6%** | **99.2%** / **99.6%** | **99.2%** / 98.8% |
| Level 2: steps per win | 187.6 / 195.4 | 162.2 / 142.9 | **145.2** / **136.6** |
| Greedy: steps on level 1 | 302 / **169** | 181 / 185 | **172** / 172 |
| Greedy: steps on level 2 | 161 / 213 | 143 / 138 | **141** / **136** |
| Training steps per second | 2,400–2,650 | 2,500–2,900 | **5,000–5,100** |

</div>

<p class="tnote">Wins and steps: 256 sampled test games per level from the real start, with the final
network; the greedy game was won in all cases. Steps on a level include its extra tries and repairs; level 2
is the last lesson. ¹ Not passed after 3 tries, and skipped: shared PPO <code>tutl2c_block</code> and
<code>tutl2d_stairs</code> (seed 1) and <code>tutb2_box_drop</code> (seed 2); IPPO <code>tutl2d_stairs</code>
(seed 2).</p>

<figure><img src="../figures/e1_steps_per_lesson.png"><figcaption>Figure 1. E1, seed 1: training steps spent on
each lesson by the three methods, extra tries and repairs included.</figcaption></figure>

<figure><div class="row"><div><img src="../figures/e1_level1.png"><div class="subcap">(a) Level 1</div></div><div><img src="../figures/e1_level2.png"><div class="subcap">(b) Level 2</div></div></div><figcaption>Figure 2.
E1, seed 1: win rate from the real start while training on level 1 and level 2. The x-axis counts only the steps
trained on that level.</figcaption></figure>
