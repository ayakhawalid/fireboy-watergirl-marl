# E2: Training settings (hyperparameter search) (DRAFT)

<!-- About 1 page. Table: report/tables/E2_table.md. Figures: report/figures/e2_sensitivity.png (Figure X),
     report/figures/e2_curves.png (Figure Y), report/figures/e2_final.png (Figure Z).
     All made by `python tools/e2_report.py` from results/data/e2_results.csv and e2_final_results.csv.
     Configs: experiments/configs/e2.yaml (search), e2_final.yaml (final runs). -->

## Question and setup

E1 compares the three methods with one set of training settings, the one our course used. A
method could look worse only because those settings suit it less. E2 asks how sensitive each
method is to its main settings, and gives each method its best one, under the same budget.

We used the button lesson (`tut4_button`), the sixth lesson of the course: one hero has to stand on
a button so that the other can pass a gate. It is a good test because in the course all three
methods failed it in their first 4M steps and passed only on a second try with more exploration.
Each run starts from the network the method had just before this lesson in its course and trains
for 4M steps without stopping early. We changed one setting at a time from the course's values
(learning rate 2.5e-4, entropy coefficient 0.01, clip range 0.2, rollout of 8 steps):

- learning rate 1e-4 and 6e-4,
- entropy coefficient 0.003 and 0.03 (the values the course used for consolidation and for the
  elevator lessons),
- clip range 0.1 and 0.3,
- a rollout of 16 steps (half as many updates for the same number of steps).

With the unchanged settings ("base"), that makes 8 settings × 3 methods × 2 seeds = 48 runs. Every
network is tested on 256 games from the real start, with sampled and with greedy actions. Before
the runs we fixed how the best setting would be chosen: the highest sampled win rate (mean of the 2
seeds), and if two settings tie, the fewer steps to 90% wins. The best setting of each method was
then trained again with 3 new runs of 8M steps (the E2 final runs).

## Results

| Setting | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| base (course settings) | 50% | 50% | 0% |
| learning rate 1e-4 | 0% | 0% | 0% |
| **learning rate 6e-4** | **100%** | **100%** | **100%** |
| entropy 0.003 | 0% | 0% | 0% |
| entropy 0.03 | 100% | 50% | 50% |
| clip 0.1 | 0% | 0% | 0% |
| clip 0.3 | 0% | 34% | 0% |
| rollout 16 | 0% | 0% | 0% |

*Sampled test win rate, mean of 2 seeds, after 4M steps. Full table with each seed, greedy results
and steps to 90%: `report/tables/E2_table.md`.*

Only 12 of the 48 runs learned the lesson, and almost every run ended at either 0% or 100%: the
heroes either found the button-and-gate trick or never won a game from the real start. So E2
mostly measures whether a setting gets the agents to the trick within the budget.

**The higher learning rate (6e-4) was the best setting for all three methods.** It won all 6 of its
runs, and it also reached 90% wins fastest: 2.62M steps for shared PPO, 2.82M for IPPO and 3.21M for
MAPPO (mean of 2 seeds). The higher entropy coefficient (more exploration) came second with 4 of 6
runs. For shared PPO it tied with the higher learning rate on win rate (100%) but needed more steps
(3.31M), so by the rule fixed before the runs the higher learning rate was chosen for every method.

Everything that makes learning slower or more careful failed: the lower learning rate, the lower
entropy, the stricter clip range and the longer rollout did not win a single test game in 4M steps.
The looser clip range (0.3) helped only one IPPO seed (67% sampled win, 0% greedy). With the course
settings, 2 of 6 runs learned the lesson, which matches what happened in the course.

The learning curves (Figure Y) show why: every run stays at 0% wins from the real start for the
first 2.3M steps, while the reverse curriculum still starts the games close to the doors. Once the
games start at the real start, the agents have to find the button quickly; bigger updates (higher
learning rate) and more exploration (higher entropy) both help with that.

One IPPO run with the higher entropy reached 90% wins during training (after 3.51M steps) but then
lost it and won no test game at the end. With a high entropy, a learned behaviour can be unlearned
again; with the higher learning rate this did not happen in any run.

**Ranking of the methods.** With the higher learning rate, all three methods win 100% of the test
games on this lesson. Across all 16 runs of each method, shared PPO learned the lesson in 5 runs,
IPPO in 4 (and 67% in one more) and MAPPO in 3: MAPPO won only with the higher learning rate and
with the higher entropy, and it was also the slowest to reach 90%. MAPPO's centralised critic has
more inputs to learn from, which may need more steps before the actor gets a useful signal.

### Final runs (3 seeds, 8M steps)

| Method | Sampled win | Greedy win | Steps to 90% (mean ± std) | Steps per won game (greedy) |
|---|---|---|---|---|
| Shared PPO | 100% (3 of 3 seeds) | 100% | 3.11M ± 0.74M | 35 |
| IPPO | 100% (3 of 3 seeds) | 100% | **2.83M ± 0.39M** | 37 |
| MAPPO | 100% (3 of 3 seeds) | 100% | 4.09M ± 1.13M | 36 |

With 3 new seeds and twice the budget, all 9 runs of the chosen setting learned the lesson, so the
result of the search holds. Won games take 35–37 steps for all three methods. IPPO reached 90% wins
fastest and most consistently; MAPPO was the slowest, and two of its three seeds needed about 4.7M
steps (Figure Z). With 3 seeds, the difference between shared PPO and IPPO is within the spread
between seeds; MAPPO's lag is larger, but also comes with the largest spread.

## Limitations

- **One lesson.** E2 is run on one short lesson. The best setting for the long levels may be
  different, and we did not retrain the course with it: E1 keeps the course settings, so E1 and E2
  answer different questions.
- **Two seeds in the search.** Because runs end at 0% or 100%, a mean of 2 seeds can only be 0%,
  50% or 100%. The ranking between "50%" settings is not reliable; the final runs with 3 more
  seeds check only the chosen setting.
- **One setting at a time.** We did not try combinations (for example a higher learning rate with
  a higher entropy), which could be better still.
- **Pre-trained networks.** Each method starts from its own course network, so the start is not
  the same for the three methods.

## Summary

The course settings were too cautious for this lesson: they learned it in only 2 of 6 runs. A
higher learning rate (6e-4) learned it in every run for all three methods, both in the search and
in the final runs with 3 more seeds and 8M steps. More exploration also helped; anything that made
updates smaller or rarer failed. With good settings, the three methods solve the lesson equally
well; MAPPO was the most sensitive to its settings and the slowest.
