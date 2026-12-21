# E2: Training settings (hyperparameter search) (DRAFT)

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Table: report/tables/E2_table.md.
     Figures: report/figures/e2_sensitivity.png (Figure X), e2_curves.png (Y), e2_final.png (Z), all from
     `python tools/e2_report.py`. Configs: experiments/configs/e2.yaml, e2_final.yaml. -->

## Question and setup

E1 uses one set of training settings for all three methods, so a method could look worse only because
those settings suit it less. E2 asks how sensitive each method is to its main settings.

We used the button lesson (`tut4_button`), where one hero must stand on a button so that the other can
pass a gate; in the course, all three methods failed it in their first 4M steps. Each run starts from the
method's network just before this lesson and trains for 4M steps. We changed one setting at a time from
the course values (learning rate 2.5e-4, entropy 0.01, clip 0.2, rollout 8): learning rate 1e-4 and 6e-4,
entropy 0.003 and 0.03, clip 0.1 and 0.3, and rollout 16. That is 8 settings × 3 methods × 2 seeds = 48
runs, each tested on 256 games from the real start. The rule for the best setting was fixed in advance:
highest sampled win rate, then fewest steps to 90% wins. The best setting was then trained again with 3
new seeds for 8M steps.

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

*Sampled test win rate, mean of 2 seeds, after 4M steps. Full table: `report/tables/E2_table.md`.*

Almost every run ended at 0% or 100%: the heroes either found the button-and-gate trick or never won from
the real start. **The higher learning rate (6e-4) was best for all three methods**: it won all 6 of its
runs and reached 90% fastest (2.62M steps for shared PPO, 2.82M for IPPO, 3.21M for MAPPO). The higher
entropy came second (4 of 6 runs). Everything that makes updates smaller or rarer (lower learning rate,
lower entropy, stricter clip, longer rollout) did not win a single test game. The course settings learned
the lesson in 2 of 6 runs, as in the course itself.

The learning curves (Figure Y) show why: every run stays at 0% from the real start for the first 2.3M
steps, while the reverse curriculum still starts the games near the doors. Once games start at the real
start, the agents must find the button quickly, and bigger updates and more exploration both help.

**Final runs (3 new seeds, 8M steps, learning rate 6e-4).**

| Method | Sampled / greedy win | Steps to 90% (mean ± std) | Steps per won game |
|---|---|---|---|
| Shared PPO | 100% / 100% | 3.11M ± 0.74M | 35 |
| IPPO | 100% / 100% | **2.83M ± 0.39M** | 37 |
| MAPPO | 100% / 100% | 4.09M ± 1.13M | 36 |

All 9 runs learned the lesson, so the result of the search holds. With good settings the three methods
play equally well; IPPO was fastest, and MAPPO was slowest and the most sensitive to its settings (it won
only with the higher learning rate or entropy). The gap between shared PPO and IPPO is within the spread
between seeds (Figure Z).

**Limitations.** E2 uses one short lesson, and the course was not retrained with the new setting, so E1
keeps the course settings. With 2 seeds in the search, a mean can only be 0%, 50% or 100%, and we did not
try combinations of settings.
