**Physics runs.** Test wins in 128 games from the real start (sampled / greedy actions).

| Run | Level | Physics training | Shared PPO | IPPO | MAPPO |
|---|---|---|---|---|---|
| Grid network, no physics training | level 1 | none | 0% / 0% | 0% / 0% | 0% / 0% |
| Grid network, trained further | level 1 | 10M steps | 0% / 0% | 0% / 0% | 0% / 0% |
| Grid network, trained further | level 1, piece 1 | 3.5M steps | 100% / 100% | 100% / 100% | 100% / 100% |
| Grid network, trained further | elevator lesson | 3M steps | 100% / 100% | – | – |
| From scratch | walk lesson | 2M steps | 100% / 100% | – | – |

Steps to 90% wins (real start, average of 5 updates, as in E3): level 1, piece 1: Shared PPO 25k, IPPO 29k, MAPPO 29k; elevator (shared PPO): 45k. Deaths after training: 0% in every run. On level 1 every trained network collects the same two gems and then waits until the 500-step limit. All lesson numbers behind figure (a): `report/tables/E4_lessons_table.md`.
