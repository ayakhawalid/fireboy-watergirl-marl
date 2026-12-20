# E2: training settings (hyperparameter search)

Button lesson (`tut4_button.txt`), 4M steps per run, 2 seeds, every run starts from the network the
method had before this lesson in its course. Win rate: 256 test games from the real start, mean of the
2 seeds (seed 1 / seed 2). Steps to 90%: mean over the runs that got there (smoothed over 5 updates).

| Setting | Shared PPO sampled win | IPPO sampled win | MAPPO sampled win | Shared PPO steps to 90% | IPPO steps to 90% | MAPPO steps to 90% |
|---|---|---|---|---|---|---|
| base (course settings) | **50%** (0 / 100) | **50%** (100 / 0) | **0%** (0 / 0) | 2.98M (1 of 2 runs) | 2.56M (1 of 2 runs) | never |
| lr 1e-4 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) | never | never | never |
| lr 6e-4 | **100%** (100 / 100) | **100%** (100 / 100) | **100%** (100 / 100) | 2.62M | 2.82M | 3.21M |
| entropy 0.003 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) | never | never | never |
| entropy 0.03 | **100%** (100 / 100) | **50%** (0 / 100) | **50%** (0 / 100) | 3.31M | 3.11M | 3.28M (1 of 2 runs) |
| clip 0.1 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) | never | never | never |
| clip 0.3 | **0%** (0 / 0) | **34%** (0 / 67) | **0%** (0 / 0) | never | 2.56M (1 of 2 runs) | never |
| rollout 16 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) | never | never | never |

Greedy test (the network's most likely move), same runs:

| Setting | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| base (course settings) | **50%** (0 / 100) | **50%** (100 / 0) | **0%** (0 / 0) |
| lr 1e-4 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) |
| lr 6e-4 | **100%** (100 / 100) | **100%** (100 / 100) | **100%** (100 / 100) |
| entropy 0.003 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) |
| entropy 0.03 | **100%** (100 / 100) | **50%** (0 / 100) | **50%** (0 / 100) |
| clip 0.1 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) |
| clip 0.3 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) |
| rollout 16 | **0%** (0 / 0) | **0%** (0 / 0) | **0%** (0 / 0) |

12 of 48 search runs won at least 90% of the sampled test games.

## E2 final runs

The best setting per method (chosen by the rule in `experiments/configs/e2.yaml`: lr 6e-4 for all
three), 3 seeds x 8M steps.

| Method | Setting | Sampled win | Greedy win | Steps to 90% | Steps per won game (greedy) |
|---|---|---|---|---|---|
| Shared PPO | lr 6e-4 | **100%** (100 / 100 / 100) | **100%** (100 / 100 / 100) | 3.11M | 35 |
| IPPO | lr 6e-4 | **100%** (100 / 100 / 100) | **100%** (100 / 100 / 100) | 2.83M | 37 |
| MAPPO | lr 6e-4 | **100%** (100 / 100 / 100) | **100%** (100 / 100 / 100) | 4.09M | 36 |
