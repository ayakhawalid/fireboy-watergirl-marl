# Experimental setup (DRAFT)

<!-- Sources: results/RESULTS.md, experiments/configs/e2.yaml, e3.yaml, e6.yaml, marl/ppo.py (PPOConfig).
     E2 and E6 were not run yet when this was written (18 Dec); check the numbers when they are. -->

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1660, 6 GB (all training) |
| CPU, memory | Intel Core i7-3770K, 3.5 GHz; 24 GB |
| Software | Python 3.12.10, PyTorch 2.14.1 (CUDA 12.6), NumPy 2.4.6 |
| Game version | Grid version, 4,096 games in parallel on the GPU |
| Training speed | about 4,500 steps/s (shared PPO), 2,500 (IPPO), 2,240 (MAPPO) |

## PPO settings (the same for every method and experiment, unless the experiment changes them)

| Setting | Value |
|---|---|
| Parallel games | 4,096 |
| Steps per game per update | 8 (32,768 steps per update) |
| Epochs per update, minibatch | 4, 8,192 hero observations |
| Learning rate | 2.5·10⁻⁴, decreased linearly during each run (Adam, ε = 10⁻⁵) |
| Discount γ, GAE λ | 0.99, 0.95 |
| Clip range | 0.2 |
| Entropy weight, value-loss weight | 0.01, 0.5 |
| Gradient norm clipping | 0.5 |
| Network | 3 convolution layers (16, 32, 32 filters) + 2 fully connected layers of 256 units |
| Time limit | 500 steps per game |
| Test | 256 games from the real start; sampled and greedy actions |

## Experiments

| Experiment | Question | Methods | Level | Start network | Steps per run | Seeds | Runs |
|---|---|---|---|---|---|---|---|
| E1 | Which method learns the course best? | shared PPO, IPPO, MAPPO | The 51-lesson course up to level 2 | Untrained | Until the course ends (178M–332M in total) | 1 | 3 courses |
| E2 search | Which training settings work best for each method? | all 3 | `tut4_button` (lesson 6) | Each method's lesson 5 network | 4M | 2 | 48 (8 settings × 3 methods × 2 seeds) |
| E2 final | How good is the best setting of each method? | all 3 | `tut4_button` | Each method's lesson 5 network | 8M | 3 | 9 |
| E3 | How much do reward shaping and the reverse curriculum help? | shared PPO | `tutl1a_bottom` (first piece of level 1) | Shared PPO's lesson 37 network | 10M | 3 | 12 (4 variants × 3 seeds) |
| E6 | How much harder is a level that needs cooperation? | all 3 | Level 1 (cooperative) and its solo version | Each method's lesson 37 network | 20M | 1 | 6 (2 levels × 3 methods) |

**E2 settings.** Each setting changes one value from the normal one: learning rate 1·10⁻⁴ or
6·10⁻⁴ (normal 2.5·10⁻⁴), entropy weight 0.003 or 0.03 (normal 0.01), clip range 0.1 or 0.3 (normal
0.2), or 16 steps per update instead of 8; plus the normal setting itself. The best setting has the
highest final win rate (mean of 2 seeds), then the fewest steps to 90%.

**E3 variants.** With and without reward shaping (all shaping rewards set to 0), and with and
without the reverse curriculum; no rehearsal and no random starts.
