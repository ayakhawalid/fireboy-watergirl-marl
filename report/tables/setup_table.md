# Experimental setup (DRAFT)

<!-- Sources: results/RESULTS.md, experiments/configs/e2.yaml, e3.yaml, e6.yaml, marl/ppo.py (PPOConfig).
     Cut on 20 Dec (agent): the E2/E3 details are in their sections. E6 seed 2 finishes about 01:00-02:00 Mon 21 Dec. -->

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
| E6 | How much harder is a level that needs cooperation? | all 3 | Level 1 (cooperative) and its solo version | Each method's lesson 37 network | 20M | 2 | 12 (2 levels × 3 methods × 2 seeds) |
