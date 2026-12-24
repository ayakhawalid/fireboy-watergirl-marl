<!-- Sources: results/RESULTS.md, experiments/configs/e2.yaml, e3.yaml, e6.yaml, marl/ppo.py (PPOConfig).
     Cut on 20 Dec (agent): the E2/E3 details are in their sections.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 6. Experimental setup

All experiments use the grid version on one GPU (hardware and software in Section 10). Table 3 lists the
PPO settings, the same for every method unless a lesson group (Section 5) or an experiment changes them, and Table 4 the
experiments. Every test plays 256 games from the real start with sampled actions and 256 with greedy
actions; greedy games are all the same, so the win rates we report are the sampled ones.

<p class="cap">Table 3. PPO settings.</p>

| Setting | Value |
|---|---|
| Parallel games; steps per game per update | 4,096; 8 (32,768 steps per update) |
| Epochs per update; minibatch | 4; 8,192 hero observations |
| Learning rate | 2.5·10⁻⁴, decreased linearly during each run (Adam, ε = 10⁻⁵) |
| Discount γ; GAE λ; clip range | 0.99; 0.95; 0.2 |
| Entropy weight; value-loss weight; gradient-norm clipping | 0.01; 0.5; 0.5 |
| Time limit | 500 steps per game |

<p class="cap">Table 4. The experiments.</p>

| | Question | Methods | Lesson or level | Runs |
|---|---|---|---|---|
| E1 | Which method learns the course best? | all 3 | the 51-lesson course, from an untrained network | 3 methods × 2 seeds = 6 courses |
| E2 search | Which settings work best for each method? | all 3 | the button lesson `tut4_button` (lesson 6) | 8 settings × 3 methods × 2 seeds = 48, 4M steps each |
| E2 final | How good is the best setting? | all 3 | `tut4_button` | 3 methods × 3 seeds = 9, 8M steps each |
| E3 | How much do shaping and the reverse curriculum help? | shared PPO | `tutl1a_bottom` (first piece of level 1) | 4 variants × 3 seeds = 12, 10M steps each |
| E4 | How much harder is the physics version? | all 3 | level 1 and 12 lessons on the physics version | 8 runs of 2–10M steps, 1 seed each, plus tests without training |
| E6 | How much harder is a level that needs cooperation? | all 3 | level 1 and its solo version | 2 levels × 3 methods × 2 seeds = 12, 20M steps each |
