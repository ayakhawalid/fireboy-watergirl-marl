# Cooperative multi-agent reinforcement learning in a two-hero puzzle game (DRAFT)

<!-- Built by `python tools/build_report.py` from report/sections/. Edit the sections, not this file. -->

# Overview (DRAFT)

<!-- About 0.75 page. Owners: Aya + Mohamed. Cut on 20 Dec (agent); the longer version is in git history.
     Physics bullet added on 24 Dec from E4 (agent). -->

Two heroes must reach their own doors in a puzzle level. Each hero dies in the other's pools, and some
paths open only while the other hero stands on a button. Both are rewarded only when both are at their
doors, so the useful action of one agent (waiting on a button) pays off only through what the other does
later. This makes the game a small but hard test of cooperation.

We built the game in two forms: a grid version that runs 4,096 games at once on a GPU, used for the main
experiments, and a physics version closer to a real platform game. We compare three forms of PPO: shared PPO
(one network for both heroes), IPPO (one network per hero) and MAPPO (a shared actor with a critic that sees
both heroes during training). Training directly on the main levels failed: in our first tries on level 1 (shared PPO, three runs of
5.5M–7.6M steps, two of them with the reverse curriculum), the agents never won a game from the real start. We therefore
wrote a course of 51 lessons that adds one skill at a time, repeats earlier lessons, and uses a reverse
curriculum: training games start near the doors, along our solver's route, and then further back.

**Results.**

- **E1:** all three methods learn both main levels (95–100% of test games won). MAPPO needed the fewest
  training steps (178M, against 221M for IPPO and 332M for shared PPO); shared PPO and IPPO played slightly
  better at the end.
- **E2:** a higher learning rate (6·10⁻⁴) was best for all three methods; MAPPO was the most sensitive.
- **E3:** without reward shaping and without the reverse curriculum, nothing was learned; either alone was
  enough on a short lesson.
- **E6:** a cooperative level was much harder to learn from scratch than a solo version of the same level.
- **Behaviour:** shared PPO learned fixed roles; shared PPO and MAPPO learned to skip buttons that are not
  needed.
- **Physics:** the grid networks carry simple skills (walking, jumping) over to the physics version and relearn
  single lessons in under 50,000 steps, but win 0% of level 1, also after 10M steps of physics training.

# Real-world relevance and related work (DRAFT)

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Check every reference
     against the original paper before the final version. -->

## Real-world relevance

Our game is a small, controlled model of a common problem: agents with different abilities must coordinate
without a central controller, and one agent's mistake ends the task for everyone. The same pattern, one
agent holding a position so another can pass, appears in warehouse robots clearing the way for each other,
search-and-rescue robots that tolerate different hazards (as the heroes tolerate different fires), vehicles
yielding to each other, and multi-robot manipulation. Three questions carry over: how much a centralised
critic helps, how much reward design and curricula matter when the goal is rare, and how agents divide
roles. A 2D game is far simpler than real robots, though: observations are perfect, the dynamics are
deterministic, and there is no noise or communication delay.

## Related work

**The game.** Our environment is a Python port of the open-source Java game *FireAndWater-Game*
(dylanroman03, MIT licence). We added hold buttons, cooperative levels, a grid version, a level editor and a
solver. The closest RL project, *FireboyWatergirlRL* (AyushG225, MIT licence), controls both characters with
one policy, needed imitation learning, and its buttons stay pressed once touched, so the characters never
have to act at the same time. In our project the heroes are separate agents, and our levels need one hero
to hold a button while the other passes.

**Multi-agent PPO.** PPO (Schulman et al., 2017) is the base of all three methods. De Witt et al. (2020)
showed that independent PPO (IPPO) is a strong baseline on the StarCraft Multi-Agent Challenge (Samvelyan et
al., 2019). Yu et al. (2022) showed that MAPPO, PPO with a centralised critic, matches or beats off-policy
methods such as QMIX on several cooperative benchmarks. This follows centralised training with decentralised
execution, as in MADDPG (Lowe et al., 2017) and COMA (Foerster et al., 2018). Sharing one network with an
agent identifier is a common, cheap baseline. Value-decomposition methods such as QMIX (Rashid et al., 2018)
are an alternative we did not test. Overcooked (Carroll et al., 2019) and Hanabi (Bard et al., 2020) are
well-known cooperative benchmarks; our levels add deadly hazards for each agent and an explicit "wait for
your partner" mechanic, which makes it easy to see whether cooperation was learned.

**Sparse rewards.** Potential-based shaping does not change the optimal policy (Ng et al., 1999); some of our
extra rewards are not potential-based, so we measure their effect (E3). Our 51-lesson course follows
curriculum learning (Bengio et al., 2009), and our reverse curriculum, where games start along a known
solution near the goal and move back to the real start, is close to reverse curriculum generation
(Florensa et al., 2017) and learning from a single demonstration (Salimans and Chen, 2018); our solution
comes from our own solver, not a human.

## References

- Bard, N. et al. (2020). The Hanabi challenge: A new frontier for AI research. *Artificial Intelligence*.
- Bengio, Y., Louradour, J., Collobert, R. and Weston, J. (2009). Curriculum learning. *ICML*.
- Carroll, M. et al. (2019). On the utility of learning about humans for human-AI coordination. *NeurIPS*.
- de Witt, C. S. et al. (2020). Is independent learning all you need in the StarCraft multi-agent challenge? *arXiv:2011.09533*.
- Florensa, C. et al. (2017). Reverse curriculum generation for reinforcement learning. *CoRL*.
- Foerster, J. et al. (2018). Counterfactual multi-agent policy gradients. *AAAI*.
- Lowe, R. et al. (2017). Multi-agent actor-critic for mixed cooperative-competitive environments. *NeurIPS*.
- Ng, A. Y., Harada, D. and Russell, S. (1999). Policy invariance under reward transformations. *ICML*.
- Rashid, T. et al. (2018). QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning. *ICML*.
- Salimans, T. and Chen, R. (2018). Learning Montezuma's Revenge from a single demonstration. *arXiv:1812.03381*.
- Samvelyan, M. et al. (2019). The StarCraft multi-agent challenge. *AAMAS*.
- Schulman, J. et al. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.
- Yu, C. et al. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. *NeurIPS Datasets and Benchmarks*.
- dylanroman03. FireAndWater-Game. GitHub, MIT licence.
- AyushG225. FireboyWatergirlRL. GitHub, MIT licence.

# Problem formulation and environments (DRAFT)

<!-- About 2 pages. Cut on 20 Dec (agent); the longer version is in git history. Sources: PROJECT_PLAN.md
     section 3, fbwg/grid.py, marl/ppo.py (reward values), fbwg/physenv.py, results/RESULTS.md section 1. -->

## The task

Two heroes, Pink and Dude, must both reach their own doors in a 2D platform level. Pink dies in blue and
green fire, Dude in purple and green fire. Levels contain buttons, levers, moving platforms, pushable boxes
and gems. In our main levels the heroes **must** cooperate: one hero stands on a button while its partner
rides the platform it moves. If either hero dies, the game is lost for both.

## Formal definition

We model the task as a fully cooperative two-agent Markov game M = ⟨N, S, {A_i}, {O_i}, T, R, γ⟩:

| Part | Definition |
|---|---|
| Agents N | {Pink, Dude} |
| State S | Both heroes' positions, jump state, alive and at-door flags; platform and box positions; lever and button states; remaining gems; the time step |
| Actions A_i | Six per hero: stay, left, right, jump, jump-left, jump-right; both act at the same time |
| Observations O_i | Each hero gets its own observation (below) |
| Transition T | The deterministic game rules |
| Terminal states | Both heroes at their doors (win), a hero in a deadly fire (loss), or 500 steps |
| Reward R | One team reward, shared by both heroes |
| Objective | Maximise E[Σ_t γ^t r_t], γ = 0.99 |

**Observation.** Maps of the whole level, one value per tile: the fixed layout (walls, fires deadly or safe
for this hero) and the changing state (both heroes, gems, levers, buttons, platforms, boxes, doors). In
addition, a vector with both heroes' positions and jump states, the time, which hero this is, the distance
to its door, and a close-up of the 6 × 7 cells around the hero.

**Reward.** The main reward is +10 when both heroes reach their doors. Because this is rare early in
training, we add smaller rewards (values used in the course):

| Event | Reward |
|---|---|
| Win | +10 |
| A hero dies | −1, plus the step costs left until the time limit |
| Every step / standing still / turning back / starting a jump | −0.005 / −0.005 / −0.02 / −0.03 |
| First use of a button or lever; gem | +0.5 each |
| First ride on a moving platform; first time on a moved platform | +2; +1 |
| Exploration: first visit of a tile, fading with visits | up to +0.03 to +0.1 per tile |
| Shaping: walking distance to the doors; boxes' distance to their goal | potential-based, weights 0.02 and 0.1 |

The death penalty is small on purpose: a large one taught the agents never to move near fire. Charging the
remaining step costs on death means dying early is never cheaper than playing on. The shaping terms are
potential-based (Ng et al., 1999) and do not change the best policy; the event rewards do, which is why E3
measures how much the extra rewards matter.

## Environments

**Physics version.** A Python port of an open-source Java game (FireAndWater-Game), with its physics,
levels and graphics: smooth movement in pixels, gravity, jump arcs, 200 ticks per second. We checked the
port tick by tick against the Java game. Its RL wrapper (`fbwg/physenv.py`) gives the agents the same
actions and observations as the grid version, with one action held for 25 ticks, so grid-trained networks
run on it unchanged. It runs about 260 steps per second on the CPU, about 12 times slower than the grid
version on the GPU. E4 tests the grid networks on it and trains them further.

**Grid version.** All results except E4 use a grid version of the same game. A hero fills one tile, and
one step is the time a hero needs to walk one tile in the physics version (25 ticks), so 500 steps are
about one minute of play. The rules mirror the physics: both heroes move at once (vertical move first,
then horizontal); a jump rises one tile per step for 3 steps, then the hero falls; buttons work only while
pressed and their platforms move one tile every 2 steps, carrying heroes and boxes; boxes are pushed one
tile and fall when unsupported. Automated tests check that both versions agree on jump height, platform
travel and boxes. The grid version runs 4,096 games in parallel on the GPU, at about 2,500–5,000 training steps
per second on one GTX 1660.

**Levels.** Level 1 and level 2 are the game's two levels, changed so that cooperation is required
<!-- CHECK (from limitations): where each level comes from -->. Their shortest solutions are 248 steps (level 1,
with the heroes moving one after the other) and 111 steps (level 2). For E6 we built a "solo" version of level 1 that each hero can finish alone. A breadth-first solver
checks that each level can be finished and gives the route the reverse curriculum uses.

# Methods (DRAFT)

<!-- About 1.5 pages. Cut on 20 Dec (agent); the longer version is in git history. Sources: marl/model.py,
     marl/ppo.py, fbwg/grid.py. The observation is described in the problem formulation. -->

## Proximal Policy Optimization

All three methods are built on PPO (Schulman et al., 2017), an on-policy actor-critic method. The actor
gives a probability for each of the six actions; the critic estimates the value of the state. PPO collects
a batch of experience and improves the policy on it for a few epochs, clipping the probability ratio to keep
each update small:

L^CLIP(θ) = E_t [ min( r_t(θ) Â_t , clip(r_t(θ), 1 − ε, 1 + ε) Â_t ) ],  with r_t(θ) = π_θ(a_t | o_t) / π_θold(a_t | o_t).

Advantages Â_t come from generalised advantage estimation (γ = 0.99, λ = 0.95). The loss adds a value term
(weight 0.5) and an entropy bonus (0.01). Our implementation follows CleanRL's PPO and runs
4,096 games at once on the GPU; all settings are in the setup table.

**Network.** A small convolutional part reads the maps (16, 32 and 32 filters, the last two with stride 2);
its output is joined with the vector and passed through two fully connected layers of 256 units, with the
actor and critic as two output layers. The close-up of the cells around the hero was added because networks
that saw only the whole map did not react to a wall right in front of them.

## The three methods

Both heroes get the same team reward; the methods differ only in how the networks are organised.

- **Shared PPO.** One network controls both heroes; its input says which hero it acts for. Every game
  trains it twice, once from each hero's view, which is efficient, but two heroes with different roles must
  fit into one set of weights.
- **IPPO.** Each hero has its own actor and critic and treats the partner as part of the environment (de
  Witt et al., 2020). It is the most decentralised method, but as one hero learns, the other's world
  changes, and neither can tell whether a win came from its own action or its partner's.
- **MAPPO.** Following Yu et al. (2022), the actor is shared as in shared PPO and sees only the hero's own
  observation, but the critic also sees the partner's observation during training. Each hero still acts on
  its own observation, while the critic can judge the team's situation, which should help with credit
  assignment: in our levels, waiting on a button pays off only when the partner passes.

The three span fully independent (IPPO), shared (shared PPO) and shared with a centralised critic (MAPPO),
so the comparison shows what each design choice adds, on the same PPO base.

# Training course (DRAFT)

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Sources: results/RESULTS.md
     section 1, tools/course.py, marl/ppo.py, marl/curriculum.py, levels/tut*.txt. -->

Training PPO directly on level 1 or level 2 did not work: the team reward comes only at the end of a long
cooperative route, and random play never gets there. We therefore train every method through the same
**course** of 51 lessons, from an untrained network to level 2, run by one script (`tools/course.py`) with
the same code and settings for all methods.

**Lessons.** 42 practice lessons made with our level editor, each teaching one skill (walking to a door,
jumps, holes, fires, buttons, levers, moving platforms, boxes, gems, long routes), several in mirrored versions;
then three pieces of level 1 and level 1 itself (lesson 46); then four pieces of level 2 and level 2 itself
(lesson 51).

**Rules.**

- **Passing:** at least 90% wins from the real start, with sampled and greedy actions, in games at most
  twice as long as the solver's route. A failed lesson gets up to 3 tries, each with 1.5 times the steps.
- **Rehearsal:** half of the training games are earlier lessons. Without it, an agent that had just learned
  to walk on flat ground stopped jumping.
- **Recheck and repair:** after each lesson, every earlier lesson is tested again (64 games); a forgotten
  lesson gets repair runs, then a consolidation run with more rehearsal and a lower learning rate.
- **Random starts:** in 30% of the games the heroes start at random places, and in half of those the doors
  move too. Otherwise the agents learned one fixed route and ignored doors elsewhere.
- **Lesson groups:** some groups of lessons used other values: entropy 0.03 for the moving-platform and gem
  lessons; shaping 0.05 and an exploration bonus of 0.03 for the level pieces, the levels and the 4-floor
  lessons; a gem reward of 3 for the gem lessons; random starts in 50% of the games for the hole and gem
  lessons, and in 80% with the doors always moved for the floor lessons.

**Reverse curriculum.** On 35 of the 51 lessons, including both main levels, training games start along the
solver's route, at first a few steps before the end. When the smoothed win rate stays at 60% or more for 3
updates, the start moves 10 steps back; below 20% it moves forward again. 20% of the games always start from
the real start. This is close to reverse curriculum generation (Florensa et al., 2017), with our solver in
place of a demonstration. It only helps during training: every test starts from the real start.

**Counting steps.** The course counts every training step, including extra tries, repairs and consolidation.
One step is one action for both heroes in one game.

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

# E1: Shared PPO, IPPO and MAPPO on the full course (DRAFT)

<!-- About 1.5 pages. Cut on 20 Dec (agent); the longer version is in git history. Figure and table numbers
     are placeholders. Figures: X = report/figures/e1_progress.png, Y = e1_steps_per_lesson.png,
     V = e1_level1.png, W = e1_level2.png (`python plot.py --e1`). -->

## Setup

Each method was trained once (one seed) on the same 51-lesson course: 42 small practice lessons, three
pieces of level 1, level 1 itself, four pieces of level 2, and level 2 itself. A lesson is passed at 90%
wins from the real start; a failed lesson gets up to two more tries, and forgotten lessons are trained
again ("repair"). All methods got the same rewards and the same help: shaping in all 51 lessons and the
reverse curriculum in 35, including both main levels. We count every training step, including tries and
repairs. The final agents were tested on 256 games per level from the real start (Table 1).

## Sample efficiency

MAPPO needed the fewest steps to finish the course: it passed level 2 after 178.4M steps, against 221.3M
for IPPO and 331.6M for shared PPO (Figure X). Up to level 1 the methods were closer (about 160M for MAPPO
and shared PPO, 181.5M for IPPO). Each method had a different weak spot (Figure Y):

- **Shared PPO** failed two pieces of level 2 (94.4M steps together) and then needed 63.1M steps on level 2;
  these three lessons took 48% of its budget.
- **MAPPO** found level 1 the hardest (22.8M steps, against 8.7M for IPPO and 4.9M for shared PPO) but
  learned level 2 in 4.2M.
- **IPPO** had no single large cost.

MAPPO also had the smoothest course: all 51 lessons passed with 4 extra tries and 35 repairs, against 7 and
52 for IPPO, and 12 and 55 for shared PPO, which passed 49 of the 51 lessons.

## Learning curves on the main levels

Figures V and W show the win rate from the real start during training on level 1 and level 2. Because of
the reverse curriculum, it stays near zero for most of the training and then rises quickly once training
games start from the real start too; the curves show when that point was reached. On level 1, shared PPO
got there first and passed after 4.9M steps, IPPO after 8.7M, and MAPPO needed two tries (22.8M). On level
2, MAPPO and IPPO passed in one try (3.2M and 5.1M steps); shared PPO needed three tries and 60.1M steps.

## Final performance

All three agents win both main levels. Shared PPO and IPPO were slightly stronger at the end: 100% on level
1 and 99.2% on level 2, against 98.4% and 95.3% for MAPPO, whose 12 lost games on level 2 all ended in a
death. Shared PPO also finished fastest: 175.3 steps per won game on level 1 and 145.2 on level 2, against
194.7 and 187.6 for MAPPO. With greedy actions, all three win both levels. Shared PPO trains about twice as
fast per second as IPPO and MAPPO, which are about the same, because it has one network; we
compare methods by training steps, not by time.

## Summary

MAPPO learned both levels with the fewest steps and had the smoothest course, which fits the idea that a
centralised critic helps with credit assignment. Shared PPO and IPPO played slightly better at the end.
With one seed per method, these differences are suggestive, not conclusive (see Limitations).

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
seeds for 8M steps.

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
runs and reached 90% fastest on average (2.62M steps for shared PPO, 2.82M for IPPO, 3.21M for MAPPO). The higher
entropy came second (4 of 6 runs). Everything that makes updates smaller or rarer (lower learning rate,
lower entropy, stricter clip, longer rollout) did not win a single test game. The course settings learned
the lesson in 2 of 6 runs.

The learning curves (Figure Y) show why: every run stays at 0% from the real start for the first 2.1M
steps, while the reverse curriculum still starts the games near the doors. Once games start at the real
start, the agents must find the button quickly, and bigger updates and more exploration both help.

**Final runs (3 seeds, 8M steps, learning rate 6e-4).**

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

# E3: Reward shaping and reverse curriculum (ablation) (DRAFT)

<!-- About 0.75 page. Cut on 20 Dec (agent); the longer version is in git history. Figure: report/figures/e3.png.
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv. -->

**Question and setup.** The course uses two kinds of help: reward shaping (extra rewards for getting closer
to the doors, exploring and first use of a button) and the reverse curriculum. E3 asks how much each
contributes. We trained shared PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63
steps), with and without each kind of help. Without shaping, all shaping rewards are 0 and the base rewards
stay. Every run starts from shared PPO's network just before this lesson, trains for 10M steps and is tested
on 256 games from the real start; 3 seeds per variant (12 runs).

| Variant | Test win rate | Steps to 90% (mean ± std) | Steps per won game |
|---|---|---|---|
| Shaping + curriculum | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

**Results.** Without either kind of help, no seed won a single game in 10M steps, not even in training; every
test game ran out of time without a death, so the heroes never found their doors. With either kind of help
alone, all seeds learned the lesson and the final agents are as good as with both. Both kinds of help show
the agents where the goal is; once they win, the win reward takes over. Both together was fastest and most
stable (Figure E3); the curriculum alone varied most between seeds (0.88M to 2.75M steps), so with 3 seeds
its difference from "both" is not clear.

**Limitations.** The lesson is short (63 steps, against 248 for level 1); in the course the long levels needed
both kinds of help and also had to be split into pieces. The start network had already learned 37 lessons
with both kinds of help, so from scratch the gaps would probably be larger.

## E6: a level that needs teamwork vs a level each hero can finish alone

<!-- Draft (plan task T12b), 2 seeds. Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. HUMAN REVIEW: agent-written. -->

**Question.** Is a level that needs the two heroes to help each other harder to learn than the same level
when each hero can finish it alone?

**Setup.** Two versions of level 1: the normal one, where a hero must stand on a button or pull a lever
so the other can pass, and a "solo" version made in the level editor, where each hero can reach its
door without help. Each method (shared PPO, IPPO, MAPPO) trains on each version for 20M steps with
2 seeds, starting from the network it had after lesson 37 of the training course. That network has
learned to walk, jump and use buttons, but has never seen level 1 or its pieces. The rewards are the
course's rewards for the main levels, the reverse curriculum is on, and no earlier lessons are mixed in.
Each run is tested on 256 games from the real start.

**Results.**

The full results are in the E6 table (`report/tables/E6_table.md`, placed after this section).

![E6](../figures/e6.png)

- **The cooperative level was learned by 1 run of 6.** Shared PPO with seed 2 reached 90% wins after
  16.1M steps and won 255 of the 256 test games with sampled actions (all 256 with greedy actions). The other 5 runs won 0% of the test games. The reverse
  curriculum shows how far they got: MAPPO with seed 2 moved the start all the way back to the real start
  but still could not win from there; shared PPO seed 1 and MAPPO seed 1 ended at 88–92%; IPPO at 56% and 85%.
- **The solo level was learned by 4 runs of 6: both seeds of shared PPO and of MAPPO.** MAPPO reached
  90% wins after 3.4M and 2.8M steps, shared PPO after 12.8M and 3.4M. All four win 100% of the test games
  in 94–109 steps. IPPO failed with both seeds (0% wins, curriculum at 88% and 94%).
- **For comparison:** in the training course (E1), all three methods win cooperative level 1, because
  they first learn its pieces one at a time.

**What this shows.** For shared PPO and MAPPO, the need for teamwork makes the level much harder to learn
from scratch: without it, all four runs learned the level in 3–13M steps; with it, one run of four
learned it, and only after 16M steps. This supports the course design: cooperative levels are learned
through smaller pieces, not in one go. IPPO failed both versions with both seeds, so for IPPO we cannot
separate the effect of teamwork from IPPO learning this level badly in general. On the solo level its
heroes never pull the lever the other methods use and get stuck away from their doors (seen in 64 sampled
games of seed 1).
<!-- CHECK: 2 seeds is still few; the 1-of-4 co-op success shows how much the seed matters. -->

| Level | Method | Seed | Test wins (256 games) | Steps to 90% wins | Reverse curriculum at the end |
|---|---|---|---|---|---|
| Cooperative level 1 | Shared PPO | 1 | 0% | never (20M) | 92% |
| Cooperative level 1 | Shared PPO | 2 | 100% | 16.1M | 100% |
| Cooperative level 1 | IPPO | 1 | 0% | never (20M) | 56% |
| Cooperative level 1 | IPPO | 2 | 0% | never (20M) | 85% |
| Cooperative level 1 | MAPPO | 1 | 0% | never (20M) | 88% |
| Cooperative level 1 | MAPPO | 2 | 0% | never (20M) | 100% |
| Solo level 1 | Shared PPO | 1 | 100% | 12.8M | 100% |
| Solo level 1 | Shared PPO | 2 | 100% | 3.4M | 100% |
| Solo level 1 | IPPO | 1 | 0% | never (20M) | 88% |
| Solo level 1 | IPPO | 2 | 0% | never (20M) | 94% |
| Solo level 1 | MAPPO | 1 | 100% | 3.4M | 100% |
| Solo level 1 | MAPPO | 2 | 100% | 2.8M | 100% |

Every run starts from the network its method had after lesson 37 and trains for 20M steps. "Reverse curriculum at the end" is how far the start positions had moved from the door back to the real start (100% = the real start).

# Behaviour of the trained agents (DRAFT)

<!-- About 0.75 page plus two figures. Owner: Aya. Cut on 20 Dec (agent); the longer version is in git
     history. Figures: report/figures/t15_01.png (H1), t15_02.png (H2). Table: report/tables/T15_behaviour.md.
     Made by `python tools/record_games.py` and `python tools/t15_heatmaps.py`. -->

The win rates say whether the agents finish a level, not how. Each final network played 256 games of each
main level from the real start (sampled actions), and we recorded both heroes' positions: where each hero
spends its time and dies (Figures H1 and H2), and who stands on each button, for how long. A hero counts as
using a button if it stands on it for at least 3 steps; running across one takes 1–2.

**Level 1: fixed or shared roles.** Every method uses both buttons in almost every game, but the work is
split differently. **Shared PPO** has fixed roles: Pink takes the upper button and Dude the lower one in 100%
of the games, so one network learned two different roles from the input that says which hero it controls.
**IPPO**'s heroes both visit both buttons in most games (92–100%); usually one waits and the other passes over.
**MAPPO** splits the roles between games (Pink takes the upper button in 67%, Dude in 33%), and its heroes wait
longest (35–40 steps on the upper button, against 5–18), which explains its longer games (199 steps per won
game, against 175 for shared PPO).

**Level 2: skipping buttons that are not needed.** Our solver shows that level 2's upper pair of buttons is
not needed, and that one button of the lower pair is enough, because both buttons of a pair move the same
platform.

| | Games with no hero on each upper button (not needed) | Games with no hero on the lower pair |
|---|---|---|
| Shared PPO | 77% and 100% | 0% |
| IPPO | 3% and 4% | 0% |
| MAPPO | 54% and 93% | 0% |

Shared PPO and MAPPO learned to skip the upper buttons, which is one reason shared PPO's games are shortest
(144 steps); MAPPO's stay long (190) because its heroes wait longer on the lower buttons (18–27 steps). IPPO
still uses both upper buttons in almost every game, possibly a habit from earlier lessons where such buttons
were needed.

**Deaths** are rare: none for shared PPO, at most 3.5% of games for IPPO and MAPPO. On level 2, every death
happens in the two green goo pools in the middle of the level (Figure H2).

These counts show what the agents do, not why: from positions alone we cannot tell whether a hero waits on a
button because it expects its partner to pass, or because standing there was part of a route that worked.

## E4: the physics version vs the grid version

<!-- Draft (plan tasks T10, T16), written 24 Dec by an AI agent on the laptop that ran the physics training.
     Numbers from results/data/physics_results.csv, physics_lesson_tests.csv and physics_curves/; table and
     figure from `python tools/e4_report.py`. HUMAN REVIEW: agent-written; owner Mohamed.
     The lesson tests and the runs on "piece 1" and the elevator (plan row 2b) were added by the agent to
     use the laptop's spare time: the team decides whether they stay (HUMAN_INPUT.md). -->

**Question.** How much harder is the physics version than the grid version of the same levels?

**Setup.** The three grid networks after the course (E1) play the physics version unchanged (same observations
and actions). We test them, then train them further there with E1's PPO settings on a laptop CPU (180–270
steps per second). The physics version has none of the course's help: no reverse curriculum, rehearsal,
random starts or exploration bonus; the rewards are the course's level-1 rewards. Tests use 128 games from the
real start (64 per lesson in the lesson tests).

**Results.**

The full results are in the E4 table (`report/tables/E4_table.md`, placed after this section).

![E4](../figures/e4.png)

- **Level 1 does not carry over, and physics training does not fix it.** All three networks win 0% of level 1
  (with sampled actions they die in 98–100% of the games), and still 0% after 10M physics steps, now with no
  deaths: each collects the same two gems and waits until the 500-step limit.
- **Skills carry over unevenly** (figure, left). Walking, jumping and gems carry over completely; levers,
  boxes, buttons and fires partly; holes mostly fail and elevators fail completely (0% against 100% on the grid).
- **Single lessons are relearned quickly** (figure, right). On the first piece of level 1, all three methods
  reach 90% wins after 25,000–29,000 steps and win every test game; shared PPO relearns the elevator in
  45,000 steps. Each run on piece 1 collapsed once briefly (0.5–1M steps) and recovered.
- **Training from scratch works:** shared PPO learns the walking lesson to 100% in 2M steps.

**What this shows.** The grid skills are close to what the physics version needs, but not exact: one lesson at
a time, physics training closes the gap in tens of thousands of steps. On the whole of level 1 the networks
never see the win reward, and PPO settles on the safe "collect two gems and wait" behaviour. Our likely
explanation is that small errors add up along the long route, so a game almost never gets far enough to be
won. Training directly on level 1 failed on the grid too (training course), so this points to the course's
tools, above all the reverse curriculum, as what the physics version would need; it does not have them yet.
<!-- CHECK: the 25k steps are not comparable with E3's 2.2M: these networks already knew the lessons on the grid,
     E3's network had never seen piece 1. One seed per run. -->

**Physics runs.** Test wins in 128 games from the real start (sampled / greedy actions).

| Run | Level | Physics training | Shared PPO | IPPO | MAPPO |
|---|---|---|---|---|---|
| Grid network, no physics training | level 1 | none | 0% / 0% | 0% / 0% | 0% / 0% |
| Grid network, trained further | level 1 | 10M steps | 0% / 0% | 0% / 0% | 0% / 0% |
| Grid network, trained further | level 1, piece 1 | 3.5M steps | 100% / 100% | 100% / 100% | 100% / 100% |
| Grid network, trained further | elevator lesson | 3M steps | 100% / 100% | – | – |
| From scratch | walk lesson | 2M steps | 100% / 100% | – | – |

Steps to 90% wins (real start, average of 5 updates, as in E3): level 1, piece 1: Shared PPO 25k, IPPO 29k, MAPPO 29k; elevator (shared PPO): 45k. Deaths after training: 0% in every run. On level 1 every trained network collects the same two gems and then waits until the 500-step limit. All lesson numbers behind figure (a): `report/tables/E4_lessons_table.md`.

# Discussion (DRAFT)

<!-- About 1 page. Owner: Aya. First draft by an AI agent on 20 Dec, cut the same day; NEEDS HUMAN REVIEW.
     "Grid and physics" filled from E4 on 24 Dec (agent). Open: the conclusion (Aya). -->

## Which method works best?

No method was best at everything:

- **Long cooperative tasks:** MAPPO needed the fewest steps for the course (178M, against 221M for IPPO and
  332M for shared PPO; E1) and learned the solo version of level 1 fastest (2.8M and 3.4M steps; E6). This fits Yu et
  al. (2022): a critic that sees both heroes makes it easier to tell whose action led to a reward.
- **Final play:** shared PPO and IPPO played slightly better at the end of the course (100% and 99.2% wins,
  against 98.4% and 95.3% for MAPPO, and shorter games), mostly because MAPPO's heroes wait longer on buttons.
- **A short lesson with good settings:** all three learn equally well (E2: 9 of 9 runs at 100%), and there
  IPPO was fastest and MAPPO slowest, the opposite of E1. De Witt et al. (2020) also found that independent
  learners can match a centralised critic.

So the centralised critic seems to help on long cooperative tasks, where credit assignment is hard, and not
on short lessons, where a hero's reward follows quickly from its own actions. With one seed in E1, this is a
pattern to test, not a result.

## Cooperation needs help to be learned

The clearest result is how much help every method needed. In E6, without the course's pieces, only 1 of 6 runs
learned cooperative level 1 in 20M steps (shared PPO, seed 2, after 16.1M steps), while all 4 shared PPO and
MAPPO runs learned the solo version of the same level in 3–13M steps. Learning cooperation from scratch is
possible, but slower and much less reliable. In E3,
without shaping and without the reverse curriculum, not a single game was won; either one alone was enough.

Our reading is that the reward is the reason: a hero's waiting on a button pays off only when its partner
then uses the path, which random play almost never does, so without help the win reward is almost never seen.
Shaping and the reverse curriculum make it reachable early, and the course's pieces teach each half of the
cooperation on its own. <!-- HUMAN REVIEW: an interpretation, not something we measured. -->

The agents also learned what the rewards ask for, not more: they finish rather than collect (they leave coins
that lie away from the doors, since a coin is worth less than the time it costs), <!-- CHECK: the coins were seen in watched games, not counted in the 256-game recordings --> and shared PPO and MAPPO
found on their own that two of level 2's buttons are not needed.

E2 suggests that the course settings were too cautious: with a learning rate of 6e-4 the test lesson was
learned in every run, against 2 of 6. The course was trained before E2, so a higher learning rate might have
shortened it for all methods and changed the ranking in E1.

**Grid and physics.** The grid version made the experiments possible, and E4 shows what it leaves out. The grid
networks run on the physics version unchanged and keep their simplest skills, but lose the precise ones
(holes, elevators), and win 0% of level 1 even after 10M steps of physics training. Single lessons, in
contrast, are relearned in under 50,000 steps. So the grid results are a first step: a physics agent would
probably need the same course, with a reverse curriculum built for the physics version.

## What we would do next

More seeds for E1 and E6; retraining the course with the E2 settings; training with less help, to see which
method needs the least; levels where no part of the cooperation can be skipped; and the training course on the physics
version, with its own reverse curriculum (E4).

## Conclusion

<!-- To write on Tue 22 Dec (Aya), 1 paragraph: the question, the main answer (MAPPO learns long cooperative
     tasks with fewer steps; shared PPO and IPPO play slightly better at the end; all need a course, shaping
     or a curriculum to learn cooperation at all), and the one-seed caveat. -->

# Limitations (DRAFT)

<!-- About 0.75 page. Owner: Boshra. Cut on 20 Dec (agent); the longer version is in git history. -->

**One seed in E1.** Each method went through the course once; a course takes 180–330M steps, 1–2 days of GPU
per method on our one GPU. Some differences in E1 may be chance: in E3 the same variant needed between 0.88M
and 2.75M steps depending on the seed, and in E6 shared PPO failed the cooperative level with one seed and
learned it with another. E6 has two seeds per cell.

**A lot of help during training.** The agents learned the main levels only with a hand-made course, reward
shaping and a reverse curriculum along our solver's route, so our results say how well the methods learn
*with* this help. All tests start from the real start with no help, so the win rates are not inflated by it.
The course rules (extra tries, repairs) were the same for all methods but were decided while the first course
ran, not fixed in advance.

**Settings tuned on one lesson.** E2 found a better learning rate on one short lesson; the course used the
default, so E1 does not show the methods at their best.

**Two levels.** <!-- CHECK: say where each level comes from (HANDOFF.md calls level 2 "a level from the real
game"; cite it if so) --> Results on other levels may differ, and level 2 can be solved without two of its
buttons, so it tests cooperation less than its layout suggests.

**A simple world.** The grid version has discrete moves, full observations and no noise. The physics version
is closer to a real game, and E4 shows it is clearly harder (0% on level 1), but real robots face partial
observations, noisy sensors and delays. The physics runs in E4 use one seed each.

**Measures of cooperation.** The behaviour analysis shows what the agents do, not why.

# Reproducibility (DRAFT)

<!-- About 0.5 page. Owner: Mohamed, with Firas's README. Cut on 20 Dec (agent). Check the commands again
     after Firas's fresh-copy test (T31). -->

All code, levels, settings and results are in our repository [link]; the trained networks and training logs
are attached to a GitHub release [link]. We used Python 3.12, PyTorch 2.14 (CUDA 12.6), NumPy 2.4 and pygame
2.6 (exact versions in `requirements-exact.txt`) on one NVIDIA GTX 1660.

| Result | Command | GPU time |
|---|---|---|
| E1 (one method) | `python tools/course.py --algo <method>` | 1–2 days |
| E2 | `python experiments/run.py e2`, then `e2_final` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | 8 h |
| E6 | `python experiments/run.py e6` | about 12 h per seed |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `python tools/e6_report.py`, `python tools/t15_heatmaps.py` | minutes |

Each run stores its settings, the git commit and a fingerprint of the level next to its results, and the
runner refuses to continue a run whose settings or level changed; a stopped queue continues from its last
checkpoint. Seeds are in each run's name and settings file. Results on a GPU can differ slightly between
machines, so a repeated run should match within the spread between seeds. `python tests/test_grid.py` and
`python tests/test_world.py` check the rules of both versions (25 and 10 tests pass).
