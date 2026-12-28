# Cooperative multi-agent reinforcement learning in a two-hero puzzle game

<p style="text-align:center">Boshra Dahamshi · Aya Khawaled · Firas Dakwar · Mohamed Shawki<br>Reinforcement Learning, University of Haifa · Prof. Teddy Lazebnik · December 2026</p>

<!-- Built by `python tools/build_report.py` from report/sections/. Edit the sections, not this file. -->

<!-- About 0.75 page. Owners: Aya + Mohamed. Cut on 20 Dec (agent); the longer version is in git history.
     Physics bullet added on 24 Dec from E4 (agent).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 1. Overview

Two heroes must reach their own doors in a puzzle level. Each hero dies in the other's pools, and some
paths open only while the other hero stands on a button. Both are rewarded only when both are at their
doors, so the useful action of one agent (waiting on a button) pays off only through what the other does
later. This makes the game a small but hard test of cooperation.

We built the game in two forms: a grid version that runs 4,096 games at once on a GPU, used for the main
experiments, and a physics version closer to a real platform game. We compare three forms of PPO: shared PPO
(one network for both heroes), IPPO (one network per hero) and MAPPO (a shared actor with a critic that sees
both heroes during training). Training shared PPO directly on level 1 failed: three runs of 5.5M–7.6M steps,
two with the reverse curriculum, never won a game from the real start. We therefore wrote a course of 51 lessons
that adds one skill at a time, repeats earlier lessons, and uses a reverse curriculum: training games start
near the doors, along our solver's route, and then further back.

**Results.** All three methods learn both main levels and win 89–100% of the test games (E1, two seeds).
MAPPO needed the fewest training steps in both seeds (178M and 147M, against 221M and 299M for IPPO and 332M
and 164M for shared PPO); at the end, the win rates were close and their order changed between the seeds. A higher learning rate (6·10⁻⁴) was best for all three methods (E2).
Without reward shaping and without the reverse curriculum nothing was learned, but either alone was enough
on a short lesson (E3). A cooperative level was much harder to learn from scratch than a solo version of the
same level (E6). Shared PPO learned fixed roles, and shared PPO and MAPPO learned to skip buttons that are
not needed. The grid networks carry simple skills (walking, jumping) over to the physics version and
relearn single lessons in under 50,000 steps, but win 0% of level 1, also after 10M steps of physics training
(E4).

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Check every reference
     against the original paper before the final version.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 2. Real-world relevance and related work

### 2.1 Real-world relevance

Our game is a small, controlled model of a common problem: agents with different abilities must coordinate
without a central controller, and one agent's mistake ends the task for everyone. The same pattern, one
agent holding a position so another can pass, appears in warehouse robots clearing the way for each other,
search-and-rescue robots that tolerate different hazards (as the heroes tolerate different fires), vehicles
yielding to each other, and multi-robot manipulation. Three questions carry over: how much a centralised
critic helps, how much reward design and curricula matter when the goal is rare, and how agents divide
roles. A 2D game is far simpler than real robots, though: observations are perfect, the dynamics are
deterministic, and there is no noise or communication delay.

### 2.2 Related work

**The game.** Our environment is a Python port of the open-source Java game *FireAndWater-Game*
(dylanroman03, MIT licence), to which we added hold buttons, cooperative levels, a grid version, a level
editor and a solver. The closest RL project, *FireboyWatergirlRL* (AyushG225, MIT licence), controls both
characters with one policy, needed imitation learning, and its buttons stay pressed once touched, so the
characters never have to act at the same time. In our project the heroes are separate agents, and our
levels need one hero to hold a button while the other passes.

**Multi-agent PPO.** PPO (Schulman et al., 2017) is the base of all three methods. De Witt et al. (2020)
showed that independent PPO (IPPO) is a strong baseline on the StarCraft Multi-Agent Challenge (Samvelyan et
al., 2019). Yu et al. (2022) showed that MAPPO, PPO with a centralised critic, matches or beats off-policy
methods such as QMIX (Rashid et al., 2018), a value-decomposition method we did not test, on several
cooperative benchmarks. MAPPO follows centralised training with decentralised execution, as in MADDPG (Lowe
et al., 2017) and COMA (Foerster et al., 2018). Sharing one network with an agent identifier is a common,
cheap baseline. Overcooked (Carroll et al., 2019) and Hanabi (Bard et al., 2020) are well-known cooperative
benchmarks; our levels add deadly hazards for each agent and an explicit "wait for your partner" mechanic,
which makes it easy to see whether cooperation was learned.

**Sparse rewards.** Potential-based shaping does not change the optimal policy (Ng et al., 1999); some of our
extra rewards are not potential-based, so we measure their effect (E3). Our course follows curriculum
learning (Bengio et al., 2009), and our reverse curriculum, where games start along a known solution near
the goal and move back to the real start, is close to reverse curriculum generation (Florensa et al., 2017)
and learning from a single demonstration (Salimans and Chen, 2018); our solution comes from our own solver,
not a human.

<!-- About 2 pages. Cut on 20 Dec (agent); the longer version is in git history. Sources: docs/PROJECT_PLAN.md
     section 3, fbwg/grid.py, marl/ppo.py (reward values), fbwg/physenv.py, results/RESULTS.md section 1.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 3. Problem formulation and environments

### 3.1 The task

Two heroes, Pink and Dude, must both reach their own doors in a 2D platform level. Pink dies in blue and
green fire, Dude in purple and green fire; we call these deadly tiles fire or pools. Levels contain buttons,
levers, moving platforms, pushable boxes and gems. In our main levels the heroes **must** cooperate: one
hero stands on a button while its partner rides the platform it moves. If either hero dies, the game is
lost for both.

### 3.2 Formal definition

We model the task as a fully cooperative two-agent Markov game M = ⟨N, S, {A<sub>i</sub>}, {O<sub>i</sub>}, T, R, γ⟩ (Table 1).

<p class="cap">Table 1. The task as a Markov game.</p>

| Part | Definition |
|---|---|
| Agents N | {Pink, Dude} |
| State S | Both heroes' positions, jump state, alive and at-door flags; platform and box positions; lever and button states; remaining gems; the time step |
| Actions A<sub>i</sub> | Six per hero: stay, left, right, jump, jump-left, jump-right; both act at the same time |
| Observations O<sub>i</sub> | Each hero gets its own observation (below) |
| Transition T | The deterministic game rules |
| Terminal states | Both heroes at their doors (win), a hero in a deadly fire (loss), or 500 steps |
| Reward R | One team reward, shared by both heroes |
| Objective | Maximise E[Σ<sub>t</sub> γ<sup>t</sup> r<sub>t</sub>], γ = 0.99 |

**Observation.** Maps of the whole level, one value per tile: the fixed layout (walls, fires deadly or safe
for this hero) and the changing state (both heroes, gems, levers, buttons, moving platforms, boxes, doors). In
addition, a vector with both heroes' positions and jump states, the time, which hero this is, the distance
to its door, and a close-up of the 6 × 7 cells around the hero.

**Reward.** The main reward is +10 when both heroes reach their doors. Because this is rare early in
training, we add smaller rewards (Table 2, values used in the course).

<p class="cap">Table 2. Rewards.</p>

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

### 3.3 Environments

**Physics version.** A Python port of the Java game with its physics, levels and graphics: smooth movement
in pixels, gravity, jump arcs and 200 ticks per second, checked tick by tick against the Java game. Its RL
wrapper (`fbwg/physenv.py`) gives the agents the same actions and observations as the grid version, with
one action held for 25 ticks, so grid-trained networks run on it unchanged, at about 260 steps per second on
the CPU, about 12 times slower than the grid version on the GPU. E4 tests the grid networks on it and trains them
further.

**Grid version.** All results except E4 use a grid version of the same game. A hero fills one tile, and
one step is the time a hero needs to walk one tile in the physics version (25 ticks), so 500 steps are
about one minute of play. The rules mirror the physics: both heroes move at once (vertical move first,
then horizontal); a jump rises one tile per step for 3 steps, then the hero falls; buttons work only while
pressed and their platforms move one tile every 2 steps, carrying heroes and boxes; boxes are pushed one
tile and fall when unsupported. Automated tests check that both versions agree on jump height, platform
travel and boxes. The grid version runs 4,096 games in parallel on the GPU.

**Levels.** Level 2 is the original game's second level, unchanged; level 1 is its first level with the top-left
corner filled in (its gem moved up with it) and one button moved one tile to the left. Their shortest solutions are
248 steps (level 1, with the heroes moving one after the other) and 111 steps (level 2). For E6 we built a
"solo" version of level 1 that each hero can finish alone. A breadth-first solver checks that each level
can be finished and gives the route the reverse curriculum uses.

<!-- About 1.5 pages. Cut on 20 Dec (agent); the longer version is in git history. Sources: marl/model.py,
     marl/ppo.py, fbwg/grid.py. The observation is described in the problem formulation.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 4. Methods

### 4.1 Proximal Policy Optimization

All three methods are built on PPO (Schulman et al., 2017), an on-policy actor-critic method. The actor
gives a probability for each of the six actions; the critic estimates the value of the state. PPO collects
a batch of experience and improves the policy on it for a few epochs, clipping the probability ratio to keep
each update small:

<p class="eq">L<sup>CLIP</sup>(θ) = E<sub>t</sub> [ min( r<sub>t</sub>(θ) Â<sub>t</sub> , clip(r<sub>t</sub>(θ), 1 − ε, 1 + ε) Â<sub>t</sub> ) ],<br>where r<sub>t</sub>(θ) = π<sub>θ</sub>(a<sub>t</sub> | o<sub>t</sub>) / π<sub>θold</sub>(a<sub>t</sub> | o<sub>t</sub>)</p>

Advantages Â<sub>t</sub> come from generalised advantage estimation (γ = 0.99, λ = 0.95). The loss adds a value term
(weight 0.5) and an entropy bonus (0.01). Our implementation follows CleanRL's PPO; all settings are in
Table 3.

**Network.** A small convolutional part reads the maps (16, 32 and 32 filters, the last two with stride 2);
its output is joined with the vector and passed through two fully connected layers of 256 units, with the
actor and critic as two output layers (MAPPO's critic has a body of its own). The close-up of the cells around the hero was added because networks
that saw only the whole map did not react to a wall right in front of them.

### 4.2 The three methods

Both heroes get the same team reward; the methods differ only in how the networks are organised.

- **Shared PPO.** One network controls both heroes; its input says which hero it acts for. Every game
  step gives it two training examples, one from each hero's view, which is efficient, but two heroes with different roles must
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

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Sources: results/RESULTS.md
     section 1, tools/course.py, marl/ppo.py, marl/curriculum.py, levels/tut*.txt.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 5. Training course

Training PPO directly on level 1 or level 2 did not work: the team reward comes only at the end of a long
cooperative route, and random play never gets there. We therefore train every method through the same
**course** of 51 lessons, from an untrained network to level 2, run by one script (`tools/course.py`) with
the same code and settings for all methods.

**Lessons.** 42 practice lessons made with our level editor, each teaching one skill (walking to a door,
jumps, holes, fires, buttons, levers, moving platforms, boxes, gems, long routes), several in mirrored
versions; three pieces of level 1 (lessons 38–40) come before level 1 itself (lesson 46), and four pieces
of level 2 (lessons 47–50) before level 2 itself (lesson 51).

**Rules.**

- **Passing:** at least 90% wins from the real start, both with sampled actions (each move drawn from the
  policy) and with greedy actions (always the most likely move), in games at most twice as long as the
  solver's route. A failed lesson gets up to 2 more tries, with 1.5 and 2 times the steps.
- **Rehearsal:** half of the training games are earlier lessons. Without it, an agent that had just learned
  to walk on flat ground stopped jumping.
- **Recheck and repair:** after each lesson, every earlier lesson is tested again (64 games); a forgotten
  lesson gets repair runs, then a consolidation run with more rehearsal and a lower learning rate.
- **Random starts:** in 30% of the games the heroes start at random places, and in half of those the doors
  move too. Otherwise the agents learned one fixed route and ignored doors elsewhere.
- **Lesson groups:** 40 of the 51 lessons changed some values: entropy 0.03 (platform and gem lessons),
  shaping 0.05 with exploration bonus 0.03 (level pieces, both levels, 4 floor lessons), gem reward +3 (gem
  lessons), and random starts in 50% (hole, gem) or 80% of the games (floor lessons, all doors moving).

**Reverse curriculum.** On 35 of the 51 lessons, including both main levels, training games start along the
solver's route, at first a few steps before the end. When the smoothed win rate stays at 60% or more for 3
updates, the start moves 10 steps back; below 20% it moves forward again. 20% of the games always start from
the real start. It only helps during training: every test starts from the real start.

**Counting steps.** The course counts every training step, including extra tries, repairs and consolidation.
One step is one action for both heroes in one game.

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

<figure><img src="figures/e1_steps_per_lesson.png"><figcaption>Figure 1. E1, seed 1: training steps spent on
each lesson by the three methods, extra tries and repairs included.</figcaption></figure>

<figure><div class="row"><div><img src="figures/e1_level1.png"><div class="subcap">(a) Level 1</div></div><div><img src="figures/e1_level2.png"><div class="subcap">(b) Level 2</div></div></div><figcaption>Figure 2.
E1, seed 1: win rate from the real start while training on level 1 and level 2. The x-axis counts only the steps
trained on that level.</figcaption></figure>

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Table: report/tables/E2_table.md.
     Figures 3 and 4: report/figures/e2_curves.png and e2_final.png, all from
     `python tools/e2_report.py`. Configs: experiments/configs/e2.yaml, e2_final.yaml.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.2 E2: training settings (hyperparameter search)

E1 uses one set of training settings for all three methods, so a method could look worse only because
those settings suit it less. E2 asks how sensitive each method is to its main settings.

We used the button lesson (`tut4_button`), where one hero must stand on a button so that the other can
pass a gate (a moving platform that the button moves); in the course, all three methods failed it in their
first 4M steps. Each run starts from the method's network just before this lesson. We changed one setting
at a time from the course values (learning rate 2.5·10⁻⁴, entropy 0.01, clip 0.2, rollout 8): learning rate
1·10⁻⁴ and 6·10⁻⁴, entropy 0.003 and 0.03, clip 0.1 and 0.3, and rollout 16. The rule for the best setting
was fixed in advance: highest sampled win rate, then fewest steps to 90% wins. The best setting was then
trained again with 3 seeds for 8M steps.

<p class="cap">Table 6. E2 search: sampled test win rate after 4M steps, mean of 2 seeds.</p>

| Setting | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| base (course settings) | 50% | 50% | 0% |
| learning rate 1·10⁻⁴ | 0% | 0% | 0% |
| **learning rate 6·10⁻⁴** | **100%** | **100%** | **100%** |
| entropy 0.003 | 0% | 0% | 0% |
| entropy 0.03 | 100% | 50% | 50% |
| clip 0.1 | 0% | 0% | 0% |
| clip 0.3 | 0% | 34% | 0% |
| rollout 16 | 0% | 0% | 0% |

Almost every run ended at 0% or 100%: the heroes either found the button-and-gate trick or never won from
the real start. **The higher learning rate (6·10⁻⁴) was best for all three methods**: it won all 6 of its
runs and reached 90% fastest on average (2.62M steps for shared PPO, 2.82M for IPPO, 3.21M for MAPPO). The higher
entropy came second (4 of 6 runs). Everything that makes updates smaller or rarer (lower learning rate,
lower entropy, stricter clip, longer rollout) did not win a single test game. The course settings learned
the lesson in 2 of 6 runs.

The learning curves (Figure 3) show why: every run stays at 0% from the real start for the first 2.1M
steps, while the reverse curriculum still starts the games near the doors. Once games start at the real
start, the agents must find the button quickly, and bigger updates and more exploration both help.

<figure><img src="figures/e2_curves.png"><figcaption>Figure 3. E2 search: win rate from the real start (mean ± std of 2 seeds).</figcaption></figure>

All 9 runs learned the lesson, so the result of the search holds. With good settings the three methods
play equally well; IPPO was fastest, and MAPPO was slowest and the most sensitive to its settings (it won
only with the higher learning rate or entropy). The gap between shared PPO and IPPO is within the spread
between seeds (Table 7, Figure 4).

<p class="cap">Table 7. E2 final runs: learning rate 6·10⁻⁴, 3 seeds, 8M steps (mean ± std).</p>

| Method | Sampled / greedy win | Steps to 90% | Steps per win |
|---|---|---|---|
| Shared PPO | 100% / 100% | 3.11M ± 0.74M | 35 |
| IPPO | 100% / 100% | **2.83M ± 0.39M** | 37 |
| MAPPO | 100% / 100% | 4.09M ± 1.13M | 36 |

<figure><img src="figures/e2_final.png"><figcaption>Figure 4. E2 final runs: win rate from the real start (mean ± std of 3 seeds).</figcaption></figure>

**The whole course with this learning rate** (seed 2, one run per method): shared PPO needed 124.5M steps
instead of 164.3M and IPPO 253.1M instead of 298.6M, but MAPPO 191.5M instead of 146.6M; all three still won
both levels. With one seed each, this is a hint, not a result.

<!-- About 0.75 page. Cut on 20 Dec (agent); the longer version is in git history. Figure: report/figures/e3.png.
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.3 E3: reward shaping and reverse curriculum (ablation)

The course uses two kinds of help: reward shaping (extra rewards for getting closer to the doors, exploring
and first use of a button) and the reverse curriculum. E3 asks how much each contributes. We trained shared
PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63 steps), with and without each kind
of help, starting from its network just before this lesson. Without shaping, all shaping rewards are 0 and
the base rewards stay.

<p class="cap">Table 8. E3: shared PPO on <code>tutl1a_bottom</code>, 10M steps, 3 seeds per variant (mean ±
std).</p>

| Variant | Test wins | Steps to 90% | Steps per win |
|---|---|---|---|
| Both | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

Without either kind of help, no seed won a single game in 10M steps, not even in training; every test game
ran out of time without a death, so the heroes never found their doors. With either kind of help alone, all
seeds learned the lesson, and the final agents are as good as with both: both kinds of help show the agents
where the goal is, and once they win, the win reward takes over. Both together was fastest and most stable
(Figure 5); the curriculum alone varied most between seeds (0.88M to 2.75M steps), so with 3 seeds its
difference from "both" is not clear. The lesson is short (63 steps, against 248 for level 1), and the start
network had already learned 37 lessons with both kinds of help, so on long levels or from scratch the gaps
would probably be larger.

<figure class="w60"><img src="figures/e3.png"><figcaption>Figure 5. E3: win rate from the real start for the four variants (3 seeds each).</figcaption></figure>

<!-- Draft (plan tasks T10, T16), written 24 Dec by an AI agent on the laptop that ran the physics training.
     Numbers from results/data/physics_results.csv, physics_lesson_tests.csv and physics_curves/; table and
     figure from `python tools/e4_report.py`. HUMAN REVIEW: agent-written; owner Mohamed.
     The lesson tests and the runs on "piece 1" and the elevator (plan row 2b) were added by the agent to
     use the laptop's spare time: the team decides whether they stay (docs/HUMAN_INPUT.md).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.4 E4: the physics version vs the grid version

**Setup.** E4 asks how much harder the physics version is than the grid version of the same levels. The three
grid networks after the course (E1, seed 1) play the physics version unchanged.
We test them, then train them further there with E1's PPO settings, but smaller batches (64 games × 64 steps per update, minibatch 1,024), on a laptop
CPU (172–275 steps per second on level 1 and its first piece, 411–447 on the walk and elevator lessons). The physics version has none of the course's help: no reverse curriculum,
rehearsal, random starts or exploration bonus; the rewards are the course's level-1 rewards. Table 9 and
Figure 6 give the results.

<figure><img src="figures/e4.png"><figcaption>Figure 6. E4: (a) the grid networks on 12 lessons of the physics
version, with no physics training (64 sampled games per lesson; circles: the same network on the grid);
(b) win rate from the real start while training on the physics version.</figcaption></figure>

- **Level 1 does not carry over, and physics training does not fix it.** All three networks win 0% of level
  1 (with sampled actions they die in 98–100% of the games), and still 0% after 10M physics steps, now with
  no deaths: each collects the same two gems and waits until the 500-step limit.

- **Skills carry over unevenly** (Figure 6a). Walking, jumping and gems carry over completely; levers, boxes,
  buttons and fires partly; holes mostly fail and elevators fail completely (0% against 100% on the grid).
- **Single lessons are relearned quickly** (Figure 6b). On the first piece of level 1, all three methods
  reach 90% wins after 25,000–29,000 steps and win every test game; shared PPO relearns the elevator in
  45,000 steps.

<p class="cap">Table 9. E4: wins in 128 test games from the real start (sampled = greedy in every run).</p>

<div class="keep" markdown="1">

| Physics run (grid network unless "from scratch") | Steps | Shared PPO | IPPO | MAPPO |
|---|---|---|---|---|
| Level 1, no physics training | 0 | 0% | 0% | 0% |
| Level 1, trained further | 10M | 0% | 0% | 0% |
| Level 1 piece 1, trained further | 3.5M | 100% | 100% | 100% |
| Elevator lesson, trained further | 3M | 100% | – | – |
| Walk lesson, from scratch | 2M | 100% | – | – |

</div>

**What this shows.** The grid skills are close to what the physics version needs: one lesson at a time,
physics training closes the gap in tens of thousands of steps. On the whole of level 1 the networks
never see the win reward, and PPO settles on the safe "collect two gems and wait" behaviour. Our likely
explanation is that small errors add up along the long route, so a game almost never gets far enough to be
won. Training directly on level 1 failed on the grid too (Section 1), so this points to the course's tools,
above all the reverse curriculum, as what the physics version would need; it does not have them yet.

<!-- Draft (plan task T12b), 2 seeds. Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. HUMAN REVIEW: agent-written.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.5 E6: a level that needs teamwork vs a level each hero can finish alone

E6 asks whether a level that needs the two heroes to help each other is harder to learn than the same level
when each hero can finish it alone. We compare the normal level 1, where a hero must stand on a button or
pull a lever so the other can pass, with a solo version made in the level editor, where each hero can reach
its door without help. Every run starts from the method's network after lesson 37, which can walk, jump and
use buttons but has never seen level 1 or its pieces. The rewards and the reverse curriculum are the
course's, and no earlier lessons are mixed in.

<p class="cap">Table 10. E6: test wins (256 games) for seed 1 / seed 2, after 20M steps.</p>

| | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| Cooperative level 1 | 0% (92%) / **99.6%** (16.1M) | 0% (56%) / 0% (85%) | 0% (88%) / 0% (100%) |
| Solo level 1 | **100%** (12.8M) / **100%** (3.4M) | 0% (88%) / 0% (94%) | **100%** (3.4M) / **100%** (2.8M) |

<p class="tnote">In brackets: the steps until 90% wins or, for failed runs, how far the reverse curriculum
had moved the start back (100% = the real start).</p>

The cooperative level was learned by 1 run of 6: shared PPO with seed 2. MAPPO with seed 2 moved the start
all the way back but still could not win from the real start. The solo level was learned by 4 runs of 6,
both seeds of shared PPO and of MAPPO, which win all test games in 94–109 steps. In the course (E1), all
three methods win cooperative level 1, because they first learn its pieces one at a time.

For shared PPO and MAPPO, the need for teamwork makes the level much harder to learn from scratch: without
it, all four runs learned the level in 3–13M steps; with it, one run of four learned it, and only after 16M
steps. This supports the course design: cooperative levels are learned through smaller pieces, not in one
go. IPPO failed both versions with both seeds, so for IPPO we cannot separate the effect of teamwork from
IPPO learning this level badly in general. On the solo level its heroes never pull the lever the other
methods use and get stuck away from their doors (seen in 64 sampled games of seed 1).

<figure class="w85"><img src="figures/e6.png"><figcaption>Figure 7. E6: how far the reverse curriculum moved the start back from the door (100% = the real start).</figcaption></figure>

<!-- About 0.75 page plus two figures. Owner: Aya. Cut on 20 Dec (agent); the longer version is in git
     history. Figures: report/figures/t15_01.png (H1), t15_02.png (H2). Table: report/tables/T15_behaviour.md.
     Made by `python tools/record_games.py` and `python tools/t15_heatmaps.py`. Gems: results/data/t15/gems.txt
     from `python tools/count_gems.py`.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.6 Behaviour of the trained agents

The win rates say whether the agents finish a level, not how. Each final network of seed 1 played 256 games
of each main level from the real start (sampled actions), and we recorded both heroes' positions: where each hero
spends its time and dies (Figures 8 and 9), and who stands on each button, for how long. A hero counts as
using a button if it stands on it for at least 3 steps; running across one takes 1–2.

**Level 1: fixed or shared roles.** Every method uses both buttons in almost every game, but the work is
split differently. **Shared PPO** has fixed roles: Pink takes the upper button and Dude the lower one in 100%
of the games, so one network learned two different roles from the input that says which hero it controls.
**IPPO**'s heroes both visit both buttons in most games (92–100%); usually one waits and the other passes
over. **MAPPO** splits the roles between games (Pink takes the upper button in 67%, Dude in 33%), and its
heroes wait longest (35–40 steps on the upper button, against 5–18), which explains its longer games (199
steps per won game, against 175 for shared PPO).

**Level 2: skipping buttons that are not needed.** Our solver shows that level 2's upper pair of buttons is
not needed, and that one button of the lower pair is enough, because both buttons of a pair move the same
platform.

<p class="cap">Table 11. Level 2: games in which no hero used a button.</p>

<div class="keep" markdown="1">

| | Each upper button (not needed) | The lower pair |
|---|---|---|
| Shared PPO | 77% and 100% | 0% |
| IPPO | 3% and 4% | 0% |
| MAPPO | 54% and 93% | 0% |

</div>

Shared PPO and MAPPO learned to skip the upper buttons, which is one reason shared PPO's games are shortest
(144 steps); MAPPO's stay long (190) because its heroes wait longer on the lower buttons (18–27 steps). IPPO
still uses both upper buttons in almost every game, possibly a habit from earlier lessons where such buttons
were needed.

**Gems.** The agents also leave gems that lie away from their route. In a further 256 sampled games per
level, Dude's gem in the top-left corner of level 1 was left in 764 of the 765 won games, and shared PPO and
MAPPO left level 2's two top gems in at least 92% of their won games. IPPO, which uses the upper buttons,
collected Dude's top gem in all of its won games.

**Deaths** are rare in these recordings: none for shared PPO, at most 3.5% of games for IPPO and MAPPO. On
level 2, every death happens in the two green pools in the middle of the level (Figure 9).

These counts show what the agents do, not why: from positions alone we cannot tell whether a hero waits on a
button because it expects its partner to pass, or because standing there was part of a route that worked.

<figure class="w70"><img src="figures/t15_01.png"><figcaption>Figure 8. Level 1: share of all steps each hero
spends on each tile (256 sampled games per method).</figcaption></figure>

<figure class="w70"><img src="figures/t15_02.png"><figcaption>Figure 9. Level 2: as Figure 8; crosses mark
deaths.</figcaption></figure>

<!-- About 1 page. Owner: Aya. First draft by an AI agent on 20 Dec, cut the same day; NEEDS HUMAN REVIEW.
     "Grid and physics" filled from E4 on 24 Dec (agent). Next steps and the conclusion are in conclusion_draft.md.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 8. Discussion

### 8.1 Which method works best?

No method was best at everything. On the long course, MAPPO needed the fewest steps in both seeds (E1), and it
learned the solo version of level 1 fastest (E6). This fits Yu et al. (2022): a critic that sees both heroes makes it
easier to tell whose action led to a reward. At the end of the course, the win rates were close and their
order changed between the seeds, but MAPPO's games on level 2 were the longest in both; in seed 1, where we
recorded the heroes' positions, its heroes wait longest on the buttons. On a short lesson with good
settings, all three learn equally well (E2: 9 of 9 runs at 100%), and there IPPO was fastest and MAPPO
slowest, the opposite of E1; de Witt et al. (2020) also found that independent learners can match a
centralised critic. So the centralised critic seems to help on long cooperative tasks, where credit
assignment is hard, and not on short lessons, where a hero's reward follows quickly from its own actions.
With two seeds in E1, this is a pattern to test, not a result.

### 8.2 Cooperation needs help to be learned

The clearest result is how much help every method needed. Without the course's pieces, only 1 of 6 runs
learned cooperative level 1, while all 4 shared PPO and MAPPO runs learned its solo version (E6); without
shaping and without the reverse curriculum, not a single game was won (E3). Our reading is that the reward
is the reason: a hero's waiting on a button pays off only when its partner then uses the path, which random
play almost never does, so without help the win reward is almost never seen. Shaping and the reverse
curriculum make it reachable early, and the course's pieces teach each half of the cooperation on its own. <!-- HUMAN REVIEW: an interpretation, not something we measured. -->

The agents also learned what the rewards ask for, not more: they finish rather than collect, leaving gems
that lie away from their route, since a gem is worth less than the time it costs, and shared PPO and MAPPO
found on their own that two of level 2's buttons are not needed (Section 7.6).

E2 suggests that the course settings were too cautious: with a learning rate of 6·10⁻⁴ the test lesson was
learned in every run, against 2 of 6. On the whole course (Section 7.2) it helped shared PPO and IPPO but
not MAPPO, so the E1 ranking also depends on the settings.

**Grid and physics.** E4 shows what the grid version leaves out: precise skills (holes, elevators) do not
carry over to the physics version, and level 1 is not learned there without the course's tools. So the grid
results are a first step; a physics agent would probably need the same course, with its own reverse
curriculum.

<!-- About 0.75 page. Owner: Boshra. Cut on 20 Dec (agent); the longer version is in git history.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 8.3 Limitations

**Two seeds in E1.** Each method went through the course twice, 14–35 hours of GPU
per course. The second seed changed the order of IPPO and shared PPO and the order of the
final win rates, so only what held in both seeds (MAPPO's fewest steps and fewest extra tries, shared PPO's
shortest games on level 2) should be read as a finding, and even that needs more seeds.

**A lot of help during training.** The agents learned the main levels only with a hand-made course, reward
shaping and a reverse curriculum along our solver's route, so our results say how well the methods learn
*with* this help. All tests start from the real start with no help, so the win rates are not inflated by it.
The course rules (extra tries, repairs) were the same for all methods but were decided while the first course
ran, not fixed in advance.

**Settings tuned on one lesson.** E2 changed one setting at a time, with 2 seeds per setting, on one short
lesson, and the course was retrained with the better learning rate only once per method, so E1 may not show
the methods at their best.

**Two levels and a simple world.** Results on other levels may differ, and level 2 can be solved without two
of its buttons, so it tests cooperation less than its layout suggests. The grid version has discrete moves,
full observations and no noise. The physics version is closer to a real game, and E4 shows it is clearly
harder (0% on level 1, one seed per run), but real robots face partial observations, noisy sensors and
delays. The
behaviour analysis shows what the agents do, not why.

<!-- What we would do next and the conclusion. Owner: Aya. Moved here from discussion_draft.md on 24 Dec, so
     that the order is discussion, limitations, next steps, conclusion. -->

### 8.4 What we would do next

More seeds for E1 and E6; more seeds of the course with the E2 settings; training with less help, to see which
method needs the least; levels where no part of the cooperation can be skipped; and the training course on the
physics version, with its own reverse curriculum (E4).

## 9. Conclusion

We asked which of three PPO-based methods (shared PPO, IPPO and MAPPO) learns cooperation best in a
two-hero puzzle game. No method was best at everything. MAPPO, whose critic sees both heroes, needed the
fewest training steps to finish the 51-lesson course in both seeds (178M and 147M, against 221M and 299M for
IPPO and 332M and 164M for shared PPO). At the end, all three won 89–100% of the test games, and which
method won most changed between the seeds; shared PPO finished level 2 fastest in both. The clearest result is that cooperation had to be taught: without
reward shaping and without the reverse curriculum, no game was won (E3), and without the course's smaller
pieces only 1 of 6 runs learned the cooperative level, while 4 of 4 shared PPO and MAPPO runs learned its
solo version (E6). A higher learning rate (6·10⁻⁴) also made learning more reliable for all three methods
(E2). Because E1 used two seeds per method and settings chosen before E2, these differences between the
methods are a pattern to test further, not a final ranking.

<!-- About 0.5 page. Owner: Mohamed, with Firas's README. Cut on 20 Dec (agent). Check the commands again
     after Firas's fresh-copy test (T31).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 10. Reproducibility

All code, levels, settings and results are in our repository (https://github.com/ayakhawalid/fireboy-watergirl-marl); the trained networks and training logs
are attached to a GitHub release (https://github.com/ayakhawalid/fireboy-watergirl-marl/releases/tag/v1.0). We used Python 3.12, PyTorch 2.14 (CUDA 12.6), NumPy 2.4 and pygame
2.6 (exact versions in `requirements-exact.txt`) on one NVIDIA GeForce GTX 1660 (6 GB), with an Intel Core
i7-3770K and 24 GB of memory.

<p class="cap">Table 12. Commands to reproduce the results (times on our GPU; E4 on a laptop CPU).</p>

| Result | Command | Time |
|---|---|---|
| E1 | `python tools/course.py --algo <method> --seed <1 or 2>` | 14–35 h |
| E2 | `python experiments/run.py e2`, then `e2_final` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | 8 h |
| E4 | `python -u tools/physics_queue.py --workers 3`, then `tools/physics_lesson_tests.py` and `tools/physics_extra_queue.py` | 2.5 days |
| E6 | `python experiments/run.py e6` | 2 × 12 h |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `e4_report.py`, `e6_report.py`, `t15_heatmaps.py` | minutes |

Each run stores its settings, the git commit and a fingerprint of the level next to its results, and the
runner refuses to continue a run whose settings or level changed. GPU results can differ slightly
between machines. `python tests/test_grid.py`
and `python tests/test_world.py` check the rules of both versions (25 and 10 tests pass).

<!-- Owner: Boshra. Moved here from the end of related_work_draft.md on 24 Dec, so that the references come
     last. Check every reference against the original paper before the final version. -->

<div style="page-break-before: always"></div>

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
