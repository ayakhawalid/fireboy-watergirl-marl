# Cooperative multi-agent reinforcement learning in a two-hero puzzle game (DRAFT)

<!-- Built by `python tools/build_report.py` from report/sections/. Edit the sections, not this file. -->

# Overview (DRAFT)

<!-- About 1 page. Owners: Aya + Mohamed. Written 19 Dec from the finished results (E1, E2, E3);
     the sentences marked [E6] and [E4] wait for those experiments. -->

Two heroes have to reach their own doors in a puzzle level. Each hero can walk through one kind of
pool and dies in the other, and some doors open only while the other hero stands on a button or
pulls a lever. Neither hero can win alone, and both are rewarded only when both are at their doors.
This makes the game a small but hard test of cooperation: the useful action of one agent (waiting on
a button) gives it nothing by itself, and pays off only through what the other agent does later.

We built our own version of such a game in two forms: a grid version that runs 4,096 games at once on
a GPU, used for all the main experiments, and a physics version with continuous movement and jumps,
closer to a real platform game. On top of the grid version we trained three versions of Proximal
Policy Optimization (PPO): shared PPO (one network for both heroes), independent PPO (IPPO, one
network per hero) and multi-agent PPO (MAPPO, one network per hero for acting and a central critic
that sees the whole game during training).

Training directly on the main levels failed: the agents never won a game, so they never saw the win
reward. <!-- CHECK: this is from our first training (T06); say which method(s) and how many steps. --> We therefore wrote a training course of 51 lessons that adds one
skill at a time (pools, buttons, levers, boxes, elevators), repeats earlier lessons so that they are
not forgotten, and uses a reverse curriculum on the long levels: training games first start close to
the doors, along the route found by our solver, and then further back.

**Results.**

- **E1, the three methods.** All three learned both main levels and win 95–100% of 256 test games
  from the real start. MAPPO needed the fewest training steps for the whole course (178M against 221M
  for IPPO and 332M for shared PPO) and the fewest extra tries; shared PPO trained about twice as fast
  per step and played the shortest games.
- **E2, training settings.** On the button lesson, a higher learning rate (6·10⁻⁴ instead of
  2.5·10⁻⁴) was the best setting for all three methods: it learned the lesson in every run, while the
  course settings did so in 2 of 6. MAPPO was the most sensitive to its settings.
- **E3, shaping and curriculum.** Without reward shaping and without the reverse curriculum, the
  agents never found the doors in 10M steps. Either kind of help alone was enough on a short lesson;
  both together learned fastest.
- **Behaviour.** [E6/T15: who presses which button, how often a button is skipped, solo vs
  cooperative level.] On level 2, the solver shows that the last two buttons are not needed, and
  shared PPO and MAPPO learned to skip them in most games (IPPO did not).
- **Physics version.** [E4: result or the reason why not.]

The rest of the report describes the problem (Section 2), the methods (Section 3), the training
course (Section 4), the experiments (Sections 5–7), and ends with the limitations and what we would
do next.

# Real-world relevance and related work (DRAFT)

<!-- About 1.5 pages. Sources: PROJECT_PLAN.md sections 1 and 11. Check every reference against the
     original paper before the final version; the year and venue are the ones we know of. -->

## Real-world relevance

Our game is a small, controlled model of a common real problem: a team of agents with different
abilities must coordinate without a central controller, and one agent's mistake ends the task
for everyone. In our levels, each hero dies in the other's element, and a hero often has to stand
on a button and wait so that its partner can pass. Similar situations appear in:

- **Warehouse and logistics robots.** Robots with different capabilities (lifting, scanning,
  opening doors) must clear the way for each other, and a robot often has to wait in place while
  another passes.
- **Search-and-rescue teams of robots or drones.** Each machine tolerates different hazards (heat,
  water, gas), much like the two heroes and their fire colours, and the team only succeeds if
  every member gets through.
- **Autonomous vehicles and traffic.** One vehicle has to hold a position so another can pass
  safely, which is the same pattern as holding a button while the partner moves.
- **Multi-robot manipulation.** One robot holds or presses something while another works on it.

Three findings of this project carry over to such settings: how much a centralised critic helps
when agents are trained together, how much the design of the reward and of the training
curriculum matters when the real goal is rare, and how agents divide roles between them. We also
state the limits clearly: a 2D game is far simpler than real robots. Observations are perfect,
the dynamics are deterministic, and there is no sensor noise or communication delay.

## Related work

**The game.** Our environment is a Python port of the open-source Java game
*FireAndWater-Game* (dylanroman03, MIT licence). We added hold buttons, cooperative levels, a
grid version of the game, a level editor and a solver.

**Reinforcement learning on Fireboy and Watergirl.** The closest existing project is
*FireboyWatergirlRL* (AyushG225, MIT licence). It controls both characters with a single
policy and needed imitation learning; plain PPO solved none of its levels. Its "temple" levels
have cooperative gates, but a button stays pressed once it is touched, so the two characters
never have to act at the same time. Our project differs in two ways: the two heroes are separate
learning agents, and our levels need real-time coordination, where one hero holds a button while
the other passes.

**Policy-gradient methods for several agents.** PPO (Schulman et al., 2017) is a stable and widely
used policy-gradient method and the base of all three methods we compare. De Witt et al. (2020)
showed that independent PPO (IPPO), where each agent learns on its own and treats the other as
part of the environment, is a surprisingly strong baseline on the StarCraft Multi-Agent Challenge
(SMAC; Samvelyan et al., 2019). Yu et al. (2022) showed that MAPPO, PPO with a centralised critic
that sees more than one agent during training, matches or beats off-policy methods such as QMIX
on SMAC, Hanabi and the multi-agent particle environments. This follows the idea of centralised
training with decentralised execution, used earlier by MADDPG (Lowe et al., 2017) and COMA
(Foerster et al., 2018). Sharing one network between agents with an agent identifier is a common
and cheap baseline in the same line of work. Value-decomposition methods such as QMIX (Rashid et
al., 2018) are an alternative that we did not test.

**Cooperative games as benchmarks.** Overcooked (Carroll et al., 2019) and Hanabi (Bard et al.,
2020) are well-known two-player cooperative benchmarks. Like ours, they need the agents to divide
work and time their actions. Our levels add a platformer setting with deadly hazards for each
agent and an explicit "wait for your partner" mechanic, which makes it easy to see whether
cooperation was learned.

**Sparse rewards: shaping and curricula.** Ng, Harada and Russell (1999) showed that
potential-based reward shaping does not change the optimal policy. Not all of our extra rewards
are potential-based (for example the bonus for exploring new tiles or for the first use of a
button), so we measure their effect directly (E3). Curriculum learning (Bengio et al., 2009) trains
on easier tasks first; our course of 51 lessons follows this idea. Our reverse curriculum, where
training games start along a known solution close to the goal and then move back to the real
start, is close to reverse curriculum generation (Florensa et al., 2017) and to learning from the
states of a single demonstration (Salimans and Chen, 2018). In our case the solution comes from
our own breadth-first solver, not from a human.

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
- Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Yu, C. et al. (2022). The surprising effectiveness of PPO in cooperative multi-agent games. *NeurIPS Datasets and Benchmarks*.
- dylanroman03. FireAndWater-Game. GitHub, MIT licence.
- AyushG225. FireboyWatergirlRL. GitHub, MIT licence.

# Problem formulation and environments (DRAFT)

<!-- About 3 pages. Sources: PROJECT_PLAN.md section 3, fbwg/grid.py (rules, observations, RewardConfig),
     marl/ppo.py (PPOConfig: the reward values used in the course), results/RESULTS.md section 1.
     [PHYSICS] marks text that depends on how far the physics version gets (T05, T10, E4). -->

## The task

Two heroes, Pink and Dude, must both reach their own doors in a 2D platform level. Each hero dies
in some fires and is safe in others: Pink dies in blue and green fire, Dude in purple and green
fire. Levels contain buttons, levers, moving platforms, pushable boxes and gems. Our levels are
built so that the heroes **must** cooperate: in level 1 and level 2, a hero has to stand on a
button and keep standing there while its partner rides a platform that the button moves. If
either hero dies, the game is lost for both.

## Formal definition

We model the task as a fully cooperative two-agent Markov game (a decentralised partially
observable setting in which both agents share one reward):

M = ⟨N, S, {A_i}, {O_i}, T, R, γ⟩

| Part | Definition |
|---|---|
| Agents N | {Pink, Dude} |
| State S | Both heroes' positions, how far into a jump each is, whether each is alive and at its door; the positions of platforms and boxes and where each platform is moving; the state of every lever and button; which gems are left; the time step |
| Actions A_i | Six per hero: stay, left, right, jump, jump-left, jump-right. Both heroes act at the same time |
| Observations O_i | Each hero gets its own observation (below); it does not see the partner's network or chosen action |
| Transition T | The game rules (deterministic, below) |
| Terminal states | Both heroes are at their doors (win), a hero touches a fire that is deadly for it (loss), or the time limit of 500 steps is reached |
| Reward R | One team reward, the same for both heroes (below) |
| Objective | Maximise the expected discounted return E[Σ_t γ^t r_t] with γ = 0.99 |

**Observation of each hero.** Maps of the whole level, one value per tile: the fixed layout (walls,
deadly fire for this hero, safe fire, and the row and column of each tile), and the changing
state (own position, partner's position, own and partner's gems, levers, buttons, platforms and
where they are moving, boxes, own door and partner's door). In addition, a vector with the hero's
own and its partner's position and jump state, whether each is at its door, the time, which hero
it is, the distance to the own door, and a close-up of the 6 × 7 cells around the hero (what
blocks it, what is deadly for it, doors, buttons, levers and gems).

**Reward.** The main reward is +10 when both heroes reach their doors. Because this is rare at the
start of training, we add smaller rewards. The values below are the ones used in the training
course of E1:

| Event | Reward |
|---|---|
| Win (both heroes at their doors) | +10 |
| A hero dies (the game ends) | −1, plus the time costs of every step left until the time limit |
| Every step | −0.005 |
| A hero does not move (except while it stands on a button or is at its door) | −0.005 |
| A hero turns back (walks left within 8 steps of walking right, or the other way round) | −0.02 |
| A hero starts a jump | −0.03 |
| First use of each button or lever in a game | +0.5 |
| Gem collected | +0.5 |
| First time a moving platform carries a hero | +2 |
| First time a hero stands on a platform that has been moved away from its resting place | +1 |
| Exploration: first visit of a tile in a game, fading for tiles visited often in training | up to +0.03 to +0.1 per tile (by lesson) |
| Shaping: change in the heroes' walking distance to their doors | potential-based, weight 0.02 |
| Shaping for boxes: change in each box's distance to where the solution puts it | potential-based, weight 0.1 |

The death penalty is small on purpose: a large penalty taught the agents never to move near fire.
Charging the remaining time costs on death makes sure that dying early is never cheaper than
playing on. The two shaping terms are potential-based (Ng et al., 1999), so they do not change the
best policy; the event rewards (first use, gems, platforms, exploration) are not, which is why E3
measures how much the extra rewards matter.

## Environments

**Physics version.** Our game is a Python port of an open-source Java game (FireAndWater-Game). It
keeps the original physics, levels and graphics: smooth movement in pixels, gravity and jump arcs,
and 200 physics ticks per second. We checked the port tick by tick against the Java game, and it
runs without a window at about 10,000–30,000 ticks per second. [PHYSICS: describe the RL wrapper
(T05) and what training on it showed (T10, E4).]

**Grid version.** All results in this report except E4 use a grid version of the same game. A hero
fills one tile, and one grid step is the time a hero needs to walk one tile in the physics version
(25 ticks, 1/8 s), so the time limit of 500 steps is about one minute of play. The rules mirror the
physics version:

- Both heroes move at the same time. The vertical move happens first, then the horizontal one, so
  jump-right climbs onto a one-tile step in one move.
- A jump rises one tile per step for 3 steps (the physics jump is 3.5 tiles high), then the hero
  falls one tile per step. Left and right still work in the air.
- Entering a fire of a deadly colour kills the hero. Gems are collected and doors reached by
  entering their tile.
- Buttons are pressed only while a hero stands on them, and their platforms move towards their
  other position while they are pressed. Levers are switched by walking into them.
- Platforms move one tile every 2 steps and carry heroes and boxes. Boxes are pushed one tile by
  walking into them and fall when nothing is under them.

Automated tests check that both versions agree on the jump height, the platform travel and the
box rules. The grid version runs thousands of games in parallel on the GPU (4,096 at once in our
experiments), at about 2,200 to 4,500 training steps per second on one GTX 1660, depending on the
method.

**Levels.** Level 1 and level 2 are the game's two levels, changed so that cooperation is required.
Level 1 has a shortest solution of 248 steps when the heroes move one after the other, and level 2
of 111 steps. For E6 we also built a "solo" version of level 1 that each hero can finish alone. All
levels were made with our level editor, and a breadth-first solver checks that each level can be
finished and gives an example solution, which the reverse curriculum uses.

# Methods (DRAFT)

<!-- About 2.5 pages. Sources: marl/model.py, marl/ppo.py, fbwg/grid.py (observations), PROJECT_PLAN.md
     section 4. The training course (lessons, rehearsal, repairs, reverse curriculum) is its own section. -->

## Proximal Policy Optimization

All three methods are built on Proximal Policy Optimization (PPO; Schulman et al., 2017), an
on-policy actor-critic method. The actor gives a probability for each of the six actions (stay,
left, right, jump, jump-left, jump-right); the critic estimates the value of the current state.
PPO collects a batch of experience with the current policy and then improves the policy on that
batch for a few epochs. To keep each update small, it clips the ratio between the new and the old
probability of each action:

L^CLIP(θ) = E_t [ min( r_t(θ) Â_t , clip(r_t(θ), 1 − ε, 1 + ε) Â_t ) ],  with r_t(θ) = π_θ(a_t | o_t) / π_θold(a_t | o_t).

The advantages Â_t are computed with generalised advantage estimation (GAE; γ = 0.99, λ = 0.95)
and normalised in each minibatch. The full loss adds a value loss (weight 0.5) and subtracts an
entropy bonus (weight 0.01) that keeps the policy exploring. Our implementation follows CleanRL's
PPO and runs every game on the GPU in parallel: 4,096 games at once, 8 steps per game for each
update, 4 epochs over minibatches of 8,192 hero observations, Adam with learning rate 2.5·10⁻⁴
(decreased linearly during a run), clip range ε = 0.2 and gradient norm clipping at 0.5.

Both heroes receive the same team reward, so the task is fully cooperative. The three methods
differ only in how the networks are organised; everything else (game, rewards, course, settings)
is the same.

## Observations and network

Each hero has its own observation, so the heroes can act without a central controller. It has two
parts:

- **Maps of the whole level** (one value per tile): the fixed layout (walls, deadly fire, safe fire,
  and the row and column of each tile) and the changing state (own position, partner's position,
  gems, levers, buttons, platforms and where they are moving, boxes, own door and partner's door).
- **A vector**: the hero's own and its partner's position, jump height and whether each is at its
  door, the time left, which hero it is (Pink or Dude), the distance to the own door, and a close-up
  of the cells right around the hero (what blocks it, what is deadly for it, doors, buttons, levers
  and gems).

The close-up was added because networks that saw only the whole map did not react to a wall right
in front of them. The network has a small convolutional part for the maps (three layers with 16,
32 and 32 filters, the last two with stride 2), whose output is joined with the vector and passed
through two fully connected layers of 256 units. The actor and the critic are two output layers
on top of this.

## The three methods

**Shared PPO (parameter sharing).** One network controls both heroes. Its input includes which
hero it is acting for ("is Pink" or "is Dude") and the map of that hero's own deadly fire, so the
same network can behave differently for each hero. Sharing means every game trains the network
twice, once from each hero's point of view, which is efficient. The risk is that two heroes with
different abilities and roles have to fit into one set of weights.

**IPPO (independent PPO).** Each hero has its own network (actor and critic) and learns only from
its own experience, treating the partner as part of the environment (de Witt et al., 2020). This
is the most decentralised method and the natural baseline. Its weakness is non-stationarity: as
one hero learns, the world the other hero sees changes. It also has no way to tell whether the
team won because of its own action or its partner's.

**MAPPO (centralised critic).** Following Yu et al. (2022), the actor is the same as in shared PPO
(one network for both heroes, with the hero's identity as input) and only sees the hero's own
observation, but the critic also sees the partner's observation during training. This is
centralised training with decentralised execution: when the agents play, each hero still acts
only on its own observation, but during training the critic can judge the team's situation as a
whole. This is meant to reduce the non-stationarity problem and to help with credit assignment,
which matters in our levels, where one hero's waiting on a button only pays off when the partner
passes.

## Why these methods

| Property of our problem | Consequence for the methods |
|---|---|
| Discrete actions (6 per hero) | Policy-gradient methods such as PPO apply directly and train stably with many parallel games |
| Fully cooperative, one shared team reward | Centralised training with decentralised execution is the standard approach (MAPPO) |
| Two heroes with different abilities | Does sharing one network help (shared PPO) or hurt, compared with separate networks (IPPO)? |
| Each hero's world changes as the other learns | MAPPO's centralised critic is designed to reduce this |
| Sparse reward (the team only wins at the end) | Reward shaping and a training course, measured in E3 |

The three methods span the range from fully independent (IPPO) to shared (shared PPO) to shared
with a centralised critic (MAPPO), so the comparison shows what each design choice adds.
Value-decomposition methods such as QMIX (Rashid et al., 2018) are an alternative for cooperative
tasks; we did not include them, to keep all methods on the same PPO base.

# Training course (DRAFT)

<!-- About 1.5 pages. Sources: results/RESULTS.md section 1, tools/course.py, marl/ppo.py (PPOConfig),
     marl/curriculum.py, levels/tut*.txt. -->

Training PPO directly on level 1 or level 2 did not work: the team reward only comes at the end of
a long, cooperative route, and random play never gets there. We therefore train every method
through the same fixed **course** of 51 lessons, from an untrained network to level 2. The course
is run by one script (`tools/course.py`), with the same code and settings for all three methods;
only the method differs.

## Lessons

- **42 practice lessons** made with our level editor. Each teaches one skill in a small level:
  walking to a door, jumps, floors and holes, fires of each colour, buttons, levers, held
  buttons and elevators, boxes, gems, and longer zig-zag routes. Several lessons come in mirrored
  versions (for example with the door on the left), so the agents do not learn only one direction.
- **Level 1 in pieces:** three lessons that are parts of level 1 (its bottom, its lever and its
  platforms), then level 1 itself (lesson 46).
- **Level 2 in pieces:** four parts of level 2, then level 2 itself (lesson 51).

## Rules of the course

- **Passing a lesson.** A lesson is passed when the agent wins at least 90% of the test games, with
  sampled and with greedy actions, and its won games are at most twice as long as the solver's
  shortest route. Every test game starts from the real start of the level.
- **Extra tries.** A lesson that is not passed is trained again, up to 3 tries in total, each with
  1.5 times the steps of the previous one. A lesson that fails all 3 tries is skipped.
- **Rehearsal.** While the agent trains on a lesson, half of the games are earlier lessons, so it
  does not forget skills the new lesson does not use. Without rehearsal, an agent that had just
  learned to walk on flat ground stopped jumping.
- **Recheck and repair.** After each lesson, every earlier lesson is tested again (64 games, 90%
  rule). A lesson that has been forgotten gets repair runs (3M steps each, up to 3 rounds),
  followed by a consolidation run with more rehearsal (75%), a lower learning rate and less
  exploration.
- **Random starts.** In 30% of the training games the heroes start at random places, and in half of
  those the doors are moved too. Otherwise the agents learned one fixed route ("the door is at
  column 10") and ignored doors in other places.

## Reverse curriculum

On the long levels, even a trained agent rarely reaches the doors from the real start by chance.
For these lessons (35 of the 51, including both main levels) we use a reverse curriculum. The
solver gives a solution route; training games then start at a point along that route, at first
only a few steps before the end. Each time the agents win often enough from there (a smoothed win
rate of at least 60%, held for 3 updates), the start moves 10 steps further back; if the win rate
falls below 20%, it moves forward again. 20% of the training games always start from the real
start. This is similar to reverse curriculum generation (Florensa et al., 2017) and to learning
from the states of a single demonstration (Salimans and Chen, 2018), with our solver in place of a
demonstration.

The reverse curriculum only helps during training: every test in this report starts from the real
start, with no help. E3 measures how much the reverse curriculum and the reward shaping
contribute.

## Counting training steps

To compare how much training each method needs, the course counts every training step: the first
try at each lesson, the extra tries, the repairs and the consolidation runs. One step is one
action for both heroes in one game. The totals in E1 include all of these.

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

# E1: Shared PPO, IPPO and MAPPO on the full course (DRAFT)

<!-- About 1.5 pages. Figure and table numbers are placeholders until the report's order is fixed.
     Figures: X = report/figures/e1_progress.png, Y = e1_steps_per_lesson.png,
     V = e1_level1.png, W = e1_level2.png (made with `python plot.py --e1`). -->

## Setup

We trained each of the three methods once (one seed) on the same 51-lesson course. The course
has 42 small practice lessons, three pieces of level 1, level 1 itself (lesson 46), four
pieces of level 2, and level 2 itself (lesson 51). A lesson counts as passed when the agent wins
at least 90% of test games from the real start of the level. A lesson that is not passed gets up
to two more tries. After each lesson, the earlier lessons are checked again, and any lesson that
has been forgotten is trained again ("repair"). All three methods used the same rewards and the
same help in the same lessons: reward shaping in all 51 lessons, and the reverse curriculum in 35
of them, including both main levels. We count every training step, including extra tries and
repairs. The final agents were tested on 256 games per level from the real start, with actions
sampled from the policy. The main results are in Table 1.

## Sample efficiency

MAPPO needed the fewest training steps to finish the course: it passed level 2 after 178.4M
steps, against 221.3M for IPPO and 331.6M for shared PPO (Figure X). Up to level 1 the methods
were closer: MAPPO and shared PPO passed level 1 after about 160M steps, and IPPO after 181.5M.

Figure Y shows where the steps went. Each method had a different weak spot:

- **Shared PPO** spent most of its extra steps at the end of the course. It did not pass two
  pieces of level 2 (lessons 49 and 50, 94.4M steps together) and then needed 63.1M steps on
  level 2 itself. These three lessons alone took almost half (48%) of its total budget.
- **MAPPO** found level 1 the hardest (22.8M steps, against 8.7M for IPPO and 4.9M for shared
  PPO), but learned level 2 in only 4.2M steps.
- **IPPO** had no single large cost; its extra steps were spread over many lessons.

The course itself went most smoothly for MAPPO: it passed all 51 lessons with 4 extra tries and
35 repairs, against 7 and 52 for IPPO, and 12 and 55 for shared PPO, which passed 49 of the 51
lessons.

## Learning curves on the two main levels

Figures V and W show the win rate from the real start while each method trained on level 1 and
level 2 (the level's own training runs only; repairs are not included, so the totals are slightly
lower than in Figure Y). Because of the reverse curriculum, training games first start close to
the doors and move back towards the real start as the agents improve. The win rate from the real
start therefore stays near zero for most of the training and then rises quickly once the training
games start from the real start too. The curves show when that point was reached, not a slow
improvement.

On level 1 (Figure V), shared PPO reached it first, after about 2.5M steps, and passed the 90% test
after 4.9M. IPPO stayed at zero for longer but then rose almost straight to 90%, after 8.7M steps.
MAPPO needed two tries (22.8M steps): its first try ended without passing, with only short
spikes of a few percent, and the second try rose quickly near the end.

On level 2 (Figure W), MAPPO and IPPO each passed in one try, after 3.2M and 5.1M steps. Shared PPO
needed three tries and 60.1M steps; the win rate from the real start stayed at zero until the
last few hundred thousand steps. Together with its two failed pieces of level 2 (lessons 49 and
50), this is where shared PPO lost most of its budget.

## Final performance

All three agents learned to win both main levels, but shared PPO and IPPO were slightly stronger
at the end. Both won 100% of the games on level 1 and 99.2% on level 2. MAPPO won 98.4% and 95.3%.
All 12 games that MAPPO lost on level 2 ended with a death, not with running out of time. Shared
PPO also finished fastest, with 175.3 steps per won game on level 1 and 145.2 on level 2, against
194.7 and 187.6 for MAPPO.

When the agents always choose their most likely action (greedy play), the game is fully
deterministic, so this is a single game per level rather than a sample. All three agents win
this game on both levels. MAPPO takes 302 steps on level 1, against 181 for IPPO and 172 for
shared PPO.

## Behaviour (observed, not yet measured)

Watching the agents shows two patterns that the numbers above do not capture. First, the agents
learned to finish, not to collect everything. All three leave one coin on level 1 because it lies
away from the doors, and shared PPO and MAPPO skip the last two buttons on level 2, together with
the coins they would reach. This fits the rewards: a coin is worth 0.5, while each step of delay
reduces the discounted win reward of 10 by about 0.1. Second, MAPPO often keeps waiting at a button
long after its partner has passed, which is consistent with its longer games. These observations
come from a small number of watched games; the behaviour analysis over 256 games per method is
reported in Section Z.

## Computation

Shared PPO ran about twice as fast per second (4,500 steps/s, against 2,500 for IPPO and 2,240 for
MAPPO), because it trains one network. We compare the methods by training steps, not by
wall-clock time.

## Limitations

Each method was trained only once, with one seed. Training with PPO varies from run to run, so
some of the differences above may be due to chance rather than to the method. This applies
especially to the size of the gaps, for example shared PPO's cost on level 2. The results should
be read as one run per method, not as a ranking. In addition, the course gives a lot of help (the
reverse curriculum and the reward shaping; see E3), and the results may differ with less help.

## Summary

MAPPO needed the fewest training steps to learn both levels and had the smoothest course, which
fits the idea that a centralised critic helps with credit assignment in cooperative tasks.
Shared PPO and IPPO played slightly better at the end: they won more often and finished faster.
With one seed per method, these differences are suggestive, not conclusive.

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

# E3: Reward shaping and reverse curriculum (ablation) (DRAFT)

<!-- About 1 page. Figure: report/figures/e3.png (`python plot.py runs/e3_<variant>_shared_s<n> ... --out e3`).
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv. -->

## Question and setup

Our training course uses two kinds of help: reward shaping (extra rewards that point the agents
towards useful events, such as getting closer to the doors, exploring new tiles and using a
button for the first time) and a reverse curriculum (training games start along the solver's
route, first close to the doors and then further back). E3 asks how much each kind of help
contributes.

We trained shared PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63
steps), in four variants: with and without shaping, and with and without the curriculum. In the
variants without shaping, all shaping rewards are set to 0; the base rewards stay (win +10,
death -1, small costs for wasted time). Every run starts from the network shared PPO had just
before this lesson in its course, trains for 10M steps without stopping early, and is tested on
256 games from the real start. Each variant was run with 3 seeds (12 runs). "Steps to 90%" is the
first point at which the win rate of the training games from the real start, averaged over 5
updates, reaches 90%.

## Results

| Variant | Final test win rate | Steps to 90% (mean ± std) | Steps per won game |
|---|---|---|---|
| Shaping + curriculum | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

Without either kind of help, no seed won a single game in 10M steps, not even during training.
No hero died either: every test game ran out of time, so the heroes never found their doors.
With either kind of help alone, all seeds learned the lesson, and the final agents are as good as
with both (100% wins, 33–36 steps per won game). Both kinds of help show the agents where the goal
is, shaping through the reward and the curriculum through starts near the doors; once the agents
win, the win reward takes over.

Using both together was the fastest and the most stable (Figure E3). The curriculum alone varied
the most between seeds (0.88M to 2.75M steps), and with 3 seeds the difference between "both" and
"curriculum only" is not clear. Shaping alone was the slowest of the three variants that learned.

## Limitations

- **Short lesson.** The lesson is 63 steps long, against 248 for level 1. In the course, the long
  levels needed both kinds of help and also had to be split into pieces; E3 does not show
  whether either kind of help alone would be enough there.
- **Pre-trained network.** The start network had already learned 37 lessons with both kinds of
  help, so some of what shaping teaches is already in it. From an untrained network, the gaps
  would probably be larger.
- **Generous budget.** 10M steps is about 5 times what the learning variants needed. With a tighter
  budget, the differences in speed would become differences in win rate.

## Summary

At least one kind of help is necessary: without both, the agents never found the goal. Either
one alone is enough on this short lesson, and both together learn fastest and most reliably,
which supports the design of our training course.

## E6: a level that needs teamwork vs a level each hero can finish alone

<!-- OUT OF DATE until seed 2 is done (about 01:00-02:00 Mon 21 Dec): seed 2 of shared PPO DID learn the
     cooperative level (99.6% wins, 16.1M steps to 90%), so the text below must be rewritten for 2 seeds.
     Draft (plan task T12). Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. One seed per cell. -->

**Question.** Is a level that needs the two heroes to help each other harder to learn than the same level
when each hero can finish it alone?

**Setup.** Two versions of level 1: the normal one, where a hero must stand on a button or pull a lever
so the other can pass, and a "solo" version made in the level editor, where each hero can reach its
door without help. Each method (shared PPO, IPPO, MAPPO) trains on each version for 20M steps, starting
from the network it had after lesson 37 of the training course. That network has learned to walk, jump
and use buttons, but has never seen level 1 or its pieces. The rewards are the course's rewards for the
main levels, the reverse curriculum is on, and no earlier lessons are mixed in. Each run is tested on
256 games from the real start.

**Results.**

The full results are in the E6 table (`report/tables/E6_table.md`, placed after this section).

![E6](../figures/e6.png)

- **No method learned the cooperative level in 20M steps.** All three won 0% of the test games and 0% of
  the training games that began at the real start. The reverse curriculum shows how far each got: shared
  PPO and MAPPO moved the start back to the real start for short stretches (88–92% at the end), but never
  held it there; IPPO got only about halfway (56%).
- **The solo level was learned by two methods.** MAPPO reached 90% wins after 3.4M steps and shared PPO
  after 12.8M; both win 100% of the test games in 109 steps. IPPO did not learn it (0% wins, curriculum
  at 88%).
- **For comparison:** in the training course (E1), all three methods win cooperative level 1, because
  they first learn its pieces one at a time. Without those pieces, 20M steps were not enough.

**What this shows.** For shared PPO and MAPPO, the need for teamwork is what made the level too hard to
learn from scratch: the same layout without it was learned in 3–13M steps. This supports the course
design: cooperative levels are learned through smaller pieces, not in one go. IPPO failed both versions,
so for IPPO we cannot separate the effect of teamwork from IPPO simply learning more slowly here.
<!-- CHECK: one seed only; IPPO's solo failure could be the seed. Say so in the limitations. -->

| Level | Method | Test wins (256 games) | Steps to 90% wins | Reverse curriculum at the end |
|---|---|---|---|---|
| Cooperative level 1 | Shared PPO | 0% | never (20M) | 92% |
| Cooperative level 1 | IPPO | 0% | never (20M) | 56% |
| Cooperative level 1 | MAPPO | 0% | never (20M) | 88% |
| Solo level 1 | Shared PPO | 100% | 12.8M | 100% |
| Solo level 1 | IPPO | 0% | never (20M) | 88% |
| Solo level 1 | MAPPO | 100% | 3.4M | 100% |

One seed per cell. Every run starts from the network its method had after lesson 37 and trains for 20M steps. "Reverse curriculum at the end" is how far the start positions had moved from the door back to the real start (100% = the real start).

# Behaviour of the trained agents (DRAFT)

<!-- About 1 page. Owner: Aya. Figures: report/figures/t15_01.png (Figure H1), t15_02.png (Figure H2).
     Table: report/tables/T15_behaviour.md. Made by `python tools/record_games.py` (256 games per network
     and level, recorded 19 Dec) and `python tools/t15_heatmaps.py`. The E6 part (solo vs cooperative)
     is added when E6 is done. -->

## What we measured

The win rates in E1 say whether the agents finish a level, not how. To see how, each of the three
final networks played 256 games of level 1 and of level 2 from the real start, with sampled actions
as in the final test, and we recorded every position of both heroes. From these recordings we drew
where each hero spends its time and where it dies (Figures H1 and H2), and counted for every button
which hero stands on it, for how long, and in how many games no hero uses it. A hero counts as using a
button if it stands on it for at least 3 steps in a game; a hero that only runs across a button
presses it for 1–2 steps.

## Level 1: fixed roles or shared roles

Level 1 has two buttons, and each one opens a path for the other hero. Every method uses both
buttons in almost every game (at most 2% of the games without one), but the methods split the work
differently:

- **Shared PPO** has fixed roles: Pink stands on the upper button in 100% of the games and Dude on the
  lower one in 100%; the other hero almost never does.
- **IPPO** has both heroes visit both buttons in most games (92–100%). Usually one hero waits and the
  other one only passes over it on its way.
- **MAPPO** splits the roles between games: Pink takes the upper button in 67% of the games and Dude
  in 33%, and the other way round for the lower button. Its heroes also wait the longest (35–40 steps
  on the upper button, against 5–18 for the other methods), which explains its longer games (199
  steps per won game, against 175 for shared PPO).

So the shared network, which is the same for both heroes, still learned two clearly different roles,
from one input that tells it which hero it controls (`fbwg/grid.py`, observation vector entry 5).

## Level 2: skipping the buttons that are not needed

Level 2 has four buttons in two pairs. Our solver shows (T29) that the upper pair (row 3) is not needed
to finish the level, and that of the lower pair (row 16) one button is enough, because both buttons of
a pair move the same platform.

| | Upper pair (not needed): games with no hero on it | Lower pair: games with no hero on either button |
|---|---|---|
| Shared PPO | 77% and 100% | 0% |
| IPPO | 3% and 4% | 0% |
| MAPPO | 54% and 93% | 0% |

Shared PPO and MAPPO learned to skip the upper buttons in most games. For shared PPO this is one
reason why its games on level 2 are the shortest (144 steps); MAPPO's games stay long (190 steps)
because its heroes wait longer on the lower buttons (18–27 steps). IPPO still stands on both upper buttons in almost every game, possibly a
habit from the earlier lessons, where buttons like these were needed. On the lower pair, all three methods
use the right-hand button (shared PPO with Pink in 99% of the games, IPPO with Dude in 98%), and
MAPPO often uses both.

## Where the heroes die

Deaths are rare: none for shared PPO on either level, at most 3.5% of the games for IPPO and MAPPO.
On level 2, every death in the recordings happens in the two green goo pools in the middle of the
level (Figure H2), where both heroes die. On level 1, MAPPO died in 2 games and ran out of time in 3.

<!-- The solo vs cooperative comparison (E6) is its own section: E6_draft.md. -->

## Limits of this analysis

The counts show what the agents do, not why. We cannot tell from positions alone whether a hero waits
on a button because it expects the other hero to pass, or only because standing there was part of a
route that worked. The recordings are from one trained network per method (one seed).

## [missing: E4, owner Mohamed]

# Discussion (DRAFT)

<!-- About 1.5 pages. Owner: Aya. First draft written by an AI agent on Sun 20 Dec from the finished
     sections (E1, E2, E3, E6, behaviour); NEEDS HUMAN REVIEW: check that every claim matches the sections
     it cites, and rewrite in your own words where needed.
     Open parts: [E6 seed 2] numbers are seed 1 only until the second seed finishes (about 01:00-02:00
     Mon 21 Dec); [E4] waits for the physics results (T10/T16); the conclusion is still to write. -->

## Which method works best?

No method was best at everything. Across our experiments, the answer depends on what is measured:

- **Learning a long cooperative task:** MAPPO needed the fewest steps to finish the course (178M,
  against 221M for IPPO and 332M for shared PPO; E1), and it was the only method to learn the solo
  version of level 1 within 4M steps (E6). This fits Yu et al. (2022): a critic that sees both heroes
  makes it easier to tell which hero's action led to a reward.
- **Final play:** shared PPO and IPPO played slightly better at the end of the course (100% and 99.2%
  wins against 98.4% and 95.3% for MAPPO; shorter games). MAPPO's heroes wait longer on buttons (35–40
  steps on level 1, against 5–18), which explains most of the gap in game length (behaviour section).
- **A short lesson with good settings:** all three methods learn equally well (E2 final: 100% for all
  9 runs). Here IPPO was fastest and MAPPO slowest and the most sensitive to its settings, the opposite
  of E1. De Witt et al. (2020) also found that independent learners can match a centralised critic,
  and our results agree for short lessons.

So the advantage of the centralised critic seems to show on the long, cooperative tasks, where credit
assignment is hard, and not on the short lessons, where each hero's reward follows quickly from its
own actions. With one seed in E1 and E6, this is a pattern to test, not a result (see Limitations).

## Cooperation needs help to be learned

The clearest result of the project is not a difference between the methods but how much help all of
them needed. A cooperative level was hard to learn without the course's pieces: in E6 (seed 1), all
three methods won 0% of the games on level 1 after 20M steps, while two of them learned the same level
without the need to cooperate in 3–13M steps. With a second seed, shared PPO did learn the cooperative
level (99.6% wins, 90% reached after 16.1M steps), so it is possible, but slower and less reliable than
the solo level. <!-- [E6 seed 2]: update with all six seed-2 runs (done about 01:00–02:00 Mon 21 Dec). --> In E3, without reward shaping and without the reverse curriculum, not a
single game of a short lesson was won in 10M steps; either kind of help alone was enough. The final
agents win both main levels only because the course splits them into pieces and starts the games near
the doors (Florensa et al., 2017; Bengio et al., 2009).

The reason is the reward. In a cooperative level, a hero is rewarded for standing on a button only
when the other hero then uses the path it opens. A random hero almost never waits long enough, so
without help the win reward is almost never seen. Shaping and the reverse curriculum make the win
reward reachable early, and the pieces of the course teach each half of the cooperation on its own.
<!-- HUMAN REVIEW: this explanation is our reading of the results, not something we measured. -->

## How the agents cooperate

The agents learned to cooperate in different ways (behaviour section). Shared PPO, with one network
for both heroes, learned two fixed roles: on level 1 each hero takes the same button in every game.
MAPPO's heroes swap roles between games, and IPPO's heroes both visit both buttons. All methods
learned to finish rather than to collect: they leave coins that lie away from the doors, and shared
PPO and MAPPO skip the two buttons of level 2 that are not needed. This is what the rewards ask for
(a coin is worth less than the time it costs), and it shows that the agents found the solver's
shortcut on their own. IPPO still uses those buttons in almost every game; one possible reason is
that buttons like them were needed in earlier lessons.

## Settings

E2 showed that the course settings were too cautious: a learning rate of 6e-4 instead of the default
learned the test lesson in every run, against 2 of 6 with the course settings. The course was trained
before E2, so E1 does not use this setting. It is possible that a higher learning rate would have
shortened the course for all three methods, and the ranking in E1 could change with it.

## Grid and physics

[E4: what the physics version showed. So far (T05): the physics version gives the agents the same
actions and observations as the grid version and runs at about 260 steps per second on the CPU, about
12 times slower than the grid on the GPU; a random agent won 0 of 1,000 games of level 1. Add the
training result (T10) or the grid network tested on physics (T16) when they are in.]

## What we would do next

1. More seeds for E1 and E6, so that the differences between the methods can be tested.
2. Retrain the course with the E2 settings, to see whether the ranking in E1 holds.
3. Train with less help, for example a shorter course or the curriculum without shaping on the long
   levels, to see which method needs the least help.
4. Levels where cooperation cannot be skipped, unlike level 2's upper buttons.
5. Train on the physics version, or move the grid agents to it through macro-actions (E4).

## Conclusion

<!-- To write on Sun 27 Dec (Aya), 1 paragraph: the question, the main answer (MAPPO learns long
     cooperative tasks with fewer steps; shared PPO and IPPO play slightly better at the end; all need
     a course, shaping or a curriculum to learn cooperation at all), and the one-seed caveat. -->

# Limitations (DRAFT)

<!-- About 1 page. Owner: Boshra (draft written 19 Dec so that she can edit it on Sat 26 Dec).
     Each point says what the limitation is, what it means for our results, and what would fix it. -->

**One seed in E1.** Each method went through the 51-lesson course once. A course takes 180–330M
steps, about 1–2 days of GPU time per method on our one GPU, so we could not repeat it. Some of the
differences in E1, such as MAPPO needing fewer steps than IPPO, may be chance. The experiments on
single lessons (E2, E3) use 2–3 seeds and show that the spread between seeds can be large: in E3 the
curriculum-only variant needed between 0.88M and 2.75M steps. More seeds for E1 would be the first
thing to add.

**A lot of help during training.** The agents learned the main levels only with a long hand-made
course, reward shaping and a reverse curriculum that starts games along our solver's route. So our
results say how well the three methods learn *with* this help, not from scratch. E3 shows that on a
short lesson at least one kind of help is necessary. All test games start from the real start with
no help, so the final win rates are not inflated by it.

**The course was tuned while it ran.** When a lesson failed, we retried it with more steps or more
exploration, and the course has repair runs for forgotten lessons. The same rules were used for all
three methods, but they were decided during training, not fixed in advance. The number of tries is
reported in E1 for that reason.

**Settings tuned on one lesson.** E2 found a better learning rate on one short lesson. The course
itself was trained with the default settings, so E1 does not show the methods at their best, and we
do not know whether the higher learning rate also helps on the long levels.

**Two levels.** The main levels are level 1 and level 2 <!-- CHECK: say where each level comes from
(HANDOFF.md calls level 2 "a level from the real game"; cite it if so) -->. Results on other levels, with more heroes or more buttons, may differ. Level 2 can be
solved without its last two buttons, so it tests cooperation less than its layout suggests.

**A simple world.** The grid version has discrete moves, the agents see the whole level, and there
is no noise. The physics version is closer to a real game, but [E4: what we got there]. Real robots
that must cooperate face partial observations, noisy sensors and communication delays, which our
game does not have.

**Measures of cooperation.** Our behaviour analysis counts who stands on which button and for how
long. It shows *what* the agents do, not *why*: we cannot tell whether a hero waits on a button
because it expects the other hero to pass, or because that tile happened to be part of a route that
worked.

# Reproducibility (DRAFT)

<!-- About half a page. Owner: Mohamed, with Firas's README. Commands from README.md, section
     "Reproduce the results"; check them again after Firas's fresh-copy test (T31). -->

All code, levels, settings files and results are in our repository [link]. The trained networks of
the three final agents are attached to a GitHub release [link], because they are too large for git.

**Software.** Python 3.12 with PyTorch 2.14 (CUDA 12.6), NumPy 2.4, PyYAML 6.0, Matplotlib 3.10 and
pygame 2.6. The exact versions we used are in `requirements-exact.txt`. All training ran on one NVIDIA
GTX 1660 (6 GB); the grid version also runs on a CPU, but much more slowly.

**One command per result.** Every experiment is described by one settings file in
`experiments/configs/` and run with one command, which trains every run, tests every network on 256
games and writes one results file:

| Result | Command | Output | GPU time |
|---|---|---|---|
| E1 (the course, one method) | `python tools/course.py --algo <method>` | `results/data/course_<method>_*.csv` | 1–2 days |
| E2 search and final runs | `python experiments/run.py e2`, then `e2_final` | `results/data/e2_results.csv`, `e2_final_results.csv` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | `results/data/e3_results.csv` | 8 h |
| E6 | `python experiments/run.py e6` | `results/data/e6_results.csv` | [ ] |
| Level 2 buttons (solver) | `python tools/check_level2_buttons.py` | printed | 20 min |
| Behaviour recordings | `python tools/record_games.py` | `results/data/t15/` | [ ] |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `python tools/t15_heatmaps.py` | `report/figures/`, `report/tables/` | minutes |

**Same code for every run.** Each run stores its full settings, the version of the code (git
commit) and a fingerprint of the level file next to its results, and the runner refuses to continue a
run whose settings or level changed. An interrupted queue can be started again: finished runs are
skipped and an interrupted run continues from its last checkpoint (saved every 20 updates). One E2 run
(`e2_ent_high_mappo_s2`) was continued this way after a pause; the log marks the restart.

**Seeds.** Every run in E2, E3 and E6 has its seed in its name and settings file. A run continued
from a checkpoint is not bit-for-bit the same as one that ran straight through, and results on a GPU
can differ slightly between machines, so a repeated run should give the same result within the
spread between seeds, not the same numbers.

**Tests.** `python tests/test_grid.py` and `python tests/test_world.py` check the game rules of both
versions; both pass (25 and 10 tests, checked 19 Dec; check again on the final code).
