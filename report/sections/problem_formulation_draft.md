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
