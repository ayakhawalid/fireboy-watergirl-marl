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
