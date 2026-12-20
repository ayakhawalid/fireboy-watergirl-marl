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
