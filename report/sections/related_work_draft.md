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
