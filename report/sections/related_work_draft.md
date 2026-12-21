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
