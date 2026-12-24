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
