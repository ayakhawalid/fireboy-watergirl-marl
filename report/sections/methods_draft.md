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
