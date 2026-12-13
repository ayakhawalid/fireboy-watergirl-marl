"""Neural networks for the three methods compared in the project.

- shared: one actor-critic network for both heroes; the "is pink / is dude"
  input tells it which hero it is controlling (parameter sharing).
- ippo:   two independent actor-critic networks, one per hero.
- mappo:  one shared actor (like "shared"), but the critic is centralised:
  during training it also sees the partner's observation.

Each observation is a stack of maps (channels x rows x cols) plus a short
vector, see fbwg/grid.py (STATIC_CHANNELS, DYN_CHANNELS, VEC_FEATURES).
"""

from __future__ import annotations

import torch
from torch import nn

ALGOS = ("shared", "ippo", "mappo")


class Encoder(nn.Module):
    def __init__(self, in_ch: int, vec_dim: int, rows: int, cols: int, hidden: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, rows, cols)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n + vec_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, x, v):
        return self.fc(torch.cat([self.conv(x), v], 1))


class ActorCritic(nn.Module):
    def __init__(self, in_ch, vec_dim, rows, cols, n_actions, critic_in_ch=None, critic_vec=None, hidden=256):
        super().__init__()
        self.enc = Encoder(in_ch, vec_dim, rows, cols, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.cenc = Encoder(critic_in_ch, critic_vec, rows, cols, hidden) if critic_in_ch else None
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, x, v, cx=None, cv=None):
        f = self.enc(x, v)
        g = self.cenc(cx, cv) if self.cenc is not None else f
        return self.pi(f), self.v(g).squeeze(-1)


class MultiAgentPolicy(nn.Module):
    """Takes per-hero observations and returns per-hero logits and values.

    Inputs (B = number of hero-observations):
      maps  (B, C_dyn, H, W) uint8, vec (B, D) float, hero (B,) long,
      pmaps / pvec: the partner's observation (only used by mappo's critic).
    """

    def __init__(self, algo: str, static_obs: torch.Tensor, n_dyn: int, vec_dim: int, n_actions: int,
                 hidden: int = 256):
        super().__init__()
        assert algo in ALGOS, algo
        self.algo = algo
        if static_obs.dim() == 4:
            static_obs = static_obs[None]
        # (L, 2, C_static, H, W): one layout per level trained on at once (rehearsal); level 0 is
        # the main one, used whenever no level index is given
        self.register_buffer("static", static_obs)
        n_static, rows, cols = static_obs.shape[2:]
        in_ch = n_static + n_dyn
        if algo == "ippo":
            self.nets = nn.ModuleList([ActorCritic(in_ch, vec_dim, rows, cols, n_actions, hidden=hidden)
                                       for _ in range(2)])
        elif algo == "shared":
            self.nets = nn.ModuleList([ActorCritic(in_ch, vec_dim, rows, cols, n_actions, hidden=hidden)])
        else:
            self.nets = nn.ModuleList([ActorCritic(in_ch, vec_dim, rows, cols, n_actions,
                                                   critic_in_ch=in_ch + n_dyn, critic_vec=2 * vec_dim,
                                                   hidden=hidden)])

    def _inputs(self, maps, vec, hero, pmaps, pvec, lvl=None):
        lvl = torch.zeros_like(hero) if lvl is None else lvl
        x = torch.cat([self.static[lvl, hero], maps.float() / 255.0], 1)
        if self.algo == "mappo":
            cx = torch.cat([x, pmaps.float() / 255.0], 1)
            cv = torch.cat([vec, pvec], 1)
            return x, vec, cx, cv
        return x, vec, None, None

    def forward(self, maps, vec, hero, pmaps=None, pvec=None, lvl=None):
        x, v, cx, cv = self._inputs(maps, vec, hero, pmaps, pvec, lvl)
        if self.algo != "ippo":
            return self.nets[0](x, v, cx, cv)
        # Both networks see the whole batch and each hero's rows are taken from its own network. Splitting
        # the batch by hero (x[hero == h]) gave a different batch size in every minibatch, and cuDNN's
        # benchmark mode re-tuned for each new size: IPPO ran at ~620 steps/s against ~4,500 for shared.
        # Same outputs and gradients (the other network's rows are not used).
        lg0, v0 = self.nets[0](x, v)
        lg1, v1 = self.nets[1](x, v)
        is1 = (hero == 1)
        return torch.where(is1[:, None], lg1.float(), lg0.float()), torch.where(is1, v1.float(), v0.float())

    def act_env(self, maps, vec, greedy: bool = False, lvl=None):
        """maps (n, 2, C, H, W), vec (n, 2, D) straight from GridGame.obs().
        Returns actions (n, 2), log-probs (n, 2), values (n, 2)."""
        n = maps.shape[0]
        hero = torch.arange(2, device=maps.device).repeat(n)
        swap = torch.tensor([1, 0], device=maps.device)
        flat = maps.reshape(n * 2, *maps.shape[2:])
        fvec = vec.reshape(n * 2, -1)
        pflat = maps[:, swap].reshape(n * 2, *maps.shape[2:])
        pfvec = vec[:, swap].reshape(n * 2, -1)
        logits, value = self(flat, fvec, hero, pflat, pfvec, None if lvl is None else lvl.repeat_interleave(2))
        dist = torch.distributions.Categorical(logits=logits.float())
        a = logits.argmax(-1) if greedy else dist.sample()
        return a.view(n, 2), dist.log_prob(a).view(n, 2), value.float().view(n, 2)
