"""Reverse curriculum ("start from the end") for the grid version.

The solver finds one way to finish the level. We replay that solution and keep
the full game state after every step. During training, most games start from
one of those states instead of the real start: at first only states close to
the end (a few steps before both heroes reach their doors), and, as the agents
succeed from there, states further and further back, until the whole level is
covered. Some games always start from the real start, so the real task is
measured all the time.

This follows the idea of Florensa et al., "Reverse Curriculum Generation for
Reinforcement Learning" (2017), using a known solution instead of random
exploration backwards from the goal.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from fbwg.grid import GridGame, GridLevel

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "solutions"

# state that is copied into a game when it starts from a bank state
BANK_FIELDS = ["pos", "rise", "alive", "at_door", "gem", "lv_on", "lv_used", "sw_on", "sw_used", "pl_lever",
               "pl_away", "pl_off", "pl_clock", "box", "box_dir", "box_fall"]


def level_key(level: GridLevel) -> str:
    return hashlib.sha1(json.dumps(level.grid).encode()).hexdigest()[:12]


def solution_for(level: GridLevel, log=print, gems: bool = False) -> list[tuple[int, int]]:
    """A list of joint actions (pink, dude) that finishes the level. Found once
    with the solver and cached in cache/solutions/ (keyed by the level's tiles,
    so editing the level makes a new search)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{level_key(level)}{'_gems' if gems else ''}.json"
    if path.exists():
        return [tuple(a) for a in json.loads(path.read_text())]
    from fbwg.solver import solve

    log("finding a solution for the reverse curriculum (once per level, can take several minutes)...")
    res = solve(level, log=log, max_states=250_000_000, gems=gems)
    if not res["solvable"]:
        if res.get("gave_up"):
            raise RuntimeError("the solver hit its size limit before finding a solution (the level may still be "
                               "solvable); the reverse curriculum needs one. Train with --curriculum false.")
        raise RuntimeError("the solver proved this level cannot be finished; the reverse curriculum needs a solution")
    path.write_text(json.dumps(res["actions"]))
    log(f"solution: {res['steps']} steps, cached in {path}")
    return res["actions"]


def solution_states(level: GridLevel, actions, device) -> dict:
    """Replay the solution and return the state after 0, 1, ..., len(actions)
    steps as a bank: {field: tensor with one row per step}."""
    g = GridGame(level, 1, device, max_steps=10**9, auto_reset=False)
    rows = []
    for k in range(len(actions) + 1):
        rows.append({f: getattr(g, f)[0].clone() for f in BANK_FIELDS})
        if k < len(actions):
            g.step(torch.tensor([actions[k]], device=device))
    if not bool(g.at_door[0].all()):
        raise RuntimeError("replaying the cached solution does not finish the level (game rules changed?); "
                           f"delete {CACHE} and try again")
    return {f: torch.stack([r[f] for r in rows]) for f in BANK_FIELDS}


class ReverseCurriculum:
    """Chooses where each new game starts.

    window: how many steps before the end of the solution games may start.
    It grows by `grow` when the smoothed success rate of the curriculum games
    stays at or above `threshold` for `patience` updates, and shrinks by `grow`
    when it falls below `drop` (so the agents are never stuck far beyond what
    they can do). Half of the curriculum games start in the newest stretch
    (the last `grow` steps added), the other half anywhere in the window, so
    new parts get practice and old parts are not forgotten.
    p_full: share of games that start from the real level start."""

    def __init__(self, n_states: int, start_window: int = 10, grow: int = 10, threshold: float = 0.6,
                 p_full: float = 0.2, device="cpu", drop: float = 0.2, patience: int = 3, ema: float = 0.3):
        self.last = n_states - 1  # index of the final state (both heroes at their doors)
        self.start_window = min(start_window, self.last)
        self.window = self.start_window
        self.grow = grow
        self.threshold = threshold
        self.drop = drop
        self.patience = patience
        self.ema = ema
        self.p_full = p_full
        self.dev = device
        self.rate: float | None = None  # smoothed success rate of curriculum games
        self.since = 0  # updates since the window last changed

    def sample(self, m: int) -> torch.Tensor:
        # never start in the final state itself (that game would already be won)
        lo = max(0, self.last - self.window)
        anywhere = torch.randint(lo, self.last, (m,), device=self.dev)
        newest_hi = min(self.last, lo + self.grow)
        newest = torch.randint(lo, max(lo + 1, newest_hi), (m,), device=self.dev)
        rows = torch.where(torch.rand(m, device=self.dev) < 0.5, newest, anywhere)
        full = torch.rand(m, device=self.dev) < self.p_full
        if lo == 0:
            full |= torch.rand(m, device=self.dev) < 0.5  # whole solution covered: train more on the real start
        return torch.where(full, torch.full_like(rows, -1), rows)

    def update(self, curriculum_win_rate: float) -> str | None:
        """Call once per update with the win rate of games that started from the
        bank. Returns "grow", "shrink" or None."""
        r = curriculum_win_rate
        self.rate = r if self.rate is None else (1 - self.ema) * self.rate + self.ema * r
        self.since += 1
        if self.since < self.patience:
            return None
        if self.rate >= self.threshold and self.window < self.last:
            self.window = min(self.last, self.window + self.grow)
            self.since = 0
            return "grow"
        if self.rate < self.drop and self.window > self.start_window:
            self.window = max(self.start_window, self.window - self.grow)
            self.since = 0
            return "shrink"
        return None

    @property
    def progress(self) -> float:
        """Share of the solution that games may start from (1.0 = the whole level)."""
        return self.window / max(1, self.last)
