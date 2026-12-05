"""Breadth-first search over grid-game states, to check that a level can be
finished and to get an example solution.

The search state holds both heroes, so it finds cooperative solutions (one
hero holding a button while the other rides a platform). To keep it small,
in each step one hero acts and the other stays still (11 joint actions
instead of 36); the shortest solution may need a few more steps this way, but
any level that needs cooperation still shows up as solvable. Gems are ignored.

Each layer of the search is one batched step of ``GridGame`` and duplicate
states are removed on the GPU, so it runs fast when a GPU is available.
"""

from __future__ import annotations

import copy
import random
import time

import torch

from . import config as C
from .grid import N_ACTIONS, GridGame, GridLevel

JOINT_ACTIONS = [(0, 0)] + [(a, 0) for a in range(1, N_ACTIONS)] + [(0, a) for a in range(1, N_ACTIONS)]
# Both heroes acting in the same step: 36 moves instead of 11, so the search is bigger, but its
# step count is the real shortest game (the default one-hero-at-a-time search counts both walks).
BOTH_ACTIONS = [(a, b) for a in range(N_ACTIONS) for b in range(N_ACTIONS)]
OFF_SHIFT = 32  # platform offsets can be negative


def _fields(game: GridGame, gems: bool = False):
    """(name, getter, setter, number of columns) for every part of the search state."""
    n = game.n
    P, B = len(game.plats), game.box.shape[1]
    L = game.lv_on.shape[1] - 1

    def setter(attr, view):
        def f(vals):
            view_t = view(getattr(game, attr))
            view_t.copy_(vals.to(view_t.dtype).view_as(view_t))
        return f

    out = [
        ("pos", lambda: game.pos.reshape(n, 4), setter("pos", lambda x: x), 4),
        ("rise", lambda: game.rise, setter("rise", lambda x: x), 2),
        ("at_door", lambda: game.at_door.long(), setter("at_door", lambda x: x), 2),
    ]
    if gems and game.level.crystals:
        cr = torch.tensor([r for r, _, _ in game.level.crystals], device=game.dev)
        cc = torch.tensor([c for _, c, _ in game.level.crystals], device=game.dev)

        def set_gems(vals, cr=cr, cc=cc):
            m = vals.shape[0]
            g = game.gem[:m]
            g[:, cr, cc] = vals.bool()

        out.append(("gem", lambda: game.gem[:, cr, cc].long(), set_gems, len(game.level.crystals)))
    if L:
        out.append(("lv_on", lambda: game.lv_on[:, 1:].long(), setter("lv_on", lambda x: x[:, 1:]), L))
    if P:
        out += [
            ("pl_lever", lambda: game.pl_lever.long(), setter("pl_lever", lambda x: x), P),
            ("pl_off", lambda: game.pl_off + OFF_SHIFT, None, P),
            ("pl_clock", lambda: game.pl_clock, setter("pl_clock", lambda x: x), P),
        ]
    if B:
        out.append(("box", lambda: game.box.reshape(n, 2 * B), setter("box", lambda x: x), 2 * B))
        out.append(("box_dir", lambda: game.box_dir + 1, None, B))
        out.append(("box_fall", lambda: game.box_fall.long(), None, B))
    return out


class _Codec:
    def __init__(self, game: GridGame, gems: bool = False):
        self.game = game
        self.fields = _fields(game, gems)
        self.width = sum(f[3] for f in self.fields)
        rng = random.Random(12345)
        mults = [rng.getrandbits(61) | 1 for _ in range(self.width)]
        self.mult = torch.tensor(mults, dtype=torch.long, device=game.dev)

    def read(self, n: int) -> torch.Tensor:
        """(n, width) int16 state rows of the first n envs."""
        return torch.cat([get()[:n].long() for _, get, _, _ in self.fields], 1).to(torch.int16)

    def write(self, rows: torch.Tensor) -> None:
        """Load the first len(rows) envs from state rows."""
        g = self.game
        m = rows.shape[0]
        g.reset()
        rows = rows.long()
        col = 0
        for name, _, set_, w in self.fields:
            part = rows[:, col:col + w]
            col += w
            if name == "pl_off":
                g.pl_off[:m] = part - OFF_SHIFT
            elif name == "box_dir":
                g.box_dir[:m] = part - 1
            elif name == "gem":
                set_(part)
            else:
                full = getattr(g, name)
                if name == "pos":
                    full[:m] = part.view(m, 2, 2)
                elif name == "box":
                    full[:m] = part.view(m, -1, 2)
                elif name == "lv_on":
                    full[:m, 1:] = part.bool()
                elif full.dtype == torch.bool:
                    full[:m] = part.bool()
                else:
                    full[:m] = part
        g.alive[:] = True
        g._update_switches()

    def hash(self, rows: torch.Tensor) -> torch.Tensor:
        # 64-bit polynomial hash (wraps around); collisions are astronomically unlikely here
        return (rows.long() * self.mult).sum(1)


def solve(level: GridLevel, device: str | None = None, chunk: int = 8192, max_depth: int = 2000,
          max_states: int = 60_000_000, log=print, goal_fn=None, both: bool = False, gems: bool = False) -> dict:
    """Returns {"solvable": bool, "actions": [(pink, dude), ...] or None, "steps": int}."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lv = copy.deepcopy(level)
    if not gems:
        lv.crystals = []  # gems do not change what is possible
    elif goal_fn is None:
        def goal_fn(g):  # every gem collected and both heroes at their doors
            return g.at_door.all(1) & ~g.gem.flatten(1).any(1)
    moves = BOTH_ACTIONS if both else JOINT_ACTIONS
    A = len(moves)
    game = GridGame(lv, chunk * A, device, max_steps=10**9, auto_reset=False)
    codec = _Codec(game, gems)
    acts_all = torch.tensor(moves, device=game.dev)

    start = GridGame(lv, 1, device, max_steps=10**9, auto_reset=False)
    c1 = _Codec(start, gems)
    frontier = c1.read(1)
    visited = codec.hash(frontier)
    layers = []  # per depth: (parent index into previous frontier, action index)
    t0 = time.perf_counter()
    for depth in range(1, max_depth + 1):
        kids, parents, actions, goals = [], [], [], []
        M = frontier.shape[0]
        for s0 in range(0, M, chunk):
            part = frontier[s0:s0 + chunk]
            m = part.shape[0]
            codec.write(part.repeat_interleave(A, 0))
            acts = acts_all.repeat(chunk, 1)
            game.step(acts)
            n = m * A
            ok = game.alive[:n].all(1)
            rows = codec.read(n)[ok]
            idx = torch.arange(n, device=game.dev)[ok]
            kids.append(rows)
            parents.append(s0 + idx // A)
            actions.append(idx % A)
            goals.append((game.at_door[:n].all(1) if goal_fn is None else goal_fn(game)[:n])[ok])
        rows = torch.cat(kids)
        parent = torch.cat(parents)
        action = torch.cat(actions)
        goal = torch.cat(goals)
        h = codec.hash(rows)
        # first occurrence of each new hash
        uniq, inv = torch.unique(h, return_inverse=True)
        first = torch.full((uniq.shape[0],), rows.shape[0], dtype=torch.long, device=game.dev)
        first.scatter_reduce_(0, inv, torch.arange(rows.shape[0], device=game.dev), reduce="amin")
        keep = first[~torch.isin(uniq, visited)]
        rows, parent, action, goal, h = rows[keep], parent[keep], action[keep], goal[keep], h[keep]
        layers.append((parent, action))
        if bool(goal.any()):
            i = int(goal.nonzero()[0])
            path = []
            for par, act in reversed(layers):
                path.append(moves[int(act[i])])
                i = int(par[i])
            path.reverse()
            if log:
                log(f"  solved: {len(path)} steps ({time.perf_counter() - t0:.0f}s, {visited.numel():,} states)")
            return {"solvable": True, "actions": path, "steps": len(path)}
        if rows.shape[0] == 0:
            break
        visited = torch.cat([visited, h])
        frontier = rows
        if log and depth % 20 == 0:
            log(f"  depth {depth}: frontier {rows.shape[0]:,}, states seen {visited.numel():,}, "
                f"{time.perf_counter() - t0:.0f}s")
        if visited.numel() > max_states:
            if log:
                log(f"  search too big ({visited.numel():,} states > max_states={max_states:,}), giving up "
                    "- this does NOT mean the level is unsolvable")
            return {"solvable": False, "actions": None, "steps": None, "gave_up": True}
    if log:
        log(f"  no solution ({visited.numel():,} states, {time.perf_counter() - t0:.0f}s)")
    return {"solvable": False, "actions": None, "steps": None}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Check that a grid level can be finished")
    ap.add_argument("--level", type=int, default=0)
    args = ap.parse_args()
    res = solve(GridLevel.from_index(args.level))
    print("solvable" if res["solvable"] else "NOT solvable", res.get("steps") or "")
    if res["solvable"]:
        names = {0: ".", 1: "L", 2: "R", 3: "J", 4: "JL", 5: "JR"}
        print("Pink:", " ".join(names[a] for a, _ in res["actions"]))
        print("Dude:", " ".join(names[b] for _, b in res["actions"]))
    _ = C  # config is imported for callers that use tile codes
