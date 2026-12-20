"""RL environment for the physics version (plan task T05).

``PhysicsGame`` runs many copies of ``fbwg.world.World`` (the physics version, 200 ticks per second)
and has the same interface as ``fbwg.grid.GridGame``: the same 6 actions per hero, ``step(actions)``
returns ``(shaped reward, done, info)`` with the same info keys, and ``obs()`` returns the same
``(maps, vec)`` tensors. So the PPO code and the networks trained on the grid version can be used on
it without changes.

    from fbwg.physenv import PhysicsGame
    env = PhysicsGame("01.txt", n_envs=16, workers=4)      # 16 games, stepped by 4 CPU processes
    maps, vec = env.obs()
    shaped, done, info = env.step(actions)                 # actions: (16, 2) long, column 0 = Pink

Actions are held for ``ticks`` physics ticks:
- ``ticks=25`` (default): one step lasts as long as walking one tile, the same as one grid step
  ("tile-sized macro-actions"). A game of ``max_steps`` steps then lasts as long as on the grid.
- ``ticks=8``: small steps (keys held 8 ticks = 0.04 s); use about 3 times as many ``max_steps``.

How the observation is made: after every step, the state of each physics game is written into a
"mirror" ``GridGame`` (the cell of each hero's centre, who is alive or at its door, gems, levers,
buttons, platform offsets in whole tiles, boxes, time and how much of a jump is left), and the
mirror's own ``obs()`` builds the tensors. Rewards use the grid version's ``RewardConfig``; the
shaping term (closer to the doors) uses the mirror's walking distances, as on the grid. The
exploration bonus and the reverse curriculum of the grid version are not available here.

With ``workers > 0`` the games are split over that many processes (``multiprocessing``), which is
what makes several copies run in parallel on the CPU; ``workers=0`` steps them in this process.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import random

import torch

from .config import HEROES, LEVELS_DIR, TILES_SIZE
from .grid import ACTION_DX, ACTION_JUMP, JUMP_ROWS, GridGame, GridLevel, RewardConfig
from .level import load_level
from .world import Player, World

T = TILES_SIZE


# ------------------------------------------------------------------ one game (also used in the workers)
def _inputs(a: int) -> tuple[bool, bool, bool]:
    dx, jump = ACTION_DX[a], ACTION_JUMP[a]
    return dx < 0, dx > 0, bool(jump)


def _cell(x: float, y: float, w: float, h: float) -> tuple[int, int]:
    """The cell of a rectangle's centre."""
    return int((y + h / 2) // T), int((x + w / 2) // T)


def _rise(p: Player) -> int:
    """Cells of the jump still to come (as GridGame.rise): the height left at the current speed."""
    if not p.in_air or p.air_speed >= 0:
        return 0
    return min(JUMP_ROWS, math.ceil(p.air_speed * p.air_speed / (2 * float(p.gravity)) / T))


def _state(w: World) -> dict:
    """Plain-Python state of one game, everything the mirror needs."""
    ps = [w.players[h] for h in HEROES]
    out = {
        "pos": [_cell(p.hitbox.x, p.hitbox.y, p.hitbox.w, p.hitbox.h) for p in ps],
        "alive": [not p.death for p in ps],
        "at_door": [p.game_won for p in ps],
        "rise": [_rise(p) for p in ps],
        "gems": [(int(c.y // T), int(c.x // T)) for h in HEROES for c in w.crystals[h] if c.visible],
        "levers": [lv.is_on for lv in w.levers],
        "switches": [s.is_on for s in w.switches],
        "plat_off": [round(((pl.hitbox.y if pl.vertical else pl.hitbox.x) - pl.home) / T) for pl in w.platforms],
        "plat_away": [pl.target == pl.away and pl.away != pl.home for pl in w.platforms],
        "boxes": [_cell(b.hitbox.x, b.hitbox.y, b.hitbox.w, b.hitbox.h) for b in w.boxes],
    }
    return out


class _Games:
    """A list of physics games of one level, stepped one after the other."""

    def __init__(self, grid: list[list[int]], n: int, ticks: int, seed: int):
        self.grid, self.ticks = grid, ticks
        random.seed(seed)
        self.worlds = [World(grid=[row[:] for row in grid]) for _ in range(n)]

    def reset(self, idx: list[int]) -> list[dict]:
        for i in idx:
            self.worlds[i] = World(grid=[row[:] for row in self.grid])
        return [_state(self.worlds[i]) for i in idx]

    def step(self, actions: list[tuple[int, int]]) -> list[tuple[dict, list]]:
        out = []
        for w, (a0, a1) in zip(self.worlds, actions):
            events = []
            w.set_inputs({HEROES[0]: _inputs(a0), HEROES[1]: _inputs(a1)})
            for _ in range(self.ticks):
                events += w.update()
                if w.finished or any(p.death for p in w.players.values()):
                    break
            out.append((_state(w), [e for e, _ in events]))
        return out

    def states(self) -> list[dict]:
        return [_state(w) for w in self.worlds]


def _worker(conn, grid, n, ticks, seed) -> None:
    games = _Games(grid, n, ticks, seed)
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            conn.send(games.step(arg))
        elif cmd == "reset":
            conn.send(games.reset(arg))
        elif cmd == "states":
            conn.send(games.states())
        elif cmd == "close":
            conn.close()
            return


# ------------------------------------------------------------------ the batched environment
class PhysicsGame:
    def __init__(self, level_file: str = "01.txt", n_envs: int = 8, max_steps: int = 500, ticks: int = 25,
                 workers: int = 0, reward: RewardConfig | None = None, seed: int = 0):
        self.grid = load_level(LEVELS_DIR / level_file)
        self.level = GridLevel.from_grid(self.grid)
        self.n, self.max_steps, self.ticks = n_envs, max_steps, ticks
        self.rw = reward or RewardConfig()
        self.dev = torch.device("cpu")
        # the mirror: a grid game whose state is overwritten with the physics state after every step
        self.mirror = GridGame(self.level, n_envs, "cpu", max_steps, reward=self.rw, auto_reset=False)
        self._check_layout()
        # split the games over the workers
        self.workers = max(0, min(workers, n_envs))
        if self.workers:
            sizes = [n_envs // self.workers + (k < n_envs % self.workers) for k in range(self.workers)]
            self.slices, start = [], 0
            for s in sizes:
                self.slices.append(range(start, start + s))
                start += s
            ctx = mp.get_context("spawn")
            self.conns, self.procs = [], []
            for k, s in enumerate(sizes):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child, self.grid, s, ticks, seed + k), daemon=True)
                p.start()
                self.conns.append(parent)
                self.procs.append(p)
            states = []
            for c in self.conns:
                c.send(("states", None))
            for c in self.conns:
                states += c.recv()
        else:
            self.games = _Games(self.grid, n_envs, ticks, seed)
            states = self.games.states()
        self.t = torch.zeros(n_envs, dtype=torch.long)
        self.ep_return = torch.zeros(n_envs)
        self.ep_gems = torch.zeros(n_envs, dtype=torch.long)
        self._n_gems = [len(s["gems"]) for s in states]
        self._write(range(n_envs), states)

    def _check_layout(self) -> None:
        """The mirror must list levers, buttons, platforms and boxes in the same order as World."""
        w = World(grid=[row[:] for row in self.grid])
        lv = self.level
        assert [(int(x.y // T), int(x.x // T)) for x in w.switches] == [(r, c) for r, c, _ in lv.switches]
        assert [(int(x.y // T), int(x.x // T)) for x in w.levers] == [(r, c) for r, c, *_ in lv.levers]
        assert len(w.platforms) == len(lv.platforms) and len(w.boxes) == len(lv.boxes)
        st = _state(w)
        assert [tuple(p) for p in st["pos"]] == [tuple(s) for s in lv.starts], (st["pos"], lv.starts)

    # -------------------------------------------------------------- mirror
    def _write(self, envs, states: list[dict]) -> None:
        m = self.mirror
        for i, s in zip(envs, states):
            m.pos[i] = torch.tensor(s["pos"])
            m.alive[i] = torch.tensor(s["alive"])
            m.at_door[i] = torch.tensor(s["at_door"])
            m.rise[i] = torch.tensor(s["rise"])
            m.gem[i] = False
            for r, c in s["gems"]:
                m.gem[i, r, c] = True
            if s["levers"]:
                m.lv_on[i, 1:1 + len(s["levers"])] = torch.tensor(s["levers"])
            if s["switches"]:
                m.sw_on[i, 1:1 + len(s["switches"])] = torch.tensor(s["switches"])
            if s["plat_off"]:
                k = len(s["plat_off"])
                m.pl_off[i, :k] = torch.tensor(s["plat_off"])
                m.pl_away[i, :k] = torch.tensor(s["plat_away"])
            if s["boxes"]:
                m.box[i, :len(s["boxes"])] = torch.tensor(s["boxes"])
            m.t[i] = int(self.t[i])

    def obs(self):
        """(maps, vec) exactly as GridGame.obs()."""
        return self.mirror.obs()

    # -------------------------------------------------------------- stepping
    def _step_all(self, acts: list[tuple[int, int]]) -> list[tuple[dict, list]]:
        if not self.workers:
            return self.games.step(acts)
        for c, sl in zip(self.conns, self.slices):
            c.send(("step", acts[sl.start:sl.stop]))
        out = []
        for c in self.conns:
            out += c.recv()
        return out

    def _reset(self, idx: list[int]) -> list[dict]:
        if not self.workers:
            return self.games.reset(idx)
        per = [[i - sl.start for i in idx if i in sl] for sl in self.slices]
        for c, ids in zip(self.conns, per):
            c.send(("reset", ids))
        out = []
        for c in self.conns:
            out += c.recv()
        return out

    def step(self, actions: torch.Tensor):
        """actions: (n, 2) long. Returns (shaped reward, done, info) like GridGame.step; finished games
        are reset before returning."""
        acts = [tuple(int(v) for v in row) for row in actions.cpu()]
        phi0 = self.mirror.potential()
        before_door = self.mirror.at_door.clone()
        self.t += 1
        results = self._step_all(acts)
        states = [s for s, _ in results]
        self._write(range(self.n), states)
        m = self.mirror
        died = ~m.alive.all(1)
        won = m.at_door.all(1)
        timeout = (self.t >= self.max_steps) & ~died & ~won
        done = died | won | timeout
        gems = torch.tensor([sum(e == "gem" for e in ev) for _, ev in results])
        doors = (m.at_door & ~before_door).sum(1)
        rw = self.rw
        m.sw_used |= m.sw_on
        m.lv_used |= m.lv_on != m.lv_on0_n
        m.sw_used[:, 0] = False
        m.lv_used[:, 0] = False
        used = m.lv_used.sum(1) + m.sw_used.sum(1)
        reward = (rw.step + rw.win * won.float() + rw.door * doors.float() + rw.death * died.float()
                  + rw.gem * gems.float() + rw.first_use * (used - m.used_prev).float())
        m.used_prev = used
        if rw.step:
            reward = reward + died.float() * (self.max_steps - self.t).clamp(min=0).float() * rw.step
        phi1 = torch.where(done, torch.zeros_like(phi0), m.potential())
        shaped = reward + rw.gamma * phi1 - phi0
        self.ep_return += reward
        self.ep_gems += gems
        info = {"won": won, "died_pink": ~m.alive[:, 0], "died_dude": ~m.alive[:, 1], "timeout": timeout,
                "ep_return": self.ep_return.clone(), "ep_len": self.t.clone(), "ep_gems": self.ep_gems.clone(),
                "start_idx": torch.full((self.n,), -1, dtype=torch.long), "reward": reward}
        idx = done.nonzero().squeeze(1).tolist()
        if idx:
            self.t[idx] = 0
            self.ep_return[idx] = 0
            self.ep_gems[idx] = 0
            m.sw_used[idx] = False
            m.lv_used[idx] = False
            m.used_prev[idx] = 0
            self._write(idx, self._reset(idx))
        return shaped, done, info

    def close(self) -> None:
        if self.workers:
            for c in self.conns:
                c.send(("close", None))
            for p in self.procs:
                p.join(timeout=5)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
