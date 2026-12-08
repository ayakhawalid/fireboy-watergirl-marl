"""Grid version of the game, batched with PyTorch.

One ``GridGame`` holds many copies ("envs") of the same level and steps them
all at once, so thousands of copies can run in parallel on the GPU. It also
works on the CPU with a single copy (human play, level editor tests).

One grid step = the time a hero needs to walk one tile in the physics version
(25 physics ticks = 1/8 s). The rules mirror the physics version:

- A hero fills one cell. Heroes do not block each other.
- Actions: stay, left, right, jump, jump-left, jump-right.
- Each step the vertical move happens first, then the horizontal move
  (so jump-right climbs onto a 1-tile ledge in one step).
- Jump (only when standing): the hero rises one cell per step for 3 steps
  (the physics jump is 3.5 tiles high), then falls one cell per step.
  Left/right still work in the air. Hitting a ceiling ends the rise.
- Fire: entering a fire cell of a deadly colour kills the hero
  (Pink: blue and green, Dude: purple and green).
- Gems are collected and doors reached by entering their cell.
  A hero that reaches its own door stays there.
- Boxes: walking (on the ground) into a box pushes it one cell if the cell
  behind it is free. Unsupported boxes fall one cell per step. A box pushed
  over an edge falls straight down and, in the step it lands, rolls one cell
  further in the direction it was pushed (if that cell is free), so it does
  not end up against the wall it fell from.
- Levers are solid. Walking left into an "on" lever turns it off, walking
  right into an "off" lever turns it on; both toggle its platforms.
- Switches (buttons) are held: a button is pressed while a hero stands on
  it, and its platforms head for their other position while it is pressed
  (a lever and a held button of the same platform each flip it once).
- Platforms move one cell every 2 steps (3 cells of travel per unit, the
  same as the physics version) and carry heroes and boxes standing on them.
  They wait while something is in the way.
- Swings are treated as fixed 4-cell bars (no tilting).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import config as C
from .level import level_path, load_level

N_ACTIONS = 6
ACTION_NAMES = ["stay", "left", "right", "jump", "jump-left", "jump-right"]
ACTION_DX = [0, -1, 1, 0, -1, 1]
ACTION_JUMP = [0, 0, 0, 1, 1, 1]

JUMP_ROWS = 3
TICKS_PER_STEP = 25
PLATFORM_STEP_EVERY = 2
PLATFORM_TRAVEL_CELLS = 3

PINK_I, DUDE_I = 0, 1  # hero index, same order as config.HEROES
DEADLY = {PINK_I: (C.T_FIRE_BLUE, C.T_FIRE_GREEN), DUDE_I: (C.T_FIRE_PURPLE, C.T_FIRE_GREEN)}
CRYSTAL_OWNER = {C.T_CRYSTAL_PURPLE: PINK_I, C.T_CRYSTAL_BLUE: DUDE_I}
UNREACHABLE = 999

# Observation layout -------------------------------------------------------
STATIC_CHANNELS = ["solid", "deadly fire", "safe fire", "row", "col"]
# Doors are per game (random_door can move them), so they are part of the changing picture.
DYN_CHANNELS = ["me", "partner", "my gems", "partner gems", "levers", "switches", "platforms",
                "platform away", "boxes", "my door", "partner door"]
# Close-up view: the cells around each hero, from LOOK_UP rows above to LOOK_DOWN below and
# LOOK_SIDE columns to each side. The whole-map input alone was not enough: lesson-2 networks gave
# the same action mix everywhere (they did not notice a wall right in front of them).
LOOK_UP, LOOK_DOWN, LOOK_SIDE = 4, 1, 3
LOOK_CHANNELS = ["blocked", "deadly for me", "my door", "button", "lever"]
LOOK_CELLS = (LOOK_UP + LOOK_DOWN + 1) * (2 * LOOK_SIDE + 1)
VEC_FEATURES = (["my rise", "partner rise", "me at door", "partner at door", "time", "is pink", "is dude",
                 "my row", "my col", "partner row", "partner col",
                 "rows to my door", "cols to my door", "partner rows to door", "partner cols to door"]
                + [f"look {ch} {k}" for ch in LOOK_CHANNELS for k in range(LOOK_CELLS)]
                # gems (added after the rest, so networks trained before keep working: see load_weights)
                + [f"look my gem {k}" for k in range(LOOK_CELLS)]
                + ["rows to my nearest gem", "cols to my nearest gem", "share of my gems left"])
N_BASE_VEC = 15
N_LOOK_VEC = len(LOOK_CHANNELS) * LOOK_CELLS


@dataclass
class PlatformSpec:
    r: int
    c: int
    pid: int
    cells: list[tuple[int, int]]  # footprint relative to (r, c)
    vertical: bool
    away: int  # signed offset in cells of the "away" position (down/right positive)


@dataclass
class GridLevel:
    grid: list[list[int]]
    rows: int
    cols: int
    solid: list[list[bool]]
    fire: list[list[int]]
    doors: list[tuple[int, int]]
    starts: list[tuple[int, int]]
    crystals: list[tuple[int, int, int]] = field(default_factory=list)  # r, c, owner
    levers: list[tuple[int, int, int, bool]] = field(default_factory=list)  # r, c, pid, on
    switches: list[tuple[int, int, int]] = field(default_factory=list)  # r, c, pid
    platforms: list[PlatformSpec] = field(default_factory=list)
    boxes: list[tuple[int, int]] = field(default_factory=list)

    @classmethod
    def from_index(cls, index: int) -> GridLevel:
        return cls.from_grid(load_level(level_path(index)))

    @classmethod
    def from_grid(cls, grid: list[list[int]]) -> GridLevel:
        T = C.TILES_SIZE
        rows, cols = len(grid), len(grid[0])
        solid = [[False] * cols for _ in range(rows)]
        fire = [[0] * cols for _ in range(rows)]
        # Same fallback start as the physics version: bottom-left corner.
        default_start = (min(rows - 1, (C.GAME_HEIGHT - int(T * 2.05)) // T), 0)
        lv = cls(grid, rows, cols, solid, fire, [(-1, -1), (-1, -1)], [default_start, default_start])
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if v == C.T_FLOOR:
                    solid[i][j] = True
                elif 700 < v < 800:
                    solid[i][j] = True
                    s = str(v)
                    lv.levers.append((i, j, int(s[1]), int(s[2]) != 0))
                elif v == C.T_SWING:
                    for k in range(4):
                        if j + k < cols:
                            solid[i][j + k] = True
                elif v in (C.T_FIRE_PURPLE, C.T_FIRE_BLUE, C.T_FIRE_GREEN):
                    fire[i][j] = v
                elif v in CRYSTAL_OWNER:
                    lv.crystals.append((i, j, CRYSTAL_OWNER[v]))
                elif v == C.T_BOX:
                    lv.boxes.append((i, j))
                elif v == C.T_DOOR_PINK:
                    lv.doors[PINK_I] = (i, j)
                elif v == C.T_DOOR_DUDE:
                    lv.doors[DUDE_I] = (i, j)
                elif v == C.T_START_PINK:
                    lv.starts[PINK_I] = (i, j)
                elif v == C.T_START_DUDE:
                    lv.starts[DUDE_I] = (i, j)
                elif 80 < v < 90:
                    lv.switches.append((i, j, int(str(v)[1])))
                elif 1000 < v < 3000:
                    lv.platforms.append(platform_spec(i, j, v))
        return lv

    def door_distance(self, hero: int) -> list[list[int]]:
        """Shortest path length (4 directions, through non-solid cells, gravity
        ignored) from every cell to the hero's door. Used for reward shaping."""
        dist = [[UNREACHABLE] * self.cols for _ in range(self.rows)]
        dr, dc = self.doors[hero]
        if dr < 0:
            return dist
        dist[dr][dc] = 0
        q = deque([(dr, dc)])
        while q:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < self.rows and 0 <= nc < self.cols and not self.solid[nr][nc]:
                    if dist[nr][nc] == UNREACHABLE:
                        dist[nr][nc] = dist[r][c] + 1
                        q.append((nr, nc))
        return dist


def walk_distances(level: "GridLevel", device) -> tuple[list, list]:
    """For each hero and each cell a door can be on (its own door and every spot a random door can
    take): the number of steps that hero needs, ALONE, to get from each cell to that door, using the
    game's own moves (walking, jumping, falling; platforms at rest, partner out of the way).
    A hero in the air counts from where it stands now, so a pointless jump is a step away.
    Cells it cannot get to the door from alone count as one more than the farthest reachable cell.
    Returns (idx_grid per hero: (H, W) long, door cell -> table row or -1,
             tables per hero: (K, H, W) float)."""
    import collections

    H, W = level.rows, level.cols
    states = [(r, c, k) for r in range(H) for c in range(W) if not level.solid[r][c] for k in range(JUMP_ROWS + 1)]
    sid = {s: i for i, s in enumerate(states)}
    S, A = len(states), N_ACTIONS
    idx_grids, tables = [], []
    for h in (0, 1):
        g = GridGame(level, S * A, device, max_steps=10**9, reward=RewardConfig(), auto_reset=False)
        o = 1 - h
        pos = torch.tensor([[r, c] for r, c, _ in states], device=g.dev).repeat_interleave(A, 0)
        rise = torch.tensor([k for _, _, k in states], device=g.dev).repeat_interleave(A, 0)
        g.pos[:, h] = pos
        g.rise[:, h] = rise
        g.at_door[:, o] = True  # partner done: it does not move or block
        g.door[:, h] = -1  # no door for the hero: we only want where each move takes it
        acts = torch.zeros(S * A, 2, dtype=torch.long, device=g.dev)
        acts[:, h] = torch.arange(A, device=g.dev).repeat(S)
        g.occ = g._build_occ()
        g.step(acts)
        nr, nc, nk, ok = g.pos[:, h, 0].tolist(), g.pos[:, h, 1].tolist(), g.rise[:, h].tolist(), g.alive[:, h].tolist()
        back = collections.defaultdict(list)  # state -> states that reach it in one move
        for i in range(S * A):
            if ok[i]:
                j = sid.get((nr[i], nc[i], nk[i]))
                if j is not None:
                    back[j].append(i // A)
        doors = [tuple(level.doors[h])] if level.doors[h][0] >= 0 else []
        for r in range(H - 1):
            for c in range(W):
                if not level.solid[r][c] and level.solid[r + 1][c] and (r, c) not in doors:
                    doors.append((r, c))
        idx = torch.full((H, W), -1, dtype=torch.long)
        tab = torch.zeros(len(doors), H, W)
        for k, (dr, dc) in enumerate(doors):
            idx[dr, dc] = k
            dist = [None] * S
            q = collections.deque()
            for j, (r, c, _) in enumerate(states):
                if (r, c) == (dr, dc):
                    dist[j] = 0
                    q.append(j)
            while q:
                j = q.popleft()
                for p in back[j]:
                    if dist[p] is None:
                        dist[p] = dist[j] + 1
                        q.append(p)
            finite = [d for d in dist if d is not None]
            far = (max(finite) + 1) if finite else 0
            for j, (r, c, kk) in enumerate(states):
                if kk == 0:
                    tab[k, r, c] = far if dist[j] is None else dist[j]
            for r in range(H):  # solid cells (never occupied) and the air above: keep finite
                for c in range(W):
                    if level.solid[r][c]:
                        tab[k, r, c] = far
        idx_grids.append(idx.to(device))
        tables.append(tab.to(device))
    return idx_grids, tables


WALK_CACHE = Path(__file__).resolve().parent.parent / "cache" / "walk"


def cached_walk_distances(level: "GridLevel", device) -> tuple[list, list]:
    """walk_distances, kept on disk (about 3 s of Python per level, at the start of every training
    run for every rehearsed lesson: 2 minutes with 39 lessons). The key is the level's tiles and this
    file's code, so changed game rules never reuse old tables."""
    import hashlib
    import json

    code = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:10]
    key = hashlib.sha1(json.dumps(level.grid).encode()).hexdigest()[:12]
    path = WALK_CACHE / f"{key}_{code}.pt"
    if path.exists():
        try:
            idx, tab = torch.load(path, map_location="cpu", weights_only=True)
            return [x.to(device) for x in idx], [x.to(device) for x in tab]
        except Exception:  # a broken file: compute again
            pass
    idx, tab = walk_distances(level, device)
    WALK_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{id(level)}.tmp")
    torch.save(([x.cpu() for x in idx], [x.cpu() for x in tab]), tmp)
    tmp.replace(path)
    return idx, tab


def platform_spec(i: int, j: int, v: int) -> PlatformSpec:
    """Tile code "<direction 1=vertical 2=horizontal><id><status><size>", same
    footprint and travel as world.Platform."""
    s = str(v)
    vertical, pid, status, size = s[0] == "1", int(s[1]), int(s[2]), int(s[3])
    T = C.TILES_SIZE
    if size > 0 and vertical:
        cells, width_px = [(k, 0) for k in range(size)], T // 2
    elif size > 0:
        cells, width_px = [(0, k) for k in range(size)], T * size
    else:
        cells, width_px = [(0, 0), (0, 1)], T * 2
    if vertical:
        travel = PLATFORM_TRAVEL_CELLS
    else:
        travel = PLATFORM_TRAVEL_CELLS if width_px == T * 2 else (width_px // (T * 2)) * PLATFORM_TRAVEL_CELLS
    return PlatformSpec(i, j, pid, cells, vertical, travel if status != 0 else -travel)


@dataclass
class RewardConfig:
    win: float = 10.0
    door: float = 2.0
    death: float = -10.0
    gem: float = 0.5
    first_use: float = 1.0  # first time each lever / switch is used in an episode
    ride: float = 0.0  # first time each moving platform carries each hero in an episode (a successful handoff)
    # Exploration bonus (count-based): `explore` the first time a hero enters a tile in an episode,
    # times 1/sqrt(1 + n/explore_scale) where n counts that hero's visits to the tile over all training,
    # so it fades for well-known places. Standing still never earns it.
    explore: float = 0.0
    explore_scale: float = 1000.0
    step: float = -0.001
    # Anti-dawdling penalties (per hero per step). `idle`: the hero did not move, except while it
    # stands on a button (holding a button is part of many solutions) or is at its door.
    # `reverse`: the hero walks left within `reverse_window` steps of walking right, or the other way
    # round (so left-left-stay-right-right-left is charged twice, not only immediate flips). Dying is charged the step and idle costs of every step left until the
    # time limit, so jumping into fire is never a cheap way out of these penalties.
    idle: float = 0.0
    reverse: float = 0.0
    reverse_window: int = 8
    # First time each hero stands on each platform while it is moved out of its resting place
    # (e.g. on an elevator a partner holds down): half of a handoff, paid even before the partner
    # learns to let go. The other half is `ride` (the platform then carries the hero).
    board: float = 0.0
    # Potential for boxes: -box_shaping * (cells between each box and its target, see GridGame.box_target).
    # Without it, pushing a box the wrong way (e.g. towards the doors instead of under a ceiling hole)
    # cost nothing until the game was lost much later.
    box_shaping: float = 0.0
    jump: float = 0.0  # each jump a hero starts: jumps that do not help (e.g. next to the door) cost steps
    # potential = -shaping * (walking distance of both heroes to their doors), see walk_distances().
    # A hero that cannot reach its door on its own (it needs its partner) gets no pull there.
    shaping: float = 0.0
    gamma: float = 0.99  # must match the learner's discount for potential-based shaping




def _level_arrays(lv: GridLevel, d) -> dict:
    """Everything that never changes in one level, as tensors (no padding)."""
    H, W = lv.rows, lv.cols

    def t(x, dtype=torch.long):
        return torch.tensor(x, dtype=dtype, device=d)

    a = {}
    solid = t(lv.solid, torch.bool)
    pad = torch.ones(H + 2, W + 2, dtype=torch.bool, device=d)
    pad[1:-1, 1:-1] = solid
    fire = t(lv.fire)
    deadly = torch.stack([(fire == DEADLY[h][0]) | (fire == DEADLY[h][1]) for h in (0, 1)])
    a.update(solid=solid, pad=pad, deadly=deadly, safe_fire=(fire > 0) & ~deadly, door0=t(lv.doors),
             start=t(lv.starts))
    gem0 = torch.zeros(H, W, dtype=torch.bool, device=d)
    owner = torch.full((H, W), -1, dtype=torch.long, device=d)
    for r, c, o in lv.crystals:
        gem0[r, c] = True
        owner[r, c] = o
    a.update(gem0=gem0, owner=owner, own=torch.stack([(owner == h) for h in (0, 1)]).to(torch.uint8))
    a["cr"] = t([r for r, _, _ in lv.crystals])
    a["cc"] = t([c for _, c, _ in lv.crystals])
    a["co"] = t([o for _, _, o in lv.crystals])

    P = len(lv.platforms)
    lv_idx = torch.zeros(H + 2, W + 2, dtype=torch.long, device=d)
    lv_on0 = torch.zeros(len(lv.levers) + 1, dtype=torch.bool, device=d)
    m_lv = torch.zeros(len(lv.levers) + 1, P, dtype=torch.bool, device=d)
    for k, (r, c, pid, on) in enumerate(lv.levers):
        lv_idx[r + 1, c + 1] = k + 1
        lv_on0[k + 1] = on
        for j, p in enumerate(lv.platforms):
            m_lv[k + 1, j] = p.pid == pid
    sw_idx = torch.zeros(H, W, dtype=torch.long, device=d)
    m_sw = torch.zeros(len(lv.switches) + 1, P, device=d)
    for k, (r, c, pid) in enumerate(lv.switches):
        sw_idx[r, c] = k + 1
        for j, p in enumerate(lv.platforms):
            m_sw[k + 1, j] = float(p.pid == pid)
    a.update(lv_idx=lv_idx, lv_on0=lv_on0, m_lv=m_lv, sw_idx=sw_idx, m_sw=m_sw)

    a["base_r"] = t([p.r for p in lv.platforms])
    a["base_c"] = t([p.c for p in lv.platforms])
    a["vert"] = t([p.vertical for p in lv.platforms])
    a["away_off"] = t([p.away for p in lv.platforms])
    a["fp_plat"] = t([k for k, p in enumerate(lv.platforms) for _ in p.cells])
    a["fp_dr"] = t([dr for p in lv.platforms for dr, _ in p.cells])
    a["fp_dc"] = t([dc for p in lv.platforms for _, dc in p.cells])
    tops, leads = [], []
    for p in lv.platforms:
        cells = set(p.cells)
        tops.append([(r - 1, c) for r, c in p.cells if (r - 1, c) not in cells])
        lead = {}
        for dv in (-1, 1):
            dr, dc = (dv, 0) if p.vertical else (0, dv)
            lead[dv] = [(r + dr, c + dc) for r, c in p.cells if (r + dr, c + dc) not in cells]
        assert len(lead[1]) == len(lead[-1])
        leads.append(list(zip(lead[1], lead[-1])))
    a["tops"], a["leads"] = tops, leads
    a["bx0"] = t(lv.boxes).reshape(-1, 2)

    rand_cells = []
    doors = {tuple(x) for x in lv.doors}
    for h in (0, 1):
        ok = []
        for r in range(H - 1):
            for c in range(W):
                if (not lv.solid[r][c] and lv.solid[r + 1][c] and not bool(deadly[h, r, c])
                        and (r, c) not in doors):
                    ok.append((r, c))
        rand_cells.append(t(ok).reshape(-1, 2))
    a["rand_cells"] = rand_cells
    return a


def _pad_stack(xs: list[torch.Tensor], shape: tuple, value) -> torch.Tensor:
    """Stack tensors of different sizes into (len(xs), *shape), filling the rest with `value`."""
    out = torch.full((len(xs), *shape), value, dtype=xs[0].dtype, device=xs[0].device)
    for i, x in enumerate(xs):
        out[(i, *[slice(0, n) for n in x.shape])] = x
    return out


class GridGame:
    """Many games, stepped together. All state lives in tensors with the game ("env") index first.
    Collision checks use a padded occupancy grid (walls, platforms, boxes) so most rules are a single
    batched lookup.

    `level` can be one GridLevel, or a list of levels with `n_envs` a list of counts: then the games
    are split over the levels (the first counts[0] games play levels[0], and so on) and still step
    together. Every level-specific table is stored per game, padded to the largest level (a level
    without levers simply has none of its padded levers on its map). Stepping 39 lessons as one batch
    instead of 39 separate games is what keeps the GPU busy: before, one CPU core spent its time
    sending 39 rounds of tiny GPU jobs per step.

    Attributes without a per-game suffix (solid_static, deadly, gem_owner, plats, sw_idx, ...) describe
    levels[0], as before (the solver, the live window and the tests read them)."""

    def __init__(
        self,
        level: GridLevel | list[GridLevel],
        n_envs: int | list[int] = 1,
        device: str | torch.device = "cpu",
        max_steps: int = 500,
        reward: RewardConfig | None = None,
        auto_reset: bool = True,
    ):
        levels = list(level) if isinstance(level, (list, tuple)) else [level]
        counts = [int(x) for x in n_envs] if isinstance(n_envs, (list, tuple)) else [int(n_envs)]
        assert len(levels) == len(counts) and all(c > 0 for c in counts), "one positive count per level"
        self.levels, self.counts = levels, counts
        self.level = L = levels[0]
        self.n_levels = NL = len(levels)
        self.n = N = sum(counts)
        self.dev = d = torch.device(device)
        self.max_steps = max_steps
        self.rw = reward or RewardConfig()
        self.auto_reset = auto_reset
        self.H, self.W = H, W = L.rows, L.cols
        assert all((lv.rows, lv.cols) == (H, W) for lv in levels), "all levels must have the same size"
        self.lvl = torch.repeat_interleave(torch.arange(NL, device=d), torch.tensor(counts, device=d))

        arr = [_level_arrays(lv, d) for lv in levels]
        a0 = arr[0]

        def per_env(x: torch.Tensor) -> torch.Tensor:
            """(NL, ...) per level -> (N, ...) per game (a free view when there is one level)."""
            if NL == 1:
                return x[0].unsqueeze(0).expand(N, *x.shape[1:])
            return x[self.lvl]

        def stack(key: str) -> torch.Tensor:
            return torch.stack([x[key] for x in arr])

        # ---- levels[0], as before
        self.solid_static = a0["solid"]
        self.static_pad = a0["pad"]
        self.deadly = a0["deadly"]
        self.safe_fire = a0["safe_fire"]
        self.door0 = a0["door0"]
        self.start = a0["start"]
        dist = torch.stack([torch.tensor(L.door_distance(h), device=d).float() for h in (0, 1)])
        finite = dist[dist < UNREACHABLE]
        self.dist = dist.clamp(max=float(finite.max()) + 1 if finite.numel() else 0.0)
        self.gem0, self.gem_owner, self.own = a0["gem0"], a0["owner"], a0["own"]
        self.plats = L.platforms
        self.lv_idx, self.lv_on0, self.M_lv = a0["lv_idx"], a0["lv_on0"], a0["m_lv"]
        self.sw_idx, self.M_sw = a0["sw_idx"], a0["m_sw"]
        self.bx0 = a0["bx0"]
        self.rand_cells = a0["rand_cells"]
        self._walk = None  # walking-distance tables, built on first use (see potential)

        # ---- per game (padded to the largest level)
        K = max(len(lv.levers) for lv in levels)
        S = max(len(lv.switches) for lv in levels)
        self.P = P = max(len(lv.platforms) for lv in levels)
        F = max(x["fp_plat"].numel() for x in arr)
        B = max(len(lv.boxes) for lv in levels)
        G = max(len(lv.crystals) for lv in levels)
        self.n_gems = G
        self.pad_n = per_env(stack("pad"))
        self.deadly_n = per_env(stack("deadly"))
        self.door0_n = per_env(stack("door0"))
        self.start_n = per_env(stack("start"))
        self.gem0_n = per_env(stack("gem0"))
        self.owner_n = per_env(stack("owner"))
        self.own_n = per_env(stack("own"))
        self.lv_idx_n = per_env(stack("lv_idx"))
        self.sw_idx_n = per_env(stack("sw_idx"))
        self.lv_on0_n = per_env(_pad_stack([x["lv_on0"] for x in arr], (K + 1,), False))
        self.M_lv_n = per_env(_pad_stack([x["m_lv"] for x in arr], (K + 1, P), False))
        self.M_sw_n = per_env(_pad_stack([x["m_sw"] for x in arr], (S + 1, P), 0.0))
        self.pl_base_r = per_env(_pad_stack([x["base_r"] for x in arr], (P,), 0))
        self.pl_base_c = per_env(_pad_stack([x["base_c"] for x in arr], (P,), 0))
        self.pl_vert = per_env(_pad_stack([x["vert"] for x in arr], (P,), 0))
        self.pl_away_off = per_env(_pad_stack([x["away_off"] for x in arr], (P,), 0))  # 0: never moves
        # footprint cells; padding cells sit far above the map, in the walls' padding row after clamping
        self.fp_plat = per_env(_pad_stack([x["fp_plat"] for x in arr], (F,), 0))
        self.fp_dr = per_env(_pad_stack([x["fp_dr"] for x in arr], (F,), -10**4))
        self.fp_dc = per_env(_pad_stack([x["fp_dc"] for x in arr], (F,), 0))
        self.fp_valid = per_env(_pad_stack([torch.ones(x["fp_plat"].numel(), dtype=torch.bool, device=d)
                                            for x in arr], (F,), False))
        T = max([len(tp) for x in arr for tp in x["tops"]] + [0])
        Q = max([len(ld) for x in arr for ld in x["leads"]] + [0])
        top = torch.zeros(NL, P, T, 2, dtype=torch.long, device=d)
        top_ok = torch.zeros(NL, P, T, dtype=torch.bool, device=d)
        lead = torch.zeros(NL, P, Q, 2, 2, dtype=torch.long, device=d)
        lead_ok = torch.zeros(NL, P, Q, dtype=torch.bool, device=d)
        for i, x in enumerate(arr):
            for k, cells in enumerate(x["tops"]):
                for j, rc in enumerate(cells):
                    top[i, k, j] = torch.tensor(rc, device=d)
                    top_ok[i, k, j] = True
            for k, pairs in enumerate(x["leads"]):
                for j, (fwd, back) in enumerate(pairs):
                    lead[i, k, j, 0] = torch.tensor(fwd, device=d)
                    lead[i, k, j, 1] = torch.tensor(back, device=d)
                    lead_ok[i, k, j] = True
        self.top_n, self.top_ok = per_env(top), per_env(top_ok)
        self.lead_n, self.lead_ok = per_env(lead), per_env(lead_ok)
        self.bx0_n = per_env(_pad_stack([x["bx0"] for x in arr], (B, 2), -1))  # padding boxes park at (-1, -1)
        self.box_ok = per_env(_pad_stack([torch.ones(len(lv.boxes), dtype=torch.bool, device=d) for lv in levels],
                                         (B,), False))
        self.cr_n = per_env(_pad_stack([x["cr"] for x in arr], (G,), 0))
        self.cc_n = per_env(_pad_stack([x["cc"] for x in arr], (G,), 0))
        self.co_n = per_env(_pad_stack([x["co"] for x in arr], (G,), -1))  # -1: nobody's (padding)
        Cmax = max(x["rand_cells"][h].shape[0] for x in arr for h in (0, 1))
        self.rc_L = torch.zeros(NL, 2, max(Cmax, 1), 2, dtype=torch.long, device=d)
        self.rc_cnt = torch.zeros(NL, 2, dtype=torch.long, device=d)
        for i, x in enumerate(arr):
            for h in (0, 1):
                cells = x["rand_cells"][h]
                self.rc_L[i, h, :cells.shape[0]] = cells
                self.rc_cnt[i, h] = cells.shape[0]
        self._box_target0 = None  # (B, 2) long for levels[0], or None; see set_box_target
        self.box_target_n = None  # (N, B, 2) per game
        self.box_target_on = torch.zeros(N, dtype=torch.bool, device=d)
        self.act_dx = torch.tensor(ACTION_DX, device=d)
        self.act_jump = torch.tensor(ACTION_JUMP, dtype=torch.bool, device=d)

        def z(*s, dt=torch.long):
            return torch.zeros(*s, dtype=dt, device=d)

        self.pos = z(N, 2, 2)
        self.rise = z(N, 2)
        self.alive = z(N, 2, dt=torch.bool)
        self.at_door = z(N, 2, dt=torch.bool)
        self.door = self.door0_n.clone(memory_format=torch.contiguous_format)  # (n, 2, 2): this game's doors
        self.gem = z(N, H, W, dt=torch.bool)
        self.lv_on = z(N, K + 1, dt=torch.bool)
        self.lv_used = z(N, K + 1, dt=torch.bool)
        self.sw_on = z(N, S + 1, dt=torch.bool)
        self.sw_used = z(N, S + 1, dt=torch.bool)
        self.pl_off = z(N, P)
        self.pl_lever = z(N, P, dt=torch.bool)  # flipped by levers
        self.pl_away = z(N, P, dt=torch.bool)  # where the platform is heading (lever xor held button)
        self.pl_clock = z(N, P)
        self.rode = z(N, P, 2, dt=torch.bool)  # platform k has carried hero h this episode
        self.boarded = z(N, P, 2, dt=torch.bool)  # hero h has stood on platform k while it was moved
        self.visited = z(N, 2, H, W, dt=torch.bool)  # tiles each hero has been in this episode
        self.visit_count_L = torch.zeros(NL, 2, H, W, device=d)  # visits over all training, per level
        self.ep_explore = z(N, dt=torch.float32)  # exploration bonus collected this episode
        self.box = z(N, B, 2)
        self.box_dir = z(N, B)  # -1 / +1: direction it was last pushed, 0: none
        self.box_fall = z(N, B, dt=torch.bool)  # fell during the last step
        self.t = z(N)
        self.jumped = z(N, 2, dt=torch.bool)  # the hero started a jump this step
        self.last_walk = z(N, 2, 2)  # step at which each hero last chose [left, right] (-10**6 = never)
        self.ep_return = z(N, dt=torch.float32)  # without shaping
        self.ep_gems = z(N)
        self.used_prev = z(N)
        # Optional start-state bank (reverse curriculum), for the games of levels[0] only: a dict of
        # state tensors with one row per start state, and a sampler(m) -> (m,) long tensor of bank rows
        # (-1 = the level's normal start). start_idx remembers each game's start row.
        self.start_bank: dict | None = None
        self.start_sampler = None
        self.start_idx = torch.full((N,), -1, dtype=torch.long, device=d)
        # Random starts: this share of the games that would start from the level's own start put
        # each hero on a random standing spot instead (start_idx -2). Networks trained only from
        # fixed starts learned a fixed route per level ("Dude goes right") and ignored where their
        # door was; random starts make reading the map the only way to win. Per game (rehearsed
        # lessons use less), see set_random; random_start / random_door set it for every game.
        self.rs_n = torch.zeros(N, device=d)
        self.rd_n = torch.zeros(N, device=d)  # share of the random-start games that also move the doors
        self.ar = torch.arange(N, device=d)
        self.swap = torch.tensor([1, 0], device=d)
        self.reset()
        self.occ = self._build_occ()

    # -------------------------------------------------------------- settings
    @property
    def random_start(self) -> float:
        return float(self.rs_n.max()) if self.n else 0.0

    @random_start.setter
    def random_start(self, v: float) -> None:
        self.rs_n.fill_(v)

    @property
    def random_door(self) -> float:
        return float(self.rd_n.max()) if self.n else 0.0

    @random_door.setter
    def random_door(self, v: float) -> None:
        self.rd_n.fill_(v)

    def set_random(self, k: int, start: float, door: float) -> None:
        """Random starts / moved doors for the games of levels[k]."""
        m = self.lvl == k
        self.rs_n[m] = start
        self.rd_n[m] = door

    def set_box_target(self, k: int, target: torch.Tensor) -> None:
        """Where each box of levels[k] should end up (box shaping), (B_k, 2)."""
        if self.box_target_n is None:
            self.box_target_n = self.bx0_n.clone(memory_format=torch.contiguous_format)
        m = self.lvl == k
        self.box_target_n[m, :target.shape[0]] = target.to(self.dev)
        self.box_target_on |= m
        if k == 0:
            self._box_target0 = target.to(self.dev)

    @property
    def box_target(self):
        """Box targets of levels[0] (B, 2), or None. Setting it is set_box_target(0, ...)."""
        return self._box_target0

    @box_target.setter
    def box_target(self, target) -> None:
        if target is None:
            self._box_target0 = None
            self.box_target_on &= self.lvl != 0
        else:
            self.set_box_target(0, torch.as_tensor(target, device=self.dev))

    @property
    def visit_count(self) -> torch.Tensor:
        return self.visit_count_L[0]

    # ------------------------------------------------------------------ reset
    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.pos[mask] = self.start_n[mask]
        self.rise[mask] = 0
        self.alive[mask] = True
        self.at_door[mask] = False
        self.gem[mask] = self.gem0_n[mask]
        self.lv_on[mask] = self.lv_on0_n[mask]
        self.lv_used[mask] = False
        self.sw_used[mask] = False
        self.pl_lever[mask] = False
        self.pl_off[mask] = 0
        self.pl_away[mask] = False
        self.pl_clock[mask] = 0
        self.rode[mask] = False
        self.boarded[mask] = False
        self.ep_explore[mask] = 0
        if self.box.shape[1]:
            self.box[mask] = self.bx0_n[mask]
            self.box_dir[mask] = 0
            self.box_fall[mask] = False
        self.t[mask] = 0
        self.door[mask] = self.door0_n[mask]
        self.last_walk[mask] = -10**6
        self.ep_return[mask] = 0
        self.ep_gems[mask] = 0
        self.used_prev[mask] = 0
        self.start_idx[mask] = -1
        if self.start_bank is not None and self.start_sampler is not None:
            envs = (mask & (self.lvl == 0)).nonzero().squeeze(1)
            if envs.numel():
                rows = self.start_sampler(envs.numel()).to(self.dev)
                use = rows >= 0
                envs, rows = envs[use], rows[use]
                if envs.numel():
                    for name, bank in self.start_bank.items():
                        vals = bank[rows]  # sized for levels[0]: fill the first columns of padded fields
                        getattr(self, name)[(envs, *[slice(0, s) for s in vals.shape[1:]])] = vals
                    self.start_idx[envs] = rows
                    self.used_prev[envs] = self.lv_used[envs].sum(1) + self.sw_used[envs].sum(1)
        if bool((self.rs_n > 0).any()):
            pick = mask & (self.start_idx == -1) & (torch.rand(self.n, device=self.dev) < self.rs_n)
            envs = pick.nonzero().squeeze(1)
            if envs.numel():
                lv = self.lvl[envs]
                for h in (0, 1):
                    self.pos[envs, h] = self._rand_cell(lv, h)
                self.start_idx[envs] = -2
                moved = envs[torch.rand(envs.numel(), device=self.dev) < self.rd_n[envs]]
                if moved.numel():
                    lm = self.lvl[moved]
                    for h in (0, 1):
                        has = self.door0_n[moved, h, 0] >= 0
                        self.door[moved, h] = torch.where(has[:, None], self._rand_cell(lm, h), self.door[moved, h])
                    # a door drawn on its own hero's spot: draw again (twice is plenty; the rare leftover
                    # only means that hero is done as soon as it moves)
                    for _ in range(2):
                        for h in (0, 1):
                            same = (self.door[moved, h] == self.pos[moved, h]).all(-1) & (self.door0_n[moved, h, 0] >= 0)
                            if bool(same.any()):
                                e = moved[same]
                                self.door[e, h] = self._rand_cell(self.lvl[e], h)
        # the start tiles count as visited
        self.visited[mask] = False
        a = self.ar[mask]
        for h in (0, 1):
            self.visited[a, h, self.pos[mask, h, 0], self.pos[mask, h, 1]] = True
        self._update_switches()

    def _rand_cell(self, lv: torch.Tensor, h: int) -> torch.Tensor:
        """A random standing spot of hero h in each game's level: (m, 2)."""
        cnt = self.rc_cnt[lv, h]
        k = (torch.rand(lv.numel(), device=self.dev) * cnt).long().clamp(max=(cnt - 1).clamp(min=0))
        return self.rc_L[lv, h, k]

    # ---------------------------------------------------------------- queries
    def plat_origin(self):
        """Top-left cell of every platform: two (n, P) tensors."""
        pr = self.pl_base_r + self.pl_off * self.pl_vert
        pc = self.pl_base_c + self.pl_off * (1 - self.pl_vert)
        return pr, pc

    def plat_cells(self):
        """Absolute cells of all platform footprints: two (n, F) tensors (padding cells far off the map)."""
        pr, pc = self.plat_origin()
        return pr.gather(1, self.fp_plat) + self.fp_dr, pc.gather(1, self.fp_plat) + self.fp_dc

    def _build_occ(self, boxes: bool = True) -> torch.Tensor:
        """(n, H+2, W+2) bool, padded with walls: walls, platforms (and boxes)."""
        H, W = self.H, self.W
        occ = self.pad_n.clone(memory_format=torch.contiguous_format)
        a = self.ar[:, None]
        if self.fp_plat.shape[1]:
            fr, fc = self.plat_cells()
            occ[a, (fr + 1).clamp(0, H + 1), (fc + 1).clamp(0, W + 1)] = True
        if boxes and self.box.shape[1]:
            occ[a, self.box[..., 0] + 1, self.box[..., 1] + 1] = True  # padding boxes: the corner wall
        return occ

    def hero_at(self, r, c):
        return (self.alive & (self.pos[..., 0] == r[:, None]) & (self.pos[..., 1] == c[:, None])).any(1)

    def _walk_tables(self):
        """Per hero: (NL, H, W) door cell -> row of the joined tables (or -1), and the joined (K, H, W)
        tables of every level (see walk_distances)."""
        if self._walk is None:
            per = [cached_walk_distances(lv, self.dev) for lv in self.levels]
            idx, tab = [], []
            for h in (0, 1):
                off, grids, tabs = 0, [], []
                for ig, tb in [(p[0][h], p[1][h]) for p in per]:
                    grids.append(torch.where(ig >= 0, ig + off, ig))
                    tabs.append(tb)
                    off += tb.shape[0]
                idx.append(torch.stack(grids))
                tab.append(torch.cat(tabs) if off else torch.zeros(1, self.H, self.W, device=self.dev))
            self._walk = (idx, tab)
        return self._walk

    def potential(self) -> torch.Tensor:
        phi = torch.zeros(self.n, device=self.dev)
        if self.rw.box_shaping and self.box_target_n is not None and self.box.shape[1]:
            gap = (self.box - self.box_target_n).abs().sum(-1).sum(1)  # (n,) cells to go, all boxes
            phi = phi - self.rw.box_shaping * torch.where(self.box_target_on, gap, torch.zeros_like(gap)).float()
        if not self.rw.shaping:
            return phi
        idx_grid, tables = self._walk_tables()
        r, c = self.pos[..., 0], self.pos[..., 1]
        d = []
        for h in (0, 1):
            k = idx_grid[h][self.lvl, self.door[:, h, 0].clamp(min=0), self.door[:, h, 1].clamp(min=0)]
            dh = tables[h][k.clamp(min=0), r[:, h], c[:, h]]
            d.append(torch.where((k >= 0) & (self.door[:, h, 0] >= 0), dh, torch.zeros_like(dh)))
        d = torch.stack(d, 1)
        d = torch.where(self.at_door | ~self.alive, torch.zeros_like(d), d)
        return phi - self.rw.shaping * d.sum(1)

    # ------------------------------------------------------------------- step
    def step(self, actions: torch.Tensor):
        """actions: (n_envs, 2) long, column 0 = Pink. Returns (shaped reward,
        done, info). With auto_reset, finished envs are reset before
        returning; ``info`` describes the episodes that just ended."""
        actions = actions.to(self.dev)
        dx = self.act_dx[actions]
        jump = self.act_jump[actions]
        phi0 = self.potential()
        self.t += 1
        pos0 = self.pos.clone()
        active0 = self.alive & ~self.at_door

        self._update_switches()
        rides0 = self.rode.sum((1, 2))
        if self.P:
            self._move_platforms()
        new_rides = self.rode.sum((1, 2)) - rides0

        self.occ = self._build_occ()
        gems = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        doors = torch.zeros_like(gems)
        for h in (0, 1):
            g, dd = self._hero_step(h, dx[:, h], jump[:, h])
            gems += g
            doors += dd
        self._boxes_fall()
        self._update_switches()

        died = ~self.alive.all(1)
        won = self.at_door.all(1)
        timeout = (self.t >= self.max_steps) & ~died & ~won
        done = died | won | timeout
        used = self.lv_used.sum(1) + self.sw_used.sum(1)
        rw = self.rw
        reward = (
            rw.step
            + rw.win * won.float()
            + rw.door * doors.float()
            + rw.death * died.float()
            + rw.gem * gems.float()
            + rw.first_use * (used - self.used_prev).float()
            + rw.ride * new_rides.float()
        )
        if rw.idle or rw.reverse:
            moved = (self.pos != pos0).any(-1)
            on_button = self.sw_idx_n[self.ar[:, None], self.pos[..., 0], self.pos[..., 1]] > 0
            # Holding a button is free, but only one hero is needed on a button: when both stand on
            # the same one, neither is exempt. (Greedy play deadlocked with both heroes waiting there.)
            shared = (self.pos[:, 0] == self.pos[:, 1]).all(-1) & self.alive.all(1)
            on_button = on_button & ~shared[:, None]
            idle = active0 & self.alive & ~self.at_door & ~moved & ~on_button
            # last time this hero chose the OPPOSITE direction (left: index 0, right: index 1)
            opposite = torch.where(dx < 0, self.last_walk[..., 1], self.last_walk[..., 0])
            turned = active0 & (dx != 0) & (self.t[:, None] - opposite <= rw.reverse_window)
            reward = reward + rw.idle * idle.sum(1).float() + rw.reverse * turned.sum(1).float()
            for side, want in ((0, dx < 0), (1, dx > 0)):
                self.last_walk[..., side] = torch.where(active0 & want, self.t[:, None], self.last_walk[..., side])
        if rw.jump:
            reward = reward + rw.jump * self.jumped.sum(1).float()
        if rw.board and self.P:
            reward = reward + rw.board * self._new_boardings().float()
        if rw.step or rw.idle:
            left = (self.max_steps - self.t).clamp(min=0).float()
            reward = reward + died.float() * left * (rw.step + 2 * rw.idle)
        if rw.explore:
            bonus = self._explore_bonus()
            reward = reward + bonus  # the agents learn from it, but the reported return excludes it
            self.ep_explore += bonus
            self._last_bonus = bonus
        self.used_prev = used
        self.ep_return += reward - (self._last_bonus if rw.explore else 0.0)
        self.ep_gems += gems
        phi1 = torch.where(done, torch.zeros_like(phi0), self.potential())
        shaped = reward + rw.gamma * phi1 - phi0
        start_idx = self.start_idx.clone()
        if self.n_levels > 1:  # games of the other levels (rehearsal) are marked -3
            start_idx = torch.where(self.lvl > 0, torch.full_like(start_idx, -3), start_idx)
        info = {
            "won": won,
            "died_pink": ~self.alive[:, 0],
            "died_dude": ~self.alive[:, 1],
            "timeout": timeout,
            "ep_return": self.ep_return.clone(),
            "ep_len": self.t.clone(),
            "ep_gems": self.ep_gems.clone(),
            "start_idx": start_idx,
            "reward": reward,
        }
        if self.auto_reset:
            self.reset(done)
        return shaped, done, info

    def _touch(self, h: int, mask, r, c):
        """Effects of the cell (r, c) that hero h is now in."""
        a = self.ar
        die = mask & self.deadly_n[a, h, r, c]
        self.alive[:, h] &= ~die
        mask = mask & ~die
        gem = mask & self.gem[a, r, c] & (self.owner_n[a, r, c] == h)
        self.gem[a, r, c] &= ~gem
        door = mask & ~self.at_door[:, h] & (r == self.door[:, h, 0]) & (c == self.door[:, h, 1])
        self.at_door[:, h] |= door
        return gem.long(), door.long()

    def _hero_step(self, h: int, dx, jump):
        a = self.ar
        occ = self.occ
        r, c = self.pos[:, h, 0], self.pos[:, h, 1]
        act = self.alive[:, h] & ~self.at_door[:, h]
        rise = self.rise[:, h]
        grounded = occ[a, r + 2, c + 1]
        start = act & jump & grounded & (rise == 0)
        self.jumped[:, h] = start
        rise = torch.where(start, torch.full_like(rise, JUMP_ROWS), rise)
        up = act & (rise > 0)
        up_free = ~occ[a, r, c + 1]
        rise = torch.where(up, torch.where(up_free, rise - 1, torch.zeros_like(rise)), rise)
        fall = act & ~up & ~grounded
        r = r - (up & up_free).long() + fall.long()
        self.rise[:, h] = rise
        self.pos[:, h, 0] = r
        # Like the physics version, cell effects are only checked for a hero that is
        # moving or trying to move (standing still on a button does not press it again).
        moved_v = (up & up_free) | fall
        g1, d1 = self._touch(h, moved_v, r, c)
        act = act & self.alive[:, h] & ~self.at_door[:, h]

        # horizontal
        on_ground = act & ~up & ~fall
        want = act & (dx != 0)
        tc = c + dx
        l = self.lv_idx_n[a, r + 1, tc + 1]
        on = self.lv_on[a, l]
        flip = want & on_ground & (l > 0) & (((dx < 0) & on) | ((dx > 0) & ~on))
        self.lv_on[a, l] = on ^ flip
        self.lv_used[a, l] |= flip
        if self.P:
            self.pl_lever ^= flip[:, None] & self.M_lv_n[a, l]
        for k in range(self.box.shape[1]):
            hit = want & on_ground & (self.box[:, k, 0] == r) & (self.box[:, k, 1] == tc)
            beyond = tc + dx
            bi = (beyond + 1).clamp(0, self.W + 1)  # a hero at the edge looks past the padding
            push = hit & ~occ[a, r + 1, bi] & ~self.hero_at(r, beyond)
            occ[a, r + 1, tc + 1] &= ~push
            occ[a, r + 1, bi] |= push
            self.box[:, k, 1] += push.long() * dx
            self.box_dir[:, k] = torch.where(push, dx, self.box_dir[:, k])
        move = want & ~occ[a, r + 1, tc + 1]
        c = c + move.long() * dx
        self.pos[:, h, 1] = c
        g2, d2 = self._touch(h, want & self.alive[:, h], r, c)
        return g1 + g2, d1 + d2

    def _new_boardings(self) -> torch.Tensor:
        """(n,) number of (hero, platform) pairs where the hero now stands on a platform that is
        out of its resting place for the first time this episode (and marks them)."""
        fr, fc = self.plat_cells()  # (n, F)
        moved = (self.pl_off != 0).gather(1, self.fp_plat) & self.fp_valid  # (n, F)
        new = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        for h in (0, 1):
            r, c = self.pos[:, h, 0:1], self.pos[:, h, 1:2]
            under = (fr == r + 1) & (fc == c) & moved & (self.alive[:, h] & ~self.at_door[:, h])[:, None]
            on = torch.zeros(self.n, self.P, dtype=torch.bool, device=self.dev)
            on.index_put_((self.ar[:, None].expand_as(under)[under], self.fp_plat.expand_as(under)[under]),
                          torch.ones(int(under.sum()), dtype=torch.bool, device=self.dev))
            first = on & ~self.boarded[:, :, h]
            self.boarded[:, :, h] |= on
            new += first.sum(1)
        return new

    def _explore_bonus(self) -> torch.Tensor:
        """Count-based exploration bonus for new tiles this episode (see RewardConfig.explore)."""
        a = self.ar
        bonus = torch.zeros(self.n, device=self.dev)
        for h in (0, 1):
            r, c = self.pos[:, h, 0], self.pos[:, h, 1]
            new = self.alive[:, h] & ~self.visited[a, h, r, c]
            self.visited[a, h, r, c] = True
            n_seen = self.visit_count_L[self.lvl, h, r, c]
            bonus += new.float() * self.rw.explore / torch.sqrt(1.0 + n_seen / self.rw.explore_scale)
            hv = torch.full_like(r[new], h)
            self.visit_count_L.index_put_((self.lvl[new], hv, r[new], c[new]),
                                          torch.ones_like(r[new], dtype=torch.float), accumulate=True)
        return bonus

    def _update_switches(self) -> None:
        """Buttons are pressed exactly while a living hero stands on them."""
        a2 = self.ar[:, None]
        on = torch.zeros_like(self.sw_on)
        s = self.sw_idx_n[a2, self.pos[..., 0], self.pos[..., 1]] * self.alive.long()  # (n, 2), 0 = no button
        on[a2, s] = True
        on[:, 0] = False
        self.sw_on = on
        self.sw_used |= on
        if self.P:
            held = torch.einsum("ns,nsp->np", on.float(), self.M_sw_n) > 0.5
            self.pl_away = self.pl_lever ^ held

    def _boxes_fall(self) -> None:
        a = self.ar
        for k in range(self.box.shape[1]):
            ok = self.box_ok[:, k]
            br, bc = self.box[:, k, 0], self.box[:, k, 1]
            fall = ok & ~(self.occ[a, br + 2, bc + 1] | self.hero_at(br + 1, bc))
            d = self.box_dir[:, k]
            sc = (bc + d + 1).clamp(0, self.W + 1)
            # landed after a fall that started at an edge it was pushed over: roll one cell on
            landed = ok & ~fall & self.box_fall[:, k] & (d != 0)
            roll = landed & ~self.occ[a, br + 1, sc] & ~self.hero_at(br, bc + d)
            nr = br + fall.long()
            nc = bc + roll.long() * d
            moved = fall | roll
            self.occ[a, br + 1, bc + 1] &= ~moved
            self.occ[a, nr + 1, (nc + 1).clamp(0, self.W + 1)] |= moved
            self.box[:, k, 0] = nr
            self.box[:, k, 1] = nc
            self.box_dir[:, k] = torch.where(fall, d, torch.zeros_like(d))  # remembered while falling
            self.box_fall[:, k] = fall

    def _move_platforms(self) -> None:
        target = torch.where(self.pl_away, self.pl_away_off, torch.zeros_like(self.pl_off))
        moving = self.pl_off != target
        clock = torch.where(moving, self.pl_clock + 1, torch.zeros_like(self.pl_clock))
        go = moving & (clock >= PLATFORM_STEP_EVERY)
        self.pl_clock = torch.where(go, torch.zeros_like(clock), clock)
        if not bool(go.any()):
            return
        step = torch.sign(target - self.pl_off) * go.long()
        occ = self._build_occ(boxes=False)  # walls + platforms
        H, W = self.H, self.W
        a = self.ar
        pr_all, pc_all = self.plat_origin()

        def free(r, c):
            return ~occ[a, (r + 1).clamp(0, H + 1), (c + 1).clamp(0, W + 1)]

        # A platform moves through the level's walls, as in the physics version (level 2's elevator
        # rises into the floor above it to open the way); other platforms and the border still stop it.
        wall = self.pad_n.clone()
        wall[:, 0, :] = wall[:, -1, :] = False
        wall[:, :, 0] = wall[:, :, -1] = False
        pocc = occ & ~wall

        def lead_free(r, c):
            return ~pocc[a, (r + 1).clamp(0, H + 1), (c + 1).clamp(0, W + 1)]

        zero = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        for k in range(self.P):
            sk = step[:, k]
            if not bool((sk != 0).any()):
                continue
            pr, pc = pr_all[:, k], pc_all[:, k]
            vert = self.pl_vert[:, k] != 0
            ddr, ddc = torch.where(vert, sk, zero), torch.where(vert, zero, sk)

            def on_top(er, ec):
                m = torch.zeros_like(sk, dtype=torch.bool)
                for j in range(self.top_n.shape[2]):
                    m |= self.top_ok[:, k, j] & (er == pr + self.top_n[:, k, j, 0]) & (ec == pc + self.top_n[:, k, j, 1])
                return m

            ents = []  # (kind, index, row, col, exists, rider, target free)
            for h in (0, 1):
                er, ec = self.pos[:, h, 0], self.pos[:, h, 1]
                ex = self.alive[:, h]
                rider = ex & (self.rise[:, h] == 0) & on_top(er, ec)
                ents.append(("hero", h, er, ec, ex, rider, free(er + ddr, ec + ddc)))
            for b in range(self.box.shape[1]):
                er, ec = self.box[:, b, 0], self.box[:, b, 1]
                ex = self.box_ok[:, b]
                rider = ex & on_top(er, ec)
                ents.append(("box", b, er, ec, ex, rider, free(er + ddr, ec + ddc)))
            ok = sk != 0
            for j in range(self.lead_n.shape[2]):
                valid = self.lead_ok[:, k, j]
                lr = pr + torch.where(sk > 0, self.lead_n[:, k, j, 0, 0], self.lead_n[:, k, j, 1, 0])
                lc = pc + torch.where(sk > 0, self.lead_n[:, k, j, 0, 1], self.lead_n[:, k, j, 1, 1])
                ok &= ~valid | lead_free(lr, lc)
                for _, _, er, ec, ex, rider, tfree in ents:
                    here = valid & ex & (er == lr) & (ec == lc)
                    ok &= ~here | (rider & tfree)
            self.pl_off[:, k] += ok.long() * sk
            for kind, idx, er, ec, ex, rider, tfree in ents:
                carry = ok & rider & (tfree | vert)  # a sideways platform only carries into free cells
                nr, nc = er + carry.long() * ddr, ec + carry.long() * ddc
                if kind == "hero":
                    self.pos[:, idx, 0], self.pos[:, idx, 1] = nr, nc
                    self.rode[:, k, idx] |= carry
                else:
                    self.box[:, idx, 0], self.box[:, idx, 1] = nr, nc

    # ------------------------------------------------------------ observation
    def static_obs(self, k: int = 0) -> torch.Tensor:
        """(2, len(STATIC_CHANNELS), H, W) float: the parts of the observation of levels[k]
        that never change, from each hero's point of view."""
        H, W = self.H, self.W
        a = _level_arrays(self.levels[k], self.dev) if k else None
        solid = a["solid"] if k else self.solid_static
        deadly = a["deadly"] if k else self.deadly
        safe = a["safe_fire"] if k else self.safe_fire
        out = torch.zeros(2, len(STATIC_CHANNELS), H, W, device=self.dev)
        rows = torch.arange(H, device=self.dev).float()[:, None].expand(H, W) / (H - 1)
        cols = torch.arange(W, device=self.dev).float()[None, :].expand(H, W) / (W - 1)
        for h in (0, 1):
            out[h, 0] = solid.float()
            out[h, 1] = deadly[h].float()
            out[h, 2] = safe[h].float()
            out[h, 3] = rows
            out[h, 4] = cols
        return out

    def static_obs_all(self) -> torch.Tensor:
        """(n_levels, 2, len(STATIC_CHANNELS), H, W): static_obs of every level."""
        return torch.stack([self.static_obs(k) for k in range(self.n_levels)])

    def obs(self):
        """Returns (maps, vec): maps (n, 2, len(DYN_CHANNELS), H, W) uint8 and
        vec (n, 2, len(VEC_FEATURES)) float, one row per hero (0 = Pink),
        each from that hero's point of view."""
        N, H, W = self.n, self.H, self.W
        a2 = self.ar[:, None]
        hh = self.swap.flip(0)  # [0, 1]
        u8 = torch.uint8
        maps = torch.zeros(N, 2, len(DYN_CHANNELS), H, W, dtype=u8, device=self.dev)
        maps[a2, hh, 0, self.pos[..., 0], self.pos[..., 1]] = 255
        maps[a2, hh, 1, self.pos[:, self.swap, 0], self.pos[:, self.swap, 1]] = 255
        gem = self.gem.to(u8) * 255
        maps[:, 0, 2] = gem * self.own_n[:, 0]
        maps[:, 0, 3] = gem * self.own_n[:, 1]
        maps[:, 1, 2] = gem * self.own_n[:, 1]
        maps[:, 1, 3] = gem * self.own_n[:, 0]
        if self.lv_on.shape[1] > 1:
            v = torch.where(self.lv_on, 255, 128).to(u8)
            v[:, 0] = 0
            maps[:, :, 4] = v.gather(1, self.lv_idx_n[:, 1:-1, 1:-1].reshape(N, -1)).reshape(N, H, W)[:, None]
        if self.sw_on.shape[1] > 1:
            v = torch.where(self.sw_on, 255, 64).to(u8)
            v[:, 0] = 0
            maps[:, :, 5] = v.gather(1, self.sw_idx_n.reshape(N, -1)).reshape(N, H, W)[:, None]
        if self.fp_plat.shape[1]:
            fr, fc = self.plat_cells()
            pm = torch.zeros(N, H + 2, W + 2, dtype=u8, device=self.dev)
            am = torch.zeros_like(pm)
            rr, cc = (fr + 1).clamp(0, H + 1), (fc + 1).clamp(0, W + 1)
            pm[a2, rr, cc] = torch.where(self.fp_valid, 255, 0).to(u8)
            am[a2, rr, cc] = (self.pl_away.gather(1, self.fp_plat) & self.fp_valid).to(u8) * 255
            maps[:, :, 6] = pm[:, None, 1:-1, 1:-1]
            maps[:, :, 7] = am[:, None, 1:-1, 1:-1]
        if self.box.shape[1]:
            bm = torch.zeros(N, H + 2, W + 2, dtype=u8, device=self.dev)  # padding boxes: the corner
            bm[a2, self.box[..., 0] + 1, self.box[..., 1] + 1] = 255
            maps[:, :, 8] = bm[:, None, 1:-1, 1:-1]
        has = self.door[..., 0] >= 0  # (n, 2)
        dr_, dc_ = self.door[..., 0].clamp(min=0), self.door[..., 1].clamp(min=0)
        for ch, who in ((9, hh), (10, self.swap)):
            v = has[:, who].to(u8) * 255  # (n, 2): seen by hero 0 / hero 1
            maps[a2, hh, ch, dr_[:, who], dc_[:, who]] = v
        vec = torch.zeros(N, 2, len(VEC_FEATURES), device=self.dev)
        rise = self.rise.float() / JUMP_ROWS
        vec[..., 0] = rise
        vec[..., 1] = rise[:, self.swap]
        vec[..., 2] = self.at_door.float()
        vec[..., 3] = self.at_door[:, self.swap].float()
        vec[..., 4] = (self.t.float() / self.max_steps)[:, None]
        vec[:, 0, 5] = 1.0
        vec[:, 1, 6] = 1.0
        pos = self.pos.float()  # (n, 2 heroes, row/col)
        scale = torch.tensor([H - 1, W - 1], dtype=torch.float32, device=self.dev)
        me = pos / scale
        vec[..., 7:9] = me
        vec[..., 9:11] = me[:, self.swap]
        to_door = (self.door.float() - pos) / scale  # each hero to its own door
        vec[..., 11:13] = to_door
        vec[..., 13:15] = to_door[:, self.swap]
        g0 = N_BASE_VEC + N_LOOK_VEC
        vec[..., N_BASE_VEC:g0] = self._look()
        vec[..., g0:] = self._gem_features()
        return maps, vec

    def _gem_features(self) -> torch.Tensor:
        """(n, 2, LOOK_CELLS + 3): own gems in the close-up view, the way to the nearest
        own gem (rows, cols, scaled like the door features) and the share of own gems left."""
        N, H, W = self.n, self.H, self.W
        out = torch.zeros(N, 2, LOOK_CELLS + 3, device=self.dev)
        if not self.n_gems:
            return out
        U, D, S = LOOK_UP, LOOK_DOWN, LOOK_SIDE
        pad = max(U, D, S) + 1
        grid = torch.zeros(N, 2, H + 2 * pad, W + 2 * pad, device=self.dev)
        for h in (0, 1):
            grid[:, h, pad:pad + H, pad:pad + W] = (self.gem & (self.owner_n == h)).float()
        dr = torch.arange(-U, D + 1, device=self.dev)
        dc = torch.arange(-S, S + 1, device=self.dev)
        rows = (self.pos[..., 0:1] + pad + dr)[..., :, None]
        cols = (self.pos[..., 1:2] + pad + dc)[..., None, :]
        a = self.ar[:, None, None, None]
        hh = torch.arange(2, device=self.dev)[None, :, None, None]
        out[..., :LOOK_CELLS] = grid[a, hh, rows, cols].reshape(N, 2, -1)
        cr, cc, co = self.cr_n, self.cc_n, self.co_n  # (n, G); padding gems have owner -1
        left = self.gem[self.ar[:, None], cr, cc] & (co >= 0)  # (n, gems)
        for h in (0, 1):
            mine = left & (co == h)
            d_r = (cr - self.pos[:, h, 0:1]).float()
            d_c = (cc - self.pos[:, h, 1:2]).float()
            dist = torch.where(mine, d_r.abs() + d_c.abs(), torch.full_like(d_r, 1e9))
            k = dist.argmin(1)
            has = mine.any(1)
            out[:, h, LOOK_CELLS] = torch.where(has, d_r[self.ar, k] / (H - 1), torch.zeros_like(has, dtype=torch.float))
            out[:, h, LOOK_CELLS + 1] = torch.where(has, d_c[self.ar, k] / (W - 1), torch.zeros_like(has, dtype=torch.float))
            total = (co == h).sum(1)
            out[:, h, LOOK_CELLS + 2] = torch.where(total > 0, mine.sum(1).float() / total.clamp(min=1),
                                                    torch.zeros_like(has, dtype=torch.float))
        return out

    def _look(self) -> torch.Tensor:
        """(n, 2, len(LOOK_CHANNELS) * LOOK_CELLS): the close-up view of each hero."""
        N, H, W = self.n, self.H, self.W
        U, D, S = LOOK_UP, LOOK_DOWN, LOOK_SIDE
        pad = max(U, D, S) + 1
        occ = self._build_occ()[:, 1:-1, 1:-1]  # walls, platforms, boxes
        grids = torch.zeros(N, 2, len(LOOK_CHANNELS), H + 2 * pad, W + 2 * pad, device=self.dev)
        grids[:, :, 0] = 1.0  # outside the level counts as blocked
        inner = (slice(pad, pad + H), slice(pad, pad + W))
        grids[:, :, 0, inner[0], inner[1]] = occ.float()[:, None]
        for h in (0, 1):
            grids[:, h, 1, inner[0], inner[1]] = self.deadly_n[:, h].float()
            ok = self.door[:, h, 0] >= 0
            grids[self.ar[ok], h, 2, pad + self.door[ok, h, 0], pad + self.door[ok, h, 1]] = 1.0
        grids[:, :, 3, inner[0], inner[1]] = (self.sw_idx_n > 0).float()[:, None]
        grids[:, :, 4, inner[0], inner[1]] = (self.lv_idx_n[:, 1:-1, 1:-1] > 0).float()[:, None]
        dr = torch.arange(-U, D + 1, device=self.dev)
        dc = torch.arange(-S, S + 1, device=self.dev)
        rows = (self.pos[..., 0:1] + pad + dr)[..., :, None]  # (n, 2, R, 1)
        cols = (self.pos[..., 1:2] + pad + dc)[..., None, :]  # (n, 2, 1, Cc)
        a = self.ar[:, None, None, None]
        hh = torch.arange(2, device=self.dev)[None, :, None, None]
        out = torch.stack([grids[a, hh, ch, rows, cols] for ch in range(len(LOOK_CHANNELS))], 2)
        return out.reshape(N, 2, -1)

    # ---------------------------------------------------------------- helpers
    def snapshot(self, i: int = 0) -> dict:
        """Plain-Python state of env i (for drawing), without padding."""
        lv = self.levels[int(self.lvl[i])]
        cells = []
        if lv.platforms:
            fr, fc = self.plat_cells()
            flat = [(k, r, c) for k, r, c, ok in zip(self.fp_plat[i].tolist(), fr[i].tolist(), fc[i].tolist(),
                                                     self.fp_valid[i].tolist()) if ok]
            cells = [[(r, c) for k2, r, c in flat if k2 == k] for k in range(len(lv.platforms))]
        owner = self.owner_n[i]
        gems = [(r, c, int(owner[r, c])) for r, c in self.gem[i].nonzero().tolist()]
        return {
            "pos": self.pos[i].tolist(),
            "rise": self.rise[i].tolist(),
            "alive": self.alive[i].tolist(),
            "at_door": self.at_door[i].tolist(),
            "gems": gems,
            "lv_on": self.lv_on[i, 1:1 + len(lv.levers)].tolist(),
            "sw_on": self.sw_on[i, 1:1 + len(lv.switches)].tolist(),
            "plat_cells": cells,
            "pl_away": self.pl_away[i, :len(lv.platforms)].tolist(),
            "box": self.box[i, :len(lv.boxes)].tolist(),
            "t": int(self.t[i]),
        }
