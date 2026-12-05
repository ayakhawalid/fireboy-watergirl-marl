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




class GridGame:
    """Many copies of one level, stepped together. All state lives in tensors
    with the env index first. Collision checks use a padded occupancy grid
    (walls, platforms, boxes) so most rules are a single batched lookup."""

    def __init__(
        self,
        level: GridLevel,
        n_envs: int = 1,
        device: str | torch.device = "cpu",
        max_steps: int = 500,
        reward: RewardConfig | None = None,
        auto_reset: bool = True,
    ):
        self.level = level
        self.n = n_envs
        self.dev = d = torch.device(device)
        self.max_steps = max_steps
        self.rw = reward or RewardConfig()
        self.auto_reset = auto_reset
        self.H, self.W = H, W = level.rows, level.cols
        L = level

        def t(x, dtype=torch.long):
            return torch.tensor(x, dtype=dtype, device=d)

        solid = t(L.solid, torch.bool)
        self.solid_static = solid
        self.static_pad = torch.ones(H + 2, W + 2, dtype=torch.bool, device=d)
        self.static_pad[1:-1, 1:-1] = solid
        fire = t(L.fire)
        self.deadly = torch.stack([(fire == DEADLY[h][0]) | (fire == DEADLY[h][1]) for h in (0, 1)])
        self.safe_fire = (fire > 0) & ~self.deadly
        self._walk = None  # walking-distance tables, built on first use (see potential)
        self.box_target = None  # (B, 2) long: where each box should end up (set by the trainer), or None
        self.door0 = t(L.doors)  # (2, 2): the level's doors
        self.door = self.door0[None].repeat(n_envs, 1, 1)  # (n, 2, 2): this game's doors
        self.start = t(L.starts)
        dist = torch.stack([t(L.door_distance(h)).float() for h in (0, 1)])
        finite = dist[dist < UNREACHABLE]
        self.dist = dist.clamp(max=float(finite.max()) + 1 if finite.numel() else 0.0)

        # gems: one map per env, owner map shared
        self.gem0 = torch.zeros(H, W, dtype=torch.bool, device=d)
        self.gem_owner = torch.full((H, W), -1, dtype=torch.long, device=d)
        for r, c, o in L.crystals:
            self.gem0[r, c] = True
            self.gem_owner[r, c] = o
        self.own = torch.stack([(self.gem_owner == h) for h in (0, 1)]).to(torch.uint8)

        P = len(L.platforms)
        self.plats = L.platforms
        # levers / switches: index maps (0 = none, k+1 = item k) and item -> platform matrices
        self.lv_idx = torch.zeros(H + 2, W + 2, dtype=torch.long, device=d)
        self.lv_on0 = torch.zeros(len(L.levers) + 1, dtype=torch.bool, device=d)
        self.M_lv = torch.zeros(len(L.levers) + 1, P, dtype=torch.bool, device=d)
        for k, (r, c, pid, on) in enumerate(L.levers):
            self.lv_idx[r + 1, c + 1] = k + 1
            self.lv_on0[k + 1] = on
            for j, p in enumerate(L.platforms):
                self.M_lv[k + 1, j] = p.pid == pid
        self.sw_idx = torch.zeros(H, W, dtype=torch.long, device=d)
        self.M_sw = torch.zeros(len(L.switches) + 1, P, device=d)
        for k, (r, c, pid) in enumerate(L.switches):
            self.sw_idx[r, c] = k + 1
            for j, p in enumerate(L.platforms):
                self.M_sw[k + 1, j] = float(p.pid == pid)

        # platforms
        self.pl_base_r = t([p.r for p in L.platforms])
        self.pl_base_c = t([p.c for p in L.platforms])
        self.pl_vert = t([p.vertical for p in L.platforms])
        self.pl_away_off = t([p.away for p in L.platforms])
        self.fp_plat = t([k for k, p in enumerate(L.platforms) for _ in p.cells])
        self.fp_dr = t([dr for p in L.platforms for dr, _ in p.cells])
        self.fp_dc = t([dc for p in L.platforms for _, dc in p.cells])
        self.plat_top, self.plat_lead = [], []
        for p in L.platforms:
            cells = set(p.cells)
            self.plat_top.append([(r - 1, c) for r, c in p.cells if (r - 1, c) not in cells])
            lead = {}
            for dv in (-1, 1):
                dr, dc = (dv, 0) if p.vertical else (0, dv)
                lead[dv] = [(r + dr, c + dc) for r, c in p.cells if (r + dr, c + dc) not in cells]
            assert len(lead[1]) == len(lead[-1])
            self.plat_lead.append(list(zip(lead[1], lead[-1])))

        self.bx0 = t(L.boxes).reshape(-1, 2)
        self.act_dx = t(ACTION_DX)
        self.act_jump = t(ACTION_JUMP, torch.bool)

        N = n_envs

        def z(*s, dt=torch.long):
            return torch.zeros(*s, dtype=dt, device=d)

        self.pos = z(N, 2, 2)
        self.rise = z(N, 2)
        self.alive = z(N, 2, dt=torch.bool)
        self.at_door = z(N, 2, dt=torch.bool)
        self.gem = z(N, H, W, dt=torch.bool)
        self.lv_on = z(N, len(L.levers) + 1, dt=torch.bool)
        self.lv_used = z(N, len(L.levers) + 1, dt=torch.bool)
        self.sw_on = z(N, len(L.switches) + 1, dt=torch.bool)
        self.sw_used = z(N, len(L.switches) + 1, dt=torch.bool)
        self.pl_off = z(N, P)
        self.pl_lever = z(N, P, dt=torch.bool)  # flipped by levers
        self.pl_away = z(N, P, dt=torch.bool)  # where the platform is heading (lever xor held button)
        self.pl_clock = z(N, P)
        self.rode = z(N, P, 2, dt=torch.bool)  # platform k has carried hero h this episode
        self.boarded = z(N, P, 2, dt=torch.bool)  # hero h has stood on platform k while it was moved
        self.visited = z(N, 2, H, W, dt=torch.bool)  # tiles each hero has been in this episode
        self.visit_count = torch.zeros(2, H, W, device=d)  # visits over all training (both heroes, all games)
        self.ep_explore = z(N, dt=torch.float32)  # exploration bonus collected this episode
        self.box = z(N, len(L.boxes), 2)
        self.box_dir = z(N, len(L.boxes))  # -1 / +1: direction it was last pushed, 0: none
        self.box_fall = z(N, len(L.boxes), dt=torch.bool)  # fell during the last step
        self.t = z(N)
        self.jumped = z(N, 2, dt=torch.bool)  # the hero started a jump this step
        self.last_walk = z(N, 2, 2)  # step at which each hero last chose [left, right] (-10**6 = never)
        self.ep_return = z(N, dt=torch.float32)  # without shaping
        self.ep_gems = z(N)
        self.used_prev = z(N)
        # Optional start-state bank (reverse curriculum): a dict of state tensors with
        # one row per start state, and a sampler(m) -> (m,) long tensor of bank rows
        # (-1 = the level's normal start). start_idx remembers each game's start row.
        self.start_bank: dict | None = None
        self.start_sampler = None
        self.start_idx = torch.full((N,), -1, dtype=torch.long, device=d)
        # Random starts: this share of the games that would start from the level's own start put
        # each hero on a random standing spot instead (start_idx -2). Networks trained only from
        # fixed starts learned a fixed route per level ("Dude goes right") and ignored where their
        # door was; random starts make reading the map the only way to win.
        self.random_start = 0.0
        self.random_door = 0.0  # share of the random-start games that also put each door on a random spot
        self.rand_cells = []
        for h in (0, 1):
            ok = []
            doors = {tuple(x) for x in L.doors}
            for r in range(H - 1):
                for c in range(W):
                    if (not L.solid[r][c] and L.solid[r + 1][c] and not bool(self.deadly[h, r, c])
                            and (r, c) not in doors):
                        ok.append((r, c))
            self.rand_cells.append(t(ok).reshape(-1, 2))
        self.ar = torch.arange(N, device=d)
        self.swap = t([1, 0])
        self.reset()
        self.occ = self._build_occ()

    # ------------------------------------------------------------------ reset
    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.pos[mask] = self.start
        self.rise[mask] = 0
        self.alive[mask] = True
        self.at_door[mask] = False
        self.gem[mask] = self.gem0
        self.lv_on[mask] = self.lv_on0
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
            self.box[mask] = self.bx0
            self.box_dir[mask] = 0
            self.box_fall[mask] = False
        self.t[mask] = 0
        self.door[mask] = self.door0
        self.last_walk[mask] = -10**6
        self.ep_return[mask] = 0
        self.ep_gems[mask] = 0
        self.used_prev[mask] = 0
        self.start_idx[mask] = -1
        if self.start_bank is not None and self.start_sampler is not None:
            envs = mask.nonzero().squeeze(1)
            if envs.numel():
                rows = self.start_sampler(envs.numel()).to(self.dev)
                use = rows >= 0
                envs, rows = envs[use], rows[use]
                if envs.numel():
                    for name, bank in self.start_bank.items():
                        getattr(self, name)[envs] = bank[rows]
                    self.start_idx[envs] = rows
                    self.used_prev[envs] = self.lv_used[envs].sum(1) + self.sw_used[envs].sum(1)
        if self.random_start > 0:
            pick = mask & (self.start_idx == -1) & (torch.rand(self.n, device=self.dev) < self.random_start)
            envs = pick.nonzero().squeeze(1)
            if envs.numel():
                for h in (0, 1):
                    cells = self.rand_cells[h]
                    k = torch.randint(0, cells.shape[0], (envs.numel(),), device=self.dev)
                    self.pos[envs, h] = cells[k]
                self.start_idx[envs] = -2
                if self.random_door > 0:
                    moved = envs[torch.rand(envs.numel(), device=self.dev) < self.random_door]
                    for h in (0, 1):
                        if moved.numel() and self.door0[h, 0] >= 0:
                            cells = self.rand_cells[h]
                            k = torch.randint(0, cells.shape[0], (moved.numel(),), device=self.dev)
                            self.door[moved, h] = cells[k]
                    # a door drawn on its own hero's spot: draw again (twice is plenty; the rare leftover
                    # only means that hero is done as soon as it moves)
                    for _ in range(2):
                        for h in (0, 1):
                            same = (self.door[moved, h] == self.pos[moved, h]).all(-1)
                            if bool(same.any()) and self.door0[h, 0] >= 0:
                                e = moved[same]
                                cells = self.rand_cells[h]
                                self.door[e, h] = cells[torch.randint(0, cells.shape[0], (e.numel(),), device=self.dev)]
        # the start tiles count as visited
        self.visited[mask] = False
        a = self.ar[mask]
        for h in (0, 1):
            self.visited[a, h, self.pos[mask, h, 0], self.pos[mask, h, 1]] = True
        self._update_switches()

    # ---------------------------------------------------------------- queries
    def plat_origin(self):
        """Top-left cell of every platform: two (n, P) tensors."""
        pr = self.pl_base_r + self.pl_off * self.pl_vert
        pc = self.pl_base_c + self.pl_off * (1 - self.pl_vert)
        return pr, pc

    def plat_cells(self):
        """Absolute cells of all platform footprints: two (n, F) tensors."""
        pr, pc = self.plat_origin()
        return pr[:, self.fp_plat] + self.fp_dr, pc[:, self.fp_plat] + self.fp_dc

    def _build_occ(self, boxes: bool = True) -> torch.Tensor:
        """(n, H+2, W+2) bool, padded with walls: walls, platforms (and boxes)."""
        H, W = self.H, self.W
        occ = self.static_pad.unsqueeze(0).repeat(self.n, 1, 1)
        a = self.ar[:, None]
        if self.fp_plat.numel():
            fr, fc = self.plat_cells()
            occ[a, (fr + 1).clamp(0, H + 1), (fc + 1).clamp(0, W + 1)] = True
        if boxes and self.box.shape[1]:
            occ[a, self.box[..., 0] + 1, self.box[..., 1] + 1] = True
        return occ

    def hero_at(self, r, c):
        return (self.alive & (self.pos[..., 0] == r[:, None]) & (self.pos[..., 1] == c[:, None])).any(1)

    def potential(self) -> torch.Tensor:
        phi = torch.zeros(self.n, device=self.dev)
        if self.rw.box_shaping and self.box_target is not None and self.box.shape[1]:
            gap = (self.box - self.box_target[None]).abs().sum(-1).sum(1)  # (n,) cells to go, all boxes
            phi = phi - self.rw.box_shaping * gap.float()
        if not self.rw.shaping:
            return phi
        if self._walk is None:
            self._walk = walk_distances(self.level, self.dev)
        idx_grid, tables = self._walk
        r, c = self.pos[..., 0], self.pos[..., 1]
        d = []
        for h in (0, 1):
            k = idx_grid[h][self.door[:, h, 0].clamp(min=0), self.door[:, h, 1].clamp(min=0)]  # door -> table row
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
        if self.plats:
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
            on_button = self.sw_idx[self.pos[..., 0], self.pos[..., 1]] > 0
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
        if rw.board and self.plats:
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
        info = {
            "won": won,
            "died_pink": ~self.alive[:, 0],
            "died_dude": ~self.alive[:, 1],
            "timeout": timeout,
            "ep_return": self.ep_return.clone(),
            "ep_len": self.t.clone(),
            "ep_gems": self.ep_gems.clone(),
            "start_idx": self.start_idx.clone(),
            "reward": reward,
        }
        if self.auto_reset:
            self.reset(done)
        return shaped, done, info

    def _touch(self, h: int, mask, r, c):
        """Effects of the cell (r, c) that hero h is now in."""
        a = self.ar
        die = mask & self.deadly[h][r, c]
        self.alive[:, h] &= ~die
        mask = mask & ~die
        gem = mask & self.gem[a, r, c] & (self.gem_owner[r, c] == h)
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
        moved_v = (up & up_free) | fall
        r = r - (up & up_free).long() + fall.long()
        self.rise[:, h] = rise
        self.pos[:, h, 0] = r
        # Like the physics version, cell effects are only checked for a hero that is
        # moving or trying to move (standing still on a button does not press it again).
        g1, d1 = self._touch(h, moved_v, r, c)
        act = act & self.alive[:, h] & ~self.at_door[:, h]

        # horizontal
        on_ground = act & ~up & ~fall
        want = act & (dx != 0)
        tc = c + dx
        l = self.lv_idx[r + 1, tc + 1]
        on = self.lv_on[a, l]
        flip = want & on_ground & (l > 0) & (((dx < 0) & on) | ((dx > 0) & ~on))
        self.lv_on[a, l] = on ^ flip
        self.lv_used[a, l] |= flip
        if self.plats:
            self.pl_lever ^= flip[:, None] & self.M_lv[l]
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
        moved = (self.pl_off != 0)[:, self.fp_plat]  # (n, F)
        new = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        for h in (0, 1):
            r, c = self.pos[:, h, 0:1], self.pos[:, h, 1:2]
            under = (fr == r + 1) & (fc == c) & moved & (self.alive[:, h] & ~self.at_door[:, h])[:, None]
            on = torch.zeros(self.n, len(self.plats), dtype=torch.bool, device=self.dev)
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
            n_seen = self.visit_count[h, r, c]
            bonus += new.float() * self.rw.explore / torch.sqrt(1.0 + n_seen / self.rw.explore_scale)
            self.visit_count[h].index_put_((r[new], c[new]), torch.ones_like(r[new], dtype=torch.float),
                                           accumulate=True)
        return bonus

    def _update_switches(self) -> None:
        """Buttons are pressed exactly while a living hero stands on them."""
        a2 = self.ar[:, None]
        on = torch.zeros_like(self.sw_on)
        s = self.sw_idx[self.pos[..., 0], self.pos[..., 1]] * self.alive.long()  # (n, 2), 0 = no button
        on[a2, s] = True
        on[:, 0] = False
        self.sw_on = on
        self.sw_used |= on
        if self.plats:
            held = (on.float() @ self.M_sw) > 0.5
            self.pl_away = self.pl_lever ^ held

    def _boxes_fall(self) -> None:
        a = self.ar
        for k in range(self.box.shape[1]):
            br, bc = self.box[:, k, 0], self.box[:, k, 1]
            fall = ~(self.occ[a, br + 2, bc + 1] | self.hero_at(br + 1, bc))
            d = self.box_dir[:, k]
            sc = (bc + d + 1).clamp(0, self.W + 1)
            # landed after a fall that started at an edge it was pushed over: roll one cell on
            landed = ~fall & self.box_fall[:, k] & (d != 0)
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

        for k, p in enumerate(self.plats):
            sk = step[:, k]
            pr, pc = pr_all[:, k], pc_all[:, k]
            ddr, ddc = (sk, 0) if p.vertical else (0, sk)

            def on_top(er, ec):
                m = torch.zeros_like(sk, dtype=torch.bool)
                for tr, tcol in self.plat_top[k]:
                    m |= (er == pr + tr) & (ec == pc + tcol)
                return m

            ents = []  # (kind, index, row, col, exists, rider, target free)
            for h in (0, 1):
                er, ec = self.pos[:, h, 0], self.pos[:, h, 1]
                ex = self.alive[:, h]
                rider = ex & (self.rise[:, h] == 0) & on_top(er, ec)
                ents.append(("hero", h, er, ec, ex, rider, free(er + ddr, ec + ddc)))
            for b in range(self.box.shape[1]):
                er, ec = self.box[:, b, 0], self.box[:, b, 1]
                rider = on_top(er, ec)
                ents.append(("box", b, er, ec, torch.ones_like(rider), rider, free(er + ddr, ec + ddc)))
            ok = sk != 0
            for (r1, c1), (r0, c0) in self.plat_lead[k]:
                lr = pr + torch.where(sk > 0, r1, r0)
                lc = pc + torch.where(sk > 0, c1, c0)
                ok &= free(lr, lc)
                for _, _, er, ec, ex, rider, tfree in ents:
                    here = ex & (er == lr) & (ec == lc)
                    ok &= ~here | (rider & tfree)
            self.pl_off[:, k] += ok.long() * sk
            for kind, idx, er, ec, ex, rider, tfree in ents:
                carry = ok & rider
                if not p.vertical:
                    carry &= tfree
                nr, nc = er + carry.long() * ddr, ec + carry.long() * ddc
                if kind == "hero":
                    self.pos[:, idx, 0], self.pos[:, idx, 1] = nr, nc
                    self.rode[:, k, idx] |= carry
                else:
                    self.box[:, idx, 0], self.box[:, idx, 1] = nr, nc

    # ------------------------------------------------------------ observation
    def static_obs(self) -> torch.Tensor:
        """(2, len(STATIC_CHANNELS), H, W) float: the parts of the observation
        that never change, from each hero's point of view."""
        H, W = self.H, self.W
        out = torch.zeros(2, len(STATIC_CHANNELS), H, W, device=self.dev)
        rows = torch.arange(H, device=self.dev).float()[:, None].expand(H, W) / (H - 1)
        cols = torch.arange(W, device=self.dev).float()[None, :].expand(H, W) / (W - 1)
        for h in (0, 1):
            out[h, 0] = self.solid_static.float()
            out[h, 1] = self.deadly[h].float()
            out[h, 2] = self.safe_fire[h].float()
            out[h, 3] = rows
            out[h, 4] = cols
        return out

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
        maps[:, 0, 2] = gem * self.own[0]
        maps[:, 0, 3] = gem * self.own[1]
        maps[:, 1, 2] = gem * self.own[1]
        maps[:, 1, 3] = gem * self.own[0]
        if self.lv_on.shape[1] > 1:
            v = torch.where(self.lv_on, 255, 128).to(u8)
            v[:, 0] = 0
            maps[:, :, 4] = v[:, self.lv_idx[1:-1, 1:-1]][:, None]
        if self.sw_on.shape[1] > 1:
            v = torch.where(self.sw_on, 255, 64).to(u8)
            v[:, 0] = 0
            maps[:, :, 5] = v[:, self.sw_idx][:, None]
        if self.fp_plat.numel():
            fr, fc = self.plat_cells()
            pm = torch.zeros(N, H + 2, W + 2, dtype=u8, device=self.dev)
            am = torch.zeros_like(pm)
            rr, cc = (fr + 1).clamp(0, H + 1), (fc + 1).clamp(0, W + 1)
            pm[a2, rr, cc] = 255
            am[a2, rr, cc] = self.pl_away[:, self.fp_plat].to(u8) * 255
            maps[:, :, 6] = pm[:, None, 1:-1, 1:-1]
            maps[:, :, 7] = am[:, None, 1:-1, 1:-1]
        if self.box.shape[1]:
            bm = torch.zeros(N, H, W, dtype=u8, device=self.dev)
            bm[a2, self.box[..., 0], self.box[..., 1]] = 255
            maps[:, :, 8] = bm[:, None]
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
        if not self.level.crystals:
            return out
        U, D, S = LOOK_UP, LOOK_DOWN, LOOK_SIDE
        pad = max(U, D, S) + 1
        grid = torch.zeros(N, 2, H + 2 * pad, W + 2 * pad, device=self.dev)
        for h in (0, 1):
            grid[:, h, pad:pad + H, pad:pad + W] = (self.gem & (self.gem_owner == h)).float()
        dr = torch.arange(-U, D + 1, device=self.dev)
        dc = torch.arange(-S, S + 1, device=self.dev)
        rows = (self.pos[..., 0:1] + pad + dr)[..., :, None]
        cols = (self.pos[..., 1:2] + pad + dc)[..., None, :]
        a = self.ar[:, None, None, None]
        hh = torch.arange(2, device=self.dev)[None, :, None, None]
        out[..., :LOOK_CELLS] = grid[a, hh, rows, cols].reshape(N, 2, -1)
        cr = torch.tensor([r for r, _, _ in self.level.crystals], device=self.dev)
        cc = torch.tensor([c for _, c, _ in self.level.crystals], device=self.dev)
        co = torch.tensor([o for _, _, o in self.level.crystals], device=self.dev)
        left = self.gem[:, cr, cc]  # (n, gems)
        for h in (0, 1):
            mine = left & (co == h)
            d_r = (cr[None] - self.pos[:, h, 0:1]).float()
            d_c = (cc[None] - self.pos[:, h, 1:2]).float()
            dist = torch.where(mine, d_r.abs() + d_c.abs(), torch.full_like(d_r, 1e9))
            k = dist.argmin(1)
            has = mine.any(1)
            out[:, h, LOOK_CELLS] = torch.where(has, d_r[self.ar, k] / (H - 1), torch.zeros_like(has, dtype=torch.float))
            out[:, h, LOOK_CELLS + 1] = torch.where(has, d_c[self.ar, k] / (W - 1), torch.zeros_like(has, dtype=torch.float))
            total = (co == h).sum()
            out[:, h, LOOK_CELLS + 2] = mine.sum(1).float() / total if int(total) else 0.0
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
            grids[:, h, 1, inner[0], inner[1]] = self.deadly[h].float()
            ok = self.door[:, h, 0] >= 0
            grids[self.ar[ok], h, 2, pad + self.door[ok, h, 0], pad + self.door[ok, h, 1]] = 1.0
        grids[:, :, 3, inner[0], inner[1]] = (self.sw_idx > 0).float()
        grids[:, :, 4, inner[0], inner[1]] = (self.lv_idx[1:-1, 1:-1] > 0).float()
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
        """Plain-Python state of env i (for drawing)."""
        fr, fc = self.plat_cells() if self.fp_plat.numel() else (None, None)
        cells = []
        if fr is not None:
            flat = list(zip(self.fp_plat.tolist(), fr[i].tolist(), fc[i].tolist()))
            cells = [[(r, c) for k2, r, c in flat if k2 == k] for k in range(len(self.plats))]
        gems = [(r, c, int(self.gem_owner[r, c])) for r, c in self.gem[i].nonzero().tolist()]
        return {
            "pos": self.pos[i].tolist(),
            "rise": self.rise[i].tolist(),
            "alive": self.alive[i].tolist(),
            "at_door": self.at_door[i].tolist(),
            "gems": gems,
            "lv_on": self.lv_on[i, 1:].tolist(),
            "sw_on": self.sw_on[i, 1:].tolist(),
            "plat_cells": cells,
            "pl_away": self.pl_away[i].tolist(),
            "box": self.box[i].tolist(),
            "t": int(self.t[i]),
        }
