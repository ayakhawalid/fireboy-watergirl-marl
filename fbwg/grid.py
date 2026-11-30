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
STATIC_CHANNELS = ["solid", "deadly fire", "safe fire", "my door", "partner door", "row", "col"]
DYN_CHANNELS = ["me", "partner", "my gems", "partner gems", "levers", "switches", "platforms",
                "platform away", "boxes"]
VEC_FEATURES = ["my rise", "partner rise", "me at door", "partner at door", "time", "is pink", "is dude"]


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
    step: float = -0.001
    shaping: float = 0.05  # potential = -shaping * (path distance of both heroes to their doors)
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
        self.door = t(L.doors)  # (2, 2)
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
        self.box = z(N, len(L.boxes), 2)
        self.box_dir = z(N, len(L.boxes))  # -1 / +1: direction it was last pushed, 0: none
        self.box_fall = z(N, len(L.boxes), dt=torch.bool)  # fell during the last step
        self.t = z(N)
        self.ep_return = z(N, dt=torch.float32)  # without shaping
        self.ep_gems = z(N)
        self.used_prev = z(N)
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
        if self.box.shape[1]:
            self.box[mask] = self.bx0
            self.box_dir[mask] = 0
            self.box_fall[mask] = False
        self.t[mask] = 0
        self.ep_return[mask] = 0
        self.ep_gems[mask] = 0
        self.used_prev[mask] = 0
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
        r, c = self.pos[..., 0], self.pos[..., 1]
        d = torch.stack([self.dist[h][r[:, h], c[:, h]] for h in (0, 1)], 1)
        d = torch.where(self.at_door, torch.zeros_like(d), d)
        return -self.rw.shaping * d.sum(1)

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

        self._update_switches()
        if self.plats:
            self._move_platforms()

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
        )
        self.used_prev = used
        self.ep_return += reward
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
        door = mask & ~self.at_door[:, h] & (r == self.door[h, 0]) & (c == self.door[h, 1])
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
            for ch, who in ((3, h), (4, 1 - h)):
                r, c = self.door[who].tolist()
                if r >= 0:
                    out[h, ch, r, c] = 1.0
            out[h, 5] = rows
            out[h, 6] = cols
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
        vec = torch.zeros(N, 2, len(VEC_FEATURES), device=self.dev)
        rise = self.rise.float() / JUMP_ROWS
        vec[..., 0] = rise
        vec[..., 1] = rise[:, self.swap]
        vec[..., 2] = self.at_door.float()
        vec[..., 3] = self.at_door[:, self.swap].float()
        vec[..., 4] = (self.t.float() / self.max_steps)[:, None]
        vec[:, 0, 5] = 1.0
        vec[:, 1, 6] = 1.0
        return maps, vec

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
