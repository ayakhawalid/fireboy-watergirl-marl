"""Live training window: watch the agents while training runs.

Views (M switches between them during training):
  swarm   all training duos at once in ONE full-size level: every dot is one
          hero in one of the parallel training games (default)
  mosaic  many training games side by side as tiny levels
  demo    one separate game played by the latest policy at real game speed
Right: training curves and numbers.

During training the window runs in its own process (LiveProcess), so drawing
never waits for training. Training sends one small frame per game step; the
window plays the frames back at an even pace (a few seconds behind), so the
duos keep moving smoothly even while the network is learning between rollouts.

Keys:
  M      next view (swarm -> mosaic -> demo)
  T      one training game in full detail
  1-5    demo speed (4, 8 = real game speed, 16, 32, unlimited steps/s)
  G      demo uses greedy actions (most likely action) / sampled actions
  - / =  mosaic: smaller / bigger tiles
  Space  pause / resume training
  S      save a checkpoint now
  Esc    stop training (saves a checkpoint first)
"""

from __future__ import annotations

import collections
import math
import multiprocessing as mp
import queue
import random
import time
from dataclasses import asdict

import pygame
import torch

from fbwg.grid import GridGame, GridLevel
from fbwg.gridrender import BOX, FIRE, FLOOR, GEM, HERO, PLATFORM, GridRenderer

PANEL_W = 460
BG = (14, 14, 20)
WHITE = (235, 235, 235)
GREY = (140, 140, 150)
GREEN = (120, 230, 140)
RED = (255, 120, 120)
PINK = (255, 105, 180)
BLUE = (70, 170, 255)
YELLOW = (255, 220, 120)
SPEEDS = {pygame.K_1: 4, pygame.K_2: 8, pygame.K_3: 16, pygame.K_4: 32, pygame.K_5: 10_000}
VIEWS = ["swarm", "mosaic", "demo"]
MOSAIC_MAX = 400  # most games the mosaic can show (tile size 1)


class LiveView:
    def __init__(self, level: GridLevel, policy, device, max_steps: int, title: str, has_train: bool = False,
                 cell: int = 22):
        pygame.init()
        pygame.display.set_caption(title)
        self.policy = policy
        self.dev = device
        self.renderer = GridRenderer(level, cell)
        self.cell = cell
        mw, mh = self.renderer.size
        self.map_size = (mw, mh)
        self.screen = pygame.display.set_mode((mw + PANEL_W, max(mh + 70, 600)))
        self.font = pygame.font.Font(None, 22)
        self.big = pygame.font.Font(None, 30)
        self.demo = GridGame(level, 1, device, max_steps=max_steps, auto_reset=False)
        self.has_train = has_train
        self.title = title
        self.view = "swarm" if has_train else "demo"
        self.show_env0 = False
        self.sps = 8
        self.greedy = False
        self.mosaic_cell = 2
        self._thumb_cache: dict[int, pygame.Surface] = {}
        self._jitter: list[tuple[int, int]] = []
        self.paused = False
        self.stop = False
        self.save_now = False
        self.last_step = time.perf_counter()
        self.last_draw = 0.0
        self.hold_until = 0.0
        self.demo_result = ""
        self.demo_return = 0.0
        self.demo_episodes: list[str] = []
        self.history: list[dict] = []
        self.status: dict = {}
        # smooth playback of training frames
        self.frames: collections.deque = collections.deque()
        self.frame: dict | None = None
        self.frame_interval = 0.1
        self.frames_since_iter = 0
        self.last_iter_time: float | None = None
        self.last_frame_time = time.perf_counter()

    # ------------------------------------------------------------------ api
    def add_iteration(self, stats: dict) -> None:
        self.history.append(stats)
        self.status = stats
        now = time.perf_counter()
        if self.last_iter_time is not None and self.frames_since_iter:
            period = now - self.last_iter_time
            target = period / self.frames_since_iter
            self.frame_interval = 0.7 * self.frame_interval + 0.3 * target
        self.last_iter_time = now
        self.frames_since_iter = 0

    def add_frame(self, frame: dict) -> None:
        self.frames.append(frame)
        self.frames_since_iter += 1

    def tick(self) -> None:
        """Handles keys, advances the demo game and the frame playback, redraws
        at most 30 times per second."""
        try:
            events = pygame.event.get()
        except (SystemError, KeyError):  # pygame bug on some controller (dis)connect events
            events = []
        for ev in events:
            if ev.type == pygame.QUIT:
                self.stop = True
            elif ev.type == pygame.KEYDOWN:
                self._key(ev.key)
        now = time.perf_counter()
        self._advance_demo(now)
        self._advance_frames(now)
        if now - self.last_draw >= 1 / 30:
            self.last_draw = now
            self.draw()
            pygame.display.flip()

    def _key(self, key) -> None:
        if key == pygame.K_ESCAPE:
            self.stop = True
        elif key in SPEEDS:
            self.sps = SPEEDS[key]
        elif key == pygame.K_g:
            self.greedy = not self.greedy
        elif key == pygame.K_m and self.has_train:
            self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
            self.show_env0 = False
        elif key == pygame.K_t and self.has_train:
            self.show_env0 = not self.show_env0
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.mosaic_cell = max(1, self.mosaic_cell - 1)
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.mosaic_cell = min(8, self.mosaic_cell + 1)
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_s:
            self.save_now = True

    def _advance_frames(self, now: float) -> None:
        # keep at most ~3 rollouts of delay: if frames pile up, play faster
        backlog = len(self.frames)
        speedup = 1.0 + max(0, backlog - 64) / 32
        if self.frames and now - self.last_frame_time >= self.frame_interval / speedup:
            self.frame = self.frames.popleft()
            self.last_frame_time = now
        elif not self.frames:
            self.last_frame_time = now

    # ---------------------------------------------------------------- demo
    def _advance_demo(self, now: float) -> None:
        if self.view != "demo":
            self.last_step = now
            return
        if now >= self.hold_until:
            if self.demo_result:
                self.demo.reset()
                self.demo_result, self.demo_return = "", 0.0
            n = 0
            while now - self.last_step >= 1.0 / self.sps and n < 64 and not self.demo_result:
                self.last_step += 1.0 / self.sps
                self._demo_step()
                n += 1
            if now - self.last_step > 1.0:
                self.last_step = now
        else:
            self.last_step = now

    @torch.no_grad()
    def _demo_step(self) -> None:
        maps, vec = self.demo.obs()
        a, _, _ = self.policy.act_env(maps, vec, greedy=self.greedy)
        _, done, info = self.demo.step(a)
        self.demo_return += float(info["reward"][0])
        if bool(done[0]):
            if bool(info["won"][0]):
                self.demo_result = "WON"
            elif bool(info["died_pink"][0]):
                self.demo_result = "Pink died"
            elif bool(info["died_dude"][0]):
                self.demo_result = "Dude died"
            else:
                self.demo_result = "time up"
            self.demo_episodes.append(self.demo_result)
            self.hold_until = time.perf_counter() + 1.2

    # ------------------------------------------------------------- drawing
    def draw(self) -> None:
        s = self.screen
        s.fill(BG)
        mw, mh = self.map_size
        f = self.frame
        if self.has_train and f is None and self.view != "demo":
            s.blit(self.big.render("waiting for the first training steps...", True, GREY), (20, 20))
        elif self.has_train and self.show_env0 and f is not None:
            self.renderer.draw(s, f["snap0"])
            self._caption("ONE TRAINING GAME (game 0 of the batch)   T: back", f"step {f['snap0']['t']}")
        elif self.view == "swarm" and f is not None:
            self._draw_swarm(f)
            self._caption(f"SWARM: all {f['n']} training duos at once, in one level   (M: next view)",
                          "each dot is one hero in one training game; white ring = reached its door")
        elif self.view == "mosaic" and f is not None:
            n = self._draw_mosaic(f)
            self._caption(f"MOSAIC: {n} of {f['n']} training games side by side   (- / = tile size, M: next view)",
                          "pink/blue = heroes, white ring = reached its door")
        else:
            snap = self.demo.snapshot(0)
            self.renderer.draw(s, snap)
            speed = "unlimited" if self.sps > 1000 else f"{self.sps} steps/s"
            line = f"step {snap['t']}   return {self.demo_return:+.2f}"
            if self.demo_result:
                line += f"   -> {self.demo_result}"
            self._caption(f"DEMO: latest policy, {'greedy' if self.greedy else 'sampled'} actions, {speed}", line)
            recent = self.demo_episodes[-20:]
            if recent:
                s.blit(self.font.render(f"last {len(recent)} demo games: {recent.count('WON')} won", True, GREY),
                       (8, mh + 50))
        self._draw_panel(mw)

    def _caption(self, title: str, line: str) -> None:
        mh = self.map_size[1]
        self.screen.blit(self.font.render(title, True, YELLOW), (8, mh + 8))
        self.screen.blit(self.font.render(line, True, GREY), (8, mh + 30))

    def _draw_swarm(self, f: dict) -> None:
        """One full-size level (platforms, boxes and gems of game 0) with the
        heroes of every training game drawn on top as see-through dots."""
        s = self.screen
        self.renderer.draw(s, {**f["snap0"], "pos": [[-5, -5], [-5, -5]]})  # level only, no game-0 heroes
        pos, door = f["pos"], f["door"]
        n = len(pos)
        if len(self._jitter) < n:
            rng = random.Random(0)
            k = int(self.cell * 0.32)
            self._jitter = [(rng.randint(-k, k), rng.randint(-k, k)) for _ in range(n)]
        overlay = pygame.Surface(self.map_size, pygame.SRCALPHA)
        cell = self.cell
        cols = [(*HERO[0], 120), (*HERO[1], 120)]
        for i in range(n):
            jx, jy = self._jitter[i]
            for h in (0, 1):
                r, c = pos[i][h]
                if r < 0:
                    continue
                center = (c * cell + cell // 2 + jx, r * cell + cell // 2 + jy)
                pygame.draw.circle(overlay, cols[h], center, 3)
                if door[i][h]:
                    pygame.draw.circle(overlay, (255, 255, 255, 200), center, 4, 1)
        s.blit(overlay, (0, 0))

    def _thumb(self, cell: int) -> pygame.Surface:
        """The level's walls, fires and doors at `cell` pixels per tile (cached)."""
        if cell not in self._thumb_cache:
            lv = self.renderer.level
            surf = pygame.Surface((lv.cols * cell, lv.rows * cell))
            surf.fill((24, 24, 34))
            for r in range(lv.rows):
                for c in range(lv.cols):
                    if lv.solid[r][c]:
                        surf.fill(FLOOR, (c * cell, r * cell, cell, cell))
                    elif lv.fire[r][c]:
                        surf.fill(FIRE[lv.fire[r][c]], (c * cell, r * cell, cell, cell))
            for h, (r, c) in enumerate(lv.doors):
                if r >= 0:
                    surf.fill(HERO[h], (c * cell, r * cell, cell, cell))
            self._thumb_cache[cell] = surf
        return self._thumb_cache[cell]

    def _draw_mosaic(self, d: dict) -> int:
        s = self.screen
        lv = self.renderer.level
        mw, mh = self.map_size
        cell = self.mosaic_cell
        thumb = self._thumb(cell)
        tw, th = thumb.get_size()
        gap = 2
        cols, rows = max(1, mw // (tw + gap)), max(1, mh // (th + gap))
        k = min(len(d["box"]), cols * rows)
        hs = max(2, cell)
        origin = [((i % cols) * (tw + gap), (i // cols) * (th + gap)) for i in range(k)]
        for i in range(k):
            x0, y0 = origin[i]
            s.blit(thumb, (x0, y0))
            for r, c in d["plats"][i]:
                if 0 <= r < lv.rows and 0 <= c < lv.cols:
                    s.fill(PLATFORM, (x0 + c * cell, y0 + r * cell, cell, cell))
            for r, c in d["box"][i]:
                s.fill(BOX, (x0 + c * cell, y0 + r * cell, cell, cell))
        owner = d["owner"]
        for i, r, c in d["gems"]:
            if i < k:
                x0, y0 = origin[i]
                s.fill(GEM[owner[r][c]], (x0 + c * cell, y0 + r * cell, cell, cell))
        for i in range(k):
            x0, y0 = origin[i]
            for h in (0, 1):
                r, c = d["pos"][i][h]
                rect = (x0 + c * cell + (cell - hs) // 2, y0 + r * cell + (cell - hs) // 2, hs, hs)
                s.fill(HERO[h], rect)
                if d["door"][i][h]:
                    pygame.draw.rect(s, WHITE, rect, 1)
        return k

    def _draw_panel(self, x0: int) -> None:
        s = self.screen
        st = self.status
        y = 10
        s.blit(self.big.render(self.title, True, WHITE), (x0 + 12, y))
        y += 32
        if self.paused:
            s.blit(self.big.render("TRAINING PAUSED (Space)", True, RED), (x0 + 12, y))
            y += 28

        def fmt(key, f="{:.2f}", default="-"):
            v = st.get(key)
            return default if v is None or (isinstance(v, float) and math.isnan(v)) else f.format(v)

        lines = [
            (f"iteration {fmt('iter', '{}')}    env steps {fmt('env_steps', '{:,}')}", WHITE),
            (f"speed {fmt('sps', '{:,.0f}')} env steps/s    time {fmt('elapsed', '{:.0f}')} s", GREY),
            (f"episodes {fmt('episodes_total', '{:,}')}  (this update: {fmt('episodes', '{}')})", GREY),
            (f"win rate {fmt('win_rate', '{:.1%}')}  (from the real start {fmt('win_rate_full', '{:.1%}')})", GREEN),
            (f"curriculum {fmt('curriculum', '{:.0%}')} of the solution    return {fmt('mean_return')}    "
             f"length {fmt('mean_len', '{:.0f}')}", YELLOW),
            (f"Pink died {fmt('pink_death_rate', '{:.0%}')}   Dude died {fmt('dude_death_rate', '{:.0%}')}   "
             f"time up {fmt('timeout_rate', '{:.0%}')}", WHITE),
            (f"gems/episode {fmt('mean_gems', '{:.2f}')}   entropy {fmt('entropy')}", GREY),
            (f"policy loss {fmt('pg_loss', '{:.3f}')}  value loss {fmt('v_loss', '{:.3f}')}  kl {fmt('approx_kl', '{:.4f}')}",
             GREY),
        ]
        for text, col in lines:
            s.blit(self.font.render(text, True, col), (x0 + 12, y))
            y += 21
        y += 8
        h = 86
        self._chart(x0 + 12, y, PANEL_W - 24, h, [("win_rate", GREEN, "win rate"),
                                                  ("win_rate_full", WHITE, "from real start"),
                                                  ("curriculum", YELLOW, "curriculum")], 0.0, 1.0)
        y += h + 26
        self._chart(x0 + 12, y, PANEL_W - 24, h, [("mean_return", YELLOW, "return")])
        y += h + 26
        self._chart(x0 + 12, y, PANEL_W - 24, h,
                    [("pink_death_rate", PINK, "Pink died"), ("dude_death_rate", BLUE, "Dude died"),
                     ("timeout_rate", GREY, "time up")], 0.0, 1.0)
        y += h + 26
        keys = "M view  T one game  1-5 speed  G greedy  Space pause  S save  Esc stop"
        s.blit(self.font.render(keys, True, GREY), (x0 + 12, min(y, s.get_height() - 22)))

    def _chart(self, x, y, w, h, series, lo=None, hi=None) -> None:
        s = self.screen
        pygame.draw.rect(s, (30, 30, 42), (x, y, w, h))
        lx = x + 4
        for key, col, name in series:
            img = self.font.render(name, True, col)
            s.blit(img, (lx, y + h + 3))
            lx += img.get_width() + 14
        pts = [(st.get("env_steps", 0), st.get(key)) for st in self.history for key, *_ in series]
        vals = [v for _, v in pts if v is not None and not math.isnan(v)]
        if not vals:
            return
        lo = min(vals) if lo is None else lo
        hi = max(vals) if hi is None else hi
        if hi - lo < 1e-9:
            hi = lo + 1.0
        xmax = max(1, self.history[-1].get("env_steps", 1))
        s.blit(self.font.render(f"{hi:.2f}", True, GREY), (x + w - 44, y + 2))
        s.blit(self.font.render(f"{lo:.2f}", True, GREY), (x + w - 44, y + h - 16))
        for key, col, _ in series:
            line = []
            for st in self.history:
                v = st.get(key)
                if v is None or math.isnan(v):
                    continue
                px = x + int(w * st.get("env_steps", 0) / xmax)
                py = y + h - int(h * (v - lo) / (hi - lo))
                line.append((px, max(y, min(y + h, py))))
            if len(line) >= 2:
                pygame.draw.lines(s, col, False, line, 2)
            elif line:
                pygame.draw.circle(s, col, line[0], 2)


# ---------------------------------------------------------------------------- separate process


def frame_from_env(env: GridGame, k: int = MOSAIC_MAX) -> dict:
    """Small, picklable snapshot of the training games for one frame: hero
    positions of all games of the lesson (swarm; rehearsed lessons are not shown), details of the
    first k games (mosaic) and the full state of game 0."""
    n0 = env.counts[0]  # the lesson's own games come first
    lv = env.level
    k = min(k, n0)
    if lv.platforms:
        fr, fc = env.plat_cells()
        F0 = int(env.fp_valid[0].sum())
        plats = [list(zip(a, b)) for a, b in zip(fr[:k, :F0].tolist(), fc[:k, :F0].tolist())]
    else:
        plats = [[] for _ in range(k)]
    return {
        "n": n0,
        "pos": env.pos[:n0].tolist(),
        "door": env.at_door[:n0].tolist(),
        "box": env.box[:k, :len(lv.boxes)].tolist(),
        "plats": plats,
        "gems": env.gem[:k].nonzero().tolist(),
        "owner": env.gem_owner.tolist(),
        "snap0": env.snapshot(0),
    }


def _viewer_process(cfg_dict, level, max_steps, title, q, flags) -> None:
    """Runs in its own process: owns the window and a CPU copy of the policy."""
    torch.set_num_threads(1)
    from .ppo import PPOConfig, build  # imported here to avoid a circular import

    cfg = PPOConfig(**cfg_dict)
    _, _, policy = build(cfg, torch.device("cpu"), 1)
    policy.eval()
    view = LiveView(level, policy, torch.device("cpu"), max_steps, title, has_train=True)
    while True:
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "frame":
                    view.add_frame(payload)
                elif kind == "weights":
                    policy.load_state_dict(payload)
                elif kind == "stats":
                    view.add_iteration(payload)
                elif kind == "quit":
                    pygame.quit()
                    return
        except queue.Empty:
            pass
        view.tick()
        flags[0] = int(view.paused)
        flags[1] = int(view.stop)
        if view.save_now:
            flags[2] = 1
            view.save_now = False
        if view.stop:
            pygame.quit()
            return
        time.sleep(0.004)


class LiveProcess:
    """The training loop's handle on the window, which runs in another process.
    step_done() sends one frame per game step; everything else is cheap."""

    def __init__(self, cfg, level: GridLevel, max_steps: int, title: str, env: GridGame, policy):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        self.flags = ctx.Array("b", 3)  # paused, stop, save requested
        self.proc = ctx.Process(target=_viewer_process,
                                args=(asdict(cfg), level, max_steps, title, self.q, self.flags), daemon=True)
        self.proc.start()
        self.env, self.policy = env, policy
        self.send_weights()

    @property
    def paused(self) -> bool:
        return bool(self.flags[0]) and self.proc.is_alive()

    @property
    def stop(self) -> bool:
        # Only an explicit stop (Esc / closing the window sets the flag). A window process that
        # crashed (pygame errors from game controllers) must not end a training run early.
        return bool(self.flags[1])

    @property
    def save_now(self) -> bool:
        return bool(self.flags[2])

    @save_now.setter
    def save_now(self, value: bool) -> None:
        self.flags[2] = int(value)

    def tick(self) -> None:
        """Nothing to do: the window process draws on its own."""

    def step_done(self) -> None:
        if self.proc.is_alive():
            self.q.put(("frame", frame_from_env(self.env)))

    def add_iteration(self, stats: dict) -> None:
        if self.proc.is_alive():
            self.q.put(("stats", stats))
            self.send_weights()

    def send_weights(self) -> None:
        if self.proc.is_alive():
            self.q.put(("weights", {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}))

    def close(self) -> None:
        if self.proc.is_alive():
            self.q.put(("quit", None))
            self.proc.join(timeout=5)
