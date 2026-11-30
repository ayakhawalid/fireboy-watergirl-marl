"""Live training window: watch the current policy play while training runs.

Left: a demo game played by the latest policy at a watchable speed (it gets
the new weights after every PPO update). Right: training curves and numbers.

Keys:
  1-5    demo speed (4, 8 = real game speed, 16, 32, unlimited steps/s)
  G      demo uses greedy actions (most likely action) / sampled actions
  T      show a training env instead of the demo (very fast)
  Space  pause / resume training (the demo keeps playing)
  S      save a checkpoint now
  Esc    stop training (saves a checkpoint first)
"""

from __future__ import annotations

import math
import time

import pygame
import torch

from fbwg.grid import GridGame, GridLevel
from fbwg.gridrender import GridRenderer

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


class LiveView:
    def __init__(self, level: GridLevel, policy, device, max_steps: int, title: str, train_env: GridGame | None = None,
                 cell: int = 22):
        pygame.init()
        pygame.display.set_caption(title)
        self.policy = policy
        self.dev = device
        self.renderer = GridRenderer(level, cell)
        mw, mh = self.renderer.size
        self.map_size = (mw, mh)
        self.screen = pygame.display.set_mode((mw + PANEL_W, max(mh + 70, 600)))
        self.font = pygame.font.Font(None, 22)
        self.big = pygame.font.Font(None, 30)
        self.demo = GridGame(level, 1, device, max_steps=max_steps, auto_reset=False)
        self.train_env = train_env
        self.title = title
        self.sps = 8
        self.greedy = False
        self.show_train = False
        self.paused = False
        self.stop = False
        self.save_now = False
        self.last_step = time.perf_counter()
        self.last_draw = 0.0
        self.hold_until = 0.0
        self.demo_result = ""
        self.demo_return = 0.0
        self.demo_episodes = []  # results of finished demo games
        self.history: list[dict] = []
        self.status: dict = {}

    # ------------------------------------------------------------------ api
    def add_iteration(self, stats: dict) -> None:
        self.history.append(stats)
        self.status = stats

    def tick(self) -> None:
        """Call often from the training loop: handles keys, advances the demo
        game when it is time, redraws at most 30 times per second."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.stop = True
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    self.stop = True
                elif ev.key in SPEEDS:
                    self.sps = SPEEDS[ev.key]
                elif ev.key == pygame.K_g:
                    self.greedy = not self.greedy
                elif ev.key == pygame.K_t and self.train_env is not None:
                    self.show_train = not self.show_train
                elif ev.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif ev.key == pygame.K_s:
                    self.save_now = True
        now = time.perf_counter()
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
        if now - self.last_draw >= 1 / 30:
            self.last_draw = now
            self.draw()
            pygame.display.flip()

    # ---------------------------------------------------------------- demo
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
        if self.show_train and self.train_env is not None:
            snap = self.train_env.snapshot(0)
            label = "TRAINING ENV 0 (full speed)"
        else:
            snap = self.demo.snapshot(0)
            speed = "unlimited" if self.sps > 1000 else f"{self.sps} steps/s"
            label = f"DEMO: latest policy, {'greedy' if self.greedy else 'sampled'} actions, {speed}"
        self.renderer.draw(s, snap)
        s.blit(self.font.render(label, True, YELLOW), (8, mh + 8))
        line = f"step {snap['t']}"
        if not self.show_train:
            line += f"   return {self.demo_return:+.2f}"
            if self.demo_result:
                line += f"   -> {self.demo_result}"
        s.blit(self.font.render(line, True, WHITE), (8, mh + 30))
        recent = self.demo_episodes[-20:]
        if recent:
            s.blit(self.font.render(f"last {len(recent)} demo games: {recent.count('WON')} won", True, GREY),
                   (8, mh + 50))
        self._draw_panel(mw)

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
            (f"win rate {fmt('win_rate', '{:.1%}')}    return {fmt('mean_return')}    length {fmt('mean_len', '{:.0f}')}",
             GREEN),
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
        self._chart(x0 + 12, y, PANEL_W - 24, h, [("win_rate", GREEN, "win rate")], 0.0, 1.0)
        y += h + 26
        self._chart(x0 + 12, y, PANEL_W - 24, h, [("mean_return", YELLOW, "return")])
        y += h + 26
        self._chart(x0 + 12, y, PANEL_W - 24, h,
                    [("pink_death_rate", PINK, "Pink died"), ("dude_death_rate", BLUE, "Dude died"),
                     ("timeout_rate", GREY, "time up")], 0.0, 1.0)
        y += h + 26
        keys = "1-5 speed  G greedy  T train env  Space pause  S save  Esc stop"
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
