"""Showcase: ONE window, ONE brain, every lesson and level one after the other.

The brain plays each level a few times, then the window moves on by itself to
the next level (and starts again from the top after the last one). Nothing has
to be closed or reopened.

Run from the project folder:
    python tools/showcase.py CHECKPOINT [--games 2] [--greedy] [--sps 12] [--levels a.txt,b.txt]

Keys:
  Right / N   next level now          Left / P   previous level
  R           replay this level       G          greedy / sampled actions
  1-5         speed (4, 8, 12, 24, 60 steps/s)
  Space       pause                   Esc        quit
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pygame
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fbwg.grid import GridGame  # noqa: E402
from fbwg.gridrender import GridRenderer  # noqa: E402
from marl.ppo import load_policy  # noqa: E402

ORDER = [  # (file, short title) in the order the brain learned them
    ("tut0a_doors_middle", "0a  doors in the middle"), ("tut0b_two_floors", "0b  two floors"),
    ("tut1_walk", "1  walk to the doors"), ("tut2_jumps", "2  jumps"), ("tut3_fires", "3  fires"),
    ("tut4_button", "4  button"), ("tut5_lever", "5  lever"), ("tut6a0_walk_on", "6a0  walk onto a platform"),
    ("tut6a_board", "6a  board the platform"), ("tut6b_hold", "6b  hold the button"),
    ("tut6_elevator", "6  elevator (teamwork)"), ("tutg1_gems_path", "G1  gems on the path"),
    ("tutg2_gems_jump", "G2  gems up high"), ("tutg3a_gem_one_back", "G3a  gem one step back"),
    ("tutg3b_gem_three_back", "G3b  gem three steps back"), ("tutg3_gems_behind", "G3  gems behind"),
    ("tutg4_gems_fire", "G4  gems and fire"), ("tutz1_two_floors_zigzag", "F2  two floors, right"),
    ("tutf2_zigzag_left", "F2L  two floors, left"), ("tutz2_three_floors_zigzag", "F3  three floors, zigzag"),
    ("tutf3_zigzag_left", "F3L  three floors, zigzag left"), ("tutf3_same_side", "F3S  three floors, same side"),
    ("tutf3_same_side_left", "F3SL  same side, left"), ("tutd2_down", "D2  going down"),
    ("tutd2_down_left", "D2L  going down, left"), ("tutd3_down", "D3  down three floors"),
    ("tutd3_down_left", "D3L  down three floors, left"), ("tutf4_mixed", "F4M  four floors, mixed"),
    ("tutf4_mixed_left", "F4ML  four floors, mixed left"), ("tutz_zigzag_tower", "F4  four-floor zigzag tower"),
    ("tutf4_zigzag_left", "F4L  zigzag tower, left (passed 12-07)"), ("tutb0_push_tunnel", "B0  push the box (tunnel)"),
    ("tutb1_box_step", "B1  box as a step"), ("tutb2_box_drop", "B2  drop the box"),
    ("tuth00_on_the_step", "H00  climb the hole (start on step)"), ("tuth0_hole_drill", "H0  hole climb drill"),
    ("tuth1_hole_climb", "H1  push box, climb the hole"), ("tutb3_box_to_hole", "B3  box to the hole (NOT trained)"),
    ("01", "LEVEL 1  (NOT beaten yet)"), ("02", "LEVEL 2  (NOT trained)"),
]
SPEEDS = {pygame.K_1: 4, pygame.K_2: 8, pygame.K_3: 12, pygame.K_4: 24, pygame.K_5: 60}
BG, GREY, WHITE = (14, 14, 20), (140, 140, 150), (230, 230, 235)
YELLOW, GREEN, RED = (255, 220, 120), (120, 230, 140), (255, 120, 120)
MAP_W, MAP_H, LIST_W = 1000, 640, 330


class Showcase:
    def __init__(self, ck: str, levels: list[tuple[str, str]], games: int, greedy: bool, sps: int, device: str):
        pygame.init()
        pygame.display.set_caption(f"Showcase - one brain: {ck}")
        self.ck, self.levels, self.games, self.greedy, self.sps = ck, levels, games, greedy, sps
        self.dev = torch.device(device)
        self.screen = pygame.display.set_mode((MAP_W + LIST_W, MAP_H + 90))
        self.font = pygame.font.Font(None, 22)
        self.small = pygame.font.Font(None, 19)
        self.big = pygame.font.Font(None, 32)
        self.results: dict[int, list[str]] = {i: [] for i in range(len(levels))}
        self.paused = False
        self.quit = False
        self.load(0)

    # ------------------------------------------------------------ levels
    def load(self, idx: int) -> None:
        self.idx = idx % len(self.levels)
        name, title = self.levels[self.idx]
        self.screen.fill(BG)
        self.screen.blit(self.big.render(f"loading {title} ...", True, YELLOW), (20, 20))
        pygame.display.flip()
        cfg, level, policy = load_policy(self.ck, str(self.dev), name + ".txt")
        self.policy, self.level = policy, level
        cell = max(8, min(MAP_W // level.cols, MAP_H // level.rows, 40))
        self.renderer = GridRenderer(level, cell)
        self.game = GridGame(level, 1, self.dev, max_steps=cfg.max_steps, auto_reset=False)
        self.results[self.idx] = []
        self.played = 0
        self.outcome = ""
        self.hold_until = 0.0
        self.last_step = time.perf_counter()

    # -------------------------------------------------------------- loop
    @torch.no_grad()
    def step(self) -> None:
        maps, vec = self.game.obs()
        a, _, _ = self.policy.act_env(maps, vec, greedy=self.greedy)
        _, done, info = self.game.step(a)
        if bool(done[0]):
            if bool(info["won"][0]):
                self.outcome = "WON"
            elif bool(info["died_pink"][0]):
                self.outcome = "Pink died"
            elif bool(info["died_dude"][0]):
                self.outcome = "Dude died"
            else:
                self.outcome = "time up"
            self.final_t = self.steps_taken
            self.results[self.idx].append(f"{self.outcome} {self.final_t}" if self.outcome == "WON" else self.outcome)
            self.played += 1
            self.hold_until = time.perf_counter() + 1.5

    def run(self) -> None:
        clock = pygame.time.Clock()
        self.steps_taken = 0
        while not self.quit:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.quit = True
                elif ev.type == pygame.KEYDOWN:
                    self.key(ev.key)
            now = time.perf_counter()
            if self.paused:
                self.last_step = now
            elif self.outcome:
                if now >= self.hold_until:
                    if self.played >= self.games:
                        self.load(self.idx + 1)
                    else:
                        self.game.reset()
                        self.outcome = ""
                    self.steps_taken = 0
                    self.last_step = time.perf_counter()
            else:
                n = 0
                while now - self.last_step >= 1.0 / self.sps and n < 16 and not self.outcome:
                    self.last_step += 1.0 / self.sps
                    self.steps_taken += 1
                    self.step()
                    n += 1
                if now - self.last_step > 1.0:
                    self.last_step = now
            self.draw()
            pygame.display.flip()
            clock.tick(60)
        pygame.quit()

    def key(self, k) -> None:
        if k == pygame.K_ESCAPE:
            self.quit = True
        elif k in (pygame.K_RIGHT, pygame.K_n):
            self.load(self.idx + 1)
            self.steps_taken = 0
        elif k in (pygame.K_LEFT, pygame.K_p):
            self.load(self.idx - 1)
            self.steps_taken = 0
        elif k == pygame.K_r:
            self.load(self.idx)
            self.steps_taken = 0
        elif k == pygame.K_g:
            self.greedy = not self.greedy
        elif k == pygame.K_SPACE:
            self.paused = not self.paused
        elif k in SPEEDS:
            self.sps = SPEEDS[k]

    # ----------------------------------------------------------- drawing
    def draw(self) -> None:
        s = self.screen
        s.fill(BG)
        snap = self.game.snapshot(0)
        mw, mh = self.renderer.size
        self.renderer.draw(s, snap, offset=((MAP_W - mw) // 2, (MAP_H - mh) // 2))
        _, title = self.levels[self.idx]
        y = MAP_H + 8
        s.blit(self.big.render(f"{self.idx + 1}/{len(self.levels)}   {title}", True, YELLOW), (10, y))
        mode = "greedy (top choice)" if self.greedy else "sampled"
        line = (f"game {min(self.played + 1, self.games)} of {self.games}   step {self.steps_taken}   "
                f"{mode}   {self.sps} steps/s" + ("   PAUSED" if self.paused else ""))
        s.blit(self.font.render(line, True, GREY), (10, y + 32))
        if self.outcome:
            col = GREEN if self.outcome == "WON" else RED
            s.blit(self.big.render(f"-> {self.outcome} in {self.final_t} steps", True, col), (560, y))
        s.blit(self.small.render("Right/Left: next/prev   R: replay   G: greedy   1-5: speed   Space: pause   Esc: quit",
                                 True, GREY), (10, y + 58))
        self.draw_list()

    def draw_list(self) -> None:
        s, x0 = self.screen, MAP_W + 8
        pygame.draw.line(s, (50, 50, 60), (MAP_W, 0), (MAP_W, MAP_H + 90))
        s.blit(self.font.render("lessons (same brain)", True, WHITE), (x0, 6))
        row_h = max(14, (MAP_H + 60) // len(self.levels))
        for i, (_, title) in enumerate(self.levels):
            y = 28 + i * row_h
            res = self.results[i]
            col = YELLOW if i == self.idx else GREY
            s.blit(self.small.render(title[:30], True, col), (x0, y))
            mx = x0 + 230
            for r in res[-4:]:
                pygame.draw.circle(s, GREEN if r.startswith("WON") else RED, (mx, y + 6), 5)
                mx += 13


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?", default="checkpoints/ap_h1_hole_climb_v3/latest.pt")
    p.add_argument("--games", type=int, default=2, help="games per level before moving on")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--sps", type=int, default=12, help="steps per second")
    p.add_argument("--levels", default="", help="comma-separated level files (default: every lesson, then 01, 02)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--start", default="", help="level file (or its start) to begin with, e.g. tutf4_zigzag_left")
    a = p.parse_args()
    if a.levels:
        levels = [(f.removesuffix(".txt"), f.removesuffix(".txt")) for f in a.levels.split(",")]
    else:
        levels = ORDER
    show = Showcase(a.checkpoint, levels, a.games, a.greedy, a.sps, a.device)
    if a.start:
        first = next((i for i, (f, _) in enumerate(levels) if f.startswith(a.start.removesuffix(".txt"))), 0)
        show.load(first)
    show.run()


if __name__ == "__main__":
    main()
