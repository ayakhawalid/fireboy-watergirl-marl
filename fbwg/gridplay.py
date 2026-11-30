"""Play the grid version with the keyboard (same keys as the physics game).

One grid step happens every 1/8 s (the time to walk one tile in the physics
version). Keys pressed between two steps still count.
"""

from __future__ import annotations

import pygame
import torch

from .app import KEYS
from . import config as C
from .grid import GridGame, GridLevel
from .gridrender import TEXT, GridRenderer

HUD_H = 44


def keys_to_action(left: bool, right: bool, jump: bool) -> int:
    dx = (1 if right else 0) - (1 if left else 0)
    if jump:
        return {0: 3, -1: 4, 1: 5}[dx]
    return {0: 0, -1: 1, 1: 2}[dx]


def play_grid(grid=None, level_index: int = 0, solution: bool = False, sps: float = 8.0,
              screen: pygame.Surface | None = None, cell: int = 28) -> None:
    """Run the grid game until Esc (or the window is closed)."""
    own_window = screen is None
    pygame.init()
    level = GridLevel.from_grid(grid) if grid is not None else GridLevel.from_index(level_index)
    renderer = GridRenderer(level, cell)
    w, h = renderer.size
    if own_window:
        screen = pygame.display.set_mode((w, h + HUD_H))
        pygame.display.set_caption("Fire and Water - grid version")
    font = pygame.font.Font(None, 24)
    game = GridGame(level, 1, "cpu", max_steps=10**9, auto_reset=False)
    plan: list | None = None
    if solution:
        screen.fill((0, 0, 0))
        screen.blit(font.render("Searching for a solution...", True, TEXT), (20, 20))
        pygame.display.flip()
        from .solver import solve

        res = solve(level, log=None)
        plan = list(res["actions"]) if res["solvable"] else None
        if plan is None:
            print("No solution found (one-hero-at-a-time search).")
    plan_i = 0
    latched = {hero: [False, False, False] for hero in C.HEROES}
    status = ""
    paused = False
    clock = pygame.time.Clock()
    acc = 0.0
    while True:
        acc += clock.tick(60) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                if own_window:
                    pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if own_window:
                        pygame.quit()
                    return
                if ev.key == pygame.K_r:
                    game.reset()
                    status, plan_i = "", 0
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    sps = min(64.0, sps * 2)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sps = max(1.0, sps / 2)
                for hero in C.HEROES:
                    for i, k in enumerate(KEYS[hero]):
                        if ev.key == k:
                            latched[hero][i] = True
                            plan = None  # a human takes over from the playback
        if paused or status:
            acc = 0.0
        while acc >= 1.0 / sps and not status and not paused:
            acc -= 1.0 / sps
            if plan is not None and plan_i < len(plan):
                acts = list(plan[plan_i])
                plan_i += 1
            else:
                pressed = pygame.key.get_pressed()
                acts = []
                for hero in C.HEROES:
                    held = [pressed[k] or latched[hero][i] for i, k in enumerate(KEYS[hero])]
                    acts.append(keys_to_action(*held))
                    latched[hero] = [False, False, False]
            _, done, info = game.step(torch.tensor([acts]))
            if done[0] or bool(game.at_door[0].all()) or not bool(game.alive[0].all()):
                if info["won"][0]:
                    status = "Both heroes reached their doors - level won!"
                elif info["died_pink"][0]:
                    status = "Pink died"
                elif info["died_dude"][0]:
                    status = "Dude died"
        snap = game.snapshot(0)
        screen.fill((0, 0, 0))
        renderer.draw(screen, snap)
        gems = [sum(1 for *_, o in snap["gems"] if o == hh) for hh in (0, 1)]
        total = [sum(1 for *_, o in level.crystals if o == hh) for hh in (0, 1)]
        line = (f"step {snap['t']}   Pink gems {total[0] - gems[0]}/{total[0]}   "
                f"Dude gems {total[1] - gems[1]}/{total[1]}   speed {sps:g} steps/s")
        if plan is not None:
            line += f"   playing solution {plan_i}/{len(plan)}"
        screen.blit(font.render(line, True, TEXT), (8, h + 4))
        hint = status + "   R restart" if status else "W/A/D and arrows to move   Space pause   +/- speed   R restart   Esc quit"
        screen.blit(font.render(hint, True, (255, 220, 120) if status else (150, 150, 150)), (8, h + 24))
        pygame.display.flip()


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Play the grid version of Fire and Water")
    ap.add_argument("--level", type=int, default=0, help="level index (0 = levels/01.txt)")
    ap.add_argument("--solution", action="store_true", help="find and play back a solution")
    ap.add_argument("--speed", type=float, default=8.0, help="grid steps per second (8 = real game speed)")
    args = ap.parse_args(argv)
    play_grid(level_index=args.level, solution=args.solution, sps=args.speed)
