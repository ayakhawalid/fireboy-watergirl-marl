"""Simple block drawing of the grid version (no textures, no sound)."""

from __future__ import annotations

import pygame

from .grid import JUMP_ROWS, GridLevel
from . import config as C

BG = (18, 18, 26)
GRIDLINE = (28, 28, 38)
FLOOR = (112, 102, 92)
FIRE = {C.T_FIRE_PURPLE: (170, 60, 210), C.T_FIRE_BLUE: (40, 120, 255), C.T_FIRE_GREEN: (50, 200, 80)}
HERO = [(255, 105, 180), (70, 170, 255)]  # Pink, Dude
GEM = [(200, 90, 255), (60, 140, 255)]  # gem for Pink (purple), gem for Dude (blue)
LEVER = (230, 140, 40)
SWITCH = (230, 210, 60)
PLATFORM = (160, 110, 60)
BOX = (205, 165, 105)
TEXT = (235, 235, 235)


class GridRenderer:
    def __init__(self, level: GridLevel, cell: int = 24):
        self.level = level
        self.cell = cell
        self.font = pygame.font.Font(None, max(14, cell * 2 // 3))
        self.size = (level.cols * cell, level.rows * cell)
        self.static = self._draw_static()

    def _rect(self, r, c, inset=0):
        s = self.cell
        return pygame.Rect(c * s + inset, r * s + inset, s - 2 * inset, s - 2 * inset)

    def _draw_static(self) -> pygame.Surface:
        lv, s = self.level, self.cell
        surf = pygame.Surface(self.size)
        surf.fill(BG)
        for r in range(lv.rows):
            for c in range(lv.cols):
                pygame.draw.rect(surf, GRIDLINE, self._rect(r, c), 1)
                if lv.solid[r][c] and not any(lr == r and lc == c for lr, lc, *_ in lv.levers):
                    pygame.draw.rect(surf, FLOOR, self._rect(r, c))
                f = lv.fire[r][c]
                if f:
                    rect = self._rect(r, c)
                    pygame.draw.rect(surf, FIRE[f], (rect.x + 1, rect.y + s // 3, rect.w - 2, rect.h - s // 3))
        for h, (r, c) in enumerate(lv.doors):
            if r >= 0:
                pygame.draw.rect(surf, HERO[h], self._rect(r, c, 2), 3)
                pygame.draw.rect(surf, HERO[h], self._rect(r, c, s // 3))
        return surf

    def draw(self, surf: pygame.Surface, snap: dict, offset=(0, 0), ghosts=True) -> None:
        lv, s = self.level, self.cell
        ox, oy = offset
        canvas = self.static.copy()
        for r, c, owner in snap["gems"]:
            rc = self._rect(r, c)
            cx, cy, k = rc.centerx, rc.centery, s // 3
            pygame.draw.polygon(canvas, GEM[owner], [(cx, cy - k), (cx + k, cy), (cx, cy + k), (cx - k, cy)])
        for k, (r, c, pid, _on) in enumerate(lv.levers):
            on = snap["lv_on"][k]
            rc = self._rect(r, c, 1)
            pygame.draw.rect(canvas, LEVER, rc)
            x2 = rc.right - 3 if on else rc.left + 3
            pygame.draw.line(canvas, BG, rc.midbottom, (x2, rc.top + 2), 3)
            self._label(canvas, str(pid), rc)
        for k, (r, c, pid) in enumerate(lv.switches):
            rc = self._rect(r, c)
            on = snap["sw_on"][k]
            h = s // 4 if on else s // 2
            pygame.draw.rect(canvas, SWITCH if not on else (150, 140, 40), (rc.x + 2, rc.bottom - h, rc.w - 4, h))
            self._label(canvas, str(pid), rc, (0, -s // 4))
        for k, cells in enumerate(snap["plat_cells"]):
            p = lv.platforms[k]
            for r, c in cells:
                if 0 <= r < lv.rows and 0 <= c < lv.cols:
                    pygame.draw.rect(canvas, PLATFORM, self._rect(r, c, 1))
            if ghosts and cells:
                # outline where the platform is heading
                away = snap["pl_away"][k]
                tr, tc = (p.r, p.c)
                if away:
                    tr, tc = (p.r + p.away, p.c) if p.vertical else (p.r, p.c + p.away)
                for dr, dc in p.cells:
                    if 0 <= tr + dr < lv.rows and 0 <= tc + dc < lv.cols:
                        pygame.draw.rect(canvas, PLATFORM, self._rect(tr + dr, tc + dc, 3), 1)
            if cells:
                r, c = cells[0]
                if 0 <= r < lv.rows and 0 <= c < lv.cols:
                    self._label(canvas, str(p.pid), self._rect(r, c))
        for r, c in snap["box"]:
            rc = self._rect(r, c, 1)
            pygame.draw.rect(canvas, BOX, rc)
            pygame.draw.rect(canvas, (120, 90, 50), rc, 2)
            pygame.draw.line(canvas, (120, 90, 50), rc.topleft, rc.bottomright, 2)
        for h in (0, 1):
            r, c = snap["pos"][h]
            rc = self._rect(r, c, 2)
            if not snap["alive"][h]:
                pygame.draw.line(canvas, HERO[h], rc.topleft, rc.bottomright, 4)
                pygame.draw.line(canvas, HERO[h], rc.topright, rc.bottomleft, 4)
                continue
            pygame.draw.ellipse(canvas, HERO[h], rc)
            if snap["at_door"][h]:
                pygame.draw.ellipse(canvas, TEXT, rc, 2)
            rise = snap["rise"][h]
            if rise:
                pygame.draw.rect(canvas, TEXT, (rc.x, rc.y - 2, rc.w * rise // JUMP_ROWS, 2))
        surf.blit(canvas, (ox, oy))

    def _label(self, canvas, text, rect, shift=(0, 0)) -> None:
        img = self.font.render(text, True, TEXT)
        canvas.blit(img, img.get_rect(center=(rect.centerx + shift[0], rect.centery + shift[1])))
