"""Level editor: python edit.py  (or python edit.py --level 1)

Paint tiles with the mouse on the real game graphics, test-play the level in
the physics version (F5) or the grid version (F6), check that it can be
finished (F7), and save it to levels/NN.txt.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import pygame

from . import config as C
from .app import KEYS
from .grid import GridLevel, platform_spec
from .level import level_files, load_level, save_level
from .render import WorldRenderer
from .world import World

T = C.TILES_SIZE
MAP_W, MAP_H = C.GAME_WIDTH, C.GAME_HEIGHT
PANEL_W = 330
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
YELLOW = (255, 220, 120)
RED = (255, 110, 110)
PANEL_BG = (24, 24, 32)


@dataclass
class Tool:
    name: str
    kind: str  # "plain", "switch", "lever", "platform"
    code: int = 0
    color: tuple = (200, 200, 200)


TOOLS = [
    Tool("Empty (eraser)", "plain", C.T_EMPTY, (40, 40, 50)),
    Tool("Floor", "plain", C.T_FLOOR, (112, 102, 92)),
    Tool("Purple fire (kills Dude)", "plain", C.T_FIRE_PURPLE, (170, 60, 210)),
    Tool("Blue fire (kills Pink)", "plain", C.T_FIRE_BLUE, (40, 120, 255)),
    Tool("Green fire (kills both)", "plain", C.T_FIRE_GREEN, (50, 200, 80)),
    Tool("Purple gem (Pink)", "plain", C.T_CRYSTAL_PURPLE, (200, 90, 255)),
    Tool("Blue gem (Dude)", "plain", C.T_CRYSTAL_BLUE, (60, 140, 255)),
    Tool("Box", "plain", C.T_BOX, (205, 165, 105)),
    Tool("Pink door", "plain", C.T_DOOR_PINK, (255, 105, 180)),
    Tool("Dude door", "plain", C.T_DOOR_DUDE, (70, 170, 255)),
    Tool("Pink start", "plain", C.T_START_PINK, (255, 160, 210)),
    Tool("Dude start", "plain", C.T_START_DUDE, (140, 200, 255)),
    Tool("Button (switch)", "switch", 0, (230, 210, 60)),
    Tool("Lever", "lever", 0, (230, 140, 40)),
    Tool("Moving platform", "platform", 0, (160, 110, 60)),
    Tool("Swing (4 wide)", "plain", C.T_SWING, (130, 130, 130)),
]
UNIQUE = {C.T_DOOR_PINK, C.T_DOOR_DUDE, C.T_START_PINK, C.T_START_DUDE}

HELP = [
    "Left drag: paint    Right drag: erase",
    "Middle click / E: pick tile under mouse",
    "[ ]  id      O  lever on/off",
    "V  platform vertical/horizontal",
    "U  platform starts up/down (left/right)",
    ", .  platform size (0 = 2 wide)",
    "G  grid lines    H  hitboxes",
    "F5 play physics   F6 play grid",
    "F7 check solvable (grid)",
    "Ctrl+S save   Ctrl+D save as new",
    "Ctrl+N new   PgUp/PgDn other level",
    "Ctrl+Z undo   Ctrl+Y redo   Esc back",
]


def describe(v: int) -> str:
    names = {t.code: t.name for t in TOOLS if t.kind == "plain"}
    if v in names:
        return names[v]
    if 80 < v < 90:
        return f"Button for platform {v - 80}"
    if 700 < v < 800:
        s = str(v)
        return f"Lever for platform {s[1]} ({'on' if s[2] != '0' else 'off'})"
    if 1000 < v < 3000:
        s = str(v)
        p = platform_spec(0, 0, v)
        if p.vertical:
            way = "down" if p.away > 0 else "up"
        else:
            way = "right" if p.away > 0 else "left"
        size = "2 wide" if s[3] == "0" else f"size {s[3]}"
        return f"Platform {s[1]}, {size}, moves {abs(p.away)} {way}"
    return f"code {v}"


class Editor:
    def __init__(self, level_index: int = 0):
        pygame.init()
        pygame.display.set_caption("Fire and Water - level editor")
        self.screen = pygame.display.set_mode((MAP_W + PANEL_W, MAP_H))
        self.clock = pygame.time.Clock()
        self.renderer = WorldRenderer()
        self.font = pygame.font.Font(None, 22)
        self.small = pygame.font.Font(None, 18)
        self.tool = 1
        self.ident = 1
        self.lever_on = True
        self.plat_vertical = True
        self.plat_status = 1
        self.plat_size = 0
        self.show_grid = True
        self.show_hitboxes = False
        self.message = ""
        self.message_color = WHITE
        self.pending_confirm = None
        files = level_files()
        if files:
            self.open(Path(C.LEVELS_DIR) / files[min(level_index, len(files) - 1)])
        else:
            self.new_level()

    # ------------------------------------------------------------- level i/o
    def open(self, path: Path) -> None:
        self.path = Path(path)
        self.grid = load_level(self.path)
        self.undo_stack, self.redo_stack = [], []
        self.dirty = False
        self.rebuild()
        self.say(f"opened {self.path.name}")

    def new_level(self) -> None:
        self.grid = [[0] * C.TILES_WIDTH for _ in range(C.TILES_HEIGHT)]
        self.grid[-1] = [C.T_FLOOR] * C.TILES_WIDTH
        self.path = None
        self.undo_stack, self.redo_stack = [], []
        self.dirty = True
        self.rebuild()
        self.say("new level (not saved yet)")

    def next_free_path(self) -> Path:
        nums = [int(f[:-4]) for f in level_files() if f[:-4].isdigit()]
        return Path(C.LEVELS_DIR) / f"{(max(nums) + 1 if nums else 1):02d}.txt"

    def save(self, as_new: bool = False) -> None:
        if self.path is None or as_new:
            self.path = self.next_free_path()
        save_level(self.path, self.grid)
        self.dirty = False
        self.say(f"saved {self.path.name}")

    def switch_level(self, step: int) -> None:
        if self.dirty and self.pending_confirm != ("switch", step):
            self.pending_confirm = ("switch", step)
            self.say("unsaved changes! press again to discard them", RED)
            return
        self.pending_confirm = None
        files = level_files()
        if not files:
            return
        cur = files.index(self.path.name) if self.path and self.path.name in files else -1
        self.open(Path(C.LEVELS_DIR) / files[(cur + step) % len(files)])

    def say(self, text: str, color=WHITE) -> None:
        self.message, self.message_color = text, color

    # ------------------------------------------------------------- editing
    def rebuild(self) -> None:
        try:
            self.world = World(0, grid=copy.deepcopy(self.grid))
            self.world_error = ""
        except Exception as e:  # noqa: BLE001 - show any problem instead of crashing
            self.world = None
            self.world_error = str(e)

    def push_undo(self) -> None:
        self.undo_stack.append(copy.deepcopy(self.grid))
        self.undo_stack = self.undo_stack[-200:]
        self.redo_stack.clear()

    def current_code(self) -> int:
        t = TOOLS[self.tool]
        if t.kind == "switch":
            return 80 + self.ident
        if t.kind == "lever":
            return 700 + self.ident * 10 + int(self.lever_on)
        if t.kind == "platform":
            return (1 if self.plat_vertical else 2) * 1000 + self.ident * 100 + self.plat_status * 10 + self.plat_size
        return t.code

    def paint(self, r: int, c: int, code: int) -> bool:
        if not (0 <= r < len(self.grid) and 0 <= c < len(self.grid[0])) or self.grid[r][c] == code:
            return False
        if code in UNIQUE:
            for row in self.grid:
                for j, v in enumerate(row):
                    if v == code:
                        row[j] = C.T_EMPTY
        self.grid[r][c] = code
        self.dirty = True
        return True

    def pick(self, r: int, c: int) -> None:
        v = self.grid[r][c]
        if 80 < v < 90:
            self.tool, self.ident = self._tool_index("switch"), v - 80
        elif 700 < v < 800:
            s = str(v)
            self.tool, self.ident, self.lever_on = self._tool_index("lever"), int(s[1]), s[2] != "0"
        elif 1000 < v < 3000:
            s = str(v)
            self.tool = self._tool_index("platform")
            self.plat_vertical, self.ident, self.plat_status, self.plat_size = s[0] == "1", int(s[1]), int(s[2]), int(s[3])
        else:
            for i, t in enumerate(TOOLS):
                if t.kind == "plain" and t.code == v:
                    self.tool = i
        self.say(f"picked: {describe(v)}")

    def _tool_index(self, kind: str) -> int:
        return next(i for i, t in enumerate(TOOLS) if t.kind == kind)

    def problems(self) -> list[str]:
        flat = [v for row in self.grid for v in row]
        out = []
        for code, name in ((C.T_DOOR_PINK, "Pink door"), (C.T_DOOR_DUDE, "Dude door"),
                           (C.T_START_PINK, "Pink start"), (C.T_START_DUDE, "Dude start")):
            if code not in flat:
                out.append(f"missing: {name}")
        plat_ids = {int(str(v)[1]) for v in flat if 1000 < v < 3000}
        trig_ids = {v - 80 for v in flat if 80 < v < 90} | {int(str(v)[1]) for v in flat if 700 < v < 800}
        for i in sorted(trig_ids - plat_ids):
            out.append(f"button/lever {i} has no platform {i}")
        for i in sorted(plat_ids - trig_ids):
            out.append(f"platform {i} has no button/lever")
        return out

    # --------------------------------------------------------------- loop
    def run(self) -> None:
        painting = None  # "paint" or "erase" while a mouse button is held
        while True:
            self.clock.tick(60)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    if self.quit_ok():
                        return
                elif ev.type == pygame.KEYDOWN:
                    if self.key(ev) == "quit":
                        return
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.pos[0] >= MAP_W:
                        self.panel_click(ev.pos)
                        continue
                    r, c = ev.pos[1] // T, ev.pos[0] // T
                    if ev.button == 2:
                        self.pick(r, c)
                    elif ev.button in (1, 3):
                        self.push_undo()
                        painting = "paint" if ev.button == 1 else "erase"
                        self.apply_brush(painting, ev.pos)
                    elif ev.button == 4:
                        self.tool = (self.tool - 1) % len(TOOLS)
                    elif ev.button == 5:
                        self.tool = (self.tool + 1) % len(TOOLS)
                elif ev.type == pygame.MOUSEBUTTONUP and ev.button in (1, 3):
                    painting = None
                elif ev.type == pygame.MOUSEMOTION and painting:
                    self.apply_brush(painting, ev.pos)
            self.draw()
            pygame.display.flip()

    def apply_brush(self, mode: str, pos) -> None:
        x, y = pos
        if x >= MAP_W or y >= MAP_H:
            return
        code = self.current_code() if mode == "paint" else C.T_EMPTY
        if self.paint(y // T, x // T, code):
            self.rebuild()

    def quit_ok(self) -> bool:
        if self.dirty and self.pending_confirm != ("quit",):
            self.pending_confirm = ("quit",)
            self.say("unsaved changes! quit again to discard them (Ctrl+S saves)", RED)
            return False
        return True

    def key(self, ev) -> str | None:
        k, ctrl = ev.key, ev.mod & pygame.KMOD_CTRL
        if k == pygame.K_ESCAPE:
            return "quit" if self.quit_ok() else None
        if ctrl and k == pygame.K_s:
            self.save()
        elif ctrl and k == pygame.K_d:
            self.save(as_new=True)
        elif ctrl and k == pygame.K_n:
            if self.dirty and self.pending_confirm != ("new",):
                self.pending_confirm = ("new",)
                self.say("unsaved changes! press Ctrl+N again to discard them", RED)
            else:
                self.pending_confirm = None
                self.new_level()
        elif ctrl and k == pygame.K_z and self.undo_stack:
            self.redo_stack.append(copy.deepcopy(self.grid))
            self.grid = self.undo_stack.pop()
            self.dirty = True
            self.rebuild()
        elif ctrl and k == pygame.K_y and self.redo_stack:
            self.undo_stack.append(copy.deepcopy(self.grid))
            self.grid = self.redo_stack.pop()
            self.dirty = True
            self.rebuild()
        elif k == pygame.K_PAGEUP:
            self.switch_level(-1)
        elif k == pygame.K_PAGEDOWN:
            self.switch_level(1)
        elif k == pygame.K_LEFTBRACKET:
            self.ident = max(1, self.ident - 1)
        elif k == pygame.K_RIGHTBRACKET:
            self.ident = min(9, self.ident + 1)
        elif k == pygame.K_o:
            self.lever_on = not self.lever_on
        elif k == pygame.K_v:
            self.plat_vertical = not self.plat_vertical
        elif k == pygame.K_u:
            self.plat_status = 1 - self.plat_status
        elif k == pygame.K_COMMA:
            self.plat_size = max(0, self.plat_size - 1)
        elif k == pygame.K_PERIOD:
            self.plat_size = min(9, self.plat_size + 1)
        elif k == pygame.K_g:
            self.show_grid = not self.show_grid
        elif k == pygame.K_h:
            self.show_hitboxes = not self.show_hitboxes
        elif k == pygame.K_e:
            mx, my = pygame.mouse.get_pos()
            if mx < MAP_W:
                self.pick(my // T, mx // T)
        elif k == pygame.K_F5:
            self.test_physics()
        elif k == pygame.K_F6:
            self.test_grid()
        elif k == pygame.K_F7:
            self.check_solvable()
        return None

    def panel_click(self, pos) -> None:
        x, y = pos
        i = (y - 40) // 24
        if 0 <= i < len(TOOLS):
            self.tool = i

    # ------------------------------------------------------------- testing
    def can_play(self) -> bool:
        missing = [p for p in self.problems() if p.startswith("missing")]
        if missing:
            self.say("cannot play: " + ", ".join(missing), RED)
            return False
        return True

    def test_physics(self) -> None:
        if not self.can_play():
            return
        world = World(0, grid=copy.deepcopy(self.grid))
        acc, status = 0.0, ""
        while True:
            acc += self.clock.tick(C.FPS)
            acc = min(acc, 250.0)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    self.say("back from physics test")
                    return
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                    world, status = World(0, grid=copy.deepcopy(self.grid)), ""
            while acc >= 1000.0 / C.UPS:
                acc -= 1000.0 / C.UPS
                if world.finished:
                    continue
                pressed = pygame.key.get_pressed()
                world.set_inputs({h: tuple(pressed[k] for k in KEYS[h]) for h in C.HEROES})
                world.update()
                if world.level_won:
                    status = "level won!"
                elif world.game_over:
                    status = "a hero died"
            self.screen.fill((0, 0, 0))
            self.renderer.draw(self.screen, world, self.show_hitboxes)
            self.draw_panel_text(["PHYSICS TEST", "W/A/D and arrows", "R restart", "Esc back to editor", "", status])
            pygame.display.flip()

    def test_grid(self) -> None:
        if not self.can_play():
            return
        from .gridplay import play_grid

        self.screen.fill((0, 0, 0))
        play_grid(copy.deepcopy(self.grid), screen=self.screen, cell=25)
        self.say("back from grid test")

    def check_solvable(self) -> None:
        if not self.can_play():
            return
        from .solver import solve

        self.say("searching... (can take a minute)", YELLOW)
        self.draw()
        pygame.display.flip()
        lines = []

        def log(text):
            lines.append(text)
            self.say(text.strip(), YELLOW)
            self.draw()
            pygame.display.flip()
            pygame.event.pump()

        res = solve(GridLevel.from_grid(copy.deepcopy(self.grid)), log=log)
        if res["solvable"]:
            self.say(f"solvable in the grid version: {res['steps']} steps", (140, 255, 140))
        else:
            self.say("no solution found (one hero at a time)", RED)

    # ------------------------------------------------------------- drawing
    def draw(self) -> None:
        s = self.screen
        s.fill((0, 0, 0))
        if self.world is not None:
            self.renderer.draw(s, self.world, self.show_hitboxes)
        if self.show_grid:
            for x in range(0, MAP_W, T):
                pygame.draw.line(s, (60, 60, 70), (x, 0), (x, MAP_H))
            for y in range(0, MAP_H, T):
                pygame.draw.line(s, (60, 60, 70), (0, y), (MAP_W, y))
        self.draw_links(s)
        mx, my = pygame.mouse.get_pos()
        if mx < MAP_W:
            pygame.draw.rect(s, YELLOW, (mx // T * T, my // T * T, T, T), 2)
        self.draw_panel()

    def draw_links(self, s) -> None:
        """Labels on buttons, levers and platforms, and where each platform moves."""
        for r, row in enumerate(self.grid):
            for c, v in enumerate(row):
                if 80 < v < 90 or 700 < v < 800 or 1000 < v < 3000:
                    ident = v - 80 if v < 90 else int(str(v)[1])
                    img = self.small.render(str(ident), True, YELLOW)
                    s.blit(img, (c * T + 2, r * T + 1))
                if 1000 < v < 3000:
                    p = platform_spec(r, c, v)
                    tr, tc = (r + p.away, c) if p.vertical else (r, c + p.away)
                    for dr, dc in p.cells:
                        pygame.draw.rect(s, YELLOW, ((tc + dc) * T + 3, (tr + dr) * T + 3, T - 6, T - 6), 1)
                    pygame.draw.line(s, YELLOW, (c * T + T // 2, r * T + T // 2),
                                     (tc * T + T // 2, tr * T + T // 2), 1)

    def draw_panel(self) -> None:
        s = self.screen
        x0 = MAP_W
        pygame.draw.rect(s, PANEL_BG, (x0, 0, PANEL_W, MAP_H))
        name = self.path.name if self.path else "(new level)"
        s.blit(self.font.render(f"{name}{'  *unsaved*' if self.dirty else ''}", True, WHITE), (x0 + 10, 12))
        for i, t in enumerate(TOOLS):
            y = 40 + i * 24
            if i == self.tool:
                pygame.draw.rect(s, (60, 60, 90), (x0 + 4, y - 2, PANEL_W - 8, 23))
            pygame.draw.rect(s, t.color, (x0 + 10, y + 2, 16, 16))
            s.blit(self.font.render(t.name, True, WHITE if i == self.tool else GREY), (x0 + 34, y + 3))
        y = 40 + len(TOOLS) * 24 + 6
        t = TOOLS[self.tool]
        lines = [f"painting: {describe(self.current_code())}"]
        if t.kind in ("switch", "lever", "platform"):
            lines.append(f"id {self.ident}  ([ ] to change)")
        mx, my = pygame.mouse.get_pos()
        if mx < MAP_W and my < MAP_H:
            lines.append(f"under mouse ({my // T},{mx // T}): {describe(self.grid[my // T][mx // T])}")
        for ln in lines:
            s.blit(self.small.render(ln, True, YELLOW), (x0 + 10, y))
            y += 18
        y += 4
        for ln in HELP:
            s.blit(self.small.render(ln, True, GREY), (x0 + 10, y))
            y += 17
        y += 4
        for p in self.problems()[:4]:
            s.blit(self.small.render(p, True, RED), (x0 + 10, y))
            y += 17
        if self.world_error:
            s.blit(self.small.render("error: " + self.world_error[:40], True, RED), (x0 + 10, y))
        s.blit(self.small.render(self.message[:52], True, self.message_color), (x0 + 10, MAP_H - 22))

    def draw_panel_text(self, lines) -> None:
        s = self.screen
        pygame.draw.rect(s, PANEL_BG, (MAP_W, 0, PANEL_W, MAP_H))
        for i, ln in enumerate(lines):
            s.blit(self.font.render(ln, True, WHITE), (MAP_W + 10, 14 + i * 24))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Fire and Water level editor")
    ap.add_argument("--level", type=int, default=0, help="level to open (0 = first file in levels/)")
    args = ap.parse_args(argv)
    Editor(args.level).run()
    pygame.quit()
