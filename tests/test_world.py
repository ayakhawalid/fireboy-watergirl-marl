"""Headless checks of the game logic: python -m pytest tests  (or python tests/test_world.py)"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbwg.config import DUDE, PINK, TILES_SIZE, UPS  # noqa: E402
from fbwg.world import World  # noqa: E402

IDLE = (False, False, False)


def test_levels_load():
    for i in range(2):
        w = World(i)
        assert w.rows == 25 and w.cols == 29
        assert set(w.doors) == {PINK, DUDE}
        assert set(w.players) == {PINK, DUDE}


def test_players_rest_on_floor():
    w = World(0)
    start = {h: (p.hitbox.x, p.hitbox.y) for h, p in w.players.items()}
    w.step({PINK: IDLE, DUDE: IDLE}, ticks=2 * UPS)
    for h, p in w.players.items():
        assert not p.in_air
        assert abs(p.hitbox.y - start[h][1]) < TILES_SIZE  # did not fall through the floor
        assert not p.death


def test_walking_and_jumping():
    w = World(0)
    p = w.players[PINK]
    x0 = p.hitbox.x
    w.step({PINK: (False, True, False), DUDE: IDLE}, ticks=UPS)
    assert p.hitbox.x > x0 + 50  # about 1.2 px per tick
    y0 = p.hitbox.y
    w.step({PINK: (False, False, True), DUDE: IDLE}, ticks=20)
    assert p.hitbox.y < y0  # going up
    w.step({PINK: IDLE, DUDE: IDLE}, ticks=2 * UPS)
    assert not p.in_air  # landed again


def test_wrong_fire_kills():
    # Level 1 bottom row: purple fire (kills DUDE) at columns 13-15, blue fire (kills PINK) at 20-22.
    # DUDE starts above PINK; walking right he drops to the bottom row and into the purple fire.
    w = World(0)
    p = w.players[DUDE]
    for _ in range(30 * UPS):
        w.step({DUDE: (False, True, False), PINK: IDLE})
        if w.finished:
            break
    assert p.death and w.game_over


def test_deterministic():
    def run():
        w = World(0)
        seq = [(False, True, False), (False, True, True), (True, False, False), IDLE]
        for k in range(3000):
            a = seq[(k // 150) % len(seq)]
            w.step({PINK: a, DUDE: a})
        return [(round(p.hitbox.x, 4), round(p.hitbox.y, 4)) for p in w.players.values()]

    assert run() == run()


def test_speed():
    w = World(0)
    t = time.perf_counter()
    n = 5000
    for k in range(n):
        w.step({PINK: (False, k % 400 < 200, k % 97 == 0), DUDE: (k % 300 < 150, False, False)})
        if w.finished:
            w = World(0)
    rate = n / (time.perf_counter() - t)
    print(f"{rate:.0f} ticks per second headless")
    assert rate > UPS  # faster than real time


def _level1_with_pink_at(r, c):
    from fbwg.level import level_path, load_level

    g = load_level(level_path(0))
    for row in g:
        for j, v in enumerate(row):
            if v == 10:
                row[j] = 0
    g[r][c] = 10
    return World(0, grid=g)


def test_button_is_held():
    # Pink walks onto the button for platform 2 (row 10, column 6) and stands there.
    w = _level1_with_pink_at(10, 4)
    pl = next(p for p in w.platforms if p.id == 2)
    home = pl.hitbox.y
    w.step({PINK: IDLE, DUDE: IDLE}, ticks=UPS // 2)
    w.step({PINK: (False, True, False), DUDE: IDLE}, ticks=60)
    w.step({PINK: IDLE, DUDE: IDLE}, ticks=2 * UPS)
    assert any(s.is_on for s in w.switches)
    assert pl.hitbox.y == home + 3 * TILES_SIZE  # moved down 3 tiles while held
    w.step({PINK: (False, True, False), DUDE: IDLE}, ticks=UPS // 3)  # walk off the button
    assert not any(s.is_on for s in w.switches)
    w.step({PINK: IDLE, DUDE: IDLE}, ticks=2 * UPS)
    assert pl.hitbox.y == home  # back as soon as it was released


def test_box_tips_over_edge():
    # Push the box left off its 1-tile block: it turns over the corner, lands on the
    # floor (y = 180) and rolls one more tile: x = 420, one tile clear of the block (x 480).
    w = _level1_with_pink_at(5, 20)
    b = w.boxes[0]
    angles = []
    for _ in range(330):
        w.step({PINK: (True, False, False), DUDE: IDLE})
        angles.append(b.angle)
    assert min(angles) < -45  # it rotated
    assert (b.hitbox.x, b.hitbox.y) == (420, 180) and b.angle == 0


def test_box_stays_on_screen():
    w = _level1_with_pink_at(5, 16)
    b = w.boxes[0]
    for _ in range(1500):
        w.step({PINK: (False, True, False), DUDE: IDLE})
        assert 0 <= b.hitbox.x <= 870 - TILES_SIZE and b.hitbox.y <= 750 - TILES_SIZE


DROP_ROWS = ["........................", "P.x.....................", "#####...................",
             "........................", "........................", "........................",
             "........................", "D......................p", "########################"]


def _drop_grid():
    code = {".": 0, "#": 1, "P": 10, "D": 11, "x": 7, "p": 8}
    g = [[code[ch] for ch in r] + [0] * 5 for r in DROP_ROWS]
    g += [[1] * 29 for _ in range(25 - len(g))]
    g[0][28] = 9
    return g


def test_box_rolls_after_falling():
    # Pushed off a ledge 5 tiles high, the box tips (ends in column 5, against the ledge),
    # falls straight down and rolls one tile on landing: column 6, the same as the grid version.
    w = World(0, grid=_drop_grid())
    b = w.boxes[0]
    for t in range(900):
        w.step({PINK: (False, t < 150, False), DUDE: IDLE})
    assert (b.hitbox.x, b.hitbox.y) == (6 * TILES_SIZE, 7 * TILES_SIZE)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
