"""Checks of the grid version's rules: python -m pytest tests  (or python tests/test_grid.py)"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbwg import config as C  # noqa: E402
from fbwg.grid import JUMP_ROWS, GridGame, GridLevel  # noqa: E402

STAY, LEFT, RIGHT, JUMP, JUMP_LEFT, JUMP_RIGHT = range(6)

# ASCII level helper: one character per cell.
CHARS = {
    ".": C.T_EMPTY, "#": C.T_FLOOR, "P": C.T_START_PINK, "D": C.T_START_DUDE,
    "p": C.T_DOOR_PINK, "d": C.T_DOOR_DUDE, "u": C.T_FIRE_PURPLE, "b": C.T_FIRE_BLUE,
    "g": C.T_FIRE_GREEN, "v": C.T_CRYSTAL_PURPLE, "c": C.T_CRYSTAL_BLUE, "x": C.T_BOX,
}


def make(rows, extra=None):
    grid = [[CHARS[ch] for ch in row] for row in rows]
    for (r, c), v in (extra or {}).items():
        grid[r][c] = v
    return GridLevel.from_grid(grid)


def run(game, seq):
    """seq: list of (pink action, dude action)."""
    out = []
    for a in seq:
        out.append(game.step(torch.tensor([a])))
    return out


def test_level_files_load():
    for i in range(2):
        lv = GridLevel.from_index(i)
        assert lv.rows == 25 and lv.cols == 29
        assert all(r >= 0 for r, _ in lv.doors)


def test_walk_and_wall():
    lv = make([
        "........",
        "P.#....d",
        "########",
        "D......p",
        "########",
    ])
    g = GridGame(lv, 1)
    run(g, [(RIGHT, STAY)])
    assert g.pos[0, 0].tolist() == [1, 1]
    run(g, [(RIGHT, STAY)])
    assert g.pos[0, 0].tolist() == [1, 1]  # wall
    run(g, [(JUMP_RIGHT, STAY)])
    assert g.pos[0, 0].tolist() == [0, 2]  # jump-right climbs onto the 1-tile wall


def test_jump_height_three_not_four():
    def climb(height):
        rows = ["." * 6 for _ in range(7)] + ["P.....", "######", "D....p", "######"]
        rows = [list(r) for r in rows]
        for k in range(height):
            rows[7 - k][2] = "#"
        rows[0][5] = "d"
        g = GridGame(make(["".join(r) for r in rows]), 1, auto_reset=False)
        run(g, [(RIGHT, STAY), (JUMP, STAY)] + [(RIGHT, STAY)] * 8)
        return g.pos[0, 0, 1].item() >= 2  # got past column 1

    assert JUMP_ROWS == 3
    assert climb(3)
    assert not climb(4)


def test_jump_arc():
    lv = make(["......", "......", "......", "......", "P....d", "######", "D....p", "######"])
    g = GridGame(lv, 1)
    rows = []
    for a in [JUMP, STAY, STAY, STAY, STAY, STAY, STAY]:
        run(g, [(a, STAY)])
        rows.append(g.pos[0, 0, 0].item())
    assert rows == [3, 2, 1, 2, 3, 4, 4]


def test_fire_colours():
    # Pink walks over purple fire safely and dies in blue; Dude the other way round.
    lv = make([
        "Pu.b...p",
        "########",
        "Db.u...d",
        "########",
    ])
    g = GridGame(lv, 1, auto_reset=False)
    run(g, [(RIGHT, RIGHT)])
    assert g.alive[0].tolist() == [True, True]  # each in its own colour
    run(g, [(RIGHT, RIGHT), (RIGHT, STAY)])
    assert g.alive[0].tolist() == [False, True]
    g2 = GridGame(make(["Pg.....p", "########", "D......d", "########"]), 1, auto_reset=False)
    run(g2, [(RIGHT, STAY)])
    assert not g2.alive[0, 0]


def test_fire_pit_and_jumping_over():
    lv = make([
        ".........",
        ".........",
        "P.......p",
        "##uuu####",
        "D.......d",
        "#########",
    ])
    g = GridGame(lv, 1, auto_reset=False)  # Pink is safe in purple fire
    run(g, [(RIGHT, STAY), (RIGHT, STAY), (STAY, STAY)])
    assert g.alive[0, 0] and g.pos[0, 0].tolist() == [3, 2]  # fell into the pit, alive
    lv2 = make([
        ".........",
        ".........",
        "D.......d",
        "##uuu####",
        "P.......p",
        "#########",
    ])
    g = GridGame(lv2, 1, auto_reset=False)
    run(g, [(STAY, RIGHT), (STAY, JUMP_RIGHT)] + [(STAY, RIGHT)] * 4)
    assert g.alive[0, 1] and g.pos[0, 1, 1].item() >= 5  # Dude jumped the purple pit


def test_gems_only_for_owner():
    lv = make(["Pcv....p", "########", "D......d", "########"])
    g = GridGame(lv, 1)
    run(g, [(RIGHT, STAY), (RIGHT, STAY)])
    assert g.gem[0, 0, 1] and not g.gem[0, 0, 2]  # Pink left the blue gem, took the purple one
    assert g.ep_gems[0].item() == 1


def test_doors_and_win():
    lv = make(["P.p.....", "########", "D.d.....", "########"])
    g = GridGame(lv, 1)
    (r1, d1, i1), = run(g, [(RIGHT, STAY)])
    run(g, [(RIGHT, STAY)])
    assert g.at_door[0, 0] and not d1[0]
    (r, d, info), = run(g, [(RIGHT, RIGHT)])
    assert not d[0]
    (r, d, info), = run(g, [(STAY, RIGHT)])
    assert d[0] and info["won"][0]
    assert info["ep_return"][0] > 10


def test_lever_moves_platform_and_carries():
    # Vertical 2-wide platform (code 1110: vertical, id 1, starts up, drops 3 cells)
    rows = [
        "..........",
        "..........",
        "P.........",
        "..........",
        "..........",
        "..........",
        "..........",
        "###.......",
        "D........p",
        "##########",
    ]
    lv = make(rows, {(3, 0): 1110, (8, 5): 711, (0, 9): C.T_DOOR_DUDE})
    g = GridGame(lv, 1, auto_reset=False)
    run(g, [(STAY, STAY)])
    assert g.pos[0, 0].tolist() == [2, 0]  # Pink stands on the platform (row 3)
    run(g, [(STAY, RIGHT)] * 4)
    assert g.pos[0, 1].tolist() == [8, 4]
    run(g, [(STAY, RIGHT)])  # Dude walks right into the lever: it is already on, nothing happens
    assert g.lv_on[0, 1] and g.pos[0, 1].tolist() == [8, 4]
    # jump over the lever: (7,5), (6,6), (5,6), then fall back to the floor at (8,6)
    run(g, [(STAY, JUMP_RIGHT), (STAY, RIGHT)] + [(STAY, STAY)] * 4)
    assert g.pos[0, 1].tolist() == [8, 6]  # now right of the lever
    run(g, [(STAY, LEFT)])
    assert not g.lv_on[0, 1]  # turned off -> platform 1 drops
    for _ in range(8):
        run(g, [(STAY, STAY)])
    assert g.pl_off[0, 0].item() == 3
    assert g.pos[0, 0].tolist() == [5, 0]  # carried down with it, 3 rows


def test_switch_held():
    rows = ["P.........", "######....", "..........", "..........", "..........", "D........p", "##########"]
    lv = make(rows, {(0, 2): 82, (1, 7): 1210, (0, 9): C.T_DOOR_DUDE})
    g = GridGame(lv, 1, auto_reset=False)
    run(g, [(RIGHT, STAY), (RIGHT, STAY)])
    assert g.sw_on[0, 1] and g.pl_away[0, 0]  # pressed at once
    for _ in range(10):
        run(g, [(STAY, STAY)])
    assert g.sw_on[0, 1] and g.pl_off[0, 0].item() == 3  # still held, platform moved 3 cells
    run(g, [(RIGHT, STAY)])
    assert not g.sw_on[0, 1] and not g.pl_away[0, 0]  # released at once
    for _ in range(8):
        run(g, [(STAY, STAY)])
    assert g.pl_off[0, 0].item() == 0


def test_box_push_and_fall():
    lv = make(["P.x.....", "####.###", "D......p", "########"], {(0, 7): C.T_DOOR_DUDE})
    g = GridGame(lv, 1, auto_reset=False)
    run(g, [(RIGHT, STAY)])
    assert g.box[0, 0].tolist() == [0, 2]
    run(g, [(RIGHT, STAY)])  # push: box moves to column 3
    assert g.box[0, 0].tolist() == [0, 3] and g.pos[0, 0].tolist() == [0, 2]
    run(g, [(RIGHT, STAY)])  # box pushed over the hole at column 4, falls one row per step
    assert g.box[0, 0].tolist() == [1, 4]
    run(g, [(STAY, STAY)])
    assert g.box[0, 0].tolist() == [2, 4]  # down into the corridor below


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
    g = GridGame(GridLevel.from_grid(_drop_grid()), 1, auto_reset=False)
    path = []
    for k in range(12):
        run(g, [(RIGHT if k < 5 else STAY, STAY)])
        path.append(tuple(g.box[0, 0].tolist()))
    # pushed over the edge at column 5: falls straight down to row 7, then rolls to column 6
    assert path[:10] == [(1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5), (7, 5), (7, 6)]
    assert path[-1] == (7, 6)


def test_batch_matches_single_envs():
    lv = GridLevel.from_index(0)
    torch.manual_seed(1)
    n, steps = 6, 300
    acts = torch.randint(0, 6, (steps, n, 2))
    big = GridGame(lv, n)
    rb = []
    for k in range(steps):
        r, d, _ = big.step(acts[k])
        rb.append(r)
    for i in range(n):
        one = GridGame(lv, 1)
        for k in range(steps):
            r, d, _ = one.step(acts[k, i:i + 1])
            assert abs(r.item() - rb[k][i].item()) < 1e-5, (i, k)
        assert one.pos[0].tolist() == big.pos[i].tolist()


def test_cuda_matches_cpu():
    if not torch.cuda.is_available():
        return
    lv = GridLevel.from_index(0)
    torch.manual_seed(2)
    acts = torch.randint(0, 6, (400, 64, 2))
    a, b = GridGame(lv, 64, "cpu"), GridGame(lv, 64, "cuda")
    for k in range(400):
        ra, _, _ = a.step(acts[k])
        rb, _, _ = b.step(acts[k])
        assert torch.allclose(ra, rb.cpu(), atol=1e-5)
    assert torch.equal(a.pos, b.pos.cpu())
    ma, va = a.obs()
    mb, vb = b.obs()
    assert torch.equal(ma, mb.cpu()) and torch.allclose(va, vb.cpu())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
