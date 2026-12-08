"""Checks of the grid version's rules: python -m pytest tests  (or python tests/test_grid.py)"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbwg import config as C  # noqa: E402
from fbwg.grid import JUMP_ROWS, GridGame, GridLevel, RewardConfig  # noqa: E402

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


def test_start_bank_reverse_curriculum():
    # Start games part-way along a solver solution; playing the rest of the solution wins.
    from fbwg.solver import solve
    from marl.curriculum import ReverseCurriculum, solution_states

    lv = make([
        "........",
        "P..x...p",
        "########",
        "D......d",
        "########",
    ])
    actions = solve(lv, device="cpu", log=None)["actions"]
    bank = solution_states(lv, actions, "cpu")
    assert bank["pos"].shape[0] == len(actions) + 1
    g = GridGame(lv, 4, auto_reset=False)
    k = len(actions) - 3
    g.start_bank = bank
    g.start_sampler = lambda m: torch.full((m,), k)
    g.reset()
    assert g.start_idx.tolist() == [k] * 4
    assert torch.equal(g.pos[0], bank["pos"][k])
    for a in actions[k:]:
        _, d, info = g.step(torch.tensor([a] * 4))
    assert bool(info["won"].all())
    cur = ReverseCurriculum(len(actions) + 1, start_window=2, grow=2, threshold=0.5, p_full=0.0,
                            patience=2, ema=1.0)
    rows = cur.sample(1000)
    assert int(rows.min()) >= len(actions) - 2 and int(rows.max()) < len(actions)
    assert cur.update(0.9) is None  # one good update is not enough
    assert cur.update(0.9) == "grow" and cur.window == 4
    assert cur.update(0.0) is None and cur.update(0.0) == "shrink" and cur.window == 2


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


def test_idle_and_turn_penalties():
    lv = GridLevel.from_index(0)
    rw = RewardConfig(step=0.0, shaping=0.0, idle=-1.0, reverse=-10.0, explore=0.0)
    g = GridGame(lv, 1, reward=rw)
    r, _, _ = g.step(torch.tensor([[0, 0]]))  # both stand still
    assert r.item() == -2.0
    rw = RewardConfig(step=0.0, shaping=0.0, reverse=-10.0, reverse_window=3, explore=0.0, first_use=0.0)
    g = GridGame(lv, 1, reward=rw)
    g.step(torch.tensor([[1, 2]]))
    r, _, _ = g.step(torch.tensor([[2, 2]]))  # pink turns around, dude keeps going
    assert r.item() == -10.0, r
    g.reset()
    g.step(torch.tensor([[1, 1]]))
    g.step(torch.tensor([[0, 0]]))
    g.step(torch.tensor([[0, 0]]))  # stops in between: still inside the 3-step window
    r, _, _ = g.step(torch.tensor([[2, 1]]))
    assert r.item() == -10.0, r
    g.reset()
    g.step(torch.tensor([[1, 1]]))
    for _ in range(3):
        g.step(torch.tensor([[0, 0]]))
    r, _, _ = g.step(torch.tensor([[2, 1]]))  # 4 steps later: outside the window, no charge
    assert r.item() == 0.0, r


def test_dying_costs_the_rest_of_the_time():
    # dying must never be cheaper than timing out while standing still
    lv = GridLevel.from_index(0)
    g = GridGame(lv, 1, max_steps=100, reward=RewardConfig(step=-0.01, idle=-0.01, shaping=0.0, death=-1.0))
    g.t[:] = 10
    g.alive[0, 0] = False  # stand-in for a hero that just died
    r, d, _ = g.step(torch.tensor([[0, 0]]))
    assert bool(d[0])
    assert abs(r.item() - (-1.0 - 0.01 - 0.01 + 89 * (-0.03))) < 1e-4, r


def test_jump_cost_only_when_a_jump_starts():
    lv = GridLevel.from_index(0)
    g = GridGame(lv, 1, reward=RewardConfig(step=0.0, shaping=0.0, explore=0.0, first_use=0.0, jump=-1.0))
    r, _, _ = g.step(torch.tensor([[3, 0]]))  # pink jumps from the ground
    assert r.item() == -1.0, r
    r, _, _ = g.step(torch.tensor([[3, 0]]))  # still in the air: pressing jump again starts nothing
    assert r.item() == 0.0, r


def test_gem_features_and_gem_solver():
    from fbwg.config import LEVELS_DIR
    from fbwg.grid import LOOK_CELLS, LOOK_DOWN, LOOK_SIDE, N_BASE_VEC, N_LOOK_VEC
    from fbwg.level import load_level
    from fbwg.solver import solve
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tutg1_gems_path.txt"))
    g = GridGame(lv, 1)
    _, v = g.obs()
    gv = v[0, 0, N_BASE_VEC + N_LOOK_VEC:]
    assert gv[LOOK_CELLS + 2].item() == 1.0  # all of Pink's gems still there
    assert gv[LOOK_CELLS + 1].item() > 0  # nearest one is to the right
    g.pos[0, 0] = torch.tensor([23, 6])  # Pink two cells left of her gem at (23, 8)
    _, v = g.obs()
    look = v[0, 0, N_BASE_VEC + N_LOOK_VEC:N_BASE_VEC + N_LOOK_VEC + LOOK_CELLS].view(-1, 2 * LOOK_SIDE + 1)
    assert look[-1 - LOOK_DOWN, LOOK_SIDE + 2].item() == 1.0
    res = solve(lv, "cpu", log=None, gems=True)
    assert res["solvable"]
    g = GridGame(lv, 1, auto_reset=False)
    for a in res["actions"]:
        g.step(torch.tensor([a]))
    assert bool(g.at_door.all()) and not bool(g.gem.any())


def test_board_bonus_on_a_held_down_elevator():
    from fbwg.config import LEVELS_DIR
    from fbwg.level import load_level
    from marl.curriculum import solution_for
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tut6a_board.txt"))
    rw = RewardConfig(step=0.0, shaping=0.0, explore=0.0, first_use=0.0, door=0.0, win=0.0, ride=0.0, board=5.0)
    g = GridGame(lv, 1, reward=rw, auto_reset=False)
    total = 0.0
    for a in solution_for(lv, log=lambda *a: None):  # the solution has Pink board the held-down elevator
        r, _, _ = g.step(torch.tensor([a]))
        total += r.item()
    assert total == 5.0, total  # paid once, for Pink, not again while she stays on it


def test_random_starts_stand_on_safe_ground():
    from fbwg.config import LEVELS_DIR
    from fbwg.level import load_level
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tut3_fires.txt"))
    g = GridGame(lv, 500)
    g.random_start = 0.5
    g.reset()
    rnd = g.start_idx == -2
    assert 150 < int(rnd.sum()) < 350
    assert bool((g.start_idx[~rnd] == -1).all())
    a = torch.arange(500)[rnd]
    for h in (0, 1):
        r, c = g.pos[rnd, h, 0], g.pos[rnd, h, 1]
        assert not g.solid_static[r, c].any() and g.solid_static[r + 1, c].all()
        assert not g.deadly[h][r, c].any()
    g.step(torch.zeros(500, 2, dtype=torch.long))
    assert bool(g.alive[a].all())  # nobody starts in a spot that kills them


def test_random_doors_are_per_game_and_seen():
    from fbwg.config import LEVELS_DIR
    from fbwg.grid import DYN_CHANNELS
    from fbwg.level import load_level
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tut1_walk.txt"))
    g = GridGame(lv, 400)
    g.random_start, g.random_door = 1.0, 1.0
    g.reset()
    moved = (g.door != g.door0[None]).any(-1).any(-1)
    assert int(moved.sum()) > 300
    maps, _ = g.obs()
    mine, partner = DYN_CHANNELS.index("my door"), DYN_CHANNELS.index("partner door")
    for i in range(20):
        for h in (0, 1):
            r, c = g.door[i, h].tolist()
            assert maps[i, h, mine, r, c] == 255 and int((maps[i, h, mine] > 0).sum()) == 1
            r, c = g.door[i, 1 - h].tolist()
            assert maps[i, h, partner, r, c] == 255
    # walking onto a moved door counts, the level's own door no longer does
    g2 = GridGame(lv, 1, auto_reset=False)
    g2.door[0, 0] = torch.tensor([23, 2])  # Pink starts at (23, 1)
    g2.step(torch.tensor([[2, 0]]))
    assert bool(g2.at_door[0, 0])
    g2.reset()
    assert g2.door[0].tolist() == g2.door0.tolist()  # a new game gets the level's doors back


def test_walking_reward_pulls_only_where_the_hero_can_walk():
    from fbwg.config import LEVELS_DIR
    from fbwg.level import load_level
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tut0a_doors_middle.txt"))  # Pink: start (23, 27), door (23, 10)
    rw = RewardConfig(step=0.0, explore=0.0, first_use=0.0, door=0.0, win=0.0, shaping=1.0, gamma=1.0)
    g = GridGame(lv, 1, reward=rw, auto_reset=False)
    r_left, _, _ = g.step(torch.tensor([[1, 0]]))  # Pink one step towards her door
    r_right, _, _ = g.step(torch.tensor([[2, 0]]))  # and back
    assert r_left.item() == 1.0 and r_right.item() == -1.0  # nothing gained by going back and forth
    r_jump, _, _ = g.step(torch.tensor([[3, 0]]))  # jumping in place earns nothing (the jump cost then makes it a loss)
    assert r_jump.item() <= 0
    lv6 = GridLevel.from_grid(load_level(LEVELS_DIR / "tut6_elevator.txt"))  # Pink downstairs needs Dude
    g6 = GridGame(lv6, 1, reward=rw, auto_reset=False)
    for a in (1, 2, 2):
        r, _, _ = g6.step(torch.tensor([[a, 0]]))
        assert r.item() == 0.0  # no pull towards a door she cannot reach alone


def test_only_one_hero_holds_a_button_for_free():
    from fbwg.config import LEVELS_DIR
    from fbwg.level import load_level
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tut4_button.txt"))  # buttons at (23, 5) and (23, 23)
    rw = RewardConfig(step=0.0, shaping=0.0, explore=0.0, first_use=0.0, idle=-1.0)
    g = GridGame(lv, 1, reward=rw, auto_reset=False)
    g.pos[0, 0] = torch.tensor([23, 5])
    g.pos[0, 1] = torch.tensor([23, 4])
    r, _, _ = g.step(torch.tensor([[0, 0]]))
    assert r.item() == -1.0, r  # Pink holds for free, Dude next to her waits and pays
    g.pos[0, 1] = torch.tensor([23, 5])
    r, _, _ = g.step(torch.tensor([[0, 0]]))
    assert r.item() == -2.0, r  # both on the same button: neither is exempt


def test_box_shaping_pays_for_pushing_towards_the_target():
    from fbwg.config import LEVELS_DIR
    from fbwg.level import load_level
    lv = GridLevel.from_grid(load_level(LEVELS_DIR / "tutb0_push_tunnel.txt"))  # box at (23, 8), Dude at (23, 3)
    rw = RewardConfig(step=0.0, shaping=0.0, explore=0.0, first_use=0.0, box_shaping=1.0, gamma=1.0)
    g = GridGame(lv, 1, reward=rw, auto_reset=False)
    g.box_target = torch.tensor([[23, 12]])
    g.pos[0, 1] = torch.tensor([23, 7])  # Dude right behind the box
    r, _, _ = g.step(torch.tensor([[0, 2]]))  # Dude pushes it one cell right, towards the target
    assert g.box[0, 0].tolist() == [23, 9] and r.item() == 1.0, (g.box[0].tolist(), r.item())
    g.pos[0, 1] = torch.tensor([23, 10])
    r, _, _ = g.step(torch.tensor([[0, 1]]))  # and back: the gain is given back
    assert g.box[0, 0].tolist() == [23, 8] and r.item() == -1.0, (g.box[0].tolist(), r.item())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_platform_moves_through_walls_like_the_physics_version():
    """Level 2's elevator rises into the floor above it while its button is held (the physics
    platforms ignore tiles); the grid used to stop it there, which made level 2 unsolvable."""
    lv = GridLevel.from_index(1)
    g = GridGame(lv, 1, torch.device("cpu"), 1000, auto_reset=False)
    k = [i for i, p in enumerate(lv.platforms) if p.vertical][0]
    g.pos[0, 0] = torch.tensor([16, 17])  # pink on the button of the elevator (id 1)
    for _ in range(20):
        g.step(torch.zeros(1, 2, dtype=torch.long))
    assert int(g.pl_off[0, k]) == lv.platforms[k].away == -3
