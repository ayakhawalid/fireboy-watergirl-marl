"""Build the tutorial levels (levels/tut*.txt), one game skill each, and check
them with the solver: every lesson must be solvable, and the cooperation
lessons (button, elevator) must NOT be solvable by one hero alone.

    python tools/make_tutorials.py            build and check
    python tools/make_tutorials.py --no-check build only
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fbwg import config as C  # noqa: E402
from fbwg.level import save_level  # noqa: E402

ROWS, COLS = C.TILES_HEIGHT, C.TILES_WIDTH  # 25 x 29, same as level 1
F, PS, DS, PD, DD = C.T_FLOOR, C.T_START_PINK, C.T_START_DUDE, C.T_DOOR_PINK, C.T_DOOR_DUDE


def blank():
    g = [[0] * COLS for _ in range(ROWS)]
    g[ROWS - 1] = [F] * COLS  # floor along the bottom
    return g


def tut0a_doors_middle():
    """Doors in the middle, heroes start on the RIGHT (every older lesson had the doors to the right).
    Trained with random starts, so a hero must read where its door is."""
    g = blank()
    g[23][27], g[23][25] = PS, DS
    g[23][10], g[23][16] = PD, DD
    return g


def tut0b_two_floors():
    """A ledge 3 tiles up on the left (one jump from the floor). Pink's door is up on the ledge,
    Dude's down on the right; each starts on the other's floor, so both must change floors."""
    g = blank()
    for c in range(0, 13):
        g[21][c] = F  # ledge: heroes stand on row 20
    g[23][24], g[20][2] = PS, DS
    g[20][4], g[23][20] = PD, DD
    return g


def tut1_walk():
    g = blank()
    g[23][1], g[23][3] = PS, DS
    g[23][20], g[23][24] = PD, DD
    return g


def tut2_jumps():
    g = blank()
    g[23][1], g[23][3] = PS, DS
    g[23][9] = F  # 1-tile step
    for r in (22, 23):
        g[r][13] = F  # 2-tile step
    for r in (21, 22, 23):
        for c in range(17, COLS):
            g[r][c] = F  # 3-tile ledge with the doors on top
    g[20][23], g[20][26] = PD, DD
    return g


def tut3_fires():
    g = blank()
    g[23][1], g[23][3] = PS, DS
    for c in (6, 7, 8):
        g[24][c] = C.T_FIRE_PURPLE  # safe for Pink, deadly for Dude
    for c in (13, 14, 15):
        g[24][c] = C.T_FIRE_BLUE  # safe for Dude, deadly for Pink
    for c in (20, 21, 22):
        g[24][c] = C.T_FIRE_GREEN  # deadly for both
    g[23][25], g[23][27] = PD, DD
    return g


def _gate(g, trigger_left, trigger_right):
    """Two rooms split by a wall at column 14 with a 4-tall gate (rows 20-23)
    that moves up 3 tiles while it is switched away (opening rows 21-23)."""
    for r in range(0, 17):
        g[r][14] = F
    g[20][14] = 1104  # vertical platform, id 1, moves up, 4 tall
    if trigger_left:
        g[23][trigger_left[0]] = trigger_left[1]
    if trigger_right:
        g[23][trigger_right[0]] = trigger_right[1]


def tut4_button():
    g = blank()
    _gate(g, (5, 81), (23, 81))  # a button in each room, far from the gate (one hero cannot make it alone)
    g[23][1], g[23][2] = PS, DS
    g[23][26], g[23][27] = PD, DD
    return g


def tut5_lever():
    g = blank()
    _gate(g, (3, 711), None)  # lever (id 1, on): walk LEFT into it to open the gate for good
    g[23][5], g[23][6] = PS, DS
    g[23][24], g[23][26] = PD, DD
    return g


def tut6_elevator():
    g = blank()
    for c in range(0, 25):
        g[18][c] = F  # upper floor (heroes stand on row 17)
    g[18][25] = 1110  # 2-wide elevator in the gap at columns 25-26, goes down 3 while a button is held
    g[23][8] = 81  # button downstairs, far from the elevator
    g[17][20] = 81  # button upstairs, next to the elevator
    g[23][1], g[23][3] = PS, DS
    g[17][3], g[17][5] = PD, DD
    return g


def _elevator_room():
    g = blank()
    for c in range(0, 25):
        g[18][c] = F  # upper floor (heroes stand on row 17)
    g[18][25] = 1110  # 2-wide elevator at columns 25-26, goes down 3 while a button is held
    g[17][3], g[17][5] = PD, DD
    return g


def tut6a0_walk_on():
    """The elevator handoff at its easiest: Pink stands on a ledge exactly as high as the lowered
    elevator, so boarding is one step right (no jump). Dude must step onto the button and hold it
    until she is on, then step off so it carries her up. No bottom button to distract her.
    With the elevator up, the floor above the ledge blocks her jump, so she still needs Dude."""
    g = _elevator_room()
    for r in range(21, 24):
        for c in range(21, 25):
            g[r][c] = F  # ledge: Pink stands on row 20, level with the lowered elevator's top
    g[17][20] = 81
    g[17][21], g[20][23] = DS, PS
    return g


def tut6a_board():
    """The elevator handoff alone: Dude steps onto the top button and holds it while Pink
    climbs onto the lowered elevator, then steps off so it carries her up."""
    g = _elevator_room()
    g[23][8], g[17][20] = 81, 81  # same buttons as lesson 6 (the bottom one is too far to help Pink here)
    g[17][21], g[23][23] = DS, PS
    return g


def tut6b_hold():
    """Both handoffs: Pink holds the bottom button so Dude can board, then Dude holds the
    top one for Pink. (The full lesson 6 adds the walk from the far start.)"""
    g = _elevator_room()
    g[23][8], g[17][20] = 81, 81
    g[23][9], g[23][23] = PS, DS
    return g


def _mirror(g):
    return [list(reversed(row)) for row in g]


def tutf2_zigzag_left():
    """Z1 mirrored: left along the bottom, up, back RIGHT to the doors."""
    return _mirror(tutz1_two_floors_zigzag())


def tutf3_zigzag_left():
    return _mirror(tutz2_three_floors_zigzag())


def tutf3_same_side():
    """Three floors, both climbs on the right: right, up, right again, up, then left to the doors
    (not every route zigzags)."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A, open on the right
        g[16][c] = F  # floor B, open on the right
    g[23][24] = F  # step up to floor A
    g[19][24] = F  # step up to floor B
    g[23][1], g[23][3] = PS, DS
    g[15][4], g[15][6] = PD, DD
    return g


def tutf3_same_side_left():
    return _mirror(tutf3_same_side())


def tutf4_zigzag_left():
    return _mirror(tutz_zigzag_tower())


def tutf4_mixed():
    """Four floors, climbs right, right, then left: the route turns only once."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A, open on the right
        g[16][c] = F  # floor B, open on the right
    for c in range(6, COLS):
        g[12][c] = F  # floor C, open on the left
    g[23][24] = F
    g[19][24] = F
    g[15][4] = F  # step up to floor C, on the left of floor B
    g[23][1], g[23][3] = PS, DS
    g[11][20], g[11][22] = PD, DD
    return g


def tutf4_mixed_left():
    return _mirror(tutf4_mixed())


def tutd2_down():
    """Going DOWN: start on floor A, doors on the bottom under it. Walk away from the doors to the open
    edge, drop off, then walk back under the floor to the doors."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A, open on the right
    g[23][24] = F
    g[19][8], g[19][10] = PS, DS
    g[23][4], g[23][6] = PD, DD
    return g


def tutd2_down_left():
    return _mirror(tutd2_down())


def tutd3_down():
    """Zigzag DOWN three floors: start on floor B, doors on the bottom: left to B's open edge, drop,
    right to A's open edge, drop, back left to the doors."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A, open on the right
    for c in range(6, COLS):
        g[16][c] = F  # floor B, open on the left
    g[23][24] = F
    g[19][4] = F
    g[15][18], g[15][20] = PS, DS
    g[23][8], g[23][10] = PD, DD
    return g


def tutd3_down_left():
    return _mirror(tutd3_down())


def tutb0_push_tunnel():
    """Pushing, before anything else: the box sits in a low tunnel (no room to jump), so the only way
    forward is to walk into it and push it. Out of the tunnel it becomes the step up to the ledge.
    (In B1 the heroes jumped over the box instead of pushing it.)"""
    g = blank()
    for c in range(0, 16):
        g[22][c] = F  # tunnel ceiling: heroes in it stand on row 23 with no headroom
    for r in range(20, 24):
        for c in range(20, COLS):
            g[r][c] = F  # ledge: stand on row 19
    g[23][1], g[23][3] = PS, DS
    g[23][8] = C.T_BOX
    g[19][24], g[19][26] = PD, DD
    return g


def tutb3_box_to_hole():
    """Level 1's box section on its own: the box sits on a small ledge on the right; push it LEFT off
    the ledge and along the floor until it is under the hole in the ceiling, stand on it and climb
    through the hole to the doors. (On level 1 the heroes went straight to the hole without the box.)"""
    g = [[0] * COLS for _ in range(ROWS)]
    for c in range(COLS):
        if c not in (3, 4):
            g[3][c] = F  # top floor with a hole at columns 3-4 (heroes stand on row 2)
        g[7][c] = F  # middle floor (heroes stand on row 6)
    for r in range(8, ROWS):
        for c in range(COLS):
            g[r][c] = F  # solid below: nothing else to wander into
    for c in range(16, 22):
        g[6][c] = F  # small ledge (stand on row 5) with the box on it
    g[5][18] = C.T_BOX
    g[6][24], g[6][26] = PS, DS
    g[2][20], g[2][22] = PD, DD
    return g


def tuth0_hole_drill():
    """The climb through a ceiling hole on its own: a fixed step (not a box) stands next to the hole.
    Up through the hole is jump-left from the step, keep rising, then step right onto the floor above:
    precise timing, so it gets its own drill before the box version."""
    g = tutb3_box_to_hole()
    for c in range(16, 22):
        g[6][c] = 0  # no ledge
    g[5][18] = 0
    g[6][5] = F  # fixed step where the box would be
    g[6][24], g[6][26] = 0, 0
    g[6][10], g[6][12] = PS, DS
    return g


def tuth00_on_the_step():
    """The hole climb from the first step of every game: Pink starts ON the step next to the hole, Dude
    right beside it. Up is jump-left into the hole, then right at the top of the jump onto the floor
    (going on left lands on the small piece left of the hole, which only leads back down)."""
    g = tuth0_hole_drill()
    g[6][10], g[6][12] = 0, 0
    g[5][5], g[6][7] = PS, DS
    return g


def tuth1_hole_climb():
    """Up through a hole in the ceiling: the box already stands next to the hole (cols 3-4); stand on
    it and jump up through the hole to the doors. No ledge to push the box to (in B3 the heroes pushed
    the box away from the hole, to the ledge, out of habit from B1/B2)."""
    g = tutb3_box_to_hole()
    for c in range(16, 22):
        g[6][c] = 0  # no ledge
    g[5][18] = 0
    g[6][5] = C.T_BOX  # where level 1's solution puts it
    g[6][24], g[6][26] = 0, 0
    g[6][10], g[6][12] = PS, DS
    return g


def _hole_room(ceil, hole, step, starts, doors, solid_below=True):
    """The H0 drill anywhere on the map: a ceiling on row `ceil` with a 2-wide hole at columns
    hole, hole+1, the floor 4 rows lower (heroes stand on row ceil+3) and a fixed step at column `step`
    next to the hole. Doors on top of the ceiling (row ceil-1)."""
    g = [[0] * COLS for _ in range(ROWS)]
    for c in range(COLS):
        if c not in (hole, hole + 1):
            g[ceil][c] = F
        g[ceil + 4][c] = F
    if solid_below:
        for r in range(ceil + 5, ROWS):
            g[r] = [F] * COLS
    g[ceil + 3][step] = F
    (g[ceil + 3][starts[0]], g[ceil + 3][starts[1]]) = PS, DS
    (g[ceil - 1][doors[0]], g[ceil - 1][doors[1]]) = PD, DD
    return g


# H00/H0/H1 always have the hole at columns 3-4 (step at 5). The same climb with the hole elsewhere
# (other columns, other rows, mirrored), so the climb is tied to seeing a hole, not to one spot.
def tuth2_hole_right():
    return _mirror(tuth0_hole_drill())  # hole at 24-25, step at 23: jump-right, then left at the top


def tuth2_hole_middle():
    return _hole_room(3, 13, 15, (21, 23), (4, 6))


def tuth2_hole_low():
    return _hole_room(20, 3, 5, (10, 12), (20, 22), solid_below=False)  # open map above, bottom rows


def tuth2_hole_low_right():
    return _hole_room(20, 20, 19, (6, 8), (5, 7), solid_below=False)  # step LEFT of the hole


def tuth3_hole_too_high():
    """Contrast to the H lessons: the heroes start on a block right under a 5-wide hole in the ceiling,
    but the hole is 7 rows up (a jump rises 3), so jumping under it goes nowhere. The way up is to the
    right: off the block, up three steps, onto the ceiling. Level 2 (2026-12-08): from the middle block
    the heroes hopped under the unreachable hole in the top floor instead of jumping right onto the swing."""
    g = [[0] * COLS for _ in range(ROWS)]
    for c in range(COLS):
        if not 11 <= c <= 15 and c <= 24:
            g[10][c] = F  # ceiling, hole at 11-15, open at 25-28
        g[20][c] = F
    for r in range(21, ROWS):
        g[r] = [F] * COLS
    for c in range(11, 16):
        g[18][c] = g[19][c] = F  # the block (heroes stand on row 17)
    for r, cs in ((17, (19, 20)), (14, (22, 23)), (12, (25, 26))):
        for c in cs:
            g[r][c] = F  # steps up to the ceiling's right end
    (g[17][12], g[17][14]) = PS, DS
    (g[9][19], g[9][21]) = PD, DD
    return g


def tuth3_hole_too_high_left():
    return _mirror(tuth3_hole_too_high())


def _level_until(file, pink, dude):
    """A real level exactly, but with the doors where the solver's route has the heroes at some step."""
    from fbwg.level import load_level
    g = [list(row) for row in load_level(C.LEVELS_DIR / file)]
    for row in g:
        for c, v in enumerate(row):
            if v in (PD, DD):
                row[c] = 0
    (g[pink[0]][pink[1]], g[dude[0]][dude[1]]) = PD, DD
    return g


# Level 2 in pieces (2026-12-08), as level 1: its reverse curriculum swung between 29% and 63% and from the
# middle block (route step 120) the heroes hopped under the top floor's unreachable hole. The walking-distance
# shaping assumes each hero alone with platforms at rest, and alone neither can reach its door on level 2,
# so in the middle of the level the shaping points nowhere; with doors moved along the route it does.
def tutl2a_right():
    return _level_until("02.txt", (16, 23), (16, 21))  # step 61: over the crossed fires, up the right side


def tutl2b_gate():
    return _level_until("02.txt", (16, 4), (16, 10))  # step 91: through the elevator gate (button 1)


def tutl2c_block():
    return _level_until("02.txt", (10, 12), (9, 5))  # step 120: up the left side, onto the block and swing


def tutl2d_stairs():
    return _level_until("02.txt", (4, 24), (3, 23))  # step 166: block -> right swing -> stairs to the top


def _level1_until(pink, dude):
    """Level 1 exactly, but the doors stand where the solver's route has the heroes at some step, so the
    lesson is level 1's first part. Level 1's own training starts games along the route from the end
    backwards and never got past the box section (60 steps before the end), so the first 190 steps
    of the 248 were never practised: from the real start the heroes hopped in place."""
    from fbwg.level import load_level
    g = [list(row) for row in load_level(C.LEVELS_DIR / "01.txt")]
    for row in g:
        for c, v in enumerate(row):
            if v in (PD, DD):
                row[c] = 0
    (g[pink[0]][pink[1]], g[dude[0]][dude[1]]) = PD, DD
    return g


def tutl1a_bottom():
    return _level1_until((17, 24), (17, 21))  # route step 63: along the bottom, over the fires, up the stairs


def tutl1b_lever():
    return _level1_until((16, 10), (15, 6))  # step 93: back left on the second floor, the lever


def tutl1c_platforms():
    return _level1_until((6, 23), (11, 25))  # step 162: the platforms and the button, before the box


def tutb1_box_step():
    """The doors are on a ledge 4 tiles up; a jump reaches only 3. Push the box against the ledge,
    stand on it, jump up. (Level 1 needs a box as a step.)"""
    g = blank()
    for r in range(20, 24):
        for c in range(20, COLS):
            g[r][c] = F  # ledge: heroes stand on row 19
    g[23][2], g[23][4] = PS, DS
    g[23][12] = C.T_BOX
    g[19][24], g[19][26] = PD, DD
    return g


def tutb2_box_drop():
    """Closer to level 1: the box sits on a shelf; push it LEFT off the shelf into the pit, then on
    along the pit floor to the ledge (4 tiles up, doors on top) and use it as the step."""
    g = blank()
    for r in range(21, 24):
        for c in range(12, COLS):
            g[r][c] = F  # shelf on the right: heroes stand on row 20
    for r in range(20, 24):
        for c in range(0, 4):
            g[r][c] = F  # ledge on the left: heroes stand on row 19, 4 above the pit floor
    g[20][18] = C.T_BOX
    g[20][22], g[20][24] = PS, DS
    g[19][1], g[19][2] = PD, DD
    return g


def tutz1_two_floors_zigzag():
    """Zigzag, smallest step: right along the bottom, up the step, back LEFT to the doors."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A (stand on row 19), open on the right
    g[23][24] = F  # step up to floor A
    g[23][1], g[23][3] = PS, DS
    g[19][4], g[19][6] = PD, DD
    return g


def tutz2_three_floors_zigzag():
    """Zigzag over three floors: right, up, left, up, then right to the doors."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A
    for c in range(6, COLS):
        g[16][c] = F  # floor B (stand on row 15), open on the left
    g[23][24] = F
    g[19][4] = F
    g[23][1], g[23][3] = PS, DS
    g[15][22], g[15][24] = PD, DD
    return g


def tutz_zigzag_tower():
    """Several floors joined by steps on alternating sides: the way up zigzags (right, up, left, up,
    right, up, left). The doors are straight above the start, so walking towards them only leads to
    the wall under them; level 1's route zigzags like this."""
    g = blank()
    for c in range(0, 23):
        g[20][c] = F  # floor A (stand on row 19), open on the right
    for c in range(6, COLS):
        g[16][c] = F  # floor B (stand on row 15), open on the left
    for c in range(0, 23):
        g[12][c] = F  # floor C (stand on row 11), open on the right
    g[23][24] = F  # step up to floor A, on the right (2 cells from its edge: a jump reaches 3 up, 2 across)
    g[19][4] = F  # step up to floor B, on the left
    g[15][24] = F  # step up to floor C, on the right
    g[23][1], g[23][3] = PS, DS
    g[11][4], g[11][6] = PD, DD
    return g


GP, GD = C.T_CRYSTAL_PURPLE, C.T_CRYSTAL_BLUE  # Pink's gems, Dude's gems


def tutg1_gems_path():
    g = tut1_walk()  # gems lie on each hero's way to its door
    g[23][8], g[23][14] = GP, GP
    g[23][11], g[23][18] = GD, GD
    return g


def tutg2_gems_jump():
    g = tut1_walk()  # gems float above the path: jump to take them
    g[21][8], g[20][14] = GP, GP
    g[21][11], g[20][18] = GD, GD
    return g


def _gems_behind(pink_gem_col, dude_gem_col):
    g = blank()  # like G3: the doors are ahead, one gem each behind the start, one each on the way
    g[23][8], g[23][10] = PS, DS
    g[23][20], g[23][24] = PD, DD
    g[23][pink_gem_col], g[23][dude_gem_col] = GP, GD
    g[21][13], g[21][15] = GP, GD
    return g


def tutg3a_gem_one_back():
    """G3 in small steps: the gem behind each hero is only 1-2 steps back."""
    return _gems_behind(6, 9)


def tutg3b_gem_three_back():
    return _gems_behind(5, 7)


def tutg3_gems_behind():
    g = blank()  # gems behind the start: turn back first, then go to the door
    g[23][8], g[23][10] = PS, DS
    g[23][20], g[23][24] = PD, DD
    g[23][1], g[23][4] = GP, GD
    g[21][13], g[21][15] = GP, GD
    return g


def tutg4_gems_fire():
    g = tut3_fires()  # each hero's gem sits over the fire only that hero survives
    g[22][7] = GP  # over the purple fire (safe for Pink)
    g[22][14] = GD  # over the blue fire (safe for Dude)
    g[20][21] = GP  # high over the green fire (deadly for both): jump across
    return g


LESSONS = {
    "tut0a_doors_middle.txt": (tut0a_doors_middle, False),
    "tut0b_two_floors.txt": (tut0b_two_floors, False),
    "tut1_walk.txt": (tut1_walk, False),
    "tut2_jumps.txt": (tut2_jumps, False),
    "tut3_fires.txt": (tut3_fires, False),
    "tut4_button.txt": (tut4_button, True),
    "tut5_lever.txt": (tut5_lever, False),
    "tut6_elevator.txt": (tut6_elevator, True),
    "tut6a0_walk_on.txt": (tut6a0_walk_on, True),
    "tut6a_board.txt": (tut6a_board, True),
    "tut6b_hold.txt": (tut6b_hold, True),
    "tutz1_two_floors_zigzag.txt": (tutz1_two_floors_zigzag, False),
    "tutz2_three_floors_zigzag.txt": (tutz2_three_floors_zigzag, False),
    "tutz_zigzag_tower.txt": (tutz_zigzag_tower, False),
    "tutf2_zigzag_left.txt": (tutf2_zigzag_left, False),
    "tutf3_zigzag_left.txt": (tutf3_zigzag_left, False),
    "tutf3_same_side.txt": (tutf3_same_side, False),
    "tutf3_same_side_left.txt": (tutf3_same_side_left, False),
    "tutf4_zigzag_left.txt": (tutf4_zigzag_left, False),
    "tutf4_mixed.txt": (tutf4_mixed, False),
    "tutf4_mixed_left.txt": (tutf4_mixed_left, False),
    "tutd2_down.txt": (tutd2_down, False),
    "tutd2_down_left.txt": (tutd2_down_left, False),
    "tutd3_down.txt": (tutd3_down, False),
    "tutd3_down_left.txt": (tutd3_down_left, False),
    "tutb0_push_tunnel.txt": (tutb0_push_tunnel, False),
    "tutb1_box_step.txt": (tutb1_box_step, False),
    "tutb2_box_drop.txt": (tutb2_box_drop, False),
    "tuth00_on_the_step.txt": (tuth00_on_the_step, False),
    "tuth0_hole_drill.txt": (tuth0_hole_drill, False),
    "tuth1_hole_climb.txt": (tuth1_hole_climb, False),
    "tutb3_box_to_hole.txt": (tutb3_box_to_hole, False),
    "tuth2_hole_right.txt": (tuth2_hole_right, False),
    "tuth2_hole_middle.txt": (tuth2_hole_middle, False),
    "tuth2_hole_low.txt": (tuth2_hole_low, False),
    "tuth2_hole_low_right.txt": (tuth2_hole_low_right, False),
    "tuth3_hole_too_high.txt": (tuth3_hole_too_high, False),
    "tuth3_hole_too_high_left.txt": (tuth3_hole_too_high_left, False),
    "tutl2a_right.txt": (tutl2a_right, False),
    "tutl2b_gate.txt": (tutl2b_gate, False),
    "tutl2c_block.txt": (tutl2c_block, False),
    "tutl2d_stairs.txt": (tutl2d_stairs, False),
    "tutl1a_bottom.txt": (tutl1a_bottom, False),
    "tutl1b_lever.txt": (tutl1b_lever, False),
    "tutl1c_platforms.txt": (tutl1c_platforms, False),
    "tutg1_gems_path.txt": (tutg1_gems_path, False),
    "tutg2_gems_jump.txt": (tutg2_gems_jump, False),
    "tutg3a_gem_one_back.txt": (tutg3a_gem_one_back, False),
    "tutg3b_gem_three_back.txt": (tutg3b_gem_three_back, False),
    "tutg3_gems_behind.txt": (tutg3_gems_behind, False),
    "tutg4_gems_fire.txt": (tutg4_gems_fire, False),
}


def main():
    check = "--no-check" not in sys.argv
    for name, (make, coop) in LESSONS.items():
        grid = make()
        save_level(C.LEVELS_DIR / name, grid)
        if not check:
            print("saved", name)
            continue
        import fbwg.solver as S
        from fbwg.grid import GridLevel

        lv = GridLevel.from_grid(grid)
        S.JOINT_ACTIONS = [(0, 0)] + [(a, 0) for a in range(1, 6)] + [(0, a) for a in range(1, 6)]
        both = S.solve(lv, log=None)
        line = f"{name:22s} both heroes: {'solvable in ' + str(both['steps']) + ' steps' if both['solvable'] else 'NOT SOLVABLE'}"
        if lv.crystals:
            wg = S.solve(lv, log=None, gems=True)
            line += f" | with all {len(lv.crystals)} gems: {'solvable in ' + str(wg['steps']) + ' steps' if wg['solvable'] else 'NOT SOLVABLE'}"
        if coop:
            alone = []
            for h in (0, 1):
                S.JOINT_ACTIONS = [(a, 0) if h == 0 else (0, a) for a in range(6)]
                r = S.solve(lv, log=None, goal_fn=lambda g, h=h: g.at_door[:, h])
                alone.append(r["solvable"])
            line += f" | alone: Pink {'CAN' if alone[0] else 'cannot'}, Dude {'CAN' if alone[1] else 'cannot'} reach its door"
        print(line)


if __name__ == "__main__":
    main()
