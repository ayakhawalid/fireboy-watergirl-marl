"""T29: can level 2 be finished without some of its buttons?

MAPPO and shared PPO never stand on the last 2 buttons of level 2 (the pair on row 3, next to the doors,
which moves the horizontal platform) and still win. This solves the level with the full set of buttons
and again with that pair removed. If the second search also finds a solution, the buttons are not
needed and skipping them is a gap in the level design, not an agent mistake. The level file is not
changed: the results were made on it.

    python tools/check_level2_buttons.py            # on the GPU if there is one
    python tools/check_level2_buttons.py --device cpu
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fbwg.grid import GridLevel  # noqa: E402
from fbwg.solver import solve  # noqa: E402

NAMES = {0: ".", 1: "L", 2: "R", 3: "J", 4: "JL", 5: "JR"}


def without_buttons(level: GridLevel, row: int) -> GridLevel:
    lv = copy.deepcopy(level)
    lv.switches = [s for s in lv.switches if s[0] != row]
    return lv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default=None)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()
    level = GridLevel.from_index(1)
    print("level 2 buttons (row, column, platform):", level.switches)
    cases = [("all buttons", level),
             ("without the last 2 buttons (row 3)", without_buttons(level, 3)),
             ("without the first 2 buttons (row 16)", without_buttons(level, 16))]
    for name, lv in cases:
        print(f"\n{name}: {len(lv.switches)} buttons")
        res = solve(lv, args.device, chunk=args.chunk, both=True)
        if res["solvable"]:
            print(f"  -> solvable in {res['steps']} steps (both heroes acting at once)")
            print("  Pink:", " ".join(NAMES[a] for a, _ in res["actions"]))
            print("  Dude:", " ".join(NAMES[b] for _, b in res["actions"]))
        elif res.get("gave_up"):
            print("  -> search too big, no answer")
        else:
            print("  -> NOT solvable")


if __name__ == "__main__":
    main()
