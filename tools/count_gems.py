"""Count the gems the final networks collect on levels 1 and 2 (the "Gems" part of the behaviour section).

    python tools/count_gems.py          -> results/data/behaviour/gems.txt

Plays 256 games with sampled actions per final network of E1 seed 1 (checkpoints/FINAL_c_<method>/latest.pt)
and level, on the CPU, and writes for the won games how many gems were collected, and how often each gem
was collected. Gems are given as (row, column, owner). Takes a few minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fbwg.grid import GridGame  # noqa: E402
from marl.ppo import load_policy  # noqa: E402

GAMES = 256
OUT = ROOT / "results" / "data" / "behaviour" / "gems.txt"


def main() -> None:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    out = []
    for algo in ("shared", "ippo", "mappo"):
        for lvf in ("01.txt", "02.txt"):
            cfg, level, policy = load_policy(str(ROOT / f"checkpoints/FINAL_c_{algo}/latest.pt"), "cpu", lvf)
            env = GridGame(level, GAMES, dev, cfg.max_steps, auto_reset=False)
            gems = level.crystals
            done = torch.zeros(GAMES, dtype=torch.bool)
            won = torch.zeros(GAMES, dtype=torch.bool)
            left = torch.zeros(GAMES, len(gems), dtype=torch.bool)  # gem still there when the game ended
            with torch.no_grad():
                while not bool(done.all()):
                    maps, vec = env.obs()
                    a, _, _ = policy.act_env(maps, vec, greedy=False)
                    _, d, info = env.step(a)
                    new = d & ~done
                    won |= new & info["won"]
                    for k, (r, c, _o) in enumerate(gems):
                        left[new, k] = env.gem[new, r, c]
                    done |= d
            got = (~left).sum(1).float()
            w = won
            line = (f"{algo:6s} level {lvf[:2]}: {len(gems)} gems; won {int(w.sum())}/{GAMES}; "
                    f"gems collected per won game: mean {got[w].mean():.2f}, min {int(got[w].min())}, "
                    f"max {int(got[w].max())}; won games with ALL gems: {int((got[w] == len(gems)).sum())}")
            per = ", ".join(f"({r},{c},{'Pink' if o == 0 else 'Dude'}) {100 * (~left[w, k]).float().mean():.0f}%"
                            for k, (r, c, o) in enumerate(gems))
            print(line)
            print("   each gem collected in won games:", per, flush=True)
            out += [line, "   each gem collected in won games: " + per]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
