"""Heatmaps and behaviour tables from the games recorded by tools/record_games.py.

    python tools/heatmaps.py                         # reads results/data/behaviour/
    python tools/heatmaps.py --data <folder> --out <folder>

Writes, for every level that was recorded:
  report/figures/heatmap_level<n>.png   where each hero spends its time (log colour scale, over all steps of all
                                    games), drawn over the level; black crosses mark where heroes died
and one table for all levels:
  report/tables/behaviour_table.md    per method and level: wins, deaths, game length, and for every button who
                                    stands on it, for how long, and how often no hero uses it

A button counts as "used" by a hero in a game if the hero stands on it for at least USED steps (a hero
that only runs over a button presses it for 1-2 steps on the way).
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from marl.ppo import _load_level  # noqa: E402

METHODS = {"shared": "Shared PPO", "ippo": "IPPO", "mappo": "MAPPO"}
HEROES = ("pink", "dude")
HERO_NAME = {"pink": "Pink", "dude": "Dude"}
USED = 3  # steps on a button that count as using it
POOL = {2: "#E4572E", 3: "#2E86DE", 4: "#4CAF50"}  # fire, water, goo pools in GridLevel.fire


def background(ax, lv) -> None:
    solid = np.array(lv.solid, dtype=float)
    ax.imshow(np.zeros_like(solid), cmap=ListedColormap(["#F2F2F2"]), vmin=0, vmax=1)
    ax.imshow(np.where(solid > 0, 1.0, np.nan), cmap=ListedColormap(["#3A3A40"]), vmin=0, vmax=1)


def pools(ax, lv) -> None:
    """Fire, water and goo, drawn over the heat (each is a single row of tiles)."""
    fire = np.array(lv.fire)
    for code, color in POOL.items():
        ax.imshow(np.where(fire == code, 1.0, np.nan), cmap=ListedColormap([color]), vmin=0, vmax=1, alpha=0.9)


def marks(ax, lv) -> None:
    for k, (r, c, _pid) in enumerate(lv.switches):
        ax.add_patch(plt.Rectangle((c - 0.5, r + 0.15), 1, 0.35, color="#F4D03F", ec="black", lw=0.4))
        ax.text(c, r - 0.75, f"B{k}", ha="center", va="center", fontsize=6, color="black",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
    for r, c, *_ in lv.levers:
        ax.plot(c, r, marker="^", color="#F4D03F", mec="black", mew=0.5, ms=4)
    for (r, c), name in zip(lv.doors, ("P", "D")):
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#00B894", lw=1.1))
        ax.text(c, r - 1.3, name, ha="center", va="center", fontsize=6.5, color="#00B894", fontweight="bold")


def heatmap(level_name: str, data: Path, out: Path) -> bool:
    files = {a: data / f"{a}_{level_name}.npz" for a in METHODS}
    files = {a: f for a, f in files.items() if f.exists()}
    if not files:
        return False
    lv = _load_level(f"{level_name}.txt", 0)
    # about 5.9 in wide, shown 4.7 in wide in the report (w80): 8.5-pt text prints at about 7 pt
    fig, axes = plt.subplots(2, len(files), figsize=(1.75 * len(files) + 0.7, 3.3), squeeze=False,
                             layout="constrained")
    counts = {}
    for a, f in files.items():
        d = np.load(f)
        pos, alive, active = d["pos"], d["alive"], d["active"]
        for h, hero in enumerate(HEROES):
            m = active & alive[:, :, h]
            r, c = pos[:, :, h, 0][m], pos[:, :, h, 1][m]
            grid = np.zeros((lv.rows, lv.cols))
            np.add.at(grid, (r, c), 1)
            dead = (~alive[:, :, h]) & np.concatenate([np.zeros((1, alive.shape[1]), bool), alive[:-1, :, h]])
            counts[(a, hero)] = (grid / grid.sum(), pos[:, :, h][dead])
    vmax = max(g.max() for g, _ in counts.values())
    vmin = vmax * 1e-4
    for j, a in enumerate(files):
        for i, hero in enumerate(HEROES):
            ax = axes[i, j]
            grid, deaths = counts[(a, hero)]
            background(ax, lv)
            im = ax.imshow(np.where(grid > 0, grid, np.nan), cmap="magma", norm=LogNorm(vmin=vmin, vmax=vmax),
                           alpha=0.9)
            pools(ax, lv)
            marks(ax, lv)
            if len(deaths):
                ax.scatter(deaths[:, 1], deaths[:, 0], marker="x", color="black", s=10, lw=0.8)
            ax.set_title(f"{METHODS[a]}: {HERO_NAME[hero]}" + (f" ({len(deaths)} deaths)" if len(deaths) else ""),
                         fontsize=8.5, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
    # no title in the image: the report caption says what it shows (level, games per method)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, aspect=25, pad=0.02)
    cb.set_label("share of all steps spent on the tile (log scale)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    fig.savefig(out / f"heatmap_level{int(level_name)}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    return True


def behaviour(data: Path) -> str:
    rows = list(csv.DictReader(open(data / "events.csv", newline="")))
    lines = ["# Behaviour of the final networks", "",
             f"Games from the real start with sampled actions. A hero \"uses\" a button if it stands on it for at least",
             f"{USED} steps in a game; \"no one\" is the share of games in which neither hero uses it. Steps on: mean",
             "over the games in which that hero uses the button. Made by `python tools/heatmaps.py`.", ""]
    for level in sorted({r["level"] for r in rows}):
        lv_rows = [r for r in rows if r["level"] == level]
        lv = _load_level(f"{level}.txt", 0)
        lines += [f"## Level {int(level)}", "",
                  "| Method | Games | Won | Pink died | Dude died | Mean length (won games) |", "|---|---|---|---|---|---|"]
        for a in METHODS:
            rs = [r for r in lv_rows if r["algo"] == a]
            if not rs:
                continue
            p = [r for r in rs if r["hero"] == "pink"]
            dd = [r for r in rs if r["hero"] == "dude"]
            won = [int(r["length"]) for r in p if r["won"] == "1"]
            lines.append(f"| {METHODS[a]} | {len(p)} | {100 * len(won) / len(p):.0f}% | "
                         f"{100 * st.mean(int(r['died']) for r in p):.0f}% | {100 * st.mean(int(r['died']) for r in dd):.0f}% | "
                         + (f"{st.mean(won):.0f}" if won else "-") + " |")
        lines += ["", "| Method | Button (row, col) | Used by Pink | Used by Dude | No one | Steps on (Pink / Dude) | First use (step) |",
                  "|---|---|---|---|---|---|---|"]
        for a in METHODS:
            rs = [r for r in lv_rows if r["algo"] == a]
            if not rs:
                continue
            games = sorted({r["game"] for r in rs}, key=int)
            by = {(r["game"], r["hero"]): r for r in rs}
            for k, (r0, c0, _pid) in enumerate(lv.switches):
                key = f"button{k}_steps"
                used = {h: [g for g in games if int(by[(g, h)][key]) >= USED] for h in HEROES}
                nobody = [g for g in games if not any(g in used[h] for h in HEROES)]
                on = {h: [int(by[(g, h)][key]) for g in used[h]] for h in HEROES}
                first = [int(by[(g, h)][f"button{k}_first"]) for h in HEROES for g in used[h]]
                lines.append(f"| {METHODS[a]} | B{k} ({r0}, {c0}) | {100 * len(used['pink']) / len(games):.0f}% | "
                             f"{100 * len(used['dude']) / len(games):.0f}% | {100 * len(nobody) / len(games):.0f}% | "
                             + " / ".join(f"{st.mean(on[h]):.0f}" if on[h] else "-" for h in HEROES) + " | "
                             + (f"{st.median(first):.0f}" if first else "-") + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "results" / "data" / "behaviour"))
    ap.add_argument("--out", default=str(ROOT / "report"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    levels = sorted({f.stem.split("_", 1)[1] for f in data.glob("*.npz")})
    for level in levels:
        if heatmap(level, data, out / "figures"):
            print(f"wrote {out / 'figures' / f'heatmap_level{int(level)}.png'}")
    (out / "tables" / "behaviour_table.md").write_text(behaviour(data), encoding="utf-8")
    print(f"wrote {out / 'tables' / 'behaviour_table.md'}")


if __name__ == "__main__":
    main()
