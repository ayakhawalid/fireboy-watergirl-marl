"""T15: play many games with each final network and record what happens, for heatmaps and the
behaviour analysis (who presses which button, for how long, where the heroes die).

    python tools/record_games.py                       # 3 final networks x level 1 and 2, 256 games each
    python tools/record_games.py --games 16 --device cpu   # quick check
    python tools/record_games.py --nets checkpoints/FINAL_c_mappo/latest.pt --levels 02.txt

Games start from the real start and use sampled actions (like the final tests); --greedy uses the
most likely action instead (then all games are the same). Output in results/data/t15/ (or --out):

- <algo>_<level>.npz, one file per network and level:
    pos      (T+1, games, 2, 2) int16   row and column of Pink (hero 0) and Dude (hero 1) at each step
    alive    (T+1, games, 2)    bool
    at_door  (T+1, games, 2)    bool
    active   (T+1, games)       bool    the game was still running at this step
    lever_on (T+1, games, K)    bool    state of each lever (K = number of levers, may be 0)
    won, died_pink, died_dude, length   (games,)  how each game ended
    switches (S, 3) int: row, column, platform id of each button; levers (K, 2): row, column
    Step 0 is the start; step t is the position after the t-th move.
- events.csv: one line per game and hero, with how it ended, where the hero died (if it did),
  and for every button: how many steps the hero stood on it and the first step it did.

The game rule for buttons (fbwg/grid.py): a button is pressed exactly while a living hero stands on it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fbwg.grid import GridGame  # noqa: E402
from marl.ppo import _load_level, load_policy, pick_device  # noqa: E402

HEROES = ("pink", "dude")
DEFAULT_NETS = [f"checkpoints/FINAL_c_{a}/latest.pt" for a in ("shared", "ippo", "mappo")]


@torch.no_grad()
def record(policy, level, max_steps: int, games: int, device, greedy: bool) -> dict:
    env = GridGame(level, games, device, max_steps, auto_reset=False)
    done = torch.zeros(games, dtype=torch.bool, device=device)
    won, died_p, died_d = torch.zeros_like(done), torch.zeros_like(done), torch.zeros_like(done)
    length = torch.zeros(games, dtype=torch.long, device=device)
    K = len(level.levers)

    pos, alive, at_door, active, lever_on = [], [], [], [], []

    def snap(running):
        pos.append(env.pos.to(torch.int16).cpu())
        alive.append(env.alive.cpu())
        at_door.append(env.at_door.cpu())
        active.append(running.cpu())
        lever_on.append(env.lv_on[:, 1:1 + K].cpu())

    snap(~done)
    while not bool(done.all()):
        maps, vec = env.obs()
        a, _, _ = policy.act_env(maps, vec, greedy=greedy)
        _, d, info = env.step(a)
        new = d & ~done
        running = ~done  # the games that made this move
        won |= new & info["won"]
        died_p |= new & info["died_pink"]
        died_d |= new & info["died_dude"]
        length = torch.where(new, info["ep_len"], length)
        done |= d
        snap(running)
    st = lambda xs: torch.stack(xs).numpy()  # noqa: E731
    return {"pos": st(pos), "alive": st(alive), "at_door": st(at_door), "active": st(active),
            "lever_on": st(lever_on), "won": won.cpu().numpy(), "died_pink": died_p.cpu().numpy(),
            "died_dude": died_d.cpu().numpy(), "length": length.cpu().numpy(),
            "switches": np.array(level.switches, dtype=np.int64).reshape(-1, 3),
            "levers": np.array([(r, c) for r, c, *_ in level.levers], dtype=np.int64).reshape(-1, 2)}


def event_rows(algo: str, level_name: str, rec: dict) -> list[dict]:
    pos, alive, active = rec["pos"], rec["alive"], rec["active"]
    sw = rec["switches"]
    rows = []
    for g in range(pos.shape[1]):
        steps = np.nonzero(active[:, g])[0]  # steps at which the game was still running
        for h, name in enumerate(HEROES):
            died = bool(rec["died_pink" if h == 0 else "died_dude"][g])
            row = {"algo": algo, "level": level_name, "game": g, "hero": name,
                   "won": int(rec["won"][g]), "died": int(died), "length": int(rec["length"][g])}
            if died:
                t = int(np.nonzero(~alive[:, g, h])[0][0])  # first step the hero is dead
                row["death_row"], row["death_col"] = int(pos[t, g, h, 0]), int(pos[t, g, h, 1])
            else:
                row["death_row"] = row["death_col"] = ""
            for k, (r, c, _pid) in enumerate(sw):
                on = (alive[steps, g, h] & (pos[steps, g, h, 0] == r) & (pos[steps, g, h, 1] == c))
                row[f"button{k}_steps"] = int(on.sum())
                row[f"button{k}_first"] = int(steps[on][0]) if on.any() else ""
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Record games of the final networks (plan task T15)")
    ap.add_argument("--nets", default=",".join(DEFAULT_NETS), help="checkpoints, comma-separated")
    ap.add_argument("--levels", default="01.txt,02.txt", help="level files, comma-separated")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "results" / "data" / "t15"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(args.device)
    all_rows = []
    for net in args.nets.split(","):
        for lf in args.levels.split(","):
            cfg, _, policy = load_policy(ROOT / net, args.device, lf)
            level = _load_level(lf, 0)
            rec = record(policy, level, cfg.max_steps, args.games, dev, args.greedy)
            tag = f"{cfg.algo}_{lf[:-4]}"
            np.savez_compressed(out / f"{tag}.npz", **rec)
            rows = event_rows(cfg.algo, lf[:-4], rec)
            all_rows += rows
            print(f"{tag}: {args.games} games, won {rec['won'].mean():.1%}, "
                  f"died {(rec['died_pink'] | rec['died_dude']).mean():.1%}, "
                  f"mean length {rec['length'].mean():.1f} -> {(out / (tag + '.npz')).relative_to(ROOT) if out.is_relative_to(ROOT) else out / (tag + '.npz')}")
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"events: {(out / 'events.csv').relative_to(ROOT) if out.is_relative_to(ROOT) else out / 'events.csv'} ({len(all_rows)} lines)")


if __name__ == "__main__":
    main()
