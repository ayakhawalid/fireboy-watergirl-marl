"""E2 table and figures (plan task T17), from results/data/e2_results.csv and the run logs.

    python tools/e2_report.py

Writes:
  report/tables/E2_table.md          win rate and steps to 90% per setting and method (the E2 search)
  report/figures/e2_sensitivity.png  win rate against learning rate and entropy coefficient
  report/figures/e2_curves.png       learning curves (mean of the 2 seeds) of base, lr_high and ent_high
If results/data/e2_final_results.csv exists, the table also gets the E2 final runs (3 seeds, 8M steps)
and report/figures/e2_final.png shows their learning curves.
"""
from __future__ import annotations

import csv
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from plot import METHODS, load, smooth  # noqa: E402

SEARCH = ROOT / "results" / "data" / "e2_results.csv"
FINAL = ROOT / "results" / "data" / "e2_final_results.csv"
TABLES, FIGURES = ROOT / "report" / "tables", ROOT / "report" / "figures"
COLORS = {"shared": "#2471A3", "ippo": "#C8452B", "mappo": "#3D8C40"}
ORDER = ["base", "lr_low", "lr_high", "ent_low", "ent_high", "clip_low", "clip_high", "rollout_long"]
LABEL = {"base": "base (course settings)", "lr_low": "lr 1e-4", "lr_high": "lr 6e-4", "ent_low": "entropy 0.003",
         "ent_high": "entropy 0.03", "clip_low": "clip 0.1", "clip_high": "clip 0.3", "rollout_long": "rollout 16"}
LR = {"lr_low": 1e-4, "base": 2.5e-4, "lr_high": 6e-4}
ENT = {"ent_low": 0.003, "base": 0.01, "ent_high": 0.03}


def read(path: Path, mode: str) -> dict[tuple[str, str], list[dict]]:
    """Rows of one test mode, grouped by (variant, algo), sorted by seed."""
    out: dict[tuple[str, str], list[dict]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"] == mode:
                out.setdefault((row["variant"], row["algo"]), []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: int(r["seed"]))
    return out


def pct(rows: list[dict]) -> str:
    wins = [float(r["win_rate"]) for r in rows]
    each = " / ".join(f"{100 * w:.0f}" for w in wins)
    return f"**{100 * st.mean(wins):.0f}%** ({each})"


def to90(rows: list[dict]) -> str:
    vals = [r["steps_to_90"] for r in rows]
    got = [int(v) for v in vals if v]
    if not got:
        return "never"
    s = f"{st.mean(got) / 1e6:.2f}M"
    return s if len(got) == len(vals) else f"{s} ({len(got)} of {len(vals)} runs)"


def table() -> str:
    sampled, greedy = read(SEARCH, "sampled"), read(SEARCH, "greedy")
    lines = ["# E2: training settings (hyperparameter search)", "",
             "Button lesson (`tut4_button.txt`), 4M steps per run, 2 seeds, every run starts from the network the",
             "method had before this lesson in its course. Win rate: 256 test games from the real start, mean of the",
             "2 seeds (seed 1 / seed 2). Steps to 90%: mean over the runs that got there (smoothed over 5 updates).", "",
             "| Setting | " + " | ".join(f"{METHODS[a]} sampled win" for a in METHODS) + " | "
             + " | ".join(f"{METHODS[a]} steps to 90%" for a in METHODS) + " |",
             "|---|" + "---|" * 6]
    for v in ORDER:
        lines.append(f"| {LABEL[v]} | " + " | ".join(pct(sampled[(v, a)]) for a in METHODS) + " | "
                     + " | ".join(to90(sampled[(v, a)]) for a in METHODS) + " |")
    lines += ["", "Greedy test (the network's most likely move), same runs:", "",
              "| Setting | " + " | ".join(METHODS.values()) + " |", "|---|---|---|---|"]
    for v in ORDER:
        lines.append(f"| {LABEL[v]} | " + " | ".join(pct(greedy[(v, a)]) for a in METHODS) + " |")
    won = sum(float(r["win_rate"]) >= 0.9 for rows in sampled.values() for r in rows)
    lines += ["", f"{won} of {sum(len(r) for r in sampled.values())} search runs won at least 90% of the sampled test games."]
    if FINAL.exists():
        fs, fg = read(FINAL, "sampled"), read(FINAL, "greedy")
        lines += ["", "## E2 final runs", "",
                  "The best setting per method (chosen by the rule in `experiments/configs/e2.yaml`: lr 6e-4 for all",
                  "three), 3 seeds x 8M steps.", "",
                  "| Method | Setting | Sampled win | Greedy win | Steps to 90% | Steps per won game (greedy) |",
                  "|---|---|---|---|---|---|"]
        for (v, a), rows in sorted(fs.items(), key=lambda kv: list(METHODS).index(kv[0][1])):
            steps = [float(r["steps_per_won_game"]) for r in fg[(v, a)] if r["steps_per_won_game"]]
            lines.append(f"| {METHODS[a]} | {LABEL.get(v, v)} | {pct(rows)} | {pct(fg[(v, a)])} | {to90(rows)} | "
                         + (f"{st.mean(steps):.0f}" if steps else "-") + " |")
    return "\n".join(lines) + "\n"


def sensitivity() -> None:
    sampled = read(SEARCH, "sampled")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (values, name) in zip(axes, [(LR, "learning rate"), (ENT, "entropy coefficient")]):
        for k, a in enumerate(METHODS):
            xs = list(values.values())
            wins = [[float(r["win_rate"]) for r in sampled[(v, a)]] for v in values]
            mean = [100 * st.mean(w) for w in wins]
            jitter = 1 + 0.04 * (k - 1)  # so that equal points of the 3 methods do not hide each other
            ax.plot([x * jitter for x in xs], mean, "-o", color=COLORS[a], label=METHODS[a])
            for x, w in zip(xs, wins):
                ax.scatter([x * jitter] * len(w), [100 * v for v in w], color=COLORS[a], s=12, alpha=0.4)
        ax.set_xscale("log")
        ax.set_xticks(list(values.values()))
        ax.set_xticklabels([f"{x:g}" for x in values.values()])
        ax.minorticks_off()
        ax.set_xlabel(name + " (middle point: course setting)")
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("sampled test win rate (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("E2: win rate on the button lesson after 4M steps (line: mean of 2 seeds, dots: each seed)")
    fig.tight_layout()
    fig.savefig(FIGURES / "e2_sensitivity.png", dpi=150)
    plt.close(fig)


def mean_curve(names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    curves = []
    for n in names:
        if (ROOT / "runs" / n / "log.csv").exists():
            steps, wins = load(ROOT / "runs" / n)
            curves.append((np.array(steps), smooth(wins)))
    if not curves:
        return None
    n = min(len(s) for s, _ in curves)
    ys = np.nan_to_num(np.stack([c[:n] for _, c in curves]), nan=0.0)
    return curves[0][0][:n], ys.mean(0), ys.std(0, ddof=1) if len(curves) > 1 else np.zeros(n)


def curves(prefix: str, variants: list[str], seeds: list[int], out: str, title: str) -> bool:
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.28), sharey=True)  # 3.33:1, text about 7.5 pt in print
    styles = ["-", "--", ":"]
    drawn = 0
    for ax, a in zip(axes, METHODS):
        for v, ls in zip(variants, styles):
            got = mean_curve([f"{prefix}_{v}_{a}_s{s}" for s in seeds])
            if got is None:
                continue
            drawn += 1
            x, m, sd = got
            ax.plot(x / 1e6, 100 * m, ls, color=COLORS[a], label=LABEL.get(v, v))
            ax.fill_between(x / 1e6, 100 * (m - sd), 100 * (m + sd), color=COLORS[a], alpha=0.12)
        ax.set_title(METHODS[a], fontsize=10)
        ax.set_xlabel("steps (millions)", fontsize=9)
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8.5)
    if not drawn:  # the training logs (runs/, not in git) are missing: keep any figure that exists
        plt.close(fig)
        print(f"skipped report/figures/{out}.png: no runs/{prefix}_*/log.csv (training logs are not in git)")
        return False
    axes[0].set_ylabel("wins from real start (%)", fontsize=9)
    fig.suptitle(title, fontsize=10)
    # one legend under the panels (the line style is the setting; the colour is already the panel's method)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="0.25", linestyle=ls, label=LABEL.get(v, v)) for v, ls in zip(variants, styles)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0, 0.09, 1, 1))
    fig.savefig(FIGURES / f"{out}.png", dpi=240)
    plt.close(fig)
    return True


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (TABLES / "E2_table.md").write_text(table(), encoding="utf-8")
    sensitivity()
    print("wrote report/tables/E2_table.md, report/figures/e2_sensitivity.png")
    if curves("e2", ["base", "lr_high", "ent_high"], [1, 2], "e2_curves",
              "E2: learning curves on the button lesson (mean ± std of 2 seeds)"):
        print("wrote report/figures/e2_curves.png")
    if FINAL.exists() and curves("e2_final", ["lr_high"], [1, 2, 3], "e2_final",
                                 "E2 final runs: lr 6e-4, 8M steps (mean ± std of 3 seeds)"):
        print("wrote report/figures/e2_final.png")


if __name__ == "__main__":
    main()
