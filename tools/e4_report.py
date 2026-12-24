"""E4 (plan tasks T10, T16): the physics version vs the grid version.

    python tools/e4_report.py

Reads results/data/physics_results.csv (test results of the physics runs),
results/data/physics_lesson_tests.csv (grid networks on 12 lessons, grid vs physics, no training) and
results/data/physics_curves/<run>.csv (training logs, copied from runs/ on the laptop).
Writes report/tables/E4_table.md (in the report), report/tables/E4_lessons_table.md (all lesson numbers,\nfor an appendix) and report/figures/e4.png.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
TABLE = ROOT / "report" / "tables" / "E4_table.md"
LESSON_TABLE = ROOT / "report" / "tables" / "E4_lessons_table.md"  # not in the report: figure (a) shows it
FIGURE = ROOT / "report" / "figures" / "e4.png"
ALGOS = [("shared", "Shared PPO"), ("ippo", "IPPO"), ("mappo", "MAPPO")]
# validated categorical slots 1-3 (all pairs pass the colour-blindness checks); direct labels on every line
COLOURS = {"shared": "#257de0", "ippo": "#f47230", "mappo": "#00b894"}
MARKERS = {"shared": "o", "ippo": "s", "mappo": "^"}
INK, INK2 = "#191919", "#666666"
LESSONS = [("tut1_walk.txt", "walk"), ("tut2_jumps.txt", "jumps"), ("tutg1_gems_path.txt", "gems"),
           ("tut5_lever.txt", "lever"), ("tutb1_box_step.txt", "box step"), ("tut4_button.txt", "button"),
           ("tut3_fires.txt", "fires"), ("tuth1_hole_climb.txt", "hole climb"), ("tut6_elevator.txt", "elevator"),
           ("tutl1a_bottom.txt", "level 1, piece 1"), ("tutl1b_lever.txt", "level 1, piece 2"),
           ("tutl1c_platforms.txt", "level 1, piece 3")]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x) * 100:.0f}%"


def steps_to_90(run):
    """First update where the real-start win rate, averaged over 5 updates, reaches 90% (as in E3)."""
    rows = read(DATA / "physics_curves" / f"{run}.csv")
    rows = [r for r in rows if r["win_rate_full"] not in ("", "nan")]  # updates with finished games only
    w = [float(r["win_rate_full"]) for r in rows]
    for i in range(4, len(w)):
        if sum(w[i - 4:i + 1]) / 5 >= 0.9:
            return int(rows[i]["env_steps"])
    return None


def table():
    res = {(r["run"], r["mode"]): r for r in read(DATA / "physics_results.csv")}
    les = {(r["algo"], r["level"], r["version"], r["mode"]): r for r in read(DATA / "physics_lesson_tests.csv")}

    def wins(run):
        return f"{pct(res[(run, 'sampled')]['win_rate'])} / {pct(res[(run, 'greedy')]['win_rate'])}"

    lines = ["**Physics runs.** Test wins in 128 games from the real start (sampled / greedy actions).", "",
             "| Run | Level | Physics training | Shared PPO | IPPO | MAPPO |", "|---|---|---|---|---|---|"]
    lines.append("| Grid network, no physics training | level 1 | none | "
                 + " | ".join(wins(f"zeroshot_{a}_01") for a, _ in ALGOS) + " |")
    lines.append("| Grid network, trained further | level 1 | 10M steps | "
                 + " | ".join(wins(f"phys_ft_{a}_01") for a, _ in ALGOS) + " |")
    lines.append("| Grid network, trained further | level 1, piece 1 | 3.5M steps | "
                 + " | ".join(wins(f"phys_l1a_{a}") for a, _ in ALGOS) + " |")
    lines.append(f"| Grid network, trained further | elevator lesson | 3M steps | {wins('phys_elev_shared')} | – | – |")
    lines.append(f"| From scratch | walk lesson | 2M steps | {wins('phys_scratch_walk')} | – | – |")
    to90 = {r: steps_to_90(r) for r in ["phys_l1a_shared", "phys_l1a_ippo", "phys_l1a_mappo", "phys_elev_shared"]}
    lines += ["", "Steps to 90% wins (real start, average of 5 updates, as in E3): level 1, piece 1: "
              + ", ".join(f"{name} {to90['phys_l1a_' + a] / 1e3:.0f}k" for a, name in ALGOS)
              + f"; elevator (shared PPO): {to90['phys_elev_shared'] / 1e3:.0f}k. "
              "Deaths after training: 0% in every run. On level 1 every trained network collects the same two gems "
              "and then waits until the 500-step limit. All lesson numbers behind figure (a): "
              "`report/tables/E4_lessons_table.md`."]
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", TABLE.relative_to(ROOT))
    lines = ["**E4, lesson tests.** Grid networks after the course, no physics training. Wins in 64 games per "
             "lesson (sampled / greedy), on the grid and on the physics version.", "",
              "| Lesson | " + " | ".join(f"{n} grid | {n} physics" for _, n in ALGOS) + " |",
              "|---|" + "---|" * 6]
    for lv, name in LESSONS:
        cells = []
        for a, _ in ALGOS:
            for v in ("grid", "physics"):
                cells.append(f"{pct(les[(a, lv, v, 'sampled')]['win_rate'])} / {pct(les[(a, lv, v, 'greedy')]['win_rate'])}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "The networks are the final ones after the 51-lesson course (E1, seed 1). Pieces 2 and 3 of level 1 "
              "are partly forgotten by then even on the grid."]
    LESSON_TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", LESSON_TABLE.relative_to(ROOT))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    les = {(r["algo"], r["level"], r["version"], r["mode"]): float(r["win_rate"])
           for r in read(DATA / "physics_lesson_tests.csv")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) dot plot: physics wins per lesson (sampled); grid wins as small grey rings
    n = len(LESSONS)
    for k, (a, name) in enumerate(ALGOS):
        y = [n - 1 - i + (k - 1) * 0.22 for i in range(n)]
        ax1.scatter([les[(a, lv, "grid", "sampled")] * 100 for lv, _ in LESSONS], y, s=36, facecolors="none",
                    edgecolors="#b0b0b0", linewidths=1.2, zorder=2)
        ax1.scatter([les[(a, lv, "physics", "sampled")] * 100 for lv, _ in LESSONS], y, s=46, color=COLOURS[a],
                    marker=MARKERS[a], edgecolors="white", linewidths=1, zorder=3, label=f"{name}, physics")
    ax1.scatter([], [], s=36, facecolors="none", edgecolors="#b0b0b0", linewidths=1.2, label="same network, grid")
    ax1.set_yticks(range(n))
    ax1.set_yticklabels([name for _, name in LESSONS][::-1], color=INK)
    ax1.set_xlim(-5, 105)
    ax1.set_xlabel("wins from the real start, sampled actions (%)", color=INK2)
    ax1.set_title("(a) Grid networks on the physics version, no training", color=INK, loc="left", fontsize=11)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=8, frameon=False)

    # (b) learning curves: real-start wins while training on physics (5-update average), log steps
    def curve(run):
        """Real-start wins per update, averaged over the last 5 updates that had finished games
        (an update with no finished game from the real start has no value and is skipped)."""
        x, y, last = [], [], []
        for r in read(DATA / "physics_curves" / f"{run}.csv"):
            if r["win_rate_full"] in ("", "nan"):
                continue
            last = (last + [float(r["win_rate_full"])])[-5:]
            x.append(int(r["env_steps"]))
            y.append(sum(last) / len(last) * 100)
        return x, y

    for a, name in ALGOS:
        for run, style, label, end_y in [(f"phys_l1a_{a}", "-", f"{name}: level 1, piece 1", None),
                                         (f"phys_ft_{a}_01", ":", None, None)]:
            x, y = curve(run)
            ax2.plot(x, y, color=COLOURS[a], linestyle=style, linewidth=2, solid_capstyle="round")
    x, y = curve("phys_elev_shared")
    ax2.plot(x, y, color=COLOURS["shared"], linestyle="--", linewidth=2)
    ax2.set_xscale("log")
    ax2.set_xlim(4e3, 1.2e7)
    ax2.set_ylim(-4, 104)
    ax2.set_xlabel("physics training steps (log scale)", color=INK2)
    ax2.set_ylabel("wins from the real start (%)", color=INK2)
    ax2.set_title("(b) Training on the physics version", color=INK, loc="left", fontsize=11)
    ax2.text(1.4e6, 82, "piece 1 of level 1 (solid):\nall 3 methods; short\ncollapses at 0.5-1M steps", color=INK, fontsize=8.5)
    ax2.text(5.5e4, 38, "elevator lesson,\nshared PPO (dashed)", color=INK, fontsize=8.5)
    ax2.text(1.5e6, 6, "whole level 1 (dotted):\n0% for all 3 methods,\n10M steps", color=INK, fontsize=8.5)
    for a, name in ALGOS:
        ax2.plot([], [], color=COLOURS[a], linewidth=2, label=name)
    ax2.legend(loc="center right", fontsize=8, frameon=False)

    for ax in (ax1, ax2):
        ax.grid(alpha=0.25, linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c8c8c8")
        ax.tick_params(colors=INK2, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    print("wrote", FIGURE.relative_to(ROOT))


if __name__ == "__main__":
    table()
    figure()
