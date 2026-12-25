"""E1, Figure 1: training steps spent on each lesson of the course by the three methods (seed 1).

    python tools/e1_steps_per_lesson.py

Reads results/data/course_<method>_summary.csv (seed 1). Writes report/figures/e1_steps_per_lesson.png and the
same numbers as a table, report/tables/steps_per_lesson.csv. Extra tries and repairs count towards their lesson.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
FIGURE = ROOT / "report" / "figures" / "e1_steps_per_lesson.png"
TABLE = ROOT / "report" / "tables" / "steps_per_lesson.csv"
METHODS = {"shared": ("Shared PPO", "#257de0"), "ippo": ("IPPO", "#f47230"), "mappo": ("MAPPO", "#00b894")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read():
    data = {}
    for algo in METHODS:
        rows = []
        with open(DATA / f"course_{algo}_summary.csv", newline="") as f:
            for r in csv.DictReader(f):
                if not r["lesson"].isdigit():  # the summary rows at the end
                    break
                rows.append((int(r["lesson"]), r["file"].removesuffix(".txt"), r["passed"] == "True",
                             int(r["steps_with_repairs"]) / 1e6))
        data[algo] = rows
    return data


def table(data):
    lessons = [r[0] for r in data["shared"]]
    names = [r[1] for r in data["shared"]]
    assert all([r[0] for r in data[a]] == lessons for a in data)
    with open(TABLE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lesson", "file"] + [f"{METHODS[a][0]} (M steps)" for a in METHODS] + ["not passed"])
        for i, (n, name) in enumerate(zip(lessons, names)):
            fails = [METHODS[a][0] for a in METHODS if not data[a][i][2]]
            w.writerow([n, name] + [f"{data[a][i][3]:.2f}" for a in METHODS] + ["; ".join(fails)])
        w.writerow(["total", ""] + [f"{sum(r[3] for r in data[a]):.1f}" for a in METHODS] + [""])
    print("wrote", TABLE.relative_to(ROOT))


def figure(data):
    lessons = [r[0] for r in data["shared"]]
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": TEXT2})
    # about 7.6 in wide after cropping, shown 6.3 in wide in the report: 9-pt text prints at about 7.5 pt
    fig, ax = plt.subplots(figsize=(8.9, 3.37))
    bw = 0.27
    for k, (algo, (label, color)) in enumerate(METHODS.items()):
        xs = [n + (k - 1) * bw for n in lessons]
        bars = ax.bar(xs, [r[3] for r in data[algo]], width=bw * 0.85, color=color, linewidth=0, zorder=3)
        for b, r in zip(bars, data[algo]):
            if not r[2]:  # lesson not passed: hatched
                b.set_hatch("////")
                b.set_edgecolor("white")
                b.set_linewidth(0)
    total = {a: sum(r[3] for r in data[a]) for a in METHODS}
    handles = [Patch(color=c, label=f"{l} ({total[a]:.1f}M in total)") for a, (l, c) in METHODS.items()]
    handles.append(Patch(facecolor="#bbbbbb", hatch="////", edgecolor="white", label="lesson not passed"))
    ax.legend(handles=handles, loc="upper left", frameon=False)

    # the two main levels
    for n, txt in ((46, "level 1"), (51, "level 2")):
        ax.axvspan(n - 0.5, n + 0.5, color="#f2f2f2", zorder=1)
        ax.text(n, 71.5, txt, ha="center", va="top", color=TEXT2, fontsize=8)
    # selective direct labels: the most expensive lessons
    for k, algo in enumerate(METHODS):
        for r in data[algo]:
            if r[3] > 20:
                ax.text(r[0] + (k - 1) * bw, r[3] + 0.8, f"{r[3]:.0f}M", ha="center", va="bottom", fontsize=8,
                        color=TEXT)

    ax.set_xlim(0.3, 51.7)
    ax.set_ylim(0, 73)
    ax.set_xticks(lessons, minor=True)  # a tick for every lesson, a number for every fifth (all 51 do not fit)
    ax.set_xticks([1] + list(range(5, 51, 5)))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("Lesson in the course (38–40: pieces of level 1, 47–50: pieces of level 2, all others: small "
                  "practice lessons)")
    ax.set_ylabel("Training steps for the lesson (millions)")
    ax.set_title("E1: training steps spent on each lesson (repairs and extra tries included)", loc="left",
                 fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIGURE, dpi=240, bbox_inches="tight")
    print("wrote", FIGURE.relative_to(ROOT), {a: round(t, 1) for a, t in total.items()})


if __name__ == "__main__":
    d = read()
    table(d)
    figure(d)
