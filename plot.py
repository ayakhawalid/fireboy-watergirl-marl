"""Learning curves from the training logs, saved as PNG in report/figures/.

    python plot.py runs/<name>              one run
    python plot.py runs/<name1> runs/<name2>    several runs in one figure
    python plot.py runs/e3_*                runs that differ only in _s1, _s2, ... become one line: mean ± std
    python plot.py runs/e3_* --out e3       choose the name of the figure
    python plot.py runs/e3_* --out e3 --title "E3" --label e3_sparse_no_curriculum_shared=Neither
                                            title and legend text (--label can be repeated)
    python plot.py "results/data/e3_curves/*.csv" --out e3   the same from the copies of the logs in git
    python plot.py --e1                     shared PPO, IPPO and MAPPO: lessons passed, level 1 and level 2

The curves show the win rate from the real start, averaged over the last 5 updates that have one.
The band is the sample standard deviation over the seeds.
"""
import argparse
import csv
import glob
import math
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to a file, open no window
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "report" / "figures"
METHODS = {"shared": "Shared PPO", "ippo": "IPPO", "mappo": "MAPPO"}
SMOOTH = 5  # updates, the same as steps_to_90 in experiments/run.py


# ------------------------------------------------------------------------------------------------ data
def log_file(run: Path) -> Path:
    """A run folder (runs/<name>/log.csv) or a copy of its log (results/data/e3_curves/<name>.csv)."""
    return run if run.suffix == ".csv" else run / "log.csv"


def run_name(run: Path) -> str:
    return run.stem if run.suffix == ".csv" else run.name


def load(run: Path) -> tuple[list[int], list[float]]:
    """Steps and win rates of one run. A resumed run repeats some updates: only the later copy is kept."""
    steps: list[int] = []
    wins: list[float] = []
    with open(log_file(run), newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["env_steps"])
            while steps and steps[-1] >= step:
                steps.pop()
                wins.pop()
            steps.append(step)
            wins.append(float(row["win_rate_full"]))
    return steps, wins


def smooth(wins: list[float]) -> np.ndarray:
    """Mean of the last SMOOTH measured win rates. Updates in which no real-start game ended are skipped."""
    recent: list[float] = []
    out = []
    for win in wins:
        if not math.isnan(win):
            recent = (recent + [win])[-SMOOTH:]
        out.append(sum(recent) / len(recent) if recent else math.nan)
    return np.array(out)


def curve(tries: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed curve of one run, or of several tries one after the other (each continues the last one)."""
    steps: list[int] = []
    wins: list[float] = []
    for run in tries:
        start = steps[-1] if steps else 0
        s, w = load(run)
        steps += [start + x for x in s]
        wins += w
    return np.array(steps), smooth(wins)


def over_seeds(runs: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Steps, mean and std (None for one seed), up to the end of the shortest run."""
    curves = [curve([r]) for r in runs]
    if len(curves) == 1:
        return *curves[0], None
    ends = [int(s[-1]) for s, _ in curves]
    if len(set(ends)) > 1:
        print(f"note: the seeds of {group_name(runs[0])} have different lengths; cut at {min(ends):,} steps")
    grid = curves[0][0]
    grid = grid[grid <= min(ends)]
    wins = np.array([np.interp(grid, s, w) for s, w in curves])
    return grid, wins.mean(axis=0), wins.std(axis=0, ddof=1)


# --------------------------------------------------------------------------------------------- figures
def group_name(run: Path) -> str:
    return re.sub(r"_s\d+$", "", run_name(run))


def win_rate_axes(title: str, size: tuple[float, float] = (4.45, 2.45)):
    # small figure, so the text stays readable when the report shows it 3-3.5 inches wide
    fig, ax = plt.subplots(figsize=size)
    ax.set(xlabel="Environment steps (millions)", ylabel="Win rate from the real start",
           ylim=(0, 1.02), title=title)
    return fig, ax


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out.relative_to(ROOT))


def plot_runs(runs: list[Path], out: str, title: str = "", labels: dict[str, str] | None = None) -> None:
    groups: dict[str, list[Path]] = {}
    for run in runs:
        groups.setdefault(group_name(run), []).append(run)
    if len(groups) == 1:
        default = run_name(runs[0]) if len(runs) == 1 else group_name(runs[0])
    else:  # the part that all names share: e3_a, e3_b -> e3
        default = os.path.commonprefix(list(groups)).rpartition("_")[0] or "runs"
    name = out or default
    fig, ax = win_rate_axes(title or name, size=(4.95, 2.1))  # wider: the report shows E3 3.45 in x 1.8 in
    for group, members in groups.items():
        steps, mean, std = over_seeds(members)
        shown = (labels or {}).get(group, group)
        label = f"{shown} ({len(members)} seeds)" if len(members) > 1 else (labels or {}).get(group, run_name(members[0]))
        line, = ax.plot(steps / 1e6, mean, label=label)
        if std is not None:
            ax.fill_between(steps / 1e6, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                            color=line.get_color(), alpha=0.2, linewidth=0)
        print(f"{label}: {steps[-1] / 1e6:.1f}M steps, win rate at the end {mean[-1]:.1%}"
              + (f" ± {std[-1]:.1%}" if std is not None else ""))
    if len(groups) > 1:
        ax.legend(fontsize=8)
    save(fig, name)


def plot_e1() -> None:
    """The method comparison, from results/data/course_<method>_*.csv and runs/c_<method>_*."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.set(xlabel="Total environment steps (millions)", ylabel="Lessons passed", title="Progress in the course")
    for algo, label in METHODS.items():
        steps, passed = [0.0], [0]
        with open(ROOT / "results" / "data" / f"course_{algo}_summary.csv", newline="") as f:
            for row in csv.DictReader(f):
                if not row["lesson"].isdigit():  # the final test, below the lessons
                    break
                steps.append(int(row["total_steps"]) / 1e6)
                passed.append(passed[-1] + (row["passed"] == "True"))
        ax.step(steps, passed, where="post", label=label)
        print(f"{label}: {passed[-1]} of {len(passed) - 1} lessons passed, {steps[-1]:.1f}M steps")
    ax.legend()
    save(fig, "e1_progress")

    for level, lesson in ((1, "46_01"), (2, "51_02")):
        runs = {}
        for algo in METHODS:
            with open(ROOT / "results" / "data" / f"course_{algo}_runs.csv", newline="") as f:
                names = [r["run"] for r in csv.DictReader(f)]
            runs[algo] = [ROOT / "runs" / n for n in names if re.fullmatch(rf"c_{algo}_{lesson}(_try\d+)?", n)]
        missing = [log_file(r) for tries in runs.values() for r in tries if not log_file(r).exists()]
        if missing:  # the training logs are not in git: keep the figure that is there
            print(f"skipped report/figures/e1_level{level}.png: no {missing[0].relative_to(ROOT)} "
                  "(training logs are not in git; see the README)")
            continue
        fig, ax = win_rate_axes(f"Level {level}")
        for algo, label in METHODS.items():
            tries = runs[algo]
            steps, wins = curve(tries)
            ax.plot(steps / 1e6, wins, label=label)
            print(f"level {level}, {label}: {steps[-1] / 1e6:.1f}M steps, {len(tries)} "
                  f"{'try' if len(tries) == 1 else 'tries'}")
        ax.legend()
        save(fig, f"e1_level{level}")


def find_runs(patterns: list[str]) -> list[Path]:
    """The run folders (or log copies). Expands * itself, because the Windows command line does not."""
    runs: list[Path] = []
    for pattern in patterns:
        found = ([Path(p) for p in sorted(glob.glob(pattern)) if log_file(Path(p)).exists()]  # skips e3_queue.err
                 if glob.has_magic(pattern) else [Path(pattern)])
        runs += [r for r in found if r not in runs]
        if not found:
            sys.exit(f"no run matches {pattern}")
    for run in runs:
        if not log_file(run).exists():
            sys.exit(f"{log_file(run)} does not exist")
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders, for example runs/e3_*")
    p.add_argument("--out", default="", help="name of the figure, without .png")
    p.add_argument("--title", default="", help="title above the plot (default: the figure name)")
    p.add_argument("--label", action="append", default=[], metavar="GROUP=TEXT",
                   help='legend text for a group of runs, e.g. e3_sparse_no_curriculum_shared="Neither" (repeatable)')
    p.add_argument("--e1", action="store_true", help="the three figures of the method comparison")
    a = p.parse_args()
    if a.e1 == bool(a.runs):
        p.error("give one or more run folders, or --e1")
    if a.e1:
        plot_e1()
    else:
        plot_runs(find_runs(a.runs), a.out, a.title, dict(x.split("=", 1) for x in a.label))
