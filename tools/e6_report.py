"""E6 (plan task T12): solo level vs cooperative level 1, 3 methods, 2 seeds.

    python tools/e6_report.py

Reads results/data/e6_results.csv (test results) and, if they are there, the training logs
runs/e6_*/log.csv. Writes report/tables/E6_table.md and report/figures/e6.png.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "data" / "e6_results.csv"
TABLE = ROOT / "report" / "tables" / "E6_table.md"
FIGURE = ROOT / "report" / "figures" / "e6.png"
ALGOS = [("shared", "Shared PPO"), ("ippo", "IPPO"), ("mappo", "MAPPO")]
VARIANTS = [("coop", "Cooperative level 1"), ("solo", "Solo level 1")]
SEEDS = [1, 2]
STYLES = {1: "-", 2: "--"}
COLOURS = {"shared": "#1f77b4", "ippo": "#ff7f0e", "mappo": "#2ca02c"}


def read_log(run):
    path = ROOT / "runs" / run / "log.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["env_steps"]) for r in rows]
    curriculum = [float(r["curriculum"]) for r in rows]
    full = [float(r["win_rate_full"]) for r in rows]
    return steps, curriculum, full


def table():
    with open(RESULTS, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "sampled"]
    missing = False
    lines = ["| Level | Method | Seed | Test wins (256 games) | Steps to 90% wins | Reverse curriculum at the end |",
             "|---|---|---|---|---|---|"]
    for v, vname in VARIANTS:
        for a, aname in ALGOS:
            for seed in SEEDS:
                r = next((r for r in rows if r["variant"] == v and r["algo"] == a and r["seed"] == str(seed)), None)
                if r is None:
                    lines.append(f"| {vname} | {aname} | {seed} | not run | | |")
                    continue
                to90 = f"{int(r['steps_to_90']) / 1e6:.1f}M" if r["steps_to_90"] else "never (20M)"
                log = read_log(r["run"])
                reached = f"{log[1][-1] * 100:.0f}%" if log else "?"
                missing = missing or log is None
                lines.append(f"| {vname} | {aname} | {seed} | {float(r['win_rate']) * 100:.0f}% | {to90} | {reached} |")
    lines += ["", "Every run starts from the network its method had after lesson 37 and "
              "trains for 20M steps. \"Reverse curriculum at the end\" is how far the start positions had moved "
              "from the door back to the real start (100% = the real start)."]
    if missing:  # the last column comes from the training logs: keep the table that is there
        print("skipped", TABLE.relative_to(ROOT), "(training logs in runs/ are missing)")
        return
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", TABLE.relative_to(ROOT))


def figure():
    logs = {(v, a, sd): read_log(f"e6_{v}_{a}_s{sd}") for v, _ in VARIANTS for a, _ in ALGOS for sd in SEEDS}
    if not all(logs.values()):
        print("skipped", FIGURE.relative_to(ROOT), "(training logs in runs/ are missing)")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.76), sharey=True)  # 2.75:1, text about 7.5 pt in print
    for ax, (v, vname) in zip(axes, VARIANTS):
        for a, aname in ALGOS:
            for sd in SEEDS:
                steps, curriculum, _ = logs[(v, a, sd)]
                ax.plot([s / 1e6 for s in steps], [c * 100 for c in curriculum], color=COLOURS[a],
                        linestyle=STYLES[sd], label=f"{aname}, seed {sd}")
        ax.set_title(vname, fontsize=10)
        ax.set_xlabel("training steps (millions)", fontsize=9)
        ax.tick_params(labelsize=8.5)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("curriculum reached (%)", fontsize=9)
    h, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(h, labels, fontsize=7.5, frameon=False, loc="lower right", ncol=2)  # the solo panel is empty there
    fig.suptitle("E6: how far the start moves back from the door (100% = real start)", fontsize=10)
    fig.tight_layout(pad=0.4, w_pad=0.6)
    fig.savefig(FIGURE, dpi=240)
    print("wrote", FIGURE.relative_to(ROOT))


if __name__ == "__main__":
    table()
    figure()
