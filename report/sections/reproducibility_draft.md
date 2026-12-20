# Reproducibility (DRAFT)

<!-- About half a page. Owner: Mohamed, with Firas's README. Commands from README.md, section
     "Reproduce the results"; check them again after Firas's fresh-copy test (T31). -->

All code, levels, settings files and results are in our repository [link]. The trained networks of
the three final agents are attached to a GitHub release [link], because they are too large for git.

**Software.** Python 3.12 with PyTorch 2.14 (CUDA 12.6), NumPy 2.4, PyYAML 6.0, Matplotlib 3.10 and
pygame 2.6. The exact versions we used are in `requirements-exact.txt`. All training ran on one NVIDIA
GTX 1660 (6 GB); the grid version also runs on a CPU, but much more slowly.

**One command per result.** Every experiment is described by one settings file in
`experiments/configs/` and run with one command, which trains every run, tests every network on 256
games and writes one results file:

| Result | Command | Output | GPU time |
|---|---|---|---|
| E1 (the course, one method) | `python tools/course.py --algo <method>` | `results/data/course_<method>_*.csv` | 1–2 days |
| E2 search and final runs | `python experiments/run.py e2`, then `e2_final` | `results/data/e2_results.csv`, `e2_final_results.csv` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | `results/data/e3_results.csv` | 8 h |
| E6 | `python experiments/run.py e6` | `results/data/e6_results.csv` | [ ] |
| Level 2 buttons (solver) | `python tools/check_level2_buttons.py` | printed | 20 min |
| Behaviour recordings | `python tools/record_games.py` | `results/data/t15/` | [ ] |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `python tools/t15_heatmaps.py` | `report/figures/`, `report/tables/` | minutes |

**Same code for every run.** Each run stores its full settings, the version of the code (git
commit) and a fingerprint of the level file next to its results, and the runner refuses to continue a
run whose settings or level changed. An interrupted queue can be started again: finished runs are
skipped and an interrupted run continues from its last checkpoint (saved every 20 updates). One E2 run
(`e2_ent_high_mappo_s2`) was continued this way after a pause; the log marks the restart.

**Seeds.** Every run in E2, E3 and E6 has its seed in its name and settings file. A run continued
from a checkpoint is not bit-for-bit the same as one that ran straight through, and results on a GPU
can differ slightly between machines, so a repeated run should give the same result within the
spread between seeds, not the same numbers.

**Tests.** `python tests/test_grid.py` and `python tests/test_world.py` check the game rules of both
versions; both pass (25 and 10 tests, checked 19 Dec; check again on the final code).
