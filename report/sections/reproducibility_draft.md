# Reproducibility (DRAFT)

<!-- About 0.5 page. Owner: Mohamed, with Firas's README. Cut on 20 Dec (agent). Check the commands again
     after Firas's fresh-copy test (T31). -->

All code, levels, settings and results are in our repository [link]; the trained networks and training logs
are attached to a GitHub release [link]. We used Python 3.12, PyTorch 2.14 (CUDA 12.6), NumPy 2.4 and pygame
2.6 (exact versions in `requirements-exact.txt`) on one NVIDIA GTX 1660.

| Result | Command | GPU time |
|---|---|---|
| E1 (one method) | `python tools/course.py --algo <method>` | 1–2 days |
| E2 | `python experiments/run.py e2`, then `e2_final` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | 8 h |
| E6 | `python experiments/run.py e6` | about 12 h per seed |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `python tools/e6_report.py`, `python tools/t15_heatmaps.py` | minutes |

Each run stores its settings, the git commit and a fingerprint of the level next to its results, and the
runner refuses to continue a run whose settings or level changed; a stopped queue continues from its last
checkpoint. Seeds are in each run's name and settings file. Results on a GPU can differ slightly between
machines, so a repeated run should match within the spread between seeds. `python tests/test_grid.py` and
`python tests/test_world.py` check the rules of both versions (25 and 10 tests pass).
