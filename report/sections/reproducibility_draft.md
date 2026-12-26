<!-- About 0.5 page. Owner: Mohamed, with Firas's README. Cut on 20 Dec (agent). Check the commands again
     after Firas's fresh-copy test (T31).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 10. Reproducibility

All code, levels, settings and results are in our repository (https://github.com/ayakhawalid/fireboy-watergirl-marl); the trained networks and training logs
are attached to a GitHub release (https://github.com/ayakhawalid/fireboy-watergirl-marl/releases/tag/v1.0). We used Python 3.12, PyTorch 2.14 (CUDA 12.6), NumPy 2.4 and pygame
2.6 (exact versions in `requirements-exact.txt`) on one NVIDIA GeForce GTX 1660 (6 GB), with an Intel Core
i7-3770K and 24 GB of memory.

<p class="cap">Table 12. Commands to reproduce the results (times on our GPU; E4 on a laptop CPU).</p>

| Result | Command | Time |
|---|---|---|
| E1 | `python tools/course.py --algo <method> --seed <1 or 2>` | 14–35 hours each |
| E2 | `python experiments/run.py e2`, then `e2_final` | 19 h + 7 h |
| E3 | `python experiments/run.py e3` | 8 h |
| E4 | `python -u tools/physics_queue.py --workers 3`, then `tools/physics_lesson_tests.py` and `tools/physics_extra_queue.py` | 2.5 days |
| E6 | `python experiments/run.py e6` | 2 × 12 h |
| Figures and tables | `python plot.py --e1`, `python tools/e2_report.py`, `e4_report.py`, `e6_report.py`, `t15_heatmaps.py` | minutes |

Each run stores its settings, the git commit and a fingerprint of the level next to its results, and the
runner refuses to continue a run whose settings or level changed. GPU results can differ slightly
between machines. `python tests/test_grid.py`
and `python tests/test_world.py` check the rules of both versions (25 and 10 tests pass).
