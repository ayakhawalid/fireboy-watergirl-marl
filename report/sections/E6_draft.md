<!-- Draft (plan task T12b), 2 seeds. Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. HUMAN REVIEW: agent-written.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.5 E6: a level that needs teamwork vs a level each hero can finish alone

E6 asks whether a level that needs the two heroes to help each other is harder to learn than the same level
when each hero can finish it alone. We compare the normal level 1, where a hero must stand on a button or
pull a lever so the other can pass, with a solo version made in the level editor, where each hero can reach
its door without help. Every run starts from the method's network after lesson 37, which can walk, jump and
use buttons but has never seen level 1 or its pieces. The rewards and the reverse curriculum are the
course's, and no earlier lessons are mixed in.

<p class="cap">Table 10. E6: test wins (256 games) for seed 1 / seed 2, after 20M steps.</p>

| | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| Cooperative level 1 | 0% (92%) / **99.6%** (16.1M) | 0% (56%) / 0% (85%) | 0% (88%) / 0% (100%) |
| Solo level 1 | **100%** (12.8M) / **100%** (3.4M) | 0% (88%) / 0% (94%) | **100%** (3.4M) / **100%** (2.8M) |

<p class="tnote">In brackets: the steps until 90% wins or, for failed runs, how far the reverse curriculum
had moved the start back (100% = the real start).</p>

The cooperative level was learned by 1 run of 6: shared PPO with seed 2. MAPPO with seed 2 moved the start
all the way back but still could not win from the real start. The solo level was learned by 4 runs of 6,
both seeds of shared PPO and of MAPPO, which win all test games in 94–109 steps. In the course (E1), all
three methods win cooperative level 1, because they first learn its pieces one at a time.

For shared PPO and MAPPO, the need for teamwork makes the level much harder to learn from scratch: without
it, all four runs learned the level in 3–13M steps; with it, one run of four learned it, and only after 16M
steps. This supports the course design: cooperative levels are learned through smaller pieces, not in one
go. IPPO failed both versions with both seeds, so for IPPO we cannot separate the effect of teamwork from
IPPO learning this level badly in general. On the solo level its heroes never pull the lever the other
methods use and get stuck away from their doors (seen in 64 sampled games of seed 1).

<figure class="w85"><img src="../figures/e6.png"><figcaption>Figure 7. E6: how far the reverse curriculum moved the start back from the door (100% = the real start).</figcaption></figure>

<!-- Notes kept from the earlier draft: -->
<!-- CHECK: 2 seeds is still few; the 1-of-4 co-op success shows how much the seed matters. -->
