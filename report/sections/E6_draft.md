## E6: a level that needs teamwork vs a level each hero can finish alone

<!-- Draft (plan task T12b), 2 seeds. Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. HUMAN REVIEW: agent-written. -->

**Question.** Is a level that needs the two heroes to help each other harder to learn than the same level
when each hero can finish it alone?

**Setup.** Two versions of level 1: the normal one, where a hero must stand on a button or pull a lever
so the other can pass, and a "solo" version made in the level editor, where each hero can reach its
door without help. Each method (shared PPO, IPPO, MAPPO) trains on each version for 20M steps with
2 seeds, starting from the network it had after lesson 37 of the training course. That network has
learned to walk, jump and use buttons, but has never seen level 1 or its pieces. The rewards are the
course's rewards for the main levels, the reverse curriculum is on, and no earlier lessons are mixed in.
Each run is tested on 256 games from the real start.

**Results.**

The full results are in the E6 table (`report/tables/E6_table.md`, placed after this section).

![E6](../figures/e6.png)

- **The cooperative level was learned by 1 run of 6.** Shared PPO with seed 2 reached 90% wins after
  16.1M steps and won 255 of the 256 test games with sampled actions (all 256 with greedy actions). The other 5 runs won 0% of the test games. The reverse
  curriculum shows how far they got: MAPPO with seed 2 moved the start all the way back to the real start
  but still could not win from there; shared PPO seed 1 and MAPPO seed 1 ended at 88–92%; IPPO at 56% and 85%.
- **The solo level was learned by 4 runs of 6: both seeds of shared PPO and of MAPPO.** MAPPO reached
  90% wins after 3.4M and 2.8M steps, shared PPO after 12.8M and 3.4M. All four win 100% of the test games
  in 94–109 steps. IPPO failed with both seeds (0% wins, curriculum at 88% and 94%).
- **For comparison:** in the training course (E1), all three methods win cooperative level 1, because
  they first learn its pieces one at a time.

**What this shows.** For shared PPO and MAPPO, the need for teamwork makes the level much harder to learn
from scratch: without it, all four runs learned the level in 3–13M steps; with it, one run of four
learned it, and only after 16M steps. This supports the course design: cooperative levels are learned
through smaller pieces, not in one go. IPPO failed both versions with both seeds, so for IPPO we cannot
separate the effect of teamwork from IPPO learning this level badly in general. On the solo level its
heroes never pull the lever the other methods use and get stuck away from their doors (seen in 64 sampled
games of seed 1).
<!-- CHECK: 2 seeds is still few; the 1-of-4 co-op success shows how much the seed matters. -->
