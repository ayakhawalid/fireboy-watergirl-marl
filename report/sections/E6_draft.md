## E6: a level that needs teamwork vs a level each hero can finish alone

<!-- OUT OF DATE until seed 2 is done (about 01:00-02:00 Mon 21 Dec): seed 2 of shared PPO DID learn the
     cooperative level (99.6% wins, 16.1M steps to 90%), so the text below must be rewritten for 2 seeds.
     Draft (plan task T12). Numbers from results/data/e6_results.csv and runs/e6_*/log.csv;
     table and figure from `python tools/e6_report.py`. One seed per cell. -->

**Question.** Is a level that needs the two heroes to help each other harder to learn than the same level
when each hero can finish it alone?

**Setup.** Two versions of level 1: the normal one, where a hero must stand on a button or pull a lever
so the other can pass, and a "solo" version made in the level editor, where each hero can reach its
door without help. Each method (shared PPO, IPPO, MAPPO) trains on each version for 20M steps, starting
from the network it had after lesson 37 of the training course. That network has learned to walk, jump
and use buttons, but has never seen level 1 or its pieces. The rewards are the course's rewards for the
main levels, the reverse curriculum is on, and no earlier lessons are mixed in. Each run is tested on
256 games from the real start.

**Results.**

The full results are in the E6 table (`report/tables/E6_table.md`, placed after this section).

![E6](../figures/e6.png)

- **No method learned the cooperative level in 20M steps.** All three won 0% of the test games and 0% of
  the training games that began at the real start. The reverse curriculum shows how far each got: shared
  PPO and MAPPO moved the start back to the real start for short stretches (88–92% at the end), but never
  held it there; IPPO got only about halfway (56%).
- **The solo level was learned by two methods.** MAPPO reached 90% wins after 3.4M steps and shared PPO
  after 12.8M; both win 100% of the test games in 109 steps. IPPO did not learn it (0% wins, curriculum
  at 88%).
- **For comparison:** in the training course (E1), all three methods win cooperative level 1, because
  they first learn its pieces one at a time. Without those pieces, 20M steps were not enough.

**What this shows.** For shared PPO and MAPPO, the need for teamwork is what made the level too hard to
learn from scratch: the same layout without it was learned in 3–13M steps. This supports the course
design: cooperative levels are learned through smaller pieces, not in one go. IPPO failed both versions,
so for IPPO we cannot separate the effect of teamwork from IPPO simply learning more slowly here.
<!-- CHECK: one seed only; IPPO's solo failure could be the seed. Say so in the limitations. -->
