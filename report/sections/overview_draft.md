<!-- About 0.75 page. Owners: Aya + Mohamed. Cut on 20 Dec (agent); the longer version is in git history.
     Physics bullet added on 24 Dec from E4 (agent).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 1. Overview

Two heroes must reach their own doors in a puzzle level. Each hero dies in the other's pools, and some
paths open only while the other hero stands on a button. Both are rewarded only when both are at their
doors, so the useful action of one agent (waiting on a button) pays off only through what the other does
later. This makes the game a small but hard test of cooperation.

We built the game in two forms: a grid version that runs 4,096 games at once on a GPU, used for the main
experiments, and a physics version closer to a real platform game. We compare three forms of PPO: shared PPO
(one network for both heroes), IPPO (one network per hero) and MAPPO (a shared actor with a critic that sees
both heroes during training). Training shared PPO directly on level 1 failed: three runs of 5.5M–7.6M steps,
two with the reverse curriculum, never won a game from the real start. We therefore wrote a course of 51 lessons
that adds one skill at a time, repeats earlier lessons, and uses a reverse curriculum: training games start
near the doors, along our solver's route, and then further back.

**Results.** All three methods learn both main levels and win 89–100% of the test games (E1, two seeds).
MAPPO needed the fewest training steps in both seeds (178M and 147M, against 221M and 299M for IPPO and 332M
and 164M for shared PPO); at the end, the win rates were close and their order changed between the seeds. A higher learning rate (6·10⁻⁴) was best for all three methods (E2).
Without reward shaping and without the reverse curriculum nothing was learned, but either alone was enough
on a short lesson (E3). A cooperative level was much harder to learn from scratch than a solo version of the
same level (E6). Shared PPO learned fixed roles, and shared PPO and MAPPO learned to skip buttons that are
not needed. The grid networks carry simple skills (walking, jumping) over to the physics version and
relearn single lessons in under 50,000 steps, but win 0% of level 1, also after 10M steps of physics training
(E4).
