<!-- Draft (plan tasks T10, T16), written 24 Dec by an AI agent on the laptop that ran the physics training.
     Numbers from results/data/physics_results.csv, physics_lesson_tests.csv and physics_curves/; table and
     figure from `python tools/e4_report.py`. HUMAN REVIEW: agent-written; owner Mohamed.
     The lesson tests and the runs on "piece 1" and the elevator (plan row 2b) were added by the agent to
     use the laptop's spare time: the team decides whether they stay (HUMAN_INPUT.md).
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.6 E4: the physics version vs the grid version

**Setup.** E4 asks how much harder the physics version is than the grid version of the same levels. The three
grid networks after the course (E1, seed 1) play the physics version unchanged.
We test them, then train them further there with E1's PPO settings, but smaller batches (64 games × 64 steps per update, minibatch 1,024), on a laptop
CPU (172–275 steps per second on level 1 and its first piece, 411–447 on the walk and elevator lessons). The physics version has none of the course's help: no reverse curriculum,
rehearsal, random starts or exploration bonus; the rewards are the course's level-1 rewards. Table 11 and
Figure 9 give the results.

- **Level 1 does not carry over, and physics training does not fix it.** All three networks win 0% of level
  1 (with sampled actions they die in 98–100% of the games), and still 0% after 10M physics steps, now with
  no deaths: each collects the same two gems and waits until the 500-step limit.

<figure><img src="../figures/e4.png"><figcaption>Figure 9. E4: (a) the grid networks on 12 lessons of the physics
version, with no physics training (64 sampled games per lesson; circles: the same network on the grid);
(b) win rate from the real start while training on the physics version.</figcaption></figure>

- **Skills carry over unevenly** (Figure 9a). Walking, jumping and gems carry over completely; levers, boxes,
  buttons and fires partly; holes mostly fail and elevators fail completely (0% against 100% on the grid).
- **Single lessons are relearned quickly** (Figure 9b). On the first piece of level 1, all three methods
  reach 90% wins after 25,000–29,000 steps and win every test game; shared PPO relearns the elevator in
  45,000 steps.

<p class="cap">Table 11. E4: wins in 128 test games from the real start (sampled = greedy in every run).</p>

<div class="keep" markdown="1">

| Physics run (grid network unless "from scratch") | Steps | Shared PPO | IPPO | MAPPO |
|---|---|---|---|---|
| Level 1, no physics training | 0 | 0% | 0% | 0% |
| Level 1, trained further | 10M | 0% | 0% | 0% |
| Level 1 piece 1, trained further | 3.5M | 100% | 100% | 100% |
| Elevator lesson, trained further | 3M | 100% | – | – |
| Walk lesson, from scratch | 2M | 100% | – | – |

</div>

**What this shows.** The grid skills are close to what the physics version needs: one lesson at a time,
physics training closes the gap in tens of thousands of steps. On the whole of level 1 the networks
never see the win reward, and PPO settles on the safe "collect two gems and wait" behaviour. Our likely
explanation is that small errors add up along the long route, so a game almost never gets far enough to be
won. Training directly on level 1 failed on the grid too (Section 1), so this points to the course's tools,
above all the reverse curriculum, as what the physics version would need; it does not have them yet.

<!-- Notes kept from the earlier draft: -->
<!-- CHECK: the 25k steps are not comparable with E3's 2.2M: these networks already knew the lessons on the grid,
     E3's network had never seen piece 1. One seed per run. -->
