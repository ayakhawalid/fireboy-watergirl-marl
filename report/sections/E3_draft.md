<!-- About 0.75 page. Cut on 20 Dec (agent); the longer version is in git history. Figure: report/figures/e3.png.
     All numbers: results/RESULTS.md section 7 and results/data/e3_results.csv.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.3 E3: reward shaping and reverse curriculum (ablation)

The course uses two kinds of help: reward shaping (extra rewards for getting closer to the doors, exploring
and first use of a button) and the reverse curriculum. E3 asks how much each contributes. We trained shared
PPO on `tutl1a_bottom`, the first piece of level 1 (shortest solution 63 steps), with and without each kind
of help, starting from its network just before this lesson. Without shaping, all shaping rewards are 0 and
the base rewards stay.

<p class="cap">Table 8. E3: shared PPO on <code>tutl1a_bottom</code>, 10M steps, 3 seeds per variant (mean ±
std).</p>

| Variant | Test wins | Steps to 90% | Steps per win |
|---|---|---|---|
| Both | 100% | 1.56M ± 0.25M | 35 |
| Curriculum only | 100% | 1.79M ± 0.94M | 33–34 |
| Shaping only | 100% | 2.23M ± 0.32M | 33–36 |
| Neither | 0% | never | – |

Without either kind of help, no seed won a single game in 10M steps, not even in training; every test game
ran out of time without a death, so the heroes never found their doors. With either kind of help alone, all
seeds learned the lesson, and the final agents are as good as with both: both kinds of help show the agents
where the goal is, and once they win, the win reward takes over. Both together was fastest and most stable
(Figure 5); the curriculum alone varied most between seeds (0.88M to 2.75M steps), so with 3 seeds its
difference from "both" is not clear. The lesson is short (63 steps, against 248 for level 1), and the start
network had already learned 37 lessons with both kinds of help, so on long levels or from scratch the gaps
would probably be larger.

<figure class="w60"><img src="../figures/e3.png"><figcaption>Figure 5. E3: win rate from the real start for the four variants (3 seeds each).</figcaption></figure>
