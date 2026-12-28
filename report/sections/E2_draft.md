<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Table: report/tables/E2_table.md.
     Figures 3 and 4: report/figures/e2_curves.png and e2_final.png, all from
     `python tools/e2_report.py`. Configs: experiments/configs/e2.yaml, e2_final.yaml.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.2 E2: training settings (hyperparameter search)

E1 uses one set of training settings for all three methods, so a method could look worse only because
those settings suit it less. E2 asks how sensitive each method is to its main settings.

We used the button lesson (`tut4_button`), where one hero must stand on a button so that the other can
pass a gate (a moving platform that the button moves); in the course, all three methods failed it in their
first 4M steps. Each run starts from the method's network just before this lesson. We changed one setting
at a time from the course values (learning rate 2.5·10⁻⁴, entropy 0.01, clip 0.2, rollout 8): learning rate
1·10⁻⁴ and 6·10⁻⁴, entropy 0.003 and 0.03, clip 0.1 and 0.3, and rollout 16. The rule for the best setting
was fixed in advance: highest sampled win rate, then fewest steps to 90% wins. The best setting was then
trained again with 3 seeds for 8M steps.

<p class="cap">Table 6. E2 search: sampled test win rate after 4M steps, mean of 2 seeds.</p>

| Setting | Shared PPO | IPPO | MAPPO |
|---|---|---|---|
| base (course settings) | 50% | 50% | 0% |
| learning rate 1·10⁻⁴ | 0% | 0% | 0% |
| **learning rate 6·10⁻⁴** | **100%** | **100%** | **100%** |
| entropy 0.003 | 0% | 0% | 0% |
| entropy 0.03 | 100% | 50% | 50% |
| clip 0.1 | 0% | 0% | 0% |
| clip 0.3 | 0% | 34% | 0% |
| rollout 16 | 0% | 0% | 0% |

Almost every run ended at 0% or 100%: the heroes either found the button-and-gate trick or never won from
the real start. **The higher learning rate (6·10⁻⁴) was best for all three methods**: it won all 6 of its
runs and reached 90% fastest on average (2.62M steps for shared PPO, 2.82M for IPPO, 3.21M for MAPPO). The higher
entropy came second (4 of 6 runs). Everything that makes updates smaller or rarer (lower learning rate,
lower entropy, stricter clip, longer rollout) did not win a single test game. The course settings learned
the lesson in 2 of 6 runs.

The learning curves (Figure 3) show why: every run stays at 0% from the real start for the first 2.1M
steps, while the reverse curriculum still starts the games near the doors. Once games start at the real
start, the agents must find the button quickly, and bigger updates and more exploration both help.

<figure><img src="../figures/e2_curves.png"><figcaption>Figure 3. E2 search: win rate from the real start (mean ± std of 2 seeds).</figcaption></figure>

All 9 runs learned the lesson, so the result of the search holds. With good settings the three methods
play equally well; IPPO was fastest, and MAPPO was slowest and the most sensitive to its settings (it won
only with the higher learning rate or entropy). The gap between shared PPO and IPPO is within the spread
between seeds (Table 7, Figure 4).

<p class="cap">Table 7. E2 final runs: learning rate 6·10⁻⁴, 3 seeds, 8M steps (mean ± std).</p>

| Method | Sampled / greedy win | Steps to 90% | Steps per win |
|---|---|---|---|
| Shared PPO | 100% / 100% | 3.11M ± 0.74M | 35 |
| IPPO | 100% / 100% | **2.83M ± 0.39M** | 37 |
| MAPPO | 100% / 100% | 4.09M ± 1.13M | 36 |

<figure><img src="../figures/e2_final.png"><figcaption>Figure 4. E2 final runs: win rate from the real start (mean ± std of 3 seeds).</figcaption></figure>

**The whole course with this learning rate** (seed 2, one run per method): shared PPO needed 124.5M steps
instead of 164.3M and IPPO 253.1M instead of 298.6M, but MAPPO 191.5M instead of 146.6M; all three still won
both levels. With one seed each, this is a hint, not a result.
