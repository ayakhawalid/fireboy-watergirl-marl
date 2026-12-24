<!-- About 0.75 page plus two figures. Owner: Aya. Cut on 20 Dec (agent); the longer version is in git
     history. Figures: report/figures/t15_01.png (H1), t15_02.png (H2). Table: report/tables/T15_behaviour.md.
     Made by `python tools/record_games.py` and `python tools/t15_heatmaps.py`. Gems: results/data/t15/gems.txt
     from `python tools/count_gems.py`.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 7.5 Behaviour of the trained agents

The win rates say whether the agents finish a level, not how. Each final network of seed 1 played 256 games
of each main level from the real start (sampled actions), and we recorded both heroes' positions: where each hero
spends its time and dies (Figures 7 and 8), and who stands on each button, for how long. A hero counts as
using a button if it stands on it for at least 3 steps; running across one takes 1–2.

**Level 1: fixed or shared roles.** Every method uses both buttons in almost every game, but the work is
split differently. **Shared PPO** has fixed roles: Pink takes the upper button and Dude the lower one in 100%
of the games, so one network learned two different roles from the input that says which hero it controls.
**IPPO**'s heroes both visit both buttons in most games (92–100%); usually one waits and the other passes
over. **MAPPO** splits the roles between games (Pink takes the upper button in 67%, Dude in 33%), and its
heroes wait longest (35–40 steps on the upper button, against 5–18), which explains its longer games (199
steps per won game, against 175 for shared PPO).

**Level 2: skipping buttons that are not needed.** Our solver shows that level 2's upper pair of buttons is
not needed, and that one button of the lower pair is enough, because both buttons of a pair move the same
platform.

<p class="cap">Table 10. Level 2: games in which no hero used a button.</p>

<div class="keep" markdown="1">

| | Each upper button (not needed) | The lower pair |
|---|---|---|
| Shared PPO | 77% and 100% | 0% |
| IPPO | 3% and 4% | 0% |
| MAPPO | 54% and 93% | 0% |

</div>

Shared PPO and MAPPO learned to skip the upper buttons, which is one reason shared PPO's games are shortest
(144 steps); MAPPO's stay long (190) because its heroes wait longer on the lower buttons (18–27 steps). IPPO
still uses both upper buttons in almost every game, possibly a habit from earlier lessons where such buttons
were needed.

**Gems.** The agents also leave gems that lie away from their route. In a further 256 sampled games per
level, Dude's gem in the top-left corner of level 1 was left in 764 of the 765 won games, and shared PPO and
MAPPO left level 2's two top gems in at least 92% of their won games. IPPO, which uses the upper buttons,
collected Dude's top gem in all of its won games.

**Deaths** are rare in these recordings: none for shared PPO, at most 3.5% of games for IPPO and MAPPO. On
level 2, every death happens in the two green pools in the middle of the level (Figure 8).

These counts show what the agents do, not why: from positions alone we cannot tell whether a hero waits on a
button because it expects its partner to pass, or because standing there was part of a route that worked.

<figure class="w80"><img src="../figures/t15_01.png"><figcaption>Figure 7. Level 1: share of all steps each hero
spends on each tile (256 sampled games per method).</figcaption></figure>

<figure class="w80"><img src="../figures/t15_02.png"><figcaption>Figure 8. Level 2: as Figure 7; crosses mark
deaths.</figcaption></figure>
