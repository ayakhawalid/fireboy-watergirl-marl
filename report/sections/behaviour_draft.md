# Behaviour of the trained agents (DRAFT)

<!-- About 1 page. Owner: Aya. Figures: report/figures/t15_01.png (Figure H1), t15_02.png (Figure H2).
     Table: report/tables/T15_behaviour.md. Made by `python tools/record_games.py` (256 games per network
     and level, recorded 19 Dec) and `python tools/t15_heatmaps.py`. The E6 part (solo vs cooperative)
     is added when E6 is done. -->

## What we measured

The win rates in E1 say whether the agents finish a level, not how. To see how, each of the three
final networks played 256 games of level 1 and of level 2 from the real start, with sampled actions
as in the final test, and we recorded every position of both heroes. From these recordings we drew
where each hero spends its time and where it dies (Figures H1 and H2), and counted for every button
which hero stands on it, for how long, and in how many games no hero uses it. A hero counts as using a
button if it stands on it for at least 3 steps in a game; a hero that only runs across a button
presses it for 1–2 steps.

## Level 1: fixed roles or shared roles

Level 1 has two buttons, and each one opens a path for the other hero. Every method uses both
buttons in almost every game (at most 2% of the games without one), but the methods split the work
differently:

- **Shared PPO** has fixed roles: Pink stands on the upper button in 100% of the games and Dude on the
  lower one in 100%; the other hero almost never does.
- **IPPO** has both heroes visit both buttons in most games (92–100%). Usually one hero waits and the
  other one only passes over it on its way.
- **MAPPO** splits the roles between games: Pink takes the upper button in 67% of the games and Dude
  in 33%, and the other way round for the lower button. Its heroes also wait the longest (35–40 steps
  on the upper button, against 5–18 for the other methods), which explains its longer games (199
  steps per won game, against 175 for shared PPO).

So the shared network, which is the same for both heroes, still learned two clearly different roles,
from one input that tells it which hero it controls (`fbwg/grid.py`, observation vector entry 5).

## Level 2: skipping the buttons that are not needed

Level 2 has four buttons in two pairs. Our solver shows (T29) that the upper pair (row 3) is not needed
to finish the level, and that of the lower pair (row 16) one button is enough, because both buttons of
a pair move the same platform.

| | Upper pair (not needed): games with no hero on it | Lower pair: games with no hero on either button |
|---|---|---|
| Shared PPO | 77% and 100% | 0% |
| IPPO | 3% and 4% | 0% |
| MAPPO | 54% and 93% | 0% |

Shared PPO and MAPPO learned to skip the upper buttons in most games. For shared PPO this is one
reason why its games on level 2 are the shortest (144 steps); MAPPO's games stay long (190 steps)
because its heroes wait longer on the lower buttons (18–27 steps). IPPO still stands on both upper buttons in almost every game, possibly a
habit from the earlier lessons, where buttons like these were needed. On the lower pair, all three methods
use the right-hand button (shared PPO with Pink in 99% of the games, IPPO with Dude in 98%), and
MAPPO often uses both.

## Where the heroes die

Deaths are rare: none for shared PPO on either level, at most 3.5% of the games for IPPO and MAPPO.
On level 2, every death in the recordings happens in the two green goo pools in the middle of the
level (Figure H2), where both heroes die. On level 1, MAPPO died in 2 games and ran out of time in 3.

<!-- The solo vs cooperative comparison (E6) is its own section: E6_draft.md. -->

## Limits of this analysis

The counts show what the agents do, not why. We cannot tell from positions alone whether a hero waits
on a button because it expects the other hero to pass, or only because standing there was part of a
route that worked. The recordings are from one trained network per method (one seed).
