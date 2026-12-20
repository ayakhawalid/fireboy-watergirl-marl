# T15 / E6: behaviour of the final networks

Games from the real start with sampled actions. A hero "uses" a button if it stands on it for at least
3 steps in a game; "no one" is the share of games in which neither hero uses it. Steps on: mean
over the games in which that hero uses the button. Made by `python tools/t15_heatmaps.py`.

## Level 1

| Method | Games | Won | Pink died | Dude died | Mean length (won games) |
|---|---|---|---|---|---|
| Shared PPO | 256 | 100% | 0% | 0% | 175 |
| IPPO | 256 | 100% | 0% | 0% | 183 |
| MAPPO | 256 | 98% | 0% | 1% | 199 |

| Method | Button (row, col) | Used by Pink | Used by Dude | No one | Steps on (Pink / Dude) | First use (step) |
|---|---|---|---|---|---|---|
| Shared PPO | B0 (6, 24) | 100% | 0% | 0% | 14 / 11 | 104 |
| Shared PPO | B1 (10, 6) | 1% | 100% | 0% | 10 / 7 | 90 |
| IPPO | B0 (6, 24) | 96% | 100% | 0% | 5 / 18 | 119 |
| IPPO | B1 (10, 6) | 100% | 92% | 0% | 11 / 6 | 85 |
| MAPPO | B0 (6, 24) | 67% | 33% | 2% | 35 / 40 | 96 |
| MAPPO | B1 (10, 6) | 31% | 67% | 2% | 8 / 14 | 74 |

## Level 2

| Method | Games | Won | Pink died | Dude died | Mean length (won games) |
|---|---|---|---|---|---|
| Shared PPO | 256 | 100% | 0% | 0% | 144 |
| IPPO | 256 | 96% | 1% | 3% | 162 |
| MAPPO | 256 | 97% | 2% | 1% | 190 |

| Method | Button (row, col) | Used by Pink | Used by Dude | No one | Steps on (Pink / Dude) | First use (step) |
|---|---|---|---|---|---|---|
| Shared PPO | B0 (3, 6) | 3% | 20% | 77% | 5 / 4 | 129 |
| Shared PPO | B1 (3, 22) | 0% | 0% | 100% | - / 3 | 105 |
| Shared PPO | B2 (16, 7) | 21% | 0% | 79% | 9 / - | 74 |
| Shared PPO | B3 (16, 17) | 99% | 5% | 0% | 6 / 5 | 45 |
| IPPO | B0 (3, 6) | 13% | 89% | 3% | 12 / 10 | 136 |
| IPPO | B1 (3, 22) | 93% | 21% | 4% | 15 / 6 | 113 |
| IPPO | B2 (16, 7) | 2% | 0% | 98% | 3 / - | 94 |
| IPPO | B3 (16, 17) | 41% | 98% | 0% | 9 / 7 | 46 |
| MAPPO | B0 (3, 6) | 9% | 39% | 54% | 13 / 5 | 134 |
| MAPPO | B1 (3, 22) | 4% | 4% | 93% | 3 / 3 | 116 |
| MAPPO | B2 (16, 7) | 93% | 58% | 0% | 27 / 18 | 59 |
| MAPPO | B3 (16, 17) | 72% | 65% | 2% | 3 / 5 | 45 |
