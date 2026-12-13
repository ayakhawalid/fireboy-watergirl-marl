DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T25: MAPPO finished the full training course

Dear Prof. Lazebnik,

MAPPO (one shared actor with a centralised critic) went through the same full training course as IPPO, from an untrained network and with the same settings. It passed all 51 lessons, including both game levels.

In the final test of 256 games from the real start, MAPPO wins level 1 in 98% of games and level 2 in 95% (100% for both with greedy actions). For sample efficiency, it needed 159.9 million training steps to pass level 1 and 178.4 million to pass level 2, against 181.5 and 221.3 million for IPPO, so about 12% and 20% fewer steps.

MAPPO also needed fewer extra tries (4 against 7) and fewer repair runs (35 against 52). Like IPPO, it tended to forget the elevator lessons while learning new ones.

The second shared PPO run has now started on the same course, which completes the comparison.

Best regards,
Boshra, Aya, Firas and Mohamed
