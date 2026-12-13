DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T26: shared PPO finished, all three methods compared

Dear Prof. Lazebnik,

Shared PPO (one network for both heroes) has now gone through the same full training course as IPPO and MAPPO, from an untrained network and with the same settings. This completes our comparison of the three methods.

All three methods beat both levels. In the final test of 256 games from the real start, IPPO and shared PPO win level 1 in 100% of games and level 2 in about 99%, and MAPPO in 98% and 95% (all three reach 100% with greedy actions).

The main difference is sample efficiency, counted as all training steps including retries and repairs. To pass level 1, MAPPO needed 160 million steps, shared PPO 162 million and IPPO 182 million. To pass level 2, MAPPO needed 178 million, IPPO 221 million and shared PPO 332 million. Shared PPO could not pass two of the level 2 practice parts within three tries each, which cost it about 90 million extra steps.

MAPPO also needed the fewest retries (4, against 7 for IPPO and 12 for shared PPO) and the fewest repair runs. Next we will write up the results.

Each method was trained once (one seed), so these differences may partly be chance. Would you like us to run extra seeds for a shorter part of the course, or is it fine to state this as a limitation?

Best regards,
Boshra, Aya, Firas and Mohamed
