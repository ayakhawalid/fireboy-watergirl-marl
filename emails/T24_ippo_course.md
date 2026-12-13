DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T24: IPPO finished the full training course

Dear Prof. Lazebnik,

IPPO (independent PPO, one network per hero) went through our full training course, starting from an untrained network. It passed all 51 lessons, including both game levels.

In the final test of 256 games from the real start, IPPO wins level 1 in 100% of games and level 2 in 99% (100% with greedy actions). For sample efficiency, it needed 181.5 million training steps to pass level 1 and 221.3 million to pass level 2, including every retry and repair. The run took about 31 hours.

IPPO needed extra tries on a few lessons, and it often forgot the elevator lessons, which require one hero to hold a button for the other. This made it relearn them repeatedly. We will compare this with the other methods.

MAPPO is now training on the same course, with the same settings. A second shared PPO run follows.

Best regards,
Boshra, Aya, Firas and Mohamed
