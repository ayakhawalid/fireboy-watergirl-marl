DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T08 (a): solo version of level 1

Dear Prof. Lazebnik,

We finished the "solo" version of level 1 for experiment E6, which asks how much harder a level is when the two heroes must cooperate.
The solo level differs from level 1 in only three tiles, so that each hero can reach its door without help from the other.
Our solver confirms this: each hero can finish the solo level alone (86 and 88 steps), while on the original level 1 neither hero can finish alone.
Next, we train all three methods (shared PPO, IPPO and MAPPO) on both versions of the level, from the same starting point, for 20 million steps each, and compare how quickly they learn.

Best regards,
Boshra, Aya, Firas and Mohamed
