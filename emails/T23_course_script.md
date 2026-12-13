DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T23: one training course for all three methods

Dear Prof. Lazebnik,

We wrote down the whole training course as one fixed procedure, so that shared PPO, IPPO and MAPPO can be compared fairly. Every method starts from an untrained network and goes through the same 51 lessons and levels, with the same step limits, rehearsal of earlier lessons, rechecks and repair rules. Only the method changes.

The procedure also counts every training step, including retries and repairs, so we can report sample efficiency as the total number of steps each method needs to pass level 1 and level 2.

Short trial runs worked for all three methods. On our GPU, shared PPO trains at about 4,500 steps per second, and IPPO and MAPPO at about 2,300 to 2,500.

The full IPPO course has started. MAPPO comes next, then a second shared PPO run. We expect results in about a week.

Each method is trained once (one seed) because of the time. We will state this as a limitation in the report. Is that acceptable?

Best regards,
Boshra, Aya, Firas and Mohamed
