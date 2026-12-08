DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T06: shared PPO now solves cooperative level 1 on the grid

Dear Prof. Lazebnik,

Our shared PPO agents now finish cooperative level 1 of the grid version. We got there with a series of small tutorial lessons (walking, jumps, fires, buttons, levers, boxes, holes, and level 1 split into three parts), plus a reverse curriculum that starts games near the end of a known solution and moves the start back.

In 256 test games from the real start, the two heroes win 100% of the time, in 181 steps on average (the solver's route takes 248). After every lesson we retest all earlier lessons; all 46 still pass at 90% or more. Training runs at about 4,700 steps per second on our GPU.

Next, we move on to level 2, and then run the comparison between shared PPO, IPPO and MAPPO.

Best regards,
Boshra, Aya, Firas and Mohamed
