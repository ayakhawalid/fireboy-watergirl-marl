DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T04: first version of the training code

Dear Prof. Lazebnik,

We wrote the first version of our training code. It implements the three methods from our proposal in one PPO implementation: independent PPO (one network per hero), shared PPO (one network for both heroes, with a hero-ID input), and MAPPO (shared actor with a centralised critic). A live window shows the current policy playing while training runs.

All three methods run end to end on the grid version. Short test runs show the agents learning to survive longer, but they do not finish the level yet; this is expected at this early stage.

Next, we run longer trainings, tune the reward shaping, and report the first win rates.

One question: since both heroes currently see the whole level, MAPPO's central critic gets no extra information. Would you prefer that we give each hero only a partial (local) view, so that the comparison with MAPPO is more meaningful?

Best regards,
Boshra, Aya, Firas and Mohamed
