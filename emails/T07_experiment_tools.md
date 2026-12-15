DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T07: experiment tools ready, first ablation started

Dear Prof. Lazebnik,

We finished the tool that runs our remaining experiments. Each experiment is described in one settings file. One command then trains every variant with every random seed, tests each trained network on 256 full games from the real start, and collects the results in one table. This makes every experiment easy to repeat.

A short trial run worked for all variants of our first experiment, and the full experiment has now started. It measures how much reward shaping and the reverse curriculum (starting training games close to the goal and moving the start back step by step) help learning. We compare training with and without each of them: 4 variants with 3 seeds each, so 12 runs of 10 million steps. We expect this to take about 8 hours on our GPU.

To keep the runs short, this experiment uses shared PPO only, on the first part of level 1. All runs start from the same network, which has already learned the basic lessons but has not seen this part.

Next comes the hyperparameter search, with the same budget for all three methods.

Best regards,
Boshra, Aya, Firas and Mohamed
