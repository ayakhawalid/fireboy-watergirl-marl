DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T01: grid version of the game is ready

Dear Prof. Lazebnik,

We finished the grid version of our Fireboy-and-Watergirl-style game, as described in our proposal. Each hero moves one tile per step, jumps follow a short arc, and buttons, levers, moving platforms and boxes work as in the original game.

The grid version runs many copies of a level at the same time on the GPU, which lets us train at about 3,600 environment steps per second on our machine. 14 automated tests check the rules, including that the GPU copies behave exactly like a single copy.

Next, we train the three methods (independent PPO, shared PPO and MAPPO) on it, while we also build the training environment for the original physics-based version.

Best regards,
Boshra, Aya, Firas and Mohamed
