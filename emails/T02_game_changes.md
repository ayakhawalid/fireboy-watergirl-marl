DRAFT - DO NOT SEND (a team member reviews and sends it by hand)

To: Prof. Teddy Lazebnik
From: Boshra, Aya, Firas and Mohamed (RL course project: Fireboy and Watergirl multi-agent RL)
Subject: Project update - T02: hold buttons and other game changes

Dear Prof. Lazebnik,

We added the "hold button" mechanic we proposed: a button now works only while a hero stands on it, and its platform moves back as soon as the hero steps off. In the original game a button moved its platform after 4 seconds and back after 8 seconds, so one hero could use it alone.

We also made a few small changes so that the physics version and the grid version match tile for tile: the jump is now exactly 3.5 tiles high, moving platforms travel exactly 3 tiles, and a box pushed over an edge tips over and rolls one tile away from the wall. Automated tests check that both versions behave the same way.

Next, we use these mechanics to make the cooperative level that both heroes must solve together.

Best regards,
Boshra, Aya, Firas and Mohamed
