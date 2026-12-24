# Limitations (DRAFT)

<!-- About 0.75 page. Owner: Boshra. Cut on 20 Dec (agent); the longer version is in git history. -->

**One seed in E1.** Each method went through the course once; a course takes 180–330M steps, 1–2 days of GPU
per method on our one GPU. Some differences in E1 may be chance: in E3 the same variant needed between 0.88M
and 2.75M steps depending on the seed, and in E6 shared PPO failed the cooperative level with one seed and
learned it with another. E6 has two seeds per cell.

**A lot of help during training.** The agents learned the main levels only with a hand-made course, reward
shaping and a reverse curriculum along our solver's route, so our results say how well the methods learn
*with* this help. All tests start from the real start with no help, so the win rates are not inflated by it.
The course rules (extra tries, repairs) were the same for all methods but were decided while the first course
ran, not fixed in advance.

**Settings tuned on one lesson.** E2 found a better learning rate on one short lesson; the course used the
default, so E1 does not show the methods at their best.

**Two levels.** <!-- CHECK: say where each level comes from (HANDOFF.md calls level 2 "a level from the real
game"; cite it if so) --> Results on other levels may differ, and level 2 can be solved without two of its
buttons, so it tests cooperation less than its layout suggests.

**A simple world.** The grid version has discrete moves, full observations and no noise. The physics version
is closer to a real game, and E4 shows it is clearly harder (0% on level 1), but real robots face partial
observations, noisy sensors and delays. The physics runs in E4 use one seed each.

**Measures of cooperation.** The behaviour analysis shows what the agents do, not why.
