# Limitations (DRAFT)

<!-- About 1 page. Owner: Boshra (draft written 19 Dec so that she can edit it on Sat 26 Dec).
     Each point says what the limitation is, what it means for our results, and what would fix it. -->

**One seed in E1.** Each method went through the 51-lesson course once. A course takes 180–330M
steps, about 1–2 days of GPU time per method on our one GPU, so we could not repeat it. Some of the
differences in E1, such as MAPPO needing fewer steps than IPPO, may be chance. The experiments on
single lessons (E2, E3) use 2–3 seeds and show that the spread between seeds can be large: in E3 the
curriculum-only variant needed between 0.88M and 2.75M steps. More seeds for E1 would be the first
thing to add.

**A lot of help during training.** The agents learned the main levels only with a long hand-made
course, reward shaping and a reverse curriculum that starts games along our solver's route. So our
results say how well the three methods learn *with* this help, not from scratch. E3 shows that on a
short lesson at least one kind of help is necessary. All test games start from the real start with
no help, so the final win rates are not inflated by it.

**The course was tuned while it ran.** When a lesson failed, we retried it with more steps or more
exploration, and the course has repair runs for forgotten lessons. The same rules were used for all
three methods, but they were decided during training, not fixed in advance. The number of tries is
reported in E1 for that reason.

**Settings tuned on one lesson.** E2 found a better learning rate on one short lesson. The course
itself was trained with the default settings, so E1 does not show the methods at their best, and we
do not know whether the higher learning rate also helps on the long levels.

**Two levels.** The main levels are level 1 and level 2 <!-- CHECK: say where each level comes from
(HANDOFF.md calls level 2 "a level from the real game"; cite it if so) -->. Results on other levels, with more heroes or more buttons, may differ. Level 2 can be
solved without its last two buttons, so it tests cooperation less than its layout suggests.

**A simple world.** The grid version has discrete moves, the agents see the whole level, and there
is no noise. The physics version is closer to a real game, but [E4: what we got there]. Real robots
that must cooperate face partial observations, noisy sensors and communication delays, which our
game does not have.

**Measures of cooperation.** Our behaviour analysis counts who stands on which button and for how
long. It shows *what* the agents do, not *why*: we cannot tell whether a hero waits on a button
because it expects the other hero to pass, or because that tile happened to be part of a route that
worked.
