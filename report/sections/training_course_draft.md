# Training course (DRAFT)

<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Sources: results/RESULTS.md
     section 1, tools/course.py, marl/ppo.py, marl/curriculum.py, levels/tut*.txt. -->

Training PPO directly on level 1 or level 2 did not work: the team reward comes only at the end of a long
cooperative route, and random play never gets there. We therefore train every method through the same
**course** of 51 lessons, from an untrained network to level 2, run by one script (`tools/course.py`) with
the same code and settings for all methods.

**Lessons.** 42 practice lessons made with our level editor, each teaching one skill (walking to a door,
jumps, holes, fires, buttons, levers, moving platforms, boxes, gems, long routes), several in mirrored versions;
then three pieces of level 1 and level 1 itself (lesson 46); then four pieces of level 2 and level 2 itself
(lesson 51).

**Rules.**

- **Passing:** at least 90% wins from the real start, with sampled and greedy actions, in games at most
  twice as long as the solver's route. A failed lesson gets up to 3 tries, each with 1.5 times the steps.
- **Rehearsal:** half of the training games are earlier lessons. Without it, an agent that had just learned
  to walk on flat ground stopped jumping.
- **Recheck and repair:** after each lesson, every earlier lesson is tested again (64 games); a forgotten
  lesson gets repair runs, then a consolidation run with more rehearsal and a lower learning rate.
- **Random starts:** in 30% of the games the heroes start at random places, and in half of those the doors
  move too. Otherwise the agents learned one fixed route and ignored doors elsewhere.
- **Lesson groups:** some groups of lessons used other values: entropy 0.03 for the moving-platform and gem
  lessons; shaping 0.05 and an exploration bonus of 0.03 for the level pieces, the levels and the 4-floor
  lessons; a gem reward of 3 for the gem lessons; random starts in 50% of the games for the hole and gem
  lessons, and in 80% with the doors always moved for the floor lessons.

**Reverse curriculum.** On 35 of the 51 lessons, including both main levels, training games start along the
solver's route, at first a few steps before the end. When the smoothed win rate stays at 60% or more for 3
updates, the start moves 10 steps back; below 20% it moves forward again. 20% of the games always start from
the real start. This is close to reverse curriculum generation (Florensa et al., 2017), with our solver in
place of a demonstration. It only helps during training: every test starts from the real start.

**Counting steps.** The course counts every training step, including extra tries, repairs and consolidation.
One step is one action for both heroes in one game.
