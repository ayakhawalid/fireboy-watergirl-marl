<!-- About 1 page. Cut on 20 Dec (agent); the longer version is in git history. Sources: results/RESULTS.md
     section 1, tools/course.py, marl/ppo.py, marl/curriculum.py, levels/tut*.txt.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 5. Training course

Training PPO directly on level 1 or level 2 did not work: the team reward comes only at the end of a long
cooperative route, and random play never gets there. We therefore train every method through the same
**course** of 51 lessons, from an untrained network to level 2, run by one script (`tools/course.py`) with
the same code and settings for all methods.

**Lessons.** 42 practice lessons made with our level editor, each teaching one skill (walking to a door,
jumps, holes, fires, buttons, levers, moving platforms, boxes, gems, long routes), several in mirrored
versions; three pieces of level 1 (lessons 38–40) come before level 1 itself (lesson 46), and four pieces
of level 2 (lessons 47–50) before level 2 itself (lesson 51).

**Rules.**

- **Passing:** at least 90% wins from the real start, both with sampled actions (each move drawn from the
  policy) and with greedy actions (always the most likely move), in games at most twice as long as the
  solver's route. A failed lesson gets up to 2 more tries, with 1.5 and 2 times the steps.
- **Rehearsal:** half of the training games are earlier lessons. Without it, an agent that had just learned
  to walk on flat ground stopped jumping.
- **Recheck and repair:** after each lesson, every earlier lesson is tested again (64 games); a forgotten
  lesson gets repair runs, then a consolidation run with more rehearsal and a lower learning rate.
- **Random starts:** in 30% of the games the heroes start at random places, and in half of those the doors
  move too. Otherwise the agents learned one fixed route and ignored doors elsewhere.
- **Lesson groups:** 40 of the 51 lessons changed some values: entropy 0.03 (platform and gem lessons),
  shaping 0.05 with exploration bonus 0.03 (level pieces, both levels, 4 floor lessons), gem reward +3 (gem
  lessons), and random starts in 50% (hole, gem) or 80% of the games (floor lessons, all doors moving).

**Reverse curriculum.** On 35 of the 51 lessons, including both main levels, training games start along the
solver's route, at first a few steps before the end. When the smoothed win rate stays at 60% or more for 3
updates, the start moves 10 steps back; below 20% it moves forward again. 20% of the games always start from
the real start. It only helps during training: every test starts from the real start.

**Counting steps.** The course counts every training step, including extra tries, repairs and consolidation.
One step is one action for both heroes in one game.
