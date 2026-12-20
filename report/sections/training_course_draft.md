# Training course (DRAFT)

<!-- About 1.5 pages. Sources: results/RESULTS.md section 1, tools/course.py, marl/ppo.py (PPOConfig),
     marl/curriculum.py, levels/tut*.txt. -->

Training PPO directly on level 1 or level 2 did not work: the team reward only comes at the end of
a long, cooperative route, and random play never gets there. We therefore train every method
through the same fixed **course** of 51 lessons, from an untrained network to level 2. The course
is run by one script (`tools/course.py`), with the same code and settings for all three methods;
only the method differs.

## Lessons

- **42 practice lessons** made with our level editor. Each teaches one skill in a small level:
  walking to a door, jumps, floors and holes, fires of each colour, buttons, levers, held
  buttons and elevators, boxes, gems, and longer zig-zag routes. Several lessons come in mirrored
  versions (for example with the door on the left), so the agents do not learn only one direction.
- **Level 1 in pieces:** three lessons that are parts of level 1 (its bottom, its lever and its
  platforms), then level 1 itself (lesson 46).
- **Level 2 in pieces:** four parts of level 2, then level 2 itself (lesson 51).

## Rules of the course

- **Passing a lesson.** A lesson is passed when the agent wins at least 90% of the test games, with
  sampled and with greedy actions, and its won games are at most twice as long as the solver's
  shortest route. Every test game starts from the real start of the level.
- **Extra tries.** A lesson that is not passed is trained again, up to 3 tries in total, each with
  1.5 times the steps of the previous one. A lesson that fails all 3 tries is skipped.
- **Rehearsal.** While the agent trains on a lesson, half of the games are earlier lessons, so it
  does not forget skills the new lesson does not use. Without rehearsal, an agent that had just
  learned to walk on flat ground stopped jumping.
- **Recheck and repair.** After each lesson, every earlier lesson is tested again (64 games, 90%
  rule). A lesson that has been forgotten gets repair runs (3M steps each, up to 3 rounds),
  followed by a consolidation run with more rehearsal (75%), a lower learning rate and less
  exploration.
- **Random starts.** In 30% of the training games the heroes start at random places, and in half of
  those the doors are moved too. Otherwise the agents learned one fixed route ("the door is at
  column 10") and ignored doors in other places.

## Reverse curriculum

On the long levels, even a trained agent rarely reaches the doors from the real start by chance.
For these lessons (35 of the 51, including both main levels) we use a reverse curriculum. The
solver gives a solution route; training games then start at a point along that route, at first
only a few steps before the end. Each time the agents win often enough from there (a smoothed win
rate of at least 60%, held for 3 updates), the start moves 10 steps further back; if the win rate
falls below 20%, it moves forward again. 20% of the training games always start from the real
start. This is similar to reverse curriculum generation (Florensa et al., 2017) and to learning
from the states of a single demonstration (Salimans and Chen, 2018), with our solver in place of a
demonstration.

The reverse curriculum only helps during training: every test in this report starts from the real
start, with no help. E3 measures how much the reverse curriculum and the reward shaping
contribute.

## Counting training steps

To compare how much training each method needs, the course counts every training step: the first
try at each lesson, the extra tries, the repairs and the consolidation runs. One step is one
action for both heroes in one game. The totals in E1 include all of these.
