# Discussion (DRAFT)

<!-- About 1 page. Owner: Aya. First draft by an AI agent on 20 Dec, cut the same day; NEEDS HUMAN REVIEW.
     "Grid and physics" filled from E4 on 24 Dec (agent). Open: the conclusion (Aya). -->

## Which method works best?

No method was best at everything:

- **Long cooperative tasks:** MAPPO needed the fewest steps for the course (178M, against 221M for IPPO and
  332M for shared PPO; E1) and learned the solo version of level 1 fastest (2.8M and 3.4M steps; E6). This fits Yu et
  al. (2022): a critic that sees both heroes makes it easier to tell whose action led to a reward.
- **Final play:** shared PPO and IPPO played slightly better at the end of the course (100% and 99.2% wins,
  against 98.4% and 95.3% for MAPPO, and shorter games), mostly because MAPPO's heroes wait longer on buttons.
- **A short lesson with good settings:** all three learn equally well (E2: 9 of 9 runs at 100%), and there
  IPPO was fastest and MAPPO slowest, the opposite of E1. De Witt et al. (2020) also found that independent
  learners can match a centralised critic.

So the centralised critic seems to help on long cooperative tasks, where credit assignment is hard, and not
on short lessons, where a hero's reward follows quickly from its own actions. With one seed in E1, this is a
pattern to test, not a result.

## Cooperation needs help to be learned

The clearest result is how much help every method needed. In E6, without the course's pieces, only 1 of 6 runs
learned cooperative level 1 in 20M steps (shared PPO, seed 2, after 16.1M steps), while all 4 shared PPO and
MAPPO runs learned the solo version of the same level in 3–13M steps. Learning cooperation from scratch is
possible, but slower and much less reliable. In E3,
without shaping and without the reverse curriculum, not a single game was won; either one alone was enough.

Our reading is that the reward is the reason: a hero's waiting on a button pays off only when its partner
then uses the path, which random play almost never does, so without help the win reward is almost never seen.
Shaping and the reverse curriculum make it reachable early, and the course's pieces teach each half of the
cooperation on its own. <!-- HUMAN REVIEW: an interpretation, not something we measured. -->

The agents also learned what the rewards ask for, not more: they finish rather than collect (they leave coins
that lie away from the doors, since a coin is worth less than the time it costs), <!-- CHECK: the coins were seen in watched games, not counted in the 256-game recordings --> and shared PPO and MAPPO
found on their own that two of level 2's buttons are not needed.

E2 suggests that the course settings were too cautious: with a learning rate of 6e-4 the test lesson was
learned in every run, against 2 of 6. The course was trained before E2, so a higher learning rate might have
shortened it for all methods and changed the ranking in E1.

**Grid and physics.** The grid version made the experiments possible, and E4 shows what it leaves out. The grid
networks run on the physics version unchanged and keep their simplest skills, but lose the precise ones
(holes, elevators), and win 0% of level 1 even after 10M steps of physics training. Single lessons, in
contrast, are relearned in under 50,000 steps. So the grid results are a first step: a physics agent would
probably need the same course, with a reverse curriculum built for the physics version.

## What we would do next

More seeds for E1 and E6; retraining the course with the E2 settings; training with less help, to see which
method needs the least; levels where no part of the cooperation can be skipped; and the training course on the physics
version, with its own reverse curriculum (E4).

## Conclusion

<!-- To write on Tue 22 Dec (Aya), 1 paragraph: the question, the main answer (MAPPO learns long cooperative
     tasks with fewer steps; shared PPO and IPPO play slightly better at the end; all need a course, shaping
     or a curriculum to learn cooperation at all), and the one-seed caveat. -->
