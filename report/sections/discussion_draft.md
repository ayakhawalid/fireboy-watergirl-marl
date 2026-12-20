# Discussion (DRAFT)

<!-- About 1.5 pages. Owner: Aya. First draft written by an AI agent on Sun 20 Dec from the finished
     sections (E1, E2, E3, E6, behaviour); NEEDS HUMAN REVIEW: check that every claim matches the sections
     it cites, and rewrite in your own words where needed.
     Open parts: [E6 seed 2] numbers are seed 1 only until the second seed finishes (about 01:00-02:00
     Mon 21 Dec); [E4] waits for the physics results (T10/T16); the conclusion is still to write. -->

## Which method works best?

No method was best at everything. Across our experiments, the answer depends on what is measured:

- **Learning a long cooperative task:** MAPPO needed the fewest steps to finish the course (178M,
  against 221M for IPPO and 332M for shared PPO; E1), and it was the only method to learn the solo
  version of level 1 within 4M steps (E6). This fits Yu et al. (2022): a critic that sees both heroes
  makes it easier to tell which hero's action led to a reward.
- **Final play:** shared PPO and IPPO played slightly better at the end of the course (100% and 99.2%
  wins against 98.4% and 95.3% for MAPPO; shorter games). MAPPO's heroes wait longer on buttons (35–40
  steps on level 1, against 5–18), which explains most of the gap in game length (behaviour section).
- **A short lesson with good settings:** all three methods learn equally well (E2 final: 100% for all
  9 runs). Here IPPO was fastest and MAPPO slowest and the most sensitive to its settings, the opposite
  of E1. De Witt et al. (2020) also found that independent learners can match a centralised critic,
  and our results agree for short lessons.

So the advantage of the centralised critic seems to show on the long, cooperative tasks, where credit
assignment is hard, and not on the short lessons, where each hero's reward follows quickly from its
own actions. With one seed in E1 and E6, this is a pattern to test, not a result (see Limitations).

## Cooperation needs help to be learned

The clearest result of the project is not a difference between the methods but how much help all of
them needed. A cooperative level was hard to learn without the course's pieces: in E6 (seed 1), all
three methods won 0% of the games on level 1 after 20M steps, while two of them learned the same level
without the need to cooperate in 3–13M steps. With a second seed, shared PPO did learn the cooperative
level (99.6% wins, 90% reached after 16.1M steps), so it is possible, but slower and less reliable than
the solo level. <!-- [E6 seed 2]: update with all six seed-2 runs (done about 01:00–02:00 Mon 21 Dec). --> In E3, without reward shaping and without the reverse curriculum, not a
single game of a short lesson was won in 10M steps; either kind of help alone was enough. The final
agents win both main levels only because the course splits them into pieces and starts the games near
the doors (Florensa et al., 2017; Bengio et al., 2009).

The reason is the reward. In a cooperative level, a hero is rewarded for standing on a button only
when the other hero then uses the path it opens. A random hero almost never waits long enough, so
without help the win reward is almost never seen. Shaping and the reverse curriculum make the win
reward reachable early, and the pieces of the course teach each half of the cooperation on its own.
<!-- HUMAN REVIEW: this explanation is our reading of the results, not something we measured. -->

## How the agents cooperate

The agents learned to cooperate in different ways (behaviour section). Shared PPO, with one network
for both heroes, learned two fixed roles: on level 1 each hero takes the same button in every game.
MAPPO's heroes swap roles between games, and IPPO's heroes both visit both buttons. All methods
learned to finish rather than to collect: they leave coins that lie away from the doors, and shared
PPO and MAPPO skip the two buttons of level 2 that are not needed. This is what the rewards ask for
(a coin is worth less than the time it costs), and it shows that the agents found the solver's
shortcut on their own. IPPO still uses those buttons in almost every game; one possible reason is
that buttons like them were needed in earlier lessons.

## Settings

E2 showed that the course settings were too cautious: a learning rate of 6e-4 instead of the default
learned the test lesson in every run, against 2 of 6 with the course settings. The course was trained
before E2, so E1 does not use this setting. It is possible that a higher learning rate would have
shortened the course for all three methods, and the ranking in E1 could change with it.

## Grid and physics

[E4: what the physics version showed. So far (T05): the physics version gives the agents the same
actions and observations as the grid version and runs at about 260 steps per second on the CPU, about
12 times slower than the grid on the GPU; a random agent won 0 of 1,000 games of level 1. Add the
training result (T10) or the grid network tested on physics (T16) when they are in.]

## What we would do next

1. More seeds for E1 and E6, so that the differences between the methods can be tested.
2. Retrain the course with the E2 settings, to see whether the ranking in E1 holds.
3. Train with less help, for example a shorter course or the curriculum without shaping on the long
   levels, to see which method needs the least help.
4. Levels where cooperation cannot be skipped, unlike level 2's upper buttons.
5. Train on the physics version, or move the grid agents to it through macro-actions (E4).

## Conclusion

<!-- To write on Sun 27 Dec (Aya), 1 paragraph: the question, the main answer (MAPPO learns long
     cooperative tasks with fewer steps; shared PPO and IPPO play slightly better at the end; all need
     a course, shaping or a curriculum to learn cooperation at all), and the one-seed caveat. -->
