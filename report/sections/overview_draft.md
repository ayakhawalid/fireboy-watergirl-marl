# Overview (DRAFT)

<!-- About 1 page. Owners: Aya + Mohamed. Written 19 Dec from the finished results (E1, E2, E3);
     the sentences marked [E6] and [E4] wait for those experiments. -->

Two heroes have to reach their own doors in a puzzle level. Each hero can walk through one kind of
pool and dies in the other, and some doors open only while the other hero stands on a button or
pulls a lever. Neither hero can win alone, and both are rewarded only when both are at their doors.
This makes the game a small but hard test of cooperation: the useful action of one agent (waiting on
a button) gives it nothing by itself, and pays off only through what the other agent does later.

We built our own version of such a game in two forms: a grid version that runs 4,096 games at once on
a GPU, used for all the main experiments, and a physics version with continuous movement and jumps,
closer to a real platform game. On top of the grid version we trained three versions of Proximal
Policy Optimization (PPO): shared PPO (one network for both heroes), independent PPO (IPPO, one
network per hero) and multi-agent PPO (MAPPO, one network per hero for acting and a central critic
that sees the whole game during training).

Training directly on the main levels failed: the agents never won a game, so they never saw the win
reward. <!-- CHECK: this is from our first training (T06); say which method(s) and how many steps. --> We therefore wrote a training course of 51 lessons that adds one
skill at a time (pools, buttons, levers, boxes, elevators), repeats earlier lessons so that they are
not forgotten, and uses a reverse curriculum on the long levels: training games first start close to
the doors, along the route found by our solver, and then further back.

**Results.**

- **E1, the three methods.** All three learned both main levels and win 95–100% of 256 test games
  from the real start. MAPPO needed the fewest training steps for the whole course (178M against 221M
  for IPPO and 332M for shared PPO) and the fewest extra tries; shared PPO trained about twice as fast
  per step and played the shortest games.
- **E2, training settings.** On the button lesson, a higher learning rate (6·10⁻⁴ instead of
  2.5·10⁻⁴) was the best setting for all three methods: it learned the lesson in every run, while the
  course settings did so in 2 of 6. MAPPO was the most sensitive to its settings.
- **E3, shaping and curriculum.** Without reward shaping and without the reverse curriculum, the
  agents never found the doors in 10M steps. Either kind of help alone was enough on a short lesson;
  both together learned fastest.
- **Behaviour.** [E6/T15: who presses which button, how often a button is skipped, solo vs
  cooperative level.] On level 2, the solver shows that the last two buttons are not needed, and
  shared PPO and MAPPO learned to skip them in most games (IPPO did not).
- **Physics version.** [E4: result or the reason why not.]

The rest of the report describes the problem (Section 2), the methods (Section 3), the training
course (Section 4), the experiments (Sections 5–7), and ends with the limitations and what we would
do next.
