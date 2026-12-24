<!-- About 1 page. Owner: Aya. First draft by an AI agent on 20 Dec, cut the same day; NEEDS HUMAN REVIEW.
     "Grid and physics" filled from E4 on 24 Dec (agent). Next steps and the conclusion are in conclusion_draft.md.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

## 8. Discussion

### 8.1 Which method works best?

No method was best at everything. On the long course, MAPPO needed the fewest steps in both seeds (E1), and it
learned the solo version of level 1 fastest (E6). This fits Yu et al. (2022): a critic that sees both heroes makes it
easier to tell whose action led to a reward. At the end of the course, the win rates were close and their
order changed between the seeds, but MAPPO's games on level 2 were the longest in both; in seed 1, where we
recorded the heroes' positions, its heroes wait longest on the buttons. On a short lesson with good
settings, all three learn equally well (E2: 9 of 9 runs at 100%), and there IPPO was fastest and MAPPO
slowest, the opposite of E1; de Witt et al. (2020) also found that independent learners can match a
centralised critic. So the centralised critic seems to help on long cooperative tasks, where credit
assignment is hard, and not on short lessons, where a hero's reward follows quickly from its own actions.
With two seeds in E1, this is a pattern to test, not a result.

### 8.2 Cooperation needs help to be learned

The clearest result is how much help every method needed. Without the course's pieces, only 1 of 6 runs
learned cooperative level 1, while all 4 shared PPO and MAPPO runs learned its solo version (E6); without
shaping and without the reverse curriculum, not a single game was won (E3). Our reading is that the reward
is the reason: a hero's waiting on a button pays off only when its partner then uses the path, which random
play almost never does, so without help the win reward is almost never seen. Shaping and the reverse
curriculum make it reachable early, and the course's pieces teach each half of the cooperation on its own. <!-- HUMAN REVIEW: an interpretation, not something we measured. -->

The agents also learned what the rewards ask for, not more: they finish rather than collect, leaving gems
that lie away from their route, since a gem is worth less than the time it costs, and shared PPO and MAPPO
found on their own that two of level 2's buttons are not needed (Section 7.5).

E2 suggests that the course settings were too cautious: with a learning rate of 6·10⁻⁴ the test lesson was
learned in every run, against 2 of 6. The course was trained before E2, so a higher learning rate might have
shortened it for all methods and changed the ranking in E1.

**Grid and physics.** E4 shows what the grid version leaves out: precise skills (holes, elevators) do not
carry over to the physics version, and level 1 is not learned there without the course's tools. So the grid
results are a first step; a physics agent would probably need the same course, with its own reverse
curriculum.
