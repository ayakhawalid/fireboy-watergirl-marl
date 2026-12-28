<!-- About 0.75 page. Owner: Boshra. Cut on 20 Dec (agent); the longer version is in git history.
     24 Dec: text replaced by Aya's 20-page version (both E1 seeds and E4), which fits Teddy's 20 pages in `python tools/report_pdf.py`; the earlier text is in git history. -->

### 8.3 Limitations

**Two seeds in E1.** Each method went through the course twice, 14–35 hours of GPU
per course. The second seed changed the order of IPPO and shared PPO and the order of the
final win rates, so only what held in both seeds (MAPPO's fewest steps and fewest extra tries, shared PPO's
shortest games on level 2) should be read as a finding, and even that needs more seeds.

**A lot of help during training.** The agents learned the main levels only with a hand-made course, reward
shaping and a reverse curriculum along our solver's route, so our results say how well the methods learn
*with* this help. All tests start from the real start with no help, so the win rates are not inflated by it.
The course rules (extra tries, repairs) were the same for all methods but were decided while the first course
ran, not fixed in advance.

**Settings tuned on one lesson.** E2 changed one setting at a time, with 2 seeds per setting, on one short
lesson, and the course was retrained with the better learning rate only once per method, so E1 may not show
the methods at their best.

**Two levels and a simple world.** Results on other levels may differ, and level 2 can be solved without two
of its buttons, so it tests cooperation less than its layout suggests. The grid version has discrete moves,
full observations and no noise. The physics version is closer to a real game, and E4 shows it is clearly
harder (0% on level 1, one seed per run), but real robots face partial observations, noisy sensors and
delays. The
behaviour analysis shows what the agents do, not why.
