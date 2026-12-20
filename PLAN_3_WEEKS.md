# Plan until submission (20 – 31 December 2026)

**Team:** Boshra, Aya, Firas, Mohamed · **Course:** Reinforcement Learning, University of Haifa
(Prof. Teddy Lazebnik) · **Submit:** Tue 29 Dec (deadline Thu 31 Dec): report (8–20 pages), code,
presentation.

**Where we are (Sun 20 Dec):** all grid experiments are done except the second E6 seed, which runs on the
GPU until about 01:00–02:00 Mon 21 Dec. Every report section has a draft except E4 and the conclusion
(`python tools/build_report.py` builds `report/report_draft.md` and lists the gaps). The physics version
is **low priority**: the grid results are the main results. All numbers: `results/RESULTS.md`.

---

## Open tasks

| Task | Owner | What | Done when | Due |
|---|---|---|---|---|
| T12b | **Aya** (numbers: agent) | Update E6 with the second seed: table, figure, section (seed 2 of shared PPO learned the cooperative level, unlike seed 1) | `report/sections/E6_draft.md` covers both seeds | Mon 21 Dec |
| T10 | **Mohamed** | First physics training (`fbwg/physenv.py`): an easy level, then level 1 | Win rate > 0, **or** a clear explanation of why not | Tue 22 Dec |
| T16 / T30 | **Mohamed** | After the 22 Dec decision (below): **E4** physics vs grid (T16), **or** a second seed for E1 (T30, needs a `--seed` option in `tools/course.py`) | E4 table and plot, or the second seed in the E1 table | Sat 26 Dec |
| T18 | **Firas** | Final figures in one style, with captions, in `report/figures/` | Every figure the report uses exists | Fri 25 – Sat 26 Dec |
| T19 | **Boshra** | Slides for the 15-minute talk, with the demo clips. Marked spaces for results not in yet | Slides ready for the rehearsal | Sat 26 Dec |
| T31 | **Firas** | Follow the README from a fresh copy of the repository on his own PC and fix what breaks | Someone else can reproduce a result | Sat 26 Dec |
| T21 | **Everyone** | Rehearsal of the presentation | One full rehearsal, timed | Sat 26 Dec, evening |
| T20 | **Everyone** | Report: review the drafts, write the conclusion, cut to 20 pages (sections below) | Full draft Sun 27 Dec, final text Mon 28 Dec | Mon 28 Dec |
| T22 | **Mohamed + Aya** | Final check (tests pass, numbers match the CSV files, networks on a GitHub release), then submit | Submitted | Tue 29 Dec |

**Decision on Tue 22 Dec (Mohamed and Aya, 15 minutes):** is the physics version learning? **Yes:** the
GPU goes to E4 (T16). **No:** it goes to the second E1 seed (T30, about 3.5 days), and E4 is written as
"harder, and why".

**No new results after Sat 26 Dec.** What is not finished goes into "future work". If time gets short,
drop in this order: T30, the small-step physics actions, E4.

---

## Report sections

The page budget adds up to 20 pages with figures. Every draft is in `report/sections/`.

| Section | Owner | Pages | Status |
|---|---|---|---|
| Overview | Aya + Mohamed | 1 | draft |
| Related work | Boshra | 1 | draft |
| Problem formulation and environments | Mohamed | 2 | draft |
| Methods | Boshra | 1.5 | draft |
| Training course | Mohamed | 1 | draft |
| Setup table | Firas | 0.5 | draft |
| E1 (method comparison) | Aya | 2 | draft |
| E2 (settings), E3 (shaping and curriculum) | Aya, Mohamed | 2 | drafts |
| E6 (solo vs cooperative) and behaviour | Aya | 2 | drafts; E6 waits for seed 2 |
| E4 (physics) | Mohamed | 1 | not started (after the 22 Dec decision) |
| Discussion and conclusion | Aya | 1.5 | discussion drafted; conclusion on Sun 27 Dec |
| Limitations, reproducibility | Boshra, Mohamed | 1.5 | drafts |

**Last days:** Sun 27 Dec full draft (Mohamed puts the sections together) · Mon 28 Dec Aya edits the whole
report; Mohamed checks numbers, figures and page count · Tue 29 Dec last read of the PDF, then submit.

---

## Done

T01–T09, T11, T13, T15, T17, T23–T29 and E6 seed 1 (T12). What each one produced: `results/RESULTS.md`
and `README.md`. Highlights:

- **E1:** all three methods finish the 51-lesson course; MAPPO needs the fewest steps (178M), shared PPO the
  most (332M); one seed each.
- **E2:** a learning rate of 6e-4 is best for all three methods (9 of 9 final runs at 100%).
- **E3:** without shaping and without the reverse curriculum, nothing is learned; either one alone is enough.
- **E6 (seed 1):** no method learned cooperative level 1 in 20M steps; MAPPO and shared PPO learned the solo
  version.
- **Behaviour (T15):** shared PPO has fixed roles; shared PPO and MAPPO skip the unneeded buttons of level 2.
- **Physics (T05):** `fbwg/physenv.py` works with the grid networks unchanged; 257 steps/s on the CPU.

Agents cannot commit or push (`CLAUDE.md`). People commit and push by hand.
