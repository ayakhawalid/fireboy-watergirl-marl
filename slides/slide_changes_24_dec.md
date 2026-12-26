# Slides: what changed (24 and 25 Dec)

`slides/slides_draft.pptx` is Mohamed's 17-slide draft, updated on 24 Dec (Aya, with an agent) with the
results in the report (24 Dec version, `report/report_draft.pdf`). The new sentences are only suggestions, so
change anything you want.

**Working on the file:** only one person edits and pushes the .pptx at a time. Git cannot merge two versions
of it.

## What changed (24 Dec)

Slide numbers in this section are the ones before the 25 Dec reorder.

| Slide | Change |
|---|---|
| 6 | Title: "51-lesson" no longer breaks across two lines |
| 7 | E1 steps for both seeds, in two rows. MAPPO needed the fewest steps in both |
| 8 | Marked as seed 1, and IPPO's big cost in seed 2 added |
| 9 | New title, and the table now has both seeds. The old title ("Shared PPO and IPPO played slightly better at the end") is no longer true |
| 11 | "never stop on the last 2 buttons" replaced with the real counts: 77% and 100% (shared PPO), 54% and 93% (MAPPO) |
| 12 | Layout fixed: the texts overlapped each other and the figure |
| 13 | E6 results instead of "RESULTS PENDING" |
| 14 | E4 results and the report's figure instead of "RESULTS PENDING" |
| 16 | "One seed" changed to "Two seeds", and the E4 result added |
| 17 | Conclusion with both seeds, E2, E6 and E4 |

The speaker notes are updated on slides 4, 7, 8, 9, 11, 13, 14 and 16.

## Changed on 25 Dec (Aya)

- **Slide 1:** the subtitle says "a two-hero puzzle game", like the report, not the original game's name.
- **Slide 5:** shared PPO: "Every game step gives it two training examples, one from each hero’s view." The three
  cards are a little taller so the text fits.
- **Order as in the report:** E1 (slides 7–9), E2 (10), E3 (11), E4 (12), E6 (13), behaviour (14), then the demo
  (15), limitations (16) and the conclusion (17).
- **Slide 15 (demo):** moving clips (animated GIFs) instead of still pictures: the greedy games of the three final
  networks on level 2, from the real start (141, 143 and 161 steps, as the captions say). They play by themselves
  in the slide show. Made with the code of `tools/record_video.py` (`--levels 02 --gif`). New speaker notes.
- **Slides 11 (E3) and 12 (E4):** the redrawn report figures, with bigger text (T18). Slide 11's old chart showed
  the runs' file names in its legend; the new one says "Shaping + curriculum", "Shaping only" and so on.

## Still open

- **Slide 10 (E2), fixed 26 Dec:** "As in the course, where all failed the first try" sits under "Course settings: 2 of 6",
  but 2 of 6 is not what happened in the course (0 of 3). The report dropped "as in the course" on 23 Dec.
  Suggestion: "The course used these; there, all three failed the button lesson at first."
- **Time:** 17 slides in 15 minutes is under a minute per slide. Check it at the rehearsal.
