**E4, lesson tests.** Grid networks after the course, no physics training. Wins in 64 games per lesson (sampled / greedy), on the grid and on the physics version.

| Lesson | Shared PPO grid | Shared PPO physics | IPPO grid | IPPO physics | MAPPO grid | MAPPO physics |
|---|---|---|---|---|---|---|
| walk | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| jumps | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| gems | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| lever | 100% / 100% | 34% / 100% | 100% / 100% | 84% / 100% | 100% / 100% | 94% / 100% |
| box step | 100% / 100% | 50% / 0% | 100% / 100% | 98% / 100% | 100% / 100% | 100% / 100% |
| button | 100% / 100% | 17% / 0% | 100% / 100% | 64% / 0% | 100% / 100% | 100% / 100% |
| fires | 100% / 100% | 61% / 100% | 100% / 100% | 38% / 0% | 100% / 100% | 19% / 0% |
| hole climb | 100% / 100% | 2% / 0% | 100% / 100% | 27% / 0% | 100% / 100% | 16% / 0% |
| elevator | 100% / 100% | 0% / 0% | 100% / 100% | 0% / 0% | 100% / 100% | 0% / 0% |
| level 1, piece 1 | 98% / 100% | 67% / 100% | 100% / 100% | 36% / 0% | 100% / 100% | 92% / 0% |
| level 1, piece 2 | 70% / 0% | 0% / 0% | 91% / 100% | 0% / 0% | 95% / 100% | 0% / 0% |
| level 1, piece 3 | 6% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 73% / 0% | 0% / 0% |

The networks are the final ones after the 51-lesson course (E1, seed 1). Pieces 2 and 3 of level 1 are partly forgotten by then even on the grid.
