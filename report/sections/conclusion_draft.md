<!-- What we would do next and the conclusion. Owner: Aya. Moved here from discussion_draft.md on 24 Dec, so
     that the order is discussion, limitations, next steps, conclusion. -->

### 8.4 What we would do next

More seeds for E1 and E6; more seeds of the course with the E2 settings; training with less help, to see which
method needs the least; levels where no part of the cooperation can be skipped; and the training course on the
physics version, with its own reverse curriculum (E4).

## 9. Conclusion

We asked which of three PPO-based methods (shared PPO, IPPO and MAPPO) learns cooperation best in a
two-hero puzzle game. No method was best at everything. MAPPO, whose critic sees both heroes, needed the
fewest training steps to finish the 51-lesson course in both seeds (178M and 147M, against 221M and 299M for
IPPO and 332M and 164M for shared PPO). At the end, all three won 89–100% of the test games, and which
method won most changed between the seeds; shared PPO finished level 2 fastest in both. The clearest result is that cooperation had to be taught: without
reward shaping and without the reverse curriculum, no game was won (E3), and without the course's smaller
pieces only 1 of 6 runs learned the cooperative level, while 4 of 4 shared PPO and MAPPO runs learned its
solo version (E6). A higher learning rate (6·10⁻⁴) also made learning more reliable for all three methods
(E2). Because E1 used two seeds per method and settings chosen before E2, these differences between the
methods are a pattern to test further, not a final ranking.
