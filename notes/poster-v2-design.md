# Poster v2 (dark, question-first) · short design · November 25, 2026

Owner: Sohail Haresh Gidwani. Agreed in conversation (via Claude Code); Sohail asked for it to be built.

## Intent

Sohail wants a more striking poster that makes a passer-by curious before they read anything: "do neural networks actually think longer? can we make them learn this? did this group succeed?" The poster leads with that question, repeats it as a graphic, then answers "Did it?" with the measured result. The current white poster (`poster/poster.pdf`) stays unchanged for comparison.

- Goals: readable on the 14-inch MacBook Pro from about 1 m; every number from run records; honest answer (not yet).
- Non-goals: new experiments; changing any scientific claim.
- Anti-goals: implying stopping was tested; dropping the limits; copying any company's logo, name or brand assets (style inspiration only).

## Approaches considered

Shown as mockups (brainstorm screens in `.superpowers/brainstorm/`): A ivory with fading loops, B dark with an unfinished spiral, C clay with tree vs chain, and the current poster. **Sohail picked B's dark theme with A's fading-loops graphic.**

## Design

- `poster/poster_v2.pdf`, 16 × 10 in, built by a second theme in `scripts/build_poster.py` (wording in `poster/poster_v2_text.yaml`), keeping all current guards: placeholders filled from run metrics, claims checked against recorded gates, 20 pt minimum, overflow/overlap checks. New guard: every text color must reach WCAG contrast ≥ 4.5:1 against its background (≥ 3:1 for text ≥ 24 pt).
- Page 1 (poster): byline; big serif question "Can a neural network learn how long to think?"; fading-loops graphic (loop 1 · stop here? · or keep going? · ?); lede "Same graphs, two rules: S3 can be regrouped, Latin can't. Would a looped network learn to think longer for one of them?". Right: "Did it?" / "Not yet: it fit the training graphs but never learned the task." / run 037 chart redrawn for dark from the same 28 pointers as Figure 01 / caption with run, one seed, depths 1–4, shortcut screen failed, depths 7–12 sealed / "Worked: a separate depth-one model…400/400" / "So stopping was never trained. The question is still open."
- Pages 2–3 (backups, same theme; → / ← in Preview slideshow): worked example + model sketch; the depth-one success with its caveats.
- Builder's calls: exact colors, spacing and graphic proportions, chosen to pass the guards.
