# Digital poster assembly plan · revised November 25, 2026

Owner: Sohail Haresh Gidwani. **November 26 revision per TA feedback:** v2 page 1 now shows run 037 accuracy by path depth and the two diagnostics (query swap, ordered path); the backups are 2 task, 3 by depth with the depth-one-only model alongside, 4 diagnostics, 5 what did work. Rehearsal answer for "why does depth one fail?": the chart shows it directly (24/100 and 22/100), and the depth-one success is a different model trained on different data. **Two versions exist.** Poster v2, dark and question-first, chosen by Sohail on November 25: [poster/poster_v2.pdf](../poster/poster_v2.pdf). Page 1 is the poster; pages 2–3 are backups (how the task works; what did work), shown with → in Preview slideshow. Design: [poster-v2-design.md](poster-v2-design.md); wording `poster/poster_v2_text.yaml`; rebuild `python3 -m scripts.build_poster_v2`. The original white version below is kept for comparison.

**The white poster is built: [poster/poster.pdf](../poster/poster.pdf)** (preview [poster/poster_preview.png](../poster/poster_preview.png)), made on November 25 at Sohail's request (Claude Code). Wording lives in [poster/poster_text.yaml](../poster/poster_text.yaml); rebuild with `python3 -m scripts.build_poster`, verify with `--check`. This document records the layout, wording decisions, speaking notes and checklist. Revised November 25 (Sohail via Claude Code) after a claims check against raw run 037 metrics: display confirmed, retrieval callout clarified, baselines added, word budget measured, poster-sized assets added.

**Booked session: Monday, November 30, 6–7 PM Pacific, SGM 124**, confirmed by Sohail. At least one presenter must stay the full hour. Each presenter should be able to answer questions individually. Teammates confirmed available for review (Sohail, November 25). No tables or projector promised: bring the MacBook, charger and a stable stand.

## Display: 14-inch MacBook Pro (M4 Pro)

- Sohail confirmed the 14-inch MacBook Pro. Panel: 14.2-inch diagonal, 3024 × 1964 pixels, so the image is about **11.9 inches wide**.
- A 16:10 slide in full-screen should fill the area below the camera notch, which is also about 16:10. This is expected, not tested: confirm in slideshow mode that nothing is cropped.
- **No Keynote or PowerPoint is installed** on the MacBook (checked November 25), so the poster is a one-page 16 × 10 in PDF (1152 × 720 pt). Present it from **Preview: open `poster/poster.pdf`, then View → Slideshow (⇧⌘F)**. Editing means changing `poster/poster_text.yaml` and rebuilding; the build refuses text under 20 pt or overflowing its box.
- The 16-inch canvas displays at about 11.9 inches, so everything appears at **~0.74×**: 22 pt canvas text looks like ~16 pt, and 20 pt looks like ~15 pt. Do not go below 20 pt anywhere on the main page.
- Type as built: title 42 pt, headline 26 pt bold, body 22 pt, subtitle and caption 20 pt (the minimum). Fonts embedded (DejaVu Sans/Serif, matching the figures).

## The story

**Can a Neural Network Learn How Long to Think?**

*Testing what must work before adaptive stopping* (alternative: *A controlled study of task-learning barriers to adaptive stopping*)

Team: Sohail Haresh Gidwani, Manaswi Kalyan, Aditya Raj Vepamaninti, Tyler Davis. Initials fit on the subtitle line; full names need their own line. All authors review the scientific wording and contribution statements.

Narrative: paired task → test whether the solver learns → training fit does not generalize → a separately trained depth-one model works with supplied binding → composition remains unreliable → learned stopping is untested. Do not present an unfinished stopping experiment as a negative finding about neural networks in general.

## Layout on the 16 × 10 canvas (measured fit-check)

```
TITLE 42pt · subtitle + team + course 20pt                           y 0.24–1.46 in
──────────────────────────────────────────────────────────────────────────────────
LEFT 5.5 in wide (x 0.35–5.85)       │ RIGHT 9.4 in wide (x 6.25–15.65)
Question (4 lines, 22pt)             │ Headline (26pt bold)                 y 1.5–1.95
  y 1.5–3.1                          │ overview_graph_result 9.4 × 4.3 in   y 1.98–6.28
operator_example 5.5 × 4.2 in        │ Caption incl. limits (3 lines, 20pt) y 6.33–7.37
  y 3.15–7.35                        │
──────────────── thin rule at y 7.42 ─────────────────────────────────────────────
model_sketch 8.0 × 2.6 in            │ Worked + takeaway (22pt)
  x 0.35–8.35, y 7.4–10.0            │   x 8.75–15.65, y 7.62–9.77
```

- Images are shifted so their **ink**, not their white margin, starts on the column edge: question text, example and model boxes share x = 0.35 in; headline, chart and caption share x = 6.25 in.
- **As built: 81 body words.** Budget about 95; not the earlier 150–200. At 22 pt, a 5.5-inch column holds about 6 words per line. If you add anything, remove something.
- White background, dark type, thin separators. Blue = S3, orange = Latin, matching the charts. No cards, gradients or report paragraphs.
- Insert overview assets at **100%** (PDF or SVG); never shrink them. Chart text is ≥ 20 pt and diagram text ≥ 18 pt in canvas points. Each asset keeps ≥ 0.12 in of white space around its text, so assets can sit edge to edge.

## Overview assets (poster/overview/)

Built by `python3 -m scripts.poster_assets`, verified by `--check`. They live outside `poster/figures/`, so a gallery rebuild cannot overwrite them. Captions and placement notes are in [poster/overview/README.md](../poster/overview/README.md).

| Asset | Size | What it is |
|---|---|---|
| `overview_graph_result` | 9.4 × 4.3 in | Run 037 values with the same 28 source pointers as gallery Figure 01. No built-in title or footnote: the poster caption carries them. Whole-percent labels (exact values in `evidence.csv`). Includes the constant-class baseline. |
| `operator_example` | 5.5 × 4.2 in | Hand-specified schematic, computed from the frozen v3 tables. Gold = left fold (1·2)·4: S3 = 3, Latin = 4. Regrouped 1·(2·4): S3 still 3, Latin becomes 5. Shows associativity concretely. Labeled illustrative; the gold path is never a model input. |
| `model_sketch` | 8.0 × 2.6 in | The **structured** model behind runs 033/034/037: 32 edge records + 1 query record with supplied endpoint-match flags → one shared Transformer layer, looped with input re-injection → query state → 6 classes. "Learned stopping: not trained." |

Use the midterm's `report/figures/architecture.svg` only on a supporting page, labeled as the **original atomic 100-token model**. It is not the Figure 01 model.

## Main-page wording (as built; source of truth is poster/poster_text.yaml)

**Question.** Same graphs, two rules: does a looped network need different amounts of computation for **S3** (associative) and **Latin** (not)?

**Headline above the chart.** Training fit did not generalize

**Chart caption.** Run 037 · one seed · 8 loops · 1,200 training / 400 held-out graphs, depths 1–4 · selected step 250, final 2,000 · binding supplied · full-depth shortcut screen failed · depths 7–12 sealed

**Bottom right.**
- **Worked:** a separate depth-one model, given binding, solved 400/400 fresh families.
- **No reliable composition, so no stopping was trained. Question still open.**

Build-time changes from the drafted wording: the question was shortened to fit 4 lines (5 did not fit above the example; it stays neutral, not "longer for Latin"); the limits line moved into the chart caption, which qualifies the result it applies to; the chart legend now says "Held-out validation". Numbers in the caption and callout are filled from run metrics, and the build checks the 034 pass, the 037 fail, 037's untrained halting head, the failed full-depth screen and both 040 gates.

### Why the wording changed

- **Retrieval callout.** The 400/400 result (run 034) comes from the checkpoint selected in run 033, which trained and validated on **depth one only** (`configs/structured_pilot.yaml`). Run 037, the Figure 01 model, trained on depths 1–4 and got only **17–24 of 100 depth-one questions** right. The old wording ("positive control") let readers assume the main model handles depth one. The callout now says "a separate depth-one model".
- **Baselines.** 037 selected held-out accuracy (S3 18.00%, Latin 18.75%) sits barely above the constant-class baseline chosen from training labels (17.25% / 17.00%). Final checkpoints: 21.00% / 18.25%. The chart now draws the baseline, and the result is described as "near baseline", not just "low".
- **Rounding.** The poster uses whole percentages to match the chart labels: training 99 / 98, held-out 18 / 21 (S3) and 19 / 18 (Latin). Exact values: `poster/overview/evidence.csv` and [results](results.md).
- **Auxiliary 040 numbers** were removed from the main page (the plan's own fallback when space is short). They stay on the supporting pages and in the answers below.
- Figure 02 (query endpoints) uses **atomic-model** checkpoints from run 025. Present it as the earlier model's diagnosis, never as the same model as Figure 01.

## Supporting full-screen pages

Open [the offline gallery](../poster/figures/index.html), one chart at a time. Full captions and alt text: [figure README](../poster/figures/README.md).

| Figure | What to say |
|---|---|
| 01 · Graph generalization | Full-precision version of the overview chart. Selected and final checkpoints are separate roles. |
| 02 · Query endpoints | **Earlier atomic model (run 025/026).** Changing the query and gold answer rarely changed predictions. High agreement is bad here. |
| 03 · Fresh retrieval | Separate depth-one-only model (033 → 034). 400/400 families in each of three views, same families reused. One loop already sufficed. |
| 04 · Padding | Masking PAD keys restored the matched S3 64-example fitting test. The masked curve stops at success. |
| 05 · Sequence generalization | Ordered-sequence auxiliary, not graphs. Selected 31.35% (S3) vs 16.27% (Latin). Both gates failed. |
| 06 · Selection loss | Checkpoints were chosen by equal-length macro cross-entropy, not final accuracy. |
| 07 · Length-specific accuracy | Neither operator reached the 90% per-length target. |
| 08 / 09 · Forced loops | 16-loop traces did not show a reliable solver. Prefix accuracy is not early-exit latency. |
| 10 · Depth audit | Full-depth structured screen failed. The conditional 2–6 screen passed only for the tested features; that is not proof of no leakage. |

## How to present

**30-second opening:** "We asked whether a looped network spends computation differently on two composition rules over the same graphs. Before comparing stopping policies, we checked whether the network actually learned to compose. Training fit was near perfect, but held-out accuracy stayed near a constant-class baseline. A separate model given explicit binding did solve fresh depth-one questions, but composition still failed our gates, so we never trained stopping."

**Two-minute version:** the worked example (same path, two rules, regrouping changes only Latin) → model sketch → Figure 01 (training vs held-out vs baseline) → the depth-one success and why it is a different model → why solver reliability had to come before stopping.

### Questions every presenter should be ready for

- **"So can a network learn how long to think?"** "Published adaptive-computation methods (ACT, PonderNet) show learned stopping is possible in some settings. We have not shown it here: we measured the prerequisites, and reliable composition was not learned in our tested setups." Cite the report's ACT/PonderNet references as background, not as our findings.
- **"Why does depth one fail in 037 when your depth-one model is perfect?"** "They are different models trained on different data. 033/034 trained on depth one only; 037 trained on depths 1–4 mixed. We never ran a matched comparison, so we can't say why the mixed model fails on depth one."
- **"Is S3 easier than Latin?"** (from 040: S3 selected 31.35% vs its constant baseline 12.30%; Latin 16.27%, *below* its baseline 17.46%) "Not something we can claim. It's one seed, on ordered-sequence inputs rather than graphs, and both operators failed the learning gate."
- **"Did you try training longer?"** The final checkpoints are shown alongside the selected ones. In 037 (2,000 updates), training rose to 99% / 98% while held-out moved only 18 → 21% (S3) and 19 → 18% (Latin). In 040 (8,000 updates), S3's final checkpoint reached 46.83% held-out but still failed the gate, Latin's fell to 8.73%, and both final validation losses were worse than the selected ones. Checkpoints were chosen by validation loss before results were seen; we don't switch to the final checkpoint after the fact.
- **"Why not trust the depth audit?"** The full-depth 1–6 screen detected a visible depth cue (~33% vs 16.7% chance). This is a stated limitation.

Do not call this a failed trained-halting experiment: no stopping head was trained. Best-fixed-loop/oracle summaries from a weak solver do not measure necessary thinking time. Do not claim speedup, impossibility or an operator-dependent compute law.

## Checklist before November 30

- [ ] Team checks counts, checkpoint roles, representation labels and wording against the linked runs (teammates confirmed available, November 25).
- [x] Sohail reports sending the TA scope email on November 24; reply pending. No message was sent by the agent.
- [x] Poster-sized chart, worked example and structured-model sketch built (`poster/overview/`).
- [x] Poster v2 (dark, question-first, 3 pages) built November 25: text ≥ 20 pt, contrast ≥ 4.5:1, no text collisions, every number from run records. Team wording review still open.
- [x] Poster built as an offline 16 × 10 in PDF with editable wording source (`poster/poster_text.yaml` + `scripts/build_poster.py`), November 25. Team wording review still open.
- [x] Sohail reports poster v2 looks right and properly aligned on the MacBook's built-in display (November 25).
- [ ] Open `poster/poster_v2.pdf` in Preview → View → Slideshow on the 14-inch MacBook Pro; confirm it fills the screen without cropping and that → / ← reach the backup pages.
- [ ] Test group-distance readability with two classmates about 0.75–1 m away.
- [ ] Keep the gallery and supporting figures available offline.
- [ ] Arrange stable laptop support and a charger.
- [ ] Rehearse individually: headline answer, source of each number, the depth-one question, the shortcut limitation and why halting was gated.
- [ ] Confirm presenters know the booked **6–7 PM** slot and who stays the full hour.

The final report page limit/rubric and any poster-file submission instructions remain unverified. The submitted midterm is preserved as a historical artifact; this plan does not revise it.
