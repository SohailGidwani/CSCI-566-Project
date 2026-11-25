# Digital poster assembly plan · November 24, 2026

Owner: Sohail Haresh Gidwani. Sohail will assemble the poster; this document supplies the layout, wording and figure choices. It is not a finished poster.

**Booked session: Monday, November 30, 6–7 PM Pacific, SGM 124**, confirmed by Sohail. At least one presenter must stay the full hour. Each presenter should be able to answer questions individually. Plan for the MacBook, with offline files and stable support: the announcement promises neither tables nor a projector.

## The story

Keep the question as the headline, then make the outcome clear in the subtitle:

**Can a Neural Network Learn How Long to Think?**

*A controlled study of task-learning barriers to adaptive stopping*

Team: Sohail Haresh Gidwani, Manaswi Kalyan, Aditya Raj Vepamaninti, Tyler Davis. Have all authors review the scientific wording and contribution statements.

The narrative is: paired task → test solver learning → diagnose failures → successful retrieval control → composition remains unreliable → learned stopping is still untested. Avoid presenting an unfinished stopping experiment as a negative finding about neural networks in general.

## Canvas and arrangement

Use a single 16:10 landscape overview, for example a custom 16 × 10 inch slide in PowerPoint or Keynote. A scalable PDF preserves that ratio; the printed-poster suggestion is not a digital size requirement.

```
TITLE, SUBTITLE, TEAM                           top 18%
─────────────────────────────────────────────────────
QUESTION / TASK / MODEL       | MAIN GRAPH RESULT
roughly 35% of the width      | roughly 65%
                             |
one illustrative graph       | Figure 01
small recurrent-layer sketch | one interpretation
                             | retrieval callout
─────────────────────────────────────────────────────
AUXILIARY CHECK · LIMITATIONS · TAKEAWAY         bottom 20%
```

- White background, dark type, thin separators. Use series colors only where needed. Avoid cards, decorative gradients and report paragraphs.
- Start with 38–44 pt title, 26–30 pt section headings and 22–26 pt body on that canvas. These are starting sizes, not a readability guarantee. Keep main-page body around 150–200 words.
- Use only **Figure 01** as the main chart. Other charts belong on separate full-screen supporting pages. Do not use the contact sheet as a poster.
- Imported figures have their own titles and notes. Preserve the caption information; avoid repeating a large heading immediately above the same chart. If the axes become too small, simplify the overview rather than shrinking everything.
- Test full-screen on the actual MacBook with two classmates about 0.75–1 m away. They should read the axes, limitations and takeaway without zoom. An external display is useful only if actually available; arrange stable support because no tables are provided.

## Suggested main-page wording

Use this as a compact starting draft, then adjust it to fit the actual screen:

**Question.** Does useful recurrent computation differ between parallel-friendly S3 and sequential-favoring Latin-square composition on matched graphs?

**Task.** Each graph has 24 nodes, 32 directed edges, six relation classes and one unique query path. We pair graph/query inputs across operators and exclude depth, path and distractor-count metadata from the model input.

**Model.** A shared Transformer layer repeats with original-input injection and no loop-index embedding. The main result below uses a declared structured representation that supplies endpoint binding.

**Main result.** Final training accuracy reached 99.00% / 97.83% for S3 / Latin; ID validation was 21.00% / 18.25%. Both selected-checkpoint learning gates failed.

**Positive control.** With supplied binding, both depth-one queries were correct in 400/400 fresh families across original, renamed and reordered views. These are the same families across views; one loop already sufficed.

**Auxiliary check.** Padding masking restored tiny-example fitting. Selected unseen-sequence accuracy remained 31.35% / 16.27%; reliable composition learning was not established.

**Takeaway.** Learned halting was not trained. Our original compute-comparison question remains unresolved. One-seed pilots and a failed full-depth shortcut screen limit interpretation; depths 7–12 remain sealed.

The overview caption must identify **run 037, cap 8, train n=1,200 and ID validation n=400 at depths 1–4**. Selected and final checkpoints are different roles; the final checkpoint is descriptive, not retrospectively chosen. Positive control: run 034. Auxiliary: runs 038–040. If space is tight, remove the auxiliary numbers before removing the takeaway or representation/audit limitations.

## Concrete example and model sketch

- Start from [the checked worked example](../report/figures/puzzle_example.svg), with its [symbolic verification](../report/illustrative_example.json). It is a hand-specified schematic, not a generated sample or measured result. Label it **“Illustrative; gold path highlighted for explanation only.”** Gold paths are never model inputs. Redraw labels larger if necessary.
- Show the same graph/query feeding two operator rules. S3 permits balanced associative regrouping; the Latin rule is a non-associative left fold. Do not claim a mathematical loop lower bound or guaranteed novelty.
- Keep a model sketch to three boxes: **visible input encoding → shared Transformer layer ↻ → six-class logits**. Add “same weights each loop; original input injected.”
- The [existing architecture SVG](../report/figures/architecture.svg) and [editable Mermaid](../report/architecture.mmd) describe the **original atomic model**. If reused, retain that label. Figure 01 instead uses the structured representation with explicit endpoint-binding features; do not imply these are the same encoder or a matched causal ablation.
- Do not put learned halting in the implemented dataflow. A dashed future-work box is acceptable if clearly labeled “not trained.”

## Figure pack and supporting pages

Open [the offline gallery](../poster/figures/index.html). Each chart is a separate PNG, vector PDF and editable SVG; full captions, alt text and source pointers are in [the figure README](../poster/figures/README.md) and [evidence CSV](../poster/figures/evidence.csv).

| Figure | Use | What to say |
|---|---|---|
| 01 · Graph generalization | Main overview; also full-screen | Strong final training fit did not yield reliable held-out graph composition. Selected/final roles are separate. |
| 02 · Query endpoints | Support | Changing the query and gold answer rarely changed predictions. Prediction agreement is undesirable in this intervention. |
| 03 · Fresh retrieval | Support for positive callout | Both queries correct in 400/400 fresh families, repeated across three views, with supplied endpoint binding. Depth one only. |
| 04 · Padding | Support | Masking PAD keys restored the matched S3 64-example fitting test. The masked curve stops at success; no later values are invented. |
| 05 · Sequence generalization | Support | Ordered relations are an auxiliary input, not graph results. Both reliability gates failed. |
| 06 · Selection loss | Support | Checkpoints were selected by equal-length macro cross-entropy, not final accuracy. Every saved check is shown. |
| 07 · Length-specific accuracy | Support | Neither operator reached the 90% per-length target; other training/stability conditions also applied. |
| 08 / 09 · Forced loops | Support | Full 16-loop traces did not establish a reliable solver. Prefix accuracy is not an online early-exit latency measurement. |
| 10 · Depth audit | Support | Full-depth structured-input screen failed. The conditional 2–6 screen did not detect a cue in its tested features/sample; this is not proof of no leakage. |

Use PNG when importing is simplest, or PDF/SVG if your editor handles vector graphics reliably. Keep files local for the session. Do not rescale charts non-uniformly or crop away denominators and scientific limitations.

## How to present

**30-second opening:** “We asked whether recurrent computation responds differently to two composition rules on matched graphs. Before comparing stopping policies, we tested whether the solver actually learned composition. We found strong training fit but weak generalization, and query-binding problems. Explicit binding solved a fresh depth-one control, but composition learning still failed our gates, so we did not train halting.”

**Two-minute version:** explain the paired inputs and one worked example, point to Figure 01, distinguish the successful depth-one control from composition, then explain why solver reliability must precede a stopping comparison. Open one supporting chart at a time.

If asked **“So can a network learn how long to think?”**, say: “Published adaptive-computation methods show that learned stopping is possible in some settings. Our experiments have not demonstrated it for this project. We measured the prerequisites and found that reliable composition learning remained unresolved under our tested setups.” Cite the existing report's ACT/PonderNet references when discussing that background; do not present them as our findings.

Do not call this a failed trained-halting experiment: no stopping head was trained. Best-fixed-loop/oracle summaries from a weak solver do not measure necessary thinking time. Do not claim speedup, impossibility or an operator-dependent compute law.

## Checklist before November 30

- [ ] Team checks counts, checkpoint roles, representation changes and wording against the linked runs.
- [x] Sohail reports sending the TA scope email on November 24; reply pending. No message was sent by the agent.
- [ ] Assemble the overview and export an offline PDF; retain editable source.
- [ ] Keep the gallery and standalone supporting figures available offline.
- [ ] Test group-distance readability on the actual MacBook.
- [ ] Arrange stable laptop support, charger and any needed display adapter.
- [ ] Rehearse individually: the headline answer, source of each result, shortcut limitation and why halting was gated.
- [ ] Confirm presenters know the booked **6–7 PM** slot and who stays for the full hour.

Final report page limit/rubric and any separate poster-file submission instructions remain unverified. Preserve the submitted midterm as a historical artifact; this plan does not replace or silently revise it.
