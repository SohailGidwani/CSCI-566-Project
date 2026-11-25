# Figure captions, source data and software

Standalone empirical figures for poster assembly and full-screen discussion. These are not a finished poster. Values come from retained runs; no model was loaded or executed. Percentage axes multiply recorded proportions by 100. No smoothing, omitted neural-seed runs or invented uncertainty. Neural curves and bars use one training seed; the only error bars are the graph-family bootstrap intervals logged in audit 035.

Rebuild: `python3 -m scripts.final_figures`. This overwrites the generated figure files, index and manifests in `poster/figures`; preserve your editable poster elsewhere. `python3 -m scripts.final_figures --check` verifies sources, value pointers and outputs.

## 01_graph_generalization · Graph fitting did not yield reliable generalization

[PNG](01_graph_generalization.png) · [Vector PDF](01_graph_generalization.pdf) · [SVG](01_graph_generalization.svg)

Graph fitting did not yield reliable generalization. Graph pilot 037 uses the supplied-binding structured representation, a declared change from the original atomic encoder. Both selected checkpoints are at step 250; final checkpoints are at step 2,000. The full-depth input audit failed, with a visible depth-one cue. Dotted lines show constant-class validation accuracy for a class chosen from training labels. One training seed; no cross-seed uncertainty bars. No learned-halting comparison was run.

Alt text: Grouped bars show training and held-out accuracy for S3 and Latin, selected and final. Training exceeds validation; neither task clears the learning gate.

## 02_query_endpoint · Weak query dependence

[PNG](02_query_endpoint.png) · [Vector PDF](02_query_endpoint.pdf) · [SVG](02_query_endpoint.svg)

Endpoint-swap probe 026 uses selected atomic-model checkpoints from 025, with zero optimizer steps. On ID selection families, 391/400 fixed-presentation and 395/400 augmented-presentation predictions stayed unchanged despite different gold labels. These are graph-family intervention results, not an independent test of final performance.

Alt text: Bars show 97.75% and 98.75% unchanged predictions after query endpoints and gold answers changed. High values indicate poor query dependence.

## 03_retrieval_confirmation · Fresh retrieval confirmation

[PNG](03_retrieval_confirmation.png) · [Vector PDF](03_retrieval_confirmation.pdf) · [SVG](03_retrieval_confirmation.svg)

Run 034: 400 fresh families, 800 queries per view, all correct. The same families are reused across views. The model has explicit endpoint-binding features; this demonstrates depth-one relation retrieval, not learned entity matching, multi-edge composition or adaptive stopping. Perfect accuracy was already observed after one loop.

Alt text: Three bars reach 100% for original, renamed and reordered views. Each uses the same 400 fresh families with both queries correct.

## 04_padding_s3 · Padding-mask tiny-fit comparison

[PNG](04_padding_s3.png) · [Vector PDF](04_padding_s3.pdf) · [SVG](04_padding_s3.svg)

S3 in unmasked run 038 remained at 14/64 after 1,500 updates; masked run 039 reached 64/64 after 100 updates. Curves include every saved 50-update check, with no smoothing or post-stop extension. Both use the same 64 sequences, seed 566, parameters, learning rate 0.003 and horizon 4. Latin has no unmasked overfit reference and is not plotted. This is a one-seed training-only intervention; it does not establish held-out generalization.

Alt text: The masked curve rises from 84.4% at 50 updates to 100% at 100; the unmasked curve remains near 20% through 1,500 updates.

## 05_sequence_generalization · Tiny fitting success did not carry over to new strings

[PNG](05_sequence_generalization.png) · [Vector PDF](05_sequence_generalization.pdf) · [SVG](05_sequence_generalization.svg)

Tiny fitting success did not carry over to new strings. Auxiliary pilot 040 supplies ordered relations rather than graph inputs. S3 was selected at step 500 and Latin at step 250 by minimum cross-entropy, weighting lengths 3 and 4 equally; final checkpoints are at step 8,000. Length 3 has 36 selection strings and length 4 has 216; aggregate bars use the natural pooled population. Dotted lines show constant-class validation accuracy for a class chosen from training labels. One training seed; no cross-seed uncertainty bars. No learned-halting comparison was run.

Alt text: Grouped bars show training and held-out accuracy for S3 and Latin, selected and final. Training exceeds validation; neither task clears the learning gate.

## 06_sequence_validation_loss · Checkpoint-selection loss

[PNG](06_sequence_validation_loss.png) · [Vector PDF](06_sequence_validation_loss.pdf) · [SVG](06_sequence_validation_loss.svg)

Run 040 selection loss is the arithmetic mean of the mean cross-entropy at lengths 3 and 4. Every 250-update check is retained. Selected S3 step 500 and Latin step 250 are shown as open circles; final step 8,000 has higher cross-entropy for both operators. This single-seed tuning curve has no test-set or cross-seed significance interpretation.

Alt text: S3 macro validation loss has its minimum at step 500 and Latin at step 250; later training raises loss, especially for Latin.

## 07_sequence_by_length · Per-length composition accuracy

[PNG](07_sequence_by_length.png) · [Vector PDF](07_sequence_by_length.pdf) · [SVG](07_sequence_by_length.svg)

Run 040 selected/final cap-8 accuracy at length 3 (n=36) and length 4 (n=216). Solid filled markers denote selected checkpoints; dashed open markers denote final checkpoints; circles denote S3 and squares Latin. Neither condition reaches 90% at each length. The full gate also requires training fit and stability over the last four checks. Lengths 1 and 2 are complete-domain training lookup checks and are excluded from unseen-string generalization.

Alt text: All four curves stay below the 90% target. Final S3 reaches 66.7% at length 3 and 43.5% at length 4; Latin remains weak.

## 08_sequence_loops_s3 · S3 forced-loop accuracy

[PNG](08_sequence_loops_s3.png) · [Vector PDF](08_sequence_loops_s3.pdf) · [SVG](08_sequence_loops_s3.svg)

Run 040 S3, ID selection on 252 strings, with selected/final checkpoints kept distinct. All 16 measured loop outputs are shown without smoothing. Training horizons were 1–8; loops 9–16 extend the cap on the same ID strings and are not depth-OOD 7–12. Each full trace executed 16 loops per example; the raw halting head is untrained. These curves cannot establish necessary computation or speedup.

Alt text: S3 selected/final accuracy remains low across 16 loops; increasing the forced rollout does not establish reliable composition.

## 09_sequence_loops_latin · Latin forced-loop accuracy

[PNG](09_sequence_loops_latin.png) · [Vector PDF](09_sequence_loops_latin.pdf) · [SVG](09_sequence_loops_latin.svg)

Run 040 Latin, ID selection on 252 strings, with selected/final checkpoints kept distinct. All 16 measured loop outputs are shown without smoothing. Training horizons were 1–8; loops 9–16 extend the cap on the same ID strings and are not depth-OOD 7–12. Each full trace executed 16 loops per example; the raw halting head is untrained. These curves cannot establish necessary computation or speedup.

Alt text: Latin selected/final accuracy remains low across 16 loops; increasing the forced rollout does not establish reliable composition.

## 10_depth_audit · Visible depth-cue audit

[PNG](10_depth_audit.png) · [Vector PDF](10_depth_audit.pdf) · [SVG](10_depth_audit.svg)

Run 035 full-depth (1–6) screen detected input signal: logistic accuracy 33.67%, forest 32.5%, both permutation p=0.01. The conditional screen (2–6) did not detect signal with the tested features and sample: logistic 20.4%, forest 18.6%. Points and 95% graph-family bootstrap intervals come from the logged audit; short dotted marks indicate analytical uniform chance of 1/6 or 1/5. These intervals do not represent neural-training-seed variability. True distractor count is an excluded oracle positive control. Full-depth screen failure and the semantic direct-edge cue remain limitations.

Alt text: Four horizontal confidence intervals: full-depth classifiers around 33%, above 16.7% chance; conditional classifiers around 19–20%, near 20% chance. This does not prove the absence of other cues.

## Tools and review
Matplotlib generated the plots; CSV pointers and SHA-256 hashes bind source values. The visualization/writing workflow used Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://arxiv.org/abs/2609.00065), [DOI](https://doi.org/10.48550/arXiv.2609.00065). Primary record checked November 24. This is a software-workflow reference, not experimental evidence or a model-method claim. Human scientific review and a group-readability check on the actual MacBook remain pending.
