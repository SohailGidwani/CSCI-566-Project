# Input-binding investigation

Goal: distinguish sensitivity to superficial serialization/entity names from response to the relevant edge label, using the existing depth-1 checkpoints without changing weights or the encoder.
Authority: Sohail authorized investigation after retrieval run 20261026-211304-27430798. Retain the v3 data/model/compute/sealing rules. This is a diagnostic, not a new solver or a confirmed remedy.

## Evidence and hypothesis
- Visible-only lookup already matches all held-out labels. Current token encoder preserves complete triples/query and uses token + absolute position embeddings; there is no explicit edge aggregation or role encoder before attention. No off-by-one or label-alignment bug found in the inspected path.
- Hypothesis: predictions may depend on serialization/entity identity or ignore the relevant relation rather than tracking graph bindings. This is unconfirmed; failed retrieval can also reflect optimization/data coverage. No mathematical loop-bound or novelty inference.

## Frozen probe
- Source: selected/final checkpoints from 20261026-211304-27430798; exact source config/model/generator/encoder/solver hashes and full manifest replay required. Read original files without mutation.
- Depth 1 only, parallel condition, first 64 training and first 64 held-out ID examples in source-bank order; no selection by labels/predictions. One fixed cap 8, original model, no optimizer updates. No pseudo-OOD or sealed depths.
- Five versions of each input: original; reverse the order of the 32 intact triples; consistently rename every entity by +1 modulo 24 (including query); increment only the queried edge relation modulo 6; increment only the first non-query edge relation modulo 6. Query and topology stay fixed except for consistent renaming. Relation replacement is a categorical counterfactual, not an operator-composition change.
- Recompute/validate answers through the independent solver; invariance edits retain the target, queried-label edit changes it, distractor edit retains it. Transformation metadata never enters model inputs. Check all four tables agree at depth 1.
- Report per split/checkpoint/version: accuracy, prediction agreement with original, mean probability total variation, target-change fraction, and counts. Save raw logits/head outputs/tokens/targets/base IDs in ignored traces. Keep training-pool and held-out sensitivity distinct; no pass threshold or setting search.
- Real evaluation only on Sohail's M4 Pro/MPS through queue 017, estimate 2 minutes (not measured). CPU smoke uses width-32 source, bounded case count and CPU fallback. No new calibration is needed for a zero-update read of unchanged checkpoints; changed model/shape would need applicable fresh checks.
- Invariance failure supports sensitivity, not exclusive root cause. Query-label sensitivity alone does not establish correct relational computation. No automatic architecture change/training follows this probe.

## Implementation and checks
- [x] Tests first: visible-only transformations, invariants/changed target and nonmutation; CPU source/replay/selected-final probe; reject stale hashes, bad replay, checkpoint tampering, invalid bounds and compute bypass.
- [x] Extract existing source-replay checks for reuse without relaxing ordinary solver replay; add src/binding.py and a binding queue task/config. Retain public frozen signatures and existing model/training behavior.
- [x] Run targeted/full CPU tests, logged input-only preflight and bounded model smoke. Record actual outputs and failed attempts; inspect saved traces/provenance.
- [x] Review connected code independently, update protocol notes/status and prepare the usual guarded Terminal handoff for exactly one MPS evaluation; no agent real model evaluation or Git workaround.

Ruling: continue in the existing user-authorized checkout; Git writes are sandbox-restricted. Scope is one fixed checkpoint probe, not an architecture ablation or training sweep.

Verification: targeted 3 tests passed (5.710 s); full 39 tests, 38 passed/one MPS-only skip (30.674 s). [Data-only preflight](runs/20261026-214036-37fcd712.md) reproduced the complete source bank and verified 640 intervention inputs (31.17165366600966 CPU seconds). [CPU smoke](runs/20261026-214232-aa4a869b.md) completed in 2.308047833997989 seconds; all paired metrics and cached traces verified. Independent review found no material issue in transformations/provenance/metadata/compute guards/unchanged old replay. Unchanged selected validation inputs also reproduce the source cache in the smoke; the post-run checker reports any corresponding real-run prediction/logit drift before interpretation. Real MPS probe remains pending.

Handoff: `/bin/bash /private/tmp/csci566-start-binding-probe.sh`. Shell/embedded Python syntax, exact 25-file staging scope, no trailing whitespace/large tracked artifacts, both CPU run snapshots/metric copies and matching current source hash verified. Script commits/pushes the reviewed setup, runs only 017 and checks cached paired metrics/source replay; zero training updates. Agent has not executed the handoff, written Git metadata or changed the encoder. Base commit 27ffa0a0af662cf6e7f3dcf775eb43e714685348.

Delivery update · 2026-10-27: Sohail authorized publishing our setup before Aditya's corrections, then posting the revised PR comment. New `/bin/bash /private/tmp/csci566-push-binding-and-comment.sh` stages the reviewed implementation/evidence/notes, pushes normally, and comments with the actual commit link only if the reviewed PR head is still current. It leaves 017 pending. The original evaluation helper stays deferred until PR integration and source checks are refreshed; do not use its old base-SHA guard after the push.

Completion update · 2026-11-03: Sohail reports 017 complete locally as run 20261103-131355-6ce73048, with cached-trace verification 20261103-131722-8d8e0889. It replayed the original source bank with zero optimizer updates. On the final checkpoint's 64 training cases, original accuracy was 58/64; queried-relation intervention accuracy was 4/64 and predictions were unchanged on 60/64. Order/name changes also strongly affected predictions. This is consistent with weak binding or memorization, without establishing an exclusive cause. The evidence bundle is to be pushed separately; measured values will be added to results only with the run records/notes. The next binding experiment remains to be chosen; arithmetic training stays deferred.
