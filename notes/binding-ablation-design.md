# Depth-one local binding ablation · approved 2026-11-03

- Owner/decision maker: Sohail Haresh Gidwani; approved with “Okay let's do it”. Implemented and CPU-verified on base57d4c8a9388d368471f1ceabcdf65d02f9275e00. Input preflight20261103-152439-b27d762a and refreshed smoke20261103-153003-202ba40a passed. Real64-example gate passed as20261103-172328-e082426c: both arms64/64 at100updates on MPS. Calibration021passed as20261103-174204-aa5f191a; 022pilot completed as20261103-175655-7c556da4 with the frozen2000update/check250budget per arm. Cached verification20261103-185900-b892bff9 passed; no pending request. The comparison stops here.
- Question: does supplying local edge/query context before the recurrent layer improve learned depth-one relation retrieval, beyond adding the same pointwise nonlinear encoder?
- Motivation: 017 and its cached verification show order/name sensitivity and mostly unchanged predictions after the queried relation changes. This supports investigating representation and optimization; it does not prove an exclusive cause.
- This is a declared architecture ablation of the v3 pointwise encoder. The original core model/checkpoints/results remain a separate reference. No novelty, guaranteed improvement, mathematical lower bound or composition-learning result is claimed.

## Representation

- Keep the external input exactly 100 atomic tokens: 32 source/relation/target triples, QUERY/source/target, READOUT. No graph metadata, gold path, depth, distractor count, labels, lookup answer or queried-edge mask enters the model.
- Keep token embeddings and the existing learned absolute position embeddings. Add a shared local MLP with dimensions 3w -> w -> w and GELU. Its output is added to the existing token-plus-position representation before original-input injection. The MLP is evaluated once during input encoding, not once per recurrence.
- The structured arm supplies the ordered token-embedding triple (source, relation, target) for each edge to that MLP. Every one of the edge's three slots receives this context. All 32 edges use the same operation; the encoder does not choose the answer edge.
- The query uses the ordered embeddings (query source, QUERY marker, query target) at the three query slots. READOUT uses its own embedding repeated three times. Use token embeddings only in the local MLP; add the existing absolute positions outside it.
- The matched pointwise control has exactly the same MLP/parameter shapes, residual addition and operations, but supplies (token, token, token) at every slot. Evaluate the MLP over all 100 slots in both arms, without replacing the structured computation by a shorter edge-token sequence.
- Both arms receive the same raw information as the current model; the structured arm explicitly groups fields already identified by the input grammar. Retaining absolute positions means this design does not guarantee edge-order or entity-renaming invariance. Test both after training.
- Equal parameter count and tensor shapes remove an extra-weights/shorter-sequence explanation, but do not make the two function classes or optimization trajectories identical. The experiment tests the usefulness of local structural context, not an exclusive causal explanation of every failure.

## Controlled comparison

- One experiment with two fresh arms: matched pointwise control and structured edge/query context. Use seed 566; start corresponding trainable tensors identically and match minibatch-index and sampled-horizon sequences. MPS bitwise determinism is not promised.
- The historical pointwise-only retrieval run 20261026-211304-27430798 is a reference, not the sole control. Do not initialize either new arm from its memorized checkpoint.
- Reuse exactly that run's 1200 training / 400 validation depth-one puzzles, including ordering, graph-family membership and labels; verify the full regenerated manifest before training. All four operators agree here, so train one six-class answer model per arm, with the same parallel label view. No multi-edge training or operator comparison in this diagnostic.
- Keep width 128, heads 4, FFN 512, dropout 0, FP32, batch 32, AdamW LR 0.0003, weight decay 0.01 and gradient clip 1. Sample a horizon uniformly from 1..8 per batch, independently of the graph. One shared Transformer layer per recurrence, original input injection, no recurrence-index embedding, no learned stopping.
- Select checkpoints by cap-8 validation cross-entropy only, with earliest step on ties. Save selected and final roles distinctly. Fix the final matched step/check schedule after fresh calibration and before either pilot; the prior 2000-step schedule is a comparability reference, not an authorized new run budget.
- The fixed ID validation set has already informed diagnosis and is used for checkpoint selection. Results remain pilot validation evidence, not an untouched test or final generalization claim.

## Gates and execution

1. Implement the isolated model/runner/configs and meaningful CPU tests. Width-32 smoke uses a few hundred examples at most and a few dozen steps with auto/CPU fallback, within the laptop smoke limit. No GPU requirement in tests.
2. Check metadata rejection, shapes/finite gradients, shared recurrence, equal trainable parameter counts and initialization across arms, manual edge/query context indexing, and unaffected legacy model behavior. Verify full source-bank identity separately from model weights.
3. Overfit the same first 64 depth-one training examples for each new arm on Sohail's M4 Pro. Freeze this diagnostic at width 128 / heads 4 / FFN 512, FP32, batch 32, AdamW LR 0.003, weight decay 0.01, clip 1, fixed horizon 4, seed 566, at most 1500 updates, checking full-pool training accuracy every 50 updates. Require 64/64 correct at horizon 4 for both arms; stop each arm when met. Do not extend a failed arm or change its settings after inspecting failure. This memorization gate is not evidence of ID generalization. CPU smoke remains width 32 and a few dozen steps.
4. Calibrate each arm on the M4 Pro: 20 warmups plus 500 measured synchronized FP32 batch-32 cap-8 training steps. Record actual model class, arm, source hashes, parameter count, device and timing scope. Old baseline calibration does not certify the new encoder.
5. Discard overfit/calibration model and optimizer states; freshly reinitialize each pilot with seed 566. Choose and record an equal pilot update/check budget from those measurements and the report cutoff; enqueue only after preceding gates pass. Do not claim wall time before measurement. No broad sweep or automatic architecture search.
6. Run the two fresh matched pilots, one request at a time. Do not prequeue later phases whose prerequisite results have not been reviewed. Queue task owns the usual logger and stopped/failed run notes; no arbitrary commands or hardware bypass.
7. Evaluate and stop this experiment. Include actual success or failure by the November 4 evening result cutoff; report writing/freeze November 5 night proceeds regardless. Any deeper-path follow-up is a separate decision after the midterm evidence review.

## Evaluation and interpretation

- Primary: selected checkpoint cap-8 ID accuracy/CE on the fixed 400-case validation bank, and matched-arm differences. Compare with a constant class selected from training counts; do not choose a constant from validation labels.
- Also report full training-pool accuracy, selected/final checkpoint role, cap-16 ID/forced-loop behavior and parameter/timing differences. Retain raw head outputs as untrained head outputs, not a learned stopping policy.
- Apply the exact five 017 interventions to the same first 64 training / 64 validation cases at cap 8 for both checkpoint roles: original, edge order, entity names, queried relation, first non-query relation. Recompute all targets independently. No post-hoc case selection.
- Report accuracy, paired prediction agreement/probability change and the response to changed gold labels. The first-edge distractor placement remains confounded; it is not a clean relevance control or the primary selection metric. No auxiliary intervention sweep.
- If structured context helps while the matched pointwise control does not, that supports the representation hypothesis within this pilot. If both improve, extra preprocessing/optimization may explain improvement. If neither improves, report the negative result without claiming no model can learn. Training fit without held-out improvement does not clear the learning gate.
- There is no success-dependent extra job in this experiment. Halting, arithmetic training, CLRS and depths 7–12 remain deferred/sealed. No adaptive-compute claim follows from depth-one classification.

## Implementation boundaries and dependencies

- Neither Tyler PR #5 nor Manaswi PR #4 is a prerequisite. Current main has working data, training primitives, forced metrics, binding-case construction, Run logging and CPU plotting.
- Add the encoder/model in a separate module, keeping the existing RecurrentTransformer constructor/core behavior unchanged. Reuse train_steps, forced_metrics and binding_cases. Use an isolated ablation runner so old retrieval/checkpoint loaders continue constructing the historical model.
- Route new-arm calibration, training and checkpoint/probe reconstruction through one experiment-local model builder. Every new checkpoint records its arm and model/config/source hashes. Calibration and inference must actually instantiate that encoder, not the old hard-coded constructor.
- Add a narrowly scoped queue dispatch/config family. New-arm prerequisites must include the new encoder/runner code and new calibration/overfit records. Do not weaken the core pilot validators or reuse old-model evidence as certification of the changed encoder.
- Keep data generator/operators/atomic encoder/solver untouched; their existing logged audit remains applicable if their hashes/manifests match. This architecture does not introduce new input-only depth cues or expose oracle fields.
- Tyler's eventual merge may overlap queue dispatch/evaluation/training integration; resolve by preserving both features and rerun combined CPU tests. Manaswi's reviewed PR is notes-only; preserve both log histories. Neither branch is edited by this design.

## Research context

Explicit relational structure is an established inductive-bias approach, not a novel method claim: Battaglia et al., *Relational inductive biases, deep learning, and graph networks* (2018), https://arxiv.org/abs/1806.01261. The proposed token-local MLP comparison is our diagnostic design; that source does not guarantee this architecture will work.

## Frozen pilot budget · 2026-11-03

- After verified021measurements, use2000updates per arm and IDvalidation every250updates, matching historical016rather than tuning to a new learning curve. All other approved model/data/optimizer/selection/probe settings stay fixed.
- Measured cap8seconds/step: pointwise0.05908662722632289,edge0.059369924223981796. The2000step-per-arm cap8-equivalent training calculation is236.91310290060937s; this is an estimate from calibration, not pilot wall time or a hard bound. Actual pilot samples1–8 and adds validation/checkpoint/evaluation overhead. Queue allowance10minutes; actual time must be logged.
- One022request executes the two fresh arms; discard prior gate/calibration weights. No extension, replacement seed or hyperparameter change after observing this pilot, and no automatic follow-up. Report the actual result/limitations before Nov4evening; writing proceeds regardless.

## Outcome · 2026-11-03

- Measured022pilot and independent cached verification are linked in results.md. Both arms select step250by IDcap8CE. Pointwise selected ID8/ID16=0.1850000023841858/0.1899999976158142; edge=0.20000000298023224/0.21250000596046448; training-selected constant ID=0.20250000059604645.
- Final train8fits rise to0.862500011920929(pointwise)/0.9683333039283752(edge), while final ID8=0.19499999284744263/0.19249999523162842. Frozen query-label probes continue to show weak label tracking. Local context did not resolve retrieval generalization under this single-seed fixed budget; broader explanations remain open.
- Execution passed, scientific learning gate unmet. Stop this experiment without extending/replacing its settings; preserve artifacts and include the negative result in the midterm. No further queue request, stopping/control/CLRS experiment or OOD exposure follows automatically.
