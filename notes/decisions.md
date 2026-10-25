# Decisions

## 2026-10-20 · Sohail session via Codex
- Implement the supplied v3 design directly; first milestone only. No halting training, broad sweeps, CLRS, or OOD access.
- Use standard-library `unittest` for CPU tests (already available); alternatives: add pytest. No test dependency needed.
- Work in the requested directory without Git: initialization was denied by the sandbox. Record `uncommitted (git unavailable)` plus source/config hashes, never a made-up SHA. Commit code and notes together once Git is available.
- Prefer MPS as specified; this sandbox reports it unavailable, so measurements here use CPU and cannot be represented as MPS throughput.
- API condition identifiers: `parallel`, `sequential`, `add`, `sub`, matching the embedded JSON. YAML's illustrative `add_mod6/sub_mod6` names are not additional operators.

## 2026-10-20 · Audit screening rule, before examining results
- Codex implementation choice for Sohail: two main depth classifiers, flag if permutation p <= 0.025 (Bonferroni for two) and family-bootstrap lower 95% bound exceeds balanced chance 1/6. Positive control must reach 0.95 accuracy. Record actual values even when the gate fails.
- Use 1,200 independent families per train/validation split, 99 refitted shuffled-training-label permutations per classifier, 1,000 family bootstrap resamples. Smoke uses lower counts and cannot clear a serious training gate. These are initial screening choices, not a proof of no leakage. Alternative: arbitrary 17–20% acceptance; rejected as specified in the brief.
- Generator choice: sample a random ordered DAG then choose a unique source-target query at requested depth, rather than plant a recognizable chain. Same fixed topology hash determines split for every query variant. Directed color-refinement hash conservatively overgroups indistinguishable graphs; exact canonical labeling is deferred unless collisions materially reduce diversity.

## 2026-10-20 · Degree-matched generator revision after failed v1 audit
- Evidence: feature ablation (logged run) localizes most depth predictability to query degrees and some global degree summaries. Source in-degree and target out-degree decrease with depth.
- Codex decision for Sohail: version `degree-matched-dag-v2`; sample upper-triangular DAGs by directed degree-preserving double-edge switches, with a frozen 32-edge degree seed, 1,000 burn-in proposals and 128 proposals per rejection. Query roles have degrees (source in/out, target in/out) = (0,2,2,0). The full joint per-node in/out degree sequence is fixed before random renaming, so all global degree histograms are matched across depths.
- Alternative: remove successful audit features (rejected); per-depth query rejection alone leaves global degree cues; joint histogram matching on a broader ensemble is a possible later upgrade.
- Limit: this is a narrower graph ensemble, and finite switching is not claimed to sample uniformly. Graph topology still varies; unique paths are independently checked. Freeze its seed/hash and rerun the unchanged audit. No OOD data accessed; test failure first captured the old query-degree mismatch.

## 2026-10-20 · Constructive degree-matched sampler after v2 attempt exhaustion
- The logged large v2 audit failed during generation (no classifier results): 9,980 no-query rejections plus 20 wrong-partition rejections exhausted the fixed 10,000-attempt limit. Do not raise that limit to hide impractical sampling.
- Codex implementation judgment for Sohail: `degree-matched-flow-v3` samples a k-edge chain from nodes with available in/out capacity, then completes the frozen degree sequence using randomized-edge-order bipartite max flow. Reject infeasible completions, alternate answer paths, and wrong partitions. Independent solver still checks every accepted graph.
- Use installed NetworkX max flow, now declared in dependencies; alternative custom flow algorithm would add unnecessary code. Fixed degree seed remains unchanged. All simple degree features remain matched, but this restricted ensemble and max-flow insertion-order sampling are not uniform graph sampling. Rerun unchanged nuisance audit and retain all failures.

## 2026-10-20 · Tiny diagnostic settings and review fixes
- Smoke and 64-example memorization use width 32/heads 4/FFN 128. Smoke: 24 sampled-horizon steps, cap 8. Memorization: fixed 4 loops, LR 0.003, check every 50 steps up to 1,500; gate is 100% training accuracy. These are plumbing/memorization diagnostics, not selected pilot settings. Pilot/calibration retain width 128/FFN 512, LR 0.0003, batch 32, FP32.
- Initial state is zero; input projection is bias-free, activation GELU. No encoder attention stack or recurrence counter. Backbone/halting stages stay unimplemented pending the converged solver benchmark.
- Smoke limits now bound all compute-driving shapes/batch/caps/warm-up and dataset sizes, not just width/steps. Low-resolution smoke audits are explicitly inconclusive and cannot clear serious training.
- Independent review found no need to change NetworkX flow: generated records matched across six Python hash-seed environments. Keep current sampler; no further generator change after the successful full screen.

## 2026-10-20 · Shared artifact recommendation
- User asked for a recommendation. Codex recommends Google Drive `CSCI-566-Structure-Compute/artifacts/<run_id>/`, owned by Sohail and shared with the four members. See `notes/artifacts.md`. No real folder link exists yet and no uploads/sharing actions occurred. Run notes retain pending actual locations.
- No full training budget proposed: CPU shape calibration exists, but convergence duration and MPS throughput remain unmeasured.

## 2026-10-20 · MPS-verified bounded solver pilot
- Evidence: successful Terminal MPS smoke and 500-step calibration, logged in `20261020-234525-4cb9a268` and `20261020-234554-3b19a205`. Actual synchronized mean 0.056081330488203095 seconds/step at width 128/4/512, batch 32, cap 8, FP32. This supersedes the earlier lack of MPS timing; no final multi-run budget has been chosen.
- Codex implementation choice for Sohail within section 09: one bounded screen, 2,000 optimizer steps per core condition, 1,200 train examples on depths 1–4, 600 validation examples balanced across depths 1–6, validation every 250 steps. Keep prescribed model, optimizer, cap and horizon sampling. Alternative: jump to the illustrative full-run budget/sweeps; rejected before learning curves exist. This screen may fail to learn; do not label it converged.
- Select minimum cap-8 depths-1–4 validation cross-entropy (earliest on ties); depths 5–6 never choose the checkpoint. Save final optimizer/RNG checkpoint separately from the selected model. Forced validation traces retain raw head outputs through loop 16. This selection rule is provisional pilot engineering, not a frozen final evaluation protocol.
- Require successful, source-matched audit/overfit/MPS smoke/calibration records before real pilot execution. CPU-bounded smoke exercises the same pipeline without heavy-run evidence. `execution_passed` indicates completion only; it is not a learning gate.
- Projected training component: about 224.33 seconds for both conditions at the measured fixed-cap rate; actual sampled horizons, generation, validation and checkpointing change wall time. Queue estimate 10–15 minutes is provisional, not a measurement. Peak accelerator memory and convergence remain open.

## 2026-10-21 · Pilot evidence review fixes
- Independent reviewer found that smoke's generic gate flag could substitute for overfit, and relevant source checks missed solver/audit/calibration code. Codex tightened the gate to require an actual 64-example overfit with both conditions at 100% and their individual gates; smoke must be actual MPS smoke. Compare relevant solver/audit/calibration implementation hashes as well as model/data hashes.
- The original full audit predates final smoke-resolution/device guard fixes. Its measured results remain unchanged; rerun the unchanged full audit for a matching current fingerprint instead of granting a source-hash exception. Alternative: document semantic compatibility with the old full audit; declined to keep automated gate behavior simple and reproducible.

## 2026-10-21 · Hold halting after first solver pilot
- Evidence: run 20261021-000948-0b8e5e48 completed on MPS, but both ID-CE-selected checkpoints are from step 250 and have ID cap-8 accuracies 0.1550000011920929 / 0.17000000178813934. Validation CE rises as minibatch training CE falls. This is consistent with overfitting, not evidence of learned algorithmic composition or the intended operator contrast.
- Codex recommendation/implementation for Sohail: keep the solver learning gate unmet and queue a zero-update selected-versus-final checkpoint replay on exactly regenerated training/ID manifests. Alternatives: immediately add steps, enlarge data, alter architecture, or tune halting; defer until the replay distinguishes training-pool fit from held-out failure. No new threshold or scientific protocol change.
- Correct console labels to distinguish final minibatch loss from validation CE and to identify selected-step training accuracy. Preserve all historical metrics unchanged; selected and final checkpoint roles remain unchanged. No architecture, table, cap, split, optimizer or data-version change.

## 2026-10-22 · Same-output generator speed-up (no data-version change)
- Decision maker: Sohail (via Manaswi): proceed only with a speed-up that preserves exactly the same puzzles; hold off on repairing alternate-route maps; open a PR and do not merge until Sohail's pending checkpoint diagnostic (010) has run against the current generator source hash.
- Implementation (Manaswi via Claude Code): `_degree_completion` builds NetworkX's residual network directly, in `build_residual_network`'s node/edge order, and calls `preflow_push` on it instead of building a graph and calling `nx.maximum_flow`. Same algorithm and tie-breaking order, so same flows and same puzzles. `VERSION` stays `degree-matched-flow-v3`.
- Alternatives: bulk `add_edges_from` only (identical output, no measurable gain; rejected); skip only `build_flow_dict` (~2% gain; rejected); repair alternate routes (large expected gain but changes the sampled distribution, needs new VERSION + Aditya's audit rerun; deferred until a dataset budget is agreed); reimplement preflow-push (rejected as high risk).
- Cost: generator.py source hash changes, so after merge the pilot prerequisites (audit, overfit, MPS smoke) must be rerun before the next real pilot, consistent with the no-source-hash-exception decision above. The mirrored residual layout depends on NetworkX internals; `GeneratorSpeedupTests` compares against the plain `nx.maximum_flow` builder on the installed NetworkX, so drift fails tests rather than silently changing data.
