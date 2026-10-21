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
