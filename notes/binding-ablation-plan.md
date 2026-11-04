# Local binding ablation implementation plan

> For agentic workers: use superpowers:executing-plans for this approved design. Owner: Sohail Haresh Gidwani.

**Goal:** Implement the approved matched two-arm encoder experiment and prove CPU integration before M4 Pro gates.
**Architecture:** Separate LocalBindingTransformer subclass and experiment-local runner. Existing core models/loaders remain intact. Reuse train_steps, binding_cases, Run, device guards and tensor-based forced-trace summaries.
**Stack:** Existing PyTorch, NumPy, YAML, unittest; no new dependency.
**Spec:** notes/binding-ablation-design.md, approved by Sohail's “Okay let's do it”.

## Global constraints

- 100 atomic tokens; one shared Transformer layer/loop; original injection; no recurrence index or oracle inputs.
- Real phases: Sohail's verified M4 Pro/MPS only. CPU smoke and input-only preflight work anywhere.
- Two arms: pointwise/edge; same trainable initialization, parameter count, minibatch/horizon seeds and source bank.
- Overfit gate: same first 64 source training cases; 128/4/512; FP32/batch32; LR .003/wd .01/clip1; horizon4; at most1500/check50; require64/64.
- Calibrate each arm:20 warmup/500 measured steps; cap8/batch32/FP32. Choose pilot budget only afterward.
- No pilot request prequeued. No halting/arithmetic/CLRS/OOD jobs or result claims from smoke.
- Current checkout is the user-authorized workspace; Git metadata is read-only. Implementation commits are deferred to a guarded normal-Terminal handoff with matching notes.

## Review focus

- Wrong query ordering (raw slots QUERY/source/target): context must be source/QUERY/target; manual tensor test.
- Same-shaped checkpoints from the other arm: explicit arm/model/config/hash rejection test.
- Old-model or smoke evidence masquerading as new real gates: phase/source/model/backend/count guards and negative fixtures.
- Cache/manifest/config tampering or split overlap: byte fingerprints plus exact source-manifest preflight checks.
- Unreviewed dependent queue phases: only the first overfit request active; later phases remain deferred until prerequisite review.

## Task 1: model and shared trace metrics

- [x] Tests first: tests/test_local_binding.py verifies manual context indices, matched initialization/parameters, finite gradients/full16 loops, invalid inputs, legacy model behavior and cached forced metrics.
- [x] Run `/Users/sohail/miniconda3/bin/python3 -m unittest tests.test_local_binding -v`; expect missing-feature failures.
- [x] Add src/models/local_binding.py: LocalBindingTransformer(..., arm='pointwise'), context_indices buffer and encode override only; 3w->w->w GELU residual over token embeddings, original absolute positions outside.
- [x] Add `forced_metrics_from_trace(traces,targets,depths)` in src/evaluate.py and delegate old forced_metrics after unchanged model checks; test output parity and invalid traces.
- [x] Rerun targeted tests; record actual outcome and keep the core model source untouched.

## Task 2: phase runner, evidence and queue

- [x] Tests first: tests/test_binding_ablation.py covers source preflight/cache tamper, CPU smoke/checkpoint probes, wrong-arm payload, short CPU calibration, real ownership/missing-evidence and paired histories.
- [x] Add src/binding_ablation.py: run_binding_ablation(config,run,member), normalize_smoke(config), build_model(config,arm,device); phases preflight/smoke/overfit/calibrate/pilot. Enforce source/model/phase gates and log all outcomes.
- [x] Add scripts/binding_ablation.py CLI; configs/binding_ablation_{preflight,smoke,overfit,calibration,pilot}.yaml. Pilot config has no chosen step/check budget or gate IDs until measurements/review.
- [x] Add binding_ablation dispatch/allowlist to scripts/run_queue.py; preserve existing tasks. Generic configs/smoke.yaml normalizes explicitly to depth1/parallel and records resolved overrides.
- [x] Use a verified ignored bank.pt from input-only preflight; retain exact source manifest and SHA. Real gates require new encoder/runner fingerprints; historical data audit remains guarded by unchanged data files.
- [x] Train/probe each arm with its experiment-local builder; save selected/final checkpoint roles/raw heads and same frozen017 interventions. Reuse selected-ID CE rule and tensor summary without duplicate inference.
- [x] Rerun targeted and full CPU suites; no real model job in agent.

## Task 3: measured CPU integration and MPS handoff

- [x] Run logged input-only preflight on the exact1600-case source bank; verify/hash/cache without model execution.
- [x] Run logged bounded CPU smoke; validate paired initialization/history, finite metrics/trace targets and model class.
- [x] Fill successful preflight/smoke IDs in the overfit config. Activate only queue/020-binding-ablation-overfit.yaml; calibration/pilot remain deferred.
- [x] Fresh whole-change review, fix important findings with regressions, rerun appropriate CPU checks.
- [x] Update notes design/decisions/data/results/status/log/artifact index with actual evidence. Prepare a guarded normal-Terminal save/push/execute-one handoff; no pilot budget or MPS result invented.

Execution evidence: input-only preflight20261103-152439-b27d762a, refreshed CPU smoke20261103-153003-202ba40a, final CPU suite77tests/76pass/1MPSskip48.067s. Fresh review's checkpoint config finding fixed RED→GREEN. Code/evidence/notes commit and real020execution are deferred to the guarded normal-Terminal handoff; those outcomes are not claimed completed here.

2026-11-03 real gate follow-up: implementation/evidence published as0c0b5f52bcbe7e9969c1fa8ca03c627f62a922ec. Request020completed as20261103-172328-e082426c (both64/64 at100updates/horizon4). Cached verification passed without model execution. Only021calibration active; fresh20warmups+500measured steps per arm, pilot budget still unset.

2026-11-03 post-calibration:021completed as20261103-174204-aa5f191a; publication7e3c989df385ab23670b71813f8677d8361f4f21 confirmed by receipt/refs. Saved measurements/source/config/note/request checked without model execution. Froze2000updates/check250per arm after measurements; only022pilot active. No pilot result or follow-up job assumed.

2026-11-03 completed pilot: publicationac206c12a6cab8c6ea48606b7626489cc22082f9confirmed.022completed as20261103-175655-7c556da4; cached verification20261103-185900-b892bff9passed with0model executions. Execution passed but no reliable held-out retrieval; no pending request. Stop the fixed experiment, save small evidence/notes and prepare report figures/text; no new training phase.
