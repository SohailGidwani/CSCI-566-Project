# Depth-1 retrieval diagnostic implementation plan

**Goal:** Check whether the existing recurrent model can retrieve the relation on a directly queried edge before investigating composition learning.
**Spec:** Sohail approved this diagnostic after the failed data10k learning screen; retain the v3 model/data/compute/notes constraints in csci566_adaptive_thinking_v3.html and configs/project_spec_v3.json.
**Architecture:** Add a separately validated `retrieval` queue task that reuses run_training, train_steps, checkpoint selection and forced traces. Extract the existing prerequisite checks for reuse without relaxing validate_pilot. No new framework or dependency.
**Execution:** Native implementation in the current authorized checkout, then an independent review. Git metadata writes are sandbox-restricted; prepare the usual guarded Terminal handoff rather than bypassing them.

## Fixed diagnostic choices (implementation judgment for Sohail)
- Generator/tables/encoder/splits unchanged. Depth 1 only in training and held-out validation; 1200/400 paired examples, seed 566. No pseudo-OOD or sealed depths. Model sees the same 100-token graph/query encoding without depth/path/count metadata.
- All four tables return the single edge label at depth 1. Verify this from visible query endpoints/edges against all four targets, and train only the parallel condition once; this is a common retrieval task, not an operator comparison.
- Pilot width 128, heads 4, FFN 512, FP32, batch 32, AdamW LR 0.0003/weight decay 0.01/clip 1; 2000 updates with horizons sampled uniformly 1–8; validate every 250 at cap 8. Select minimum held-out ID CE, earliest on ties. Keep final checkpoint separate and report its whole-pool training accuracy too.
- Record selected forced curves/raw head outputs through 16, training-chosen global constant baseline and direct-edge target checks. Preserve existing selected/final artifacts and logging. No halting training or automatic larger follow-up.
- Success would support retrieval on this sampled ensemble; it cannot establish composition/generalization or clear the composition solver gate. No invented numerical pass threshold or convergence claim.
- Real execution requires Sohail's M4 Pro/MPS and the same successful source-matched audit/overfit/smoke/calibration checks. A width-32 CPU/auto smoke config exercises the task in a few dozen steps.
- Five-minute queue estimate is provisional, informed by the logged cap-8 calibration; record actual runtime, not this estimate, as data.

## Review focus
- A depth-1 diagnostic must never relax the ordinary depths-1–4 pilot gate.
- Reject wrong depths/conditions/horizons and missing, failed or stale evidence before data/model execution.
- Check targets using visible edges; never feed oracle metadata to the model.
- Keep selected versus final checkpoint metrics distinguishable, including training-selected constant baseline labels.
- Exercise the real queue dispatch and CPU fallback; preserve failed-request run notes and immutable historical records.

## Task 1: validated retrieval task, reproducible configuration and handoff

Files: src/train.py, scripts/run_queue.py, tests/test_pilot.py; new configs/retrieval.yaml and configs/retrieval_smoke.yaml; queue/016-depth1-retrieval.yaml; queue/README.md and mandatory notes.
Interfaces: validate_retrieval(config, root=ROOT) validates the diagnostic and shared evidence; run_training(config, run, member, task='retrieval') keeps its existing signature/artifacts; queue task name `retrieval` uses existing execute_task dispatch.

- [x] Write regression tests for diagnostic-shape/evidence rejection, unmodified pilot rejection, real CPU queue training, direct-edge target identity, selected/final checkpoint roles and smoke bounds.
- [x] Run the new tests before implementation; expect missing retrieval validator / unknown queue task, not fixture errors.
- [x] Extract prerequisite checks and add the smallest retrieval branch using the current training path. Add bounded real/smoke configs and one pending request; no real job launched by the agent.
- [x] Run targeted and full CPU suite; run a separately logged retrieval smoke and inspect actual metadata/checkpoint/traces. Record failed/killed attempts truthfully.
- [x] Review full change independently; fix material defects, update status/decisions/results/logs, verify whitespace including new files, and prepare a guarded one-command commit/push/MPS handoff.

Ruling: continue in the existing clean user-authorized checkout; no worktree or Git permission workaround. This diagnostic changes the task-depth distribution and condition count, so it is documented separately and is not a controlled accuracy comparison with either mixed-depth screen.

Verification: targeted 8 tests passed (5.538 s); full suite 37 tests, 36 passed/one MPS-only skip (27.828 s). Logged CPU smoke [20261026-210657-3f92149d](runs/20261026-210657-3f92149d.md) completed in 3.7700542919919826 seconds; manifests, source/checkpoint hashes and raw selected traces verified. Independent reviewer found no material issue after tracing the connected queue/validator/data/model/checkpoint/evaluation paths. Real MPS execution remains pending.

Handoff: `/bin/bash /private/tmp/csci566-start-retrieval.sh`, syntax/embedded Python checked. Explicit staging covers exactly the 19 changed/new small Git-visible files; whitespace and matching CPU-smoke source hash checked. No agent commit/push or real MPS job. Current base 7984fa7d729d15d788a43c38fccb80c0887824b7; no implementation-plan task remains before Sohail's normal-Terminal execution.

Outcome: Sohail committed/pushed implementation 4f292c129c47c7d224dbb0228eb4b81c3a70993c and executed 016 as [20261026-211304-27430798](runs/20261026-211304-27430798.md). Selected step 250 train/ID cap-8 accuracy 0.28333333134651184 / 0.18000000715255737; final step 2000 train/ID 0.8799999952316284 / 0.1850000023841858, versus training-selected constant ID 0.20250000059604645. Wall 105.67827054200461 seconds. No reliable held-out retrieval learned at this budget. Deterministic lookup from saved visible tokens matches all 400 held-out targets, so inspect input binding/generalization before changing composition training. Proposed explicit edge-binding control would be a separately labeled architecture ablation, not a silent change to the frozen model; it is not implemented or queued. Halting remains deferred and sealed depths untouched.
