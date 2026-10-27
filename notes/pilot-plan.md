# Bounded non-halting pilot implementation plan

**Goal:** Execute section 09's first depths-1–4 solver pilot after the measured MPS gates, without opening sealed depths or claiming convergence.
**Spec:** csci566_adaptive_thinking_v3.html sections 08/09; configs/project_spec_v3.json. The user's supplied design and instruction to proceed through staged gates authorize this work.
**Architecture:** Extend the existing training loop and queue task, retaining one shared block and per-batch sampled horizons. Select the best cap-8 checkpoint by depths-1–4 validation CE; report depths 5–6 separately after selection.
**Stack:** Existing PyTorch, YAML/JSON, unittest; no dependencies or new training framework.

## Global constraints and decisions
- Width 128, 4 heads, FFN 512, FP32, batch 32, AdamW LR 0.0003; train horizons uniformly 1–8 independent of depth; final-step CE.
- Separate models, paired inputs/seeds; metadata stays outside the model. Depths 7–12 remain sealed.
- First screen: 2,000 optimizer steps per condition, validate every 250 steps, 1,200 train examples and 600 validation examples (balanced across depths 1–6). This is an agent-chosen bounded screening budget, not a convergence guarantee or final experiment budget.
- Based on logged MPS calibration 0.056081330488203095 seconds/step, projected fixed-cap training for both conditions is about 224.33 seconds. Sampled horizons, generation, evaluation and checkpointing change actual wall time; record actual timing separately.
- Real execution requires Sohail's verified M4 Pro plus successful audit, tiny overfit, MPS smoke and calibration records matching relevant source hashes. CPU-bounded smoke exercises the same pilot path without these heavy-run requirements.
- Best checkpoint supports evaluation/warm-start; final checkpoint additionally stores optimizer/RNG state. No automatic halting training follows this screen.

## Review focus
- Pseudo-OOD examples must never select a solver checkpoint; test the saved selection split and sample counts.
- Perfect training accuracy must not stop validation-monitored pilot training early; test all requested steps execute.
- Failed/stale leakage evidence must reject before data generation; test gate and source mismatch.
- Failed/killed jobs retain existing Run/queue provenance; retain existing regression tests.
- CPU smoke stays bounded and OOD stays sealed; exercise a tiny real pilot integration and reject invalid pilot settings.

## Tasks
- [x] Reconcile MPS logs/config/source/checkpoint hashes and copy measured numbers into results; record pending uploads truthfully.
- [x] Write failing tests for validation-monitored training, prerequisite rejection and a tiny CPU pilot with best/final checkpoints; implement the smallest extension in src/train.py and scripts/run_queue.py.
- [x] Set configs/pilot.yaml to the bounded MPS screen; queue 009 with measured-budget rationale and document execution.
- [x] Run the full CPU suite and a logged pilot smoke, inspect artifacts, review the complete change and update session notes/status. Do not launch real MPS training from Codex.

Ruling: continue in the existing user-authorized workspace; Git metadata writes have been sandbox-restricted. Leave code/configs/notes together for Sohail's commit; do not invent a commit.

Review ruling: require true 64-example overfit evidence and fingerprint solver/audit/calibrator implementations. The original audit's source predates smoke guard fixes; rerun unchanged full audit as 008c and use its ID. CPU full suite after fixes: 30 tests, 29 passed, 1 MPS skip (25.495 s). Logged CPU pilot-path smoke: 20261020-235545-5212507a, 39.483332625 s. Real solver pilot had not yet executed at that verification point.

Fresh current-source audit 20261020-235958-61207493 passed in 320.874201125 CPU seconds; unchanged statistical values and thresholds, not independent replication. This cleared request 009 for Sohail's MPS Terminal.

Subsequently Sohail executed 009 as 20261021-000948-0b8e5e48: both ID-selected checkpoints were step 250, ID cap-8 accuracies 0.1550000011920929 / 0.17000000178813934. Diagnostic 010 completed as 20261024-213605-a0d7347c and confirmed strong final-checkpoint training fit with poor held-out ID performance. The solver learning gate remains unmet; see notes/results.md and notes/solver-diagnostic-plan.md.

## Controlled data-volume follow-up · 2026-10-26

- Authorized by Sohail after reviewing/merging Manaswi's dataset-statistics PR #2. This is one follow-up pilot within section 09, not the final study budget or a sweep. The hypothesis is that broader coverage and less reuse of a small fixed pool improve held-out ID learning; this is not established by the earlier overfitting result.
- Reference: 20261021-000948-0b8e5e48 (1,200 training examples); its selected/final replay is 20261024-213605-a0d7347c. New configs/pilot_data10k.yaml clones current configs/pilot.yaml with exactly one semantic change: data.train_examples = 10000. These are paired examples per core condition, generated together. No claim that every generated family is distinct.
- Fresh models, seed 566, 2,000 optimizer steps per condition, width 128/heads 4/FFN 512, FP32, batch 32, LR 0.0003, shared layer, original input injection and sampled horizon 1–8 remain unchanged. Fixed steps hold the optimizer-update budget constant; larger-pool examples are revisited less often. This is not a comparison at equal epochs.
- Validation remains the same 600-example seed/config bank: 400 ID depths 1–4 select the minimum cap-8 cross-entropy checkpoint; 200 pseudo-OOD depths 5–6 are descriptive only after selection. Verify the full validation manifest against the reference in the matching Python/NetworkX environment before handing off execution, then compare the new run's saved validation manifest again afterward. Replay checks inspect data identity, not model performance or a tuning signal.
- Use the current successful audit, 64-example overfit, MPS smoke and existing 500-step calibration IDs. This reporting-text/config addition changes no generator/model/calibrator file used by the prerequisite gate. No new full audit or calibration is needed just for this config.
- Queue 015-nonhalting-data10k-pilot.yaml, task pilot, owner Sohail. Only his M4 Pro executes it. A fixed-cap timing projection from the logged 0.056081330488203095 seconds/step is about 224.33 seconds for 4,000 training steps across both conditions; sampled horizons and all generation/evaluation costs change actual wall time. The queue's 20-minute total is an estimate, not a measurement. Initial generation may be silent for minutes.
- Read selected-checkpoint ID CE and per-depth accuracy/forced-loop curves through 16 alongside the reference; distinguish selected training accuracy from final minibatch loss. Retain final checkpoints and all failures. No invented accuracy target, automatic extra budget, halting, arithmetic model track, CLRS or depths 7–12. If ID learning remains weak, this fixed-budget null does not prove that more data can never help.

Outcome: Sohail executed request 015 as [20261026-201158-5295f871](runs/20261026-201158-5295f871.md), source commit 6c488b4cf75fa8a7486fdf1b9fe6f3bf58c0ba63. Both selected step 1000; S3/Latin held-out ID cap-8 accuracies 0.17000000178813934 / 0.16249999403953552, selected training accuracies 0.1915999948978424 / 0.1624000072479248. Exact validation identity and training-horizon sequence verified; no reliable solver learning yet. Actual total wall time 384.77741429102025 seconds, replacing the earlier runtime estimate only for this completed run. Next recommendation is a bounded depth-1 edge-retrieval diagnostic to isolate binding from composition; it is a proposal, not an implemented or queued experiment. Do not weaken the existing pilot guard or start a sweep.
