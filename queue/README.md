# One machine run queue

Place active requests directly here as `*.yaml`. `done/` and `failed/` hold completed requests. `running/` holds claimed requests; inspect and log a killed run before manually retrying an interrupted request. `deferred/` holds proposals the default runner must not claim; promote one only after explicit approval.

```yaml
config: configs/smoke.yaml
purpose: CPU smoke integration
owner: Tyler Davis
expected_wall_time: 2 minutes
task: smoke
```

Run `python3 -m scripts.run_queue --member 'Sohail Haresh Gidwani'` on Sohail's M4 Pro. Tasks are `smoke`, `audit`, `overfit`, `calibrate`, `latency`, `pilot`, `diagnose_solver`, `retrieval`, `binding`, `arithmetic`, `binding_ablation`; requests cannot contain shell commands. Use `--limit 1` to execute one request. Real runs require verified hardware; smoke works on any CPU. Each run records “ran by Sohail for <owner>”.

For requests 007/008, use Sohail's Mac Terminal with the Conda environment that reports MPS available:

```sh
python3 -m scripts.run_queue --member 'Sohail Haresh Gidwani' --limit 1
```

Run once for 007 (MPS smoke). Only after `DONE 007-mps-smoke.yaml` and `{'done': 1, 'failed': 0}`, repeat the same command for 008 (500 measured calibration steps after 20 warm-up steps). Both configs explicitly require MPS. Do not run the whole queue together: the runner continues to later requests after a failure. If either fails, inspect its run note and fix the failure before proceeding; completed filenames cannot be reused.

The logger saves device, package versions, config, source snapshot, metrics and a run note automatically. Calibration measures a repeated preloaded batch and synchronized training steps; it excludes data generation and does not measure validation accuracy or peak accelerator memory. Use its actual timing before choosing a solver training budget. Depths 7–12 remain sealed.

For a real latency request, use `configs/latency.yaml` with task `latency` and run it on Sohail's M4 Pro. It warms up 20 calls, then measures 100 synchronized fixed-policy inference calls for batch sizes 1 and 32 at caps 8 and 16. Batch-1 p50/p95 latency and batched examples/second are recorded in the automatically generated run note. Weights are seeded random initialization, so the result is an architecture/hardware timing measurement, not trained-checkpoint latency or model quality. Do not interpret it as peak accelerator memory. `configs/latency_smoke.yaml` is a bounded CPU-only integration check; use `python3 -m scripts.latency --config configs/latency_smoke.yaml --member 'Tyler Davis'` locally. No latency request is prequeued; add a new unique request only after the existing queue handoff is cleared. Request template:

```yaml
config: configs/latency.yaml
purpose: MPS batch-1 latency and batched-throughput benchmark
owner: Tyler Davis
expected_wall_time: 5 minutes estimated
task: latency
```

Request 009 is the first solver pilot: 2,000 steps per core condition, train depths 1–4, validate every 250 steps, select by cap-8 depths-1–4 validation CE. Depths 5–6 are reported separately after selection. It requires the successful, source-matched evidence listed in configs/pilot.yaml. Best `<condition>.pt` checkpoints support evaluation/warm-start; `<condition>-last.pt` stores final model/optimizer/RNG state. Full selected-checkpoint validation logits and raw halting outputs through loop 16 go in ignored `traces/`. `execution_passed` means the job finished; convergence is not certified. For CPU integration, the same `pilot` task accepts bounded configs/smoke.yaml without real-run evidence.

Request 010 evaluates the selected and final checkpoints from 009 on exactly regenerated training/ID examples. `diagnostic_source_run` names the source; model/data/seed/config and full replayed manifest must agree, and checkpoint hashes are checked. The inherited `training.steps` describes the source run; this task performs zero optimizer steps. No pseudo-OOD result selects the remedy. Bounded CPU source replay is exercised by 009b; real 010 requires Sohail's M4 Pro and MPS. Inspect its training-versus-ID gap before choosing any next training job or starting halting.

Request 015 is one controlled data-volume follow-up: configs/pilot_data10k.yaml changes only the training pool from 1200 to 10000 paired examples, keeping 2000 steps per condition, seed/model/optimizer/caps and validation configuration fixed. Reference validation replay passed as 20261026-200045-7a48a63a in the matching software environment. The 20-minute total is an estimate; initial data generation may be silent for minutes. Run once with `--limit 1` on Sohail's M4 Pro, then inspect the actual ID learning curves and saved validation manifest. It does not automatically start further training or halting; depths 7–12 stay sealed. See notes/pilot-plan.md for controls and interpretation limits.

Request 016 is the separate depth-1 retrieval diagnostic in configs/retrieval.yaml: 1200 training/400 held-out ID puzzles, one parallel model, 2000 updates, unchanged pilot architecture/optimizer and sampled horizons 1–8. All four targets must equal the visible direct-edge relation before model training; operators coincide on this task, so duplicate condition training is unnecessary. It retains all real-run prerequisites and leaves the ordinary pilot's depths-1–4 guard unchanged. Select by depth-1 ID cap-8 CE and save raw selected traces through 16; report final whole-training-pool and held-out accuracy separately, plus a constant class chosen only from training answers. The five-minute total is an estimate. Success diagnoses retrieval only; it cannot clear the composition-learning gate or start halting. A bounded CPU/auto config, configs/retrieval_smoke.yaml, exercises the same task; see notes/retrieval-plan.md. No pseudo-OOD or sealed depths are used.

Request 017 uses configs/binding.yaml to probe the existing 016 selected/final checkpoints, with zero optimizer updates. It requires exact source-bank replay and matching data/encoder/model/checkpoint hashes. For the first 64 training/64 held-out ID cases, compare unchanged inputs with intact-edge reordering, consistent entity renaming, queried-relation replacement and one distractor-relation replacement. Independent solver checks freeze correct targets; only ordinary 100-token inputs enter the model. Fixed cap 8; ignored traces retain every intervention's inputs/logits/raw head outputs. The inherited training.steps=2000 describes the source checkpoint budget, not updates executed here. Results diagnose sensitivity, not a proven root cause or architecture remedy. Only Sohail's M4 Pro runs real inference; the two-minute total is an estimate. configs/binding_smoke.yaml uses the local ignored width-32 source checkpoint, while CI tests create their own fresh CPU source. See notes/binding-plan.md. No pseudo-OOD, sealed depths, calibration or training job is added.

Request 020 is the approved local-binding experiment's first real gate, not the pilot: configs/binding_ablation_overfit.yaml uses the verified exact source bank and new-model CPU smoke. Fresh pointwise and edge/query arms must each memorize the same first64 source training examples (128/4/512, FP32/batch32, LR .003, fixed horizon4, at most1500 updates/check50, require64/64). Failure stops this request; no dependent request is active. After reviewing both gates, separately calibrate each new arm for500 measured cap8 MPS steps before fixing a pilot budget. Calibration/pilot configs remain inactive with missing gate IDs/budget. Use `--limit 1`; see notes/binding-ablation-design.md and binding-ablation-plan.md. Depths7–12 stay sealed.

Request 020 completed as20261103-172328-e082426c: both new arms64/64 at100updates. Only021calibration is now active. Its config uses that verified overfit plus the existing source-matched CPU smoke/preflight. Each fresh arm runs20warmups and500measured synchronized FP32/batch32/cap8 training steps on a repeated preloaded source batch. No checkpoint warm-start, held-out evaluation or pilot runs in021. Review actual timings before choosing an equal pilot update/check budget. The pilot config still has null calibration evidence/steps/check schedule; no pilot request exists. Use `--limit 1`; preserve all run records on failure.

Request021 completed as20261103-174204-aa5f191a: both arms20warmups/500measured cap8MPSsteps; measured seconds/step pointwise0.05908662722632289,edge0.059369924223981796. Only022pilot is now active: fresh seed566 models,2000updates each/check250,sampled horizons1–8,exact1200train/400ID cases. Select by IDcap8CE/earliest tie; preserve selected/final checkpoints, full ID traces through16/raw heads and five017interventions on first64cases/split. Calibration weights are discarded; no warm-start. The roughly237s cap8-equivalent training calculation excludes evaluation/other overhead and is not measured pilot wall time;10minutes is an allowance. Use `--limit 1`; no dependent request follows. Completion does not certify learned generalization. Inspect actual outcomes before further decisions; no halting/arithmetic/CLRS/OOD job.

Request022 completed as20261103-175655-7c556da4; cached verification20261103-185900-b892bff9passed with zero model executions. Both selected cap8ID accuracies remain below the training-selected constant baseline, while final training fit rises. Execution passed; scientific learning gate remains unmet. No pending request and no automatic follow-up. Preserve outcomes and prepare the midterm; do not rerun022or extend its budget.
