# One machine run queue

Place pending requests directly here as `*.yaml`. `done/` and `failed/` hold completed requests. `running/` holds claimed requests; inspect and log a killed run before manually retrying an interrupted request.

```yaml
config: configs/smoke.yaml
purpose: CPU smoke integration
owner: Tyler Davis
expected_wall_time: 2 minutes
task: smoke
```

Run `python3 -m scripts.run_queue --member 'Sohail Haresh Gidwani'` on Sohail's M4 Pro. Tasks are `smoke`, `audit`, `overfit`, `calibrate`, `latency`, `pilot`, `diagnose_solver`, `retrieval`, `binding`; requests cannot contain shell commands. Use `--limit 1` to execute one request. Real runs require verified hardware; smoke works on any CPU. Each run records “ran by Sohail for <owner>”.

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

Requests 018/019 are the paired Z6 arithmetic controls in configs/arithmetic_add.yaml and configs/arithmetic_sub.yaml. Each is a separate fresh model, seed 566, one operator, shared 10,000-example train and 600-example validation banks, train depths 1–4, ID selection on depths 1–4 cap-8 CE, and descriptive pseudo-OOD depths 5–6 after selection. The 2,000-step sampled-horizon 1–8 budget, architecture and optimizer match data-volume pilot 015. Existing successful core audit/overfit/MPS-smoke/calibration evidence is required. Run one request at a time on Sohail's M4 Pro. These are non-halting pilots: they cannot measure decoy compute. After both finish, `python3 -m scripts.analyze_decoy RUN_ADD RUN_SUB` verifies matching inputs and reports selected ID/train accuracy differences; the spec's adaptive compute difference remains unmeasured until adaptive-policy evaluation.
