# First milestone implementation plan

**Goal:** Reproducible, CPU-tested foundation, a real leakage report, two tiny memorization checks, and measured 500-step calibration before any broader budget.
**Spec:** `csci566_adaptive_thinking_v3.html`, section 08 and embedded JSON (`configs/project_spec_v3.json`). Supplied written design is the implementation authority.
**Architecture:** Pure-Python paired graph data with separate visible inputs, targets, and metadata; one shared PyTorch Transformer layer; standard YAML/JSON/Markdown run records. No condition or recurrence counter enters the model.
**Stack:** Python ≥3.9, installed PyTorch, NumPy, scikit-learn, PyYAML; unittest. No extra framework.

## Scope and frozen interfaces

- `src/data/operators.py`: `TABLES`, `fold(labels, table)`, `table_hash(table)`, `properties(table)`.
- `src/data/solver.py`: `solve(visible, table) -> (answer, path_edge_ids)`; separate traversal/fold from generator.
- `src/data/generator.py`: `generate(depth, seed, split) -> paired records`, `make_dataset(n, depths, seed, split)`, `group_id(edges)`, `partition(group)`; all variants of one topology share a partition.
- `src/data/encode.py`: `encode(visible) -> list[int]`, `decode(tokens) -> visible`; rejects metadata and malformed graphs. 24 nodes, 32 edges, 100 tokens, vocab 32.
- `src/runtime.py`: `Run(config, purpose, owner, command, ...)`, automatic metrics/environment/config/hash/run-note writing including failures; seeding/device guards.
- `scripts/run_queue.py`: pending YAML → one logged run → done/failed; no arbitrary shell requests.
- `src/audit.py`: held-out topology features, logistic/RF, shuffled labels, bootstrap/permutation uncertainty, oracle positive control, answer/depth checks.
- `src/models/recurrent.py`: `encode(tokens)`, `step(state,e,attention_mask=None)`, `rollout(tokens,max_steps,force_all=True)`, `infer(tokens,policy,cap)`; signatures match section 08. Learned stopping remains a clearly failing stub in this milestone.
- `src/models/halting.py`: frozen future probability/loss interfaces, explicitly unimplemented until the next gate.
- `src/train.py`: fixed overfit and sampled-horizon smoke; separate models/paired seeds per core condition; metadata never passed to forward.
- `src/evaluate.py`: ID-only forced-loop smoke diagnostics; future stopping/latency stubs.
- `src/plots.py`: measured metrics only; future figure stub.
- `configs/{smoke,pilot,overfit,calibration,audit}.yaml`, `.github/workflows/tests.yml`, tests, queue docs, run records, and mandatory notes are in scope. Existing reference documents remain unchanged.

## Gates and execution ledger

- [x] Skeleton, notes, exact spec extraction, CPU CI, frozen stubs.
- [x] Logger and queue: tests for success/failure, config persistence, no overwrite, ownership/device guards.
- [x] Data: write failing tests, implement tables/independent solver/generator/grouping/encoder, verify closure, all triples, renaming, uniqueness, metadata boundary, split separation, sealed depths.
- [x] Audit: held-out families, input-only features, intervals and refitted permutation null, shuffled labels, answer prediction, oracle count positive control; log failures as failures.
- [x] Model: failing tests then shared recurrence implementation; parameter invariance, shapes, finite CPU gradients, fixed online exit parity. CPU test suite requires no MPS.
- [x] Run smoke end to end, overfit 64 paired examples separately in both core conditions; log gates and diagnostics honestly.
- [x] On verified M4 Pro only, queue 500-step width-128/batch-32/cap-8 FP32 calibration, warm-up/synchronize, report measured device/time/memory. No training-duration recommendation before this measurement.
- [x] Full suite, review, run-note/results reconciliation, status handoff. Do not proceed to section 09 if first-milestone gates fail.

Review focus: topology renamings crossing partitions; malformed graph rejection; queue failures/interruptions losing provenance; accidental audit metadata in tokens/model; calibration misreported as MPS or expected compute.
