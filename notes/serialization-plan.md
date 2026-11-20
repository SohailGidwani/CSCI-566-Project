# Serialization diagnostic implementation plan

> Execution: native, in the existing checkout. Follow the project notes protocol; Git metadata writes are unavailable in the agent sandbox. No commits are claimed until performed in Terminal.

**Goal:** Implement the fixed-versus-fresh presentation diagnostic proposed in the midterm, authorized by Sohail's November 16 instruction to start work and gated real runs.

**Architecture:** Keep the original RecurrentTransformer and source bank. Add deterministic token-only bijection/permutation at the training-batch boundary; reuse the training loop, run logger and queue. Freeze a separate ID acceptance bank and views before any training; evaluate it only after both checkpoints have been selected.

**Spec:** `report/solver_followup_proposal.json` (historical proposal remains unchanged). Alternatives already considered: longer fixed-serialization training or another encoder change would confound this targeted comparison; use augmentation only.

**Tech stack:** existing Python/PyTorch/PyYAML; no new dependencies.

## Constraints and implementation decisions
- Same 1200 training / 400 selection source cases, seed566, original128/4/512 FP32 model, batch32, horizons1..8, AdamW .0003/.01/clip1 for the pilot. Keep paired initial weights, indices, horizons and update count. Acceptance never selects weights or budget.
- Fresh acceptance namespace `serialization-acceptance-v2`, 400 depth-one `id_test` families, disjoint group IDs from source pools and each other. Four frozen views: original, independently renamed, independently reordered, queried relation incremented modulo6. Require360/400 in every augmented-arm selected cap8 view. Labels checked independently before freeze. ID only, not sealed-depth OOD.
- Tiny-overfit is a mechanical memorization test:64 fixed presentations per arm, horizon4, LR.003, at most1500steps/check50, stop at64/64. Augmented arm uses one frozen transformed presentation per example here; fresh augmentation correctness is separately tested. This does not certify fresh-view learning.
- Calibration: each arm freshly initialized;20warmups then500measured cap8 updates, real batch preparation/augmentation/transfers included, evaluation/generation excluded. Pilot budget stays unset until these measurements exist. No sweep, automatic extension or halting/OOD.
- CPU smoke uses bounded models/counts/steps and resolved depth-one config. Real phases require Sohail/M4Pro/MPS and current successful source/config-bound prerequisites. Data preflight alone may run CPU at full scale.
- Save selected/final checkpoints, progress, paired RNG histories/hashes, raw logits/head outputs, exact input/target tensors, manifests and run notes. Report selected/final/training-selected constant separately. Large artifacts ignored.

## Review focus
- Query remapping and edge-triplet integrity; compare decoded transformed graphs with independent solver.
- Acceptance overlap, altered bank/hash, invalid input or stage bypass: reject before model work.
- Augmentation RNG must not perturb minibatch/horizon/model RNG; prove paired histories and matching initialization.
- No acceptance metrics during selection; trace counts and source/checkpoint identities must match.
- Calibration measures only post-warmup updates; overfit does not become a generalization gate.

## Tasks
- [x] 1. Tests then token transformation and optional training-batch transform (`src/serialization.py`, `src/train.py`, `tests/test_serialization.py`). Verify labels, shape, determinism, RNG isolation and paired schedules.
- [x] 2. Tests then logged preflight, frozen acceptance cache, phase validation/evidence, paired training/calibration/evaluation runner; queue dispatch and CLI. Configs for smoke/preflight/overfit/calibration/pilot; pilot inactive until calibrated budget.
- [x] 3. Full CPU suite, logged generic smoke and CPU preflight; inspect exact artifacts and freeze hashes. Queue only the next eligible real overfit. MPS unavailable in agent process: provide normal-Terminal command; never silently substitute long CPU training.
- [x] 4. Review diff and update status/data/decisions/log/artifacts with actual outcomes and exact next command. Preserve historical report/evidence/runs. Commit with code when normal-Terminal publication is requested.

## Verification commands
- `/Users/sohail/miniconda3/bin/python3 -m unittest tests.test_serialization -v`
- `/Users/sohail/miniconda3/bin/python3 -m unittest discover -v`
- `/Users/sohail/miniconda3/bin/python3 -m scripts.serialization --config configs/smoke.yaml --member 'Sohail Haresh Gidwani'`
- `/Users/sohail/miniconda3/bin/python3 -m scripts.serialization --config configs/serialization_preflight.yaml --member 'Sohail Haresh Gidwani'`
- `git diff --check`

## Progress
- Initial checkout clean at ab8a0ec46e26554037b5086863b2fd181051c937; source cache present. Agent hardware Apple M4 Pro, PyTorch2.9.1, MPS unavailable. No real model job attempted.

- Implemented and independently reviewed. Review correction before real freeze: smoke validation partition/own namespace, real id_test/v2; v1 discarded after temporary smoke exposure. Calibration labels now preloaded exactly as training.
- Full suite95tests/93pass/2MPSskips44.713s; logged CPU smoke20261116-230743-7607d256 and preflight20261116-230744-1ea1e7a4passed. Only023overfitpending. MPS execution and commit remain Terminal handoffs, not completed work.

-023passed in Sohail Terminal as20261116-232525-283c2789: fixed100updates/augmented50,64/64each at horizon4; both MPS regressions passed. Source/config/cache/trace verification passed with no model execution.024fresh calibration is the sole pending job; pilot remains unset.

-024completed as20261116-233722-e3805877; verified20warmups/500measured updates each. Freeze025at2000updates/arm/check250; estimated cap8-equivalent training239.90606150205713s (actual sampled/evaluation wall unmeasured). Sole pending025; fresh weights, unchanged acceptance rule, no follow-up on autopilot.

-025completed20261116-234225-0c2c9075; execution passed, retrieval gate failed in every acceptance view. Cached verification/analysis20261116-234829-2acfad67passed with zero model execution. Stop; no budget/seed/architecture/halting/OOD continuation. Acceptance consumed. Proposed query-endpoint swap diagnostic remains unimplemented/unqueued.
