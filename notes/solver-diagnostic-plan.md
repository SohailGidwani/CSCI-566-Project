# Solver pilot diagnostic

- Source: `20261021-000948-0b8e5e48`, actual MPS pilot, completed in 242.1748985410086 seconds. Both minimum-ID-CE checkpoints are from step 250; held-out ID accuracy is not reliable evidence of learning.
- Question: did step-2000 models fit the training pool while failing on held-out families, or does training-pool evaluation also fail? Low last-minibatch CE alone does not answer this.
- Keep architecture, tables, data, seed, training recipe and OOD seal unchanged. No extra training or halting job.
- [x] Verify saved run-note/config/source/checkpoint/trace provenance and record selected-checkpoint results.
- [x] Correct progress/output labels to distinguish minibatch loss, validation CE and selected-checkpoint training accuracy; write a failing output regression first.
- [x] Add one queue diagnostic that regenerates exactly the source manifests, checks matching data/model source and checkpoint hashes, then evaluates selected and final checkpoints on training and depths-1–4 validation through loop 16. Do not use pseudo-OOD to choose a remedy.
- [x] Exercise the same evaluator with a bounded CPU smoke source, reject changed/mismatched evidence, run full CPU tests and update notes/status/queue. Leave real evaluation to Sohail's MPS Terminal.

Verification: full CPU suite 31 tests, 30 passed/1 MPS skip (18.465 s). Logged bounded replay run 20261021-002027-3c894db5 passed in 38.439980208 CPU seconds. Real MPS replay completed as 20261024-213605-a0d7347c on 24 October: exact manifest replay verified, zero optimizer updates, strong final training fit with poor held-out ID accuracy. See notes/results.md and the automatic run note. Original pilot metrics remain unchanged.

This is an agent implementation choice within the user's staged diagnosis requirement, not a change to the scientific protocol. Future remedies depend on the diagnostic result; do not pre-commit to more steps, a larger dataset or a different architecture.
