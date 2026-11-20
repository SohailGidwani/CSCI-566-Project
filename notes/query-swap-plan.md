# Query-endpoint swap diagnostic

Authorized by Sohail's request to change only query endpoints after025failed retrieval. Implementation uses existing PyTorch model/logger/queue and independent solver; no new dependency, training, acceptance tuning or OOD.

## Frozen design
- Source025selected fixed/augmented checkpoints; all1200training and400selection source inputs. No final checkpoints or consumed acceptance inputs are evaluated.
- For each valid depth-one source case, enumerate existing edges whose source AND target differ from the original query and whose relation differs from the original answer. Retain only queries with exactly one source-target path of length1, checked independently for all four tables.
- Choose one eligible query uniformly with a per-case seed derived from seed566, namespace `query-endpoints-v1`, and original visible-input identity. Sort candidates by endpoint IDs before choosing. Selection uses no model outputs. Exclude cases without candidates; report counts, candidate counts and target-transition distribution. No minimum coverage chosen after predictions.
- Only token slots97/98 may differ; all96edge tokens plus query/readout markers identical. Original/new gold labels must differ. Both arms use exactly the same frozen cases and order.
- CPU input preflight freezes case manifest/cache/checkpoint IDs/source input trace hashes before real inference. Bounded CPU smoke uses explicitly untrained tiny fixtures generated from configs/smoke.yaml, not any real checkpoints.
- Real probe: MPS, FP32, batch32, cap8, zero optimizer steps. Replay original full training/selection inputs at original batch size; require identical cached argmax predictions and maximum absolute logit difference<=0.0001 before interpreting query swaps. Fail/log disagreement; no silent fallback or tolerance change.
- Save eligible original/swapped logits and raw head outputs, inputs/targets/source indices, checkpoint hashes and manifest identity. Log original/swapped accuracy, prediction agreement, both-correct pairs, originally-correct answers retained now-wrong, probability total variation and query-blind plurality baseline. An unchanged output cannot be correct for both changed labels.
- Engineering execution checks only, no newly invented learning threshold. Interpret as post-hoc query-response diagnostic; cannot establish exclusive cause or convergence. No automatic training/architecture remedy.

## Implementation and checks
- [x] `src/query_swap.py`: candidate construction, summaries, source integrity, frozen preflight, zero-update inference and bounded smoke; tests for only-query edits, ambiguity/same-answer rejection, empty eligibility, exact metric counts, tampering/ownership and queue output.
- [x] `scripts/query_swap.py`, queue task dispatch, preflight/probe configs; preserve prior run bytes. Source025archive hashes remain checked; adding queue dispatch is permitted while model/encoder/solver source identity must match. Do not relax old training gates or rewrite025source files.
- [x] CPU suite and logged smoke/preflight, source-bound real probe request026only. No MPS here if process still unavailable; guarded Terminal helper.
- [x] Notes/data/results/status/artifacts updated with actual checks and exact next action. Commit code/evidence/notes together when publication requested; Git metadata is read-only in agent sandbox.

## Scope and alternatives
A new trained model or more025steps would confound this question. Label-edit results already exist; swapping queries holds the entire graph/label histogram fixed. Requiring both endpoint IDs to change is an implementation choice to make the intervention unambiguous; report eligible-case coverage instead of replacing ineligible cases.

- Limitation: changing query nodes can change structural roles relative to the original generator. Even a failed response cannot establish exclusive query neglect; report as a controlled input intervention, not an in-distribution generalization benchmark.

- Implementation/review/full suite complete. Logged CPU smoke/preflight passed;026ready. Actual MPS inference and commit/publication remain pending Terminal actions.

-026completed20261117-000350-f55e8602: exact original replay, unchanged weights,204forward batches/0updates. Selection predictions unchanged395/400augmented and391/400fixed; neither model correct on both questions for any selection pair. Recorded weak intervention response with query-role-shift caveat; no follow-up queued.
