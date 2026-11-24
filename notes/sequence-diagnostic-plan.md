# Composition-only diagnostic: frozen preparation and analysis protocol

- Owner: Sohail Haresh Gidwani. Approved auxiliary direction on November 20; implementation choices below made November 21 before predictions. Base commit: 29b9a09a62fea27d76af5c54cb4a511f1f0779bb. Graph pilot 037 remains closed.
- Question: can the existing recurrent Transformer learn the left fold when the ordered relations are supplied, without graph navigation? This changes the task and representation. Success cannot establish graph generalization, learned routing, or an operator-dependent compute effect; failure is limited to the chosen budget.
- Alternatives: more graph training leaves navigation/composition entangled; a new architecture adds another confound. Use the existing atomic RecurrentTransformer unchanged, with the same two frozen S3/Latin tables and paired input sequences. No graph paths or graph examples enter this auxiliary bank.

## Frozen data and input
- Alphabet 0..5. Canonical sequence identity is the ordered tuple, independent of operator. Sort each finite length domain by SHA256 of `sequence-fold-v1:566:<comma-separated sequence>` (tuple tie-break). No answer-dependent filtering or sampling.
- Lengths 1 and 2: all 6 and 36 unique sequences are training lookup examples. They are never reported as unseen-sequence generalization.
- Length 3: first 144 train, next 36 selection, last 36 reserved confirmation. Length 4: first 864 train, next 216 selection, last 216 confirmation. Exact disjointness across those pools, paired across operators. Training unique total 1050; selection 252; confirmation 252.
- Lengths 5 and 6: first 100 hash-ranked sequences each, pseudo-OOD only. No lengths 7–12 are generated or predicted. Confirmation/pseudo-OOD get no predictions during preparation.
- Encoding: original 100-slot input, relation IDs 0..5 in initial slots in order, EOS=6 immediately after the last relation, PAD=7 elsewhere, READ=8 in slot 99. No attention mask, no change to recurrent layer or readout. Length is intentionally visible through EOS/padding; auxiliary input is not a leakage-cleared graph representation. Config nodes/edges fields retain loader compatibility only; no 24-node graph is generated.
- Targets checked both by existing fold and an independent recursive left-fold implementation. Manifest includes pool, sequence, length, group hash and both labels. No metadata is passed to the model.
- For later training/calibration, repeat each length's training domain to 864 rows: 3456 presentations, 1050 unique strings, equal weight per length. Repeats never cross splits. Log both counts. Selection macro-average CE across lengths 3/4 will be required; no training lookup examples in selection.
- CPU smoke uses only a bounded subset of the frozen TRAINING pool, at most 256 examples, width 32, at most 32 overfit updates and 32 measured calibration updates plus one warmup. Deliberate training-only overlap; no selection, confirmation or pseudo-OOD inference and no smoke weights reused.

## Preparation now; no pilot budget yet
- CPU preflight generates/checks bank and manifest only. CPU smoke exercises both operators, checkpoint/trace logger and timing; no scientific learning conclusion.
- Queue 038: verified Sohail M4 Pro/MPS only, FP32, width128/heads4/FF512, dropout0, batch32, shared layer/input injection/no recurrence index. Fresh identical initialization for each operator and phase, seed566.
- Overfit 64 UNIQUE train examples: 6 length1, 18 length2, 20 length3, 20 length4. Horizon4, AdamW LR.003/weight decay.01/clip1, check50, maximum1500 updates. Both must achieve64/64; otherwise fail and do not calibrate either operator.
- Then discard those weights: fresh20 warmups +500 measured cap8 updates/operator, LR.0003, matched balanced training pool and sampling. Synchronize MPS around timing; record transfer/forward/backward/optimizer time, exclude generation/validation/logging. No held-out predictions. This measured timing determines one later pilot budget.
- Preserve original numerical helpers; add only new module/CLI/configs/tests and queue dispatch. Evidence checks bind current numerical sources, archived sources, exact inputs/configs/checkpoint/trace hashes and successful CPU smoke. No automatic pilot, halting, OOD, commit or push.

## Later pilot/stop rule (separate activation)
- One bounded matched sampled-horizon1–8 pilot with fixed updates/check interval chosen after calibration, same initialization and example/horizon schedules. Select earliest minimum macro CE on selection lengths3/4 at cap8; preserve selected/final checkpoints and raw head outputs through16.
- Candidate gate: selected accuracy >=90% separately at lengths3 and4 for BOTH operators. This is a pragmatic auxiliary continuation threshold, not a significance test. If false, close this diagnostic without budget extensions/sweeps.
- If true, freeze one zero-update confirmation on reserved36/216 sequences, same per-length threshold; confirmation cannot tune. Training lookup accuracy and lengths5/6 are separate descriptive results. No claim of statistical independence across repeated presentations or operator pairs. Any replication/controls require a separately recorded bounded decision.
- Development cutoff November21 evening; November22 validation/evidence freeze. Graph learned halting and OOD7–12 remain blocked regardless of auxiliary result.

## Implementation checklist
- [x] Tests: unique paired splits/independent labels/round-trip encoding; reject altered bank/length7/real-via-smoke; queue CPU smoke, failed overfit blocks calibration, fresh identical initialization; stale/corrupt evidence; MPS finite gradients (skip without MPS).
- [x] Implement `src/sequence_diagnostic.py`: `validate_config`, `encode_sequence`, `decode_sequence`, `build_bank`, `validate_bank`, `training_inputs`, `overfit_inputs`, `verify_evidence`, `preparation_inputs`, `run_sequence`; reuse runtime, train_steps, build_model, measure, calibrate_arm.
- [x] Add CLI `scripts/sequence_diagnostic.py`, frozen preflight/prepare configs and queue task `sequence_diagnostic`. Real pilot phase must be rejected.
- [x] Full CPU suite plus one fresh review; logged CPU preflight/smoke; freeze hashes and prepare only038 normal-Terminal launcher. Record commands/results/status; no scientific results invented.

## Observed outcome: preparation stopped November21
- Request038failed on S3overfit at1500updates,14/64correct; Latin and both calibrations never ran. Source [20261121-195422-885e9313](runs/20261121-195422-885e9313.md). CPU/MPSfinite-gradient tests passing did not predict learning.
- Cached verification [20261121-195703-a69d6748](runs/20261121-195703-a69d6748.md) found inputs/labels/identity/history/finite traces consistent; two-class prediction concentration and length1lookupfailure. No exclusive cause established. Retaining100slots leaves94–97unmaskedPADpositions; a possible confound of this auxiliary design, not proof of an implementation defect.
- Preparation gate not met: no pilot budget/request, no automaticretry/continuation, no calibration. Queue empty; request preserved in failed/. Keep all original artifacts. Follow prior timebox: freeze evidence for clinic; any new encoding/optimization comparison needs an explicit separate bounded decision and fresh mechanical gates.
