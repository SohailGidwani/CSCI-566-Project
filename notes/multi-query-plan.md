# Matched multi-query retrieval experiment

> Implementation: inline execution with a fresh final review; notes/log is the ledger. User approved the same-graph, different-question experiment on November 17. Numerical and implementation choices below are Sohail's implementation decisions via Codex, not measured results.

## Design

- Question: does requiring different answers for the same graph improve query-conditioned depth-one retrieval? Keep the original 265863-parameter RecurrentTransformer, FP32, width128/heads4/FF512, input injection and shared recurrence; no architecture, halting or OOD changes.
- Alternatives: continue presentation-only augmentation (already tested); enumerate every eligible query (variable supervision and compute); use two checked queries per graph (chosen bounded matched comparison).
- Generate fresh depth-one graph families with the unchanged degree-matched-flow-v3 generator and adapter multi_query_v1. Each pair is the designated query plus the deterministic alternate selected by query_swap.make_cases; endpoints and answers differ, graph tokens match. Independently solve all four tables. Log rejected families, group IDs, label transitions and generator/table identities outside model inputs.
- Real bank: 1200 training,400 selection,400 acceptance families (2400/800/800 query rows). Namespace multi-query-v1; topology-based partitions and unique family IDs. Exclude all groups from the previous serialization acceptance bank, checked against its logged bank hash. Smoke has separate namespace and validation-only acceptance, never the real id_test partition.
- Control single: choose one of the two queries once per family, balanced original/alternate assignment using a seeded permutation independent of labels. Duplicate that query within each training pair. Multi: show both queries. Thus batch32 =16 same graph families in both arms,32 answers and identical graph exposures/update count. The control has half as many distinct supervised queries; this is the intervention, not an extra-compute advantage. Report label distributions and training-selected constant baselines separately.
- Both arms start from identical fresh weights and use the same family-index/horizon schedules. Apply the same fresh entity bijection and edge permutation to both rows of each graph and both arms. Metadata is never encoded. Graph-family grouping includes all query and presentation variants.
- Select earliest minimum cap8 cross-entropy on all800 selection queries; train with sampled horizons1..8. Measure selected and final separately, forced8/16 on selection. Selection supplies tuning only; final checkpoint is descriptive.
- Freeze both selected checkpoints before acceptance. Acceptance has original, entity-renamed and edge-reordered paired views,800 queries each. Save raw per-loop answer/head traces, per-query accuracy, both-correct families and unchanged predictions. The engineering gate is >=360/400 BOTH-correct families in every selected multi view at cap8; not a significance claim or a composition/convergence certificate. Query-independent deterministic answers can get at most one of each different-label pair correct. No acceptance prediction in preflight, overfit or calibration.
- These paired data deliberately condition on differing answers and mix original/alternate structural roles. Findings are specific to this adapter; they do not establish a general failure mechanism or the core structure/compute hypothesis. Before mixed depths, version and audit that expanded query distribution anew.

## Staging and frozen bounds

1. Input-only preflight, CPU smoke and full tests before queueing027.
2. Mechanical overfit: first32 training families,64 presented rows/arm, fixed serialization and horizon4; AdamW LR.003/wd.01/clip1, max1500updates/check50. Single has32 distinct queries repeated; multi64distinct queries. Require64/64 presented answers each. Different early-stop counts are not a comparative learning result. This gate checks the new paired batching; earlier ordinary64-example gate remains separate.
3. Fresh calibration: new matched initialization,20warmups+500measured cap8steps/arm, batch32, LR.0003. Include family sampling, paired augmentation, transfer, loss/backward/update and MPS synchronization. No acceptance or selection predictions.
4. Only after calibration freeze a pilot budget, then queue it separately. Pilot was initially dormant; after verified028, budget is frozen at2000updates/check250 per arm; no automatic continuation, seed sweep or budget extension.
5. Depths7–12 and consumed prior acceptance remain sealed from this experiment. Real compute only Sohail M4 Pro/MPS; CPU smoke works anywhere. No commit or push in this step; existing work remains intact.

## Implementation plan and verification

- [x] Data adapter/tests: src/multi_query.py build_bank/config guards/paired_batch; reuse generator, independent solver, query_swap.make_cases and serialization transforms. Tests assert same graph/different gold, unique paths, disjoint family groups, pair-consistent augmentation, balanced fixed anchors and exact matched graph exposures. Reject malformed/frozen-cache data before model work.
- [x] Training/evidence/tests: reuse model constructor, trace measurement, runtime logger and source hashing; add the minimal paired-family training loop (existing train_steps samples individual rows). Test matched RNG/horizons, selection vs final metadata, paired summaries against hand counts, smoke bounds and real prerequisites. Calibrate and pilot remain evidence-gated.
- [x] Integration: scripts/multi_query.py, queue dispatcher, phase configs and tests/test_multi_query.py; generic configs/smoke.yaml works end to end. Historical model/train/generator files untouched.
- [x] Run targeted tests RED then GREEN, full unittest discovery, logged CPU smoke and input preflight. Review final change before freezing the evidence. Record exact runs and failures.
- [x] Prepare only027 overfit and a normal-Terminal launcher verifying current source/bank/smoke hashes, sole eligible request and hardware. Preserve every run including failures. Stop after027; calibration and pilot inactive.

Review focus: no same-family split leakage or consumed acceptance reuse; both questions see exactly identical graph tokens; control label agrees with duplicated query; actual32-row batch and model gradients on CPU/MPS; stale evidence and large smoke requests fail before model creation.

## Verified implementation outcome

- Data preflight20261117-002313-32d5f418and CPU smoke20261117-002451-d0311ea4completed.114tests/111passed/3MPSskips; targeted11tests/10passed/1MPSskip. Sources frozen before logged evidence.
- Review corrections: calibration history hashes, actual520cap8updates and500finite timing samples/mean now checked; malformed smoke calibration cannot claim cap8. Both regression tests failed before fix and passed afterward.
-027completed as 20261117-004527-d5ac1266: both64/64at horizon4, single100updates/32distinct questions, multi500updates/64distinct questions. Saved inputs/checkpoints/traces/history verified; not a generalization or speed result. 028fresh20+500step calibration is verified; only029pilot is now queued at2000updates/check250 per arm; no commit/push.

## Calibration and pilot freeze · November17

-02820261117-102014-40f260b9: single0.058277229959494435s/update,multi0.060067140476196074s/update;20warmups/500measured each, fresh matched initialization and family schedule. Saved histories/timing arrays/source and note copies verified without model execution.
- Implementation decision:2000updates/check250 each,seed566,sampled1–8; calculated236.688740871s cap8-equivalent training, actual pilot wall unmeasured. Same selection/acceptance criterion; no automatic extension.
- Full suite114tests/111passed/3MPSskips45.342s. Negative-budget test fixture now explicitly creates an unfrozen config; production source unchanged.029launch guard and shell syntax verified; no pilot execution in this turn.

##029outcome · November17

-20261117-110723-60d6b0a7completed; execution gate passed, frozen paired retrieval gate failed. Both selected step1500. Multi selected original acceptance173/800correct,0/400both,393/400unchanged; train0/1200both,1184/1200unchanged. Single original189/800correct,2/400both,392/400unchanged. All three selected multi views fail360/400both criterion.
- Verification checked4checkpoints,20traces,2matched histories and all copied metrics/targets without model execution. Acceptance consumed; no threshold/budget/seed revision. Queue empty. Investigate query-conditioning/optimization before designing another experiment; no new architecture authorized by recording these results.
