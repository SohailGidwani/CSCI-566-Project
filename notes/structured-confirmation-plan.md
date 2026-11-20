# Structured retrieval confirmation

Authorized next stage of the bounded structured-recovery plan after033candidate gate passed. This is zero-update depth-one confirmation, not composition or OOD evaluation. November21recovery cutoff remains.

- Candidate frozen: selected checkpoint from20261118-202943-68fbf2ce, chosen by original selectioncap8CE before any new confirmation inputs. No final-checkpoint alternative, training, calibration, threshold tuning or seed search.
- Input preflight generates400new graph families/800different-answer queries in namespace structured-confirmation-v1, seed566, grouped id_test partition. Use unchanged generator and the existing alternate-query adapter. Exclude every group in the verified serialization preflight20261116-230744-1ea1e7a4and multi-query preflight20261117-002313-32d5f418manifests (includes consumed acceptance plus source train/selection groups). Read group IDs for exclusion only; never use old acceptance predictions as tuning evidence.
- Independently verify unique direct path and labels under all four operator tables; identical graph per query pair, both endpoints and answers differ. Freeze original,renamed,reordered token views, source checkpoint hash, exclusion manifest hashes, group IDs, generator/table identities before inference. Labels and metadata stay outside model inputs. No gold labels influence sampling except requiring the preregistered different-answer query pair.
- CPU smoke uses a separate smoke-structured-confirmation-v1namespace and validation partition, small generated bank and explicitly untrained width32fixture; never loads real candidate weights or id_testbank. All modules run through configs/smoke.yaml. Real evaluation only on SohailM4Pro/MPS,FP32,batch32.
- Evaluate only the frozen selected checkpoint at cap8 on all3views. Gate: at least360/400families both correct in EVERY view; no pooling across views, no cap16rescue. Log row counts, both-correct/unchanged counts, raw outputs and head logits, input/checkpoint hashes and before/after parameter hash. No optimizer exists in the confirmation path.
- Stop after one evaluation; confirmation is consumed regardless of success. Success permits a separate mixed-depth representation/leakage audit and fixed-loop composition plan, not automatic training or halting/OOD. Failure ends recovery expansion under the existing cutoff.
- Implementation: new src/structured_confirmation.py,scripts/structured_confirmation.py,tests/test_structured_confirmation.py, configs/structured_confirmation_{preflight,evaluate}.yaml and queue dispatch. Reuse model builder, generator/query adapter, measure_pairs, sourcehashes and logger. Preserve original033code/records; only reviewed queue dispatch difference admitted for historical source.
- Tests first: source/manifest/candidate validation, disjoint pair generation, saved-bank/view tamper rejection, zero-update checkpoint identity, full queued CPU smoke, real hardware/shape guards, 90%paired-per-view gate. Fresh review, full suite, logged CPU smoke and input-only preflight before queue034evaluation.

- Review correction: atomically claim checkpoint/bank in queue/confirmation-claims before model construction; retain claim on failures/interruptions. A repeated CLI attempt must fail before building a model. Regression observed red then green. No other important review issue.

## Prepared handoff
- Full suite148tests/143passed/5MPS-only skips54.319s; eight targeted tests passed1.063s. Fresh review retry finding fixed with regression.
- Logged input-only preflight20261118-204200-daf824ac and untrained CPU smoke20261118-204241-aaa0aafc; fixed033candidate/fresh bank/exclusion hashes, three finite fixture traces and metric/note copies verified without inference. Only034queued; guarded launcher prepared. Real confirmation remains unrun.

## Actual034 outcome (verified November19)
-20261118-210158-b3642ee4:400/400pairs and800/800answers in every view,cap8,zero updates,unchanged weights; fresh gate passed. All raw/source/input/claim/metric identities verified. Bank now consumed. Proceed only to the separate structured representation audit before composition planning.
