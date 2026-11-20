# Structured-edge recovery implementation plan

> For agentic workers: use superpowers:executing-plans for native implementation; test first and obtain a fresh review before queueing.

Goal: one substantive representation recovery, bounded by November21evening, with final deliverable preparation proceeding regardless of outcome.

Architecture: retain external100atomic tokens but encode32edge records plus one query record. Use explicit source/target roles, learned entity identities and relation embeddings, plus visible endpoint/query equality features. One globally connected shared Transformer layer per loop, original input injection, final query-state readout, no edge position or recurrence-index embedding. No path traversal mask, gold path, depth, distractor count or answer supplied.

Tech stack: existing PyTorch/Python/YAML/Run logger; no dependency additions.

Spec/authorization: Sohail approved the November18schedule-aware recommendation with “Okay let's work on what you recommend.” Details below are implementation choices via Codex, not claims of prior user specification. Original031branch remains closed. This is a new declared representation experiment, not a continuation of031.

## Design decisions and interpretation
- Edge vector: W_source E(source)+W_target E(target)+R(relation)+W_match[edge_source=query_source,edge_source=query_target,edge_target=query_source,edge_target=query_target]. Query vector: W_source E(query_source)+W_target E(query_target)+learned query-type vector. Same entity embedding shared across roles. No joint queried-edge indicator, hard attention mask or deterministic relation lookup in prediction.
- Fresh design review approved the four separate visible flags; their aligned conjunction identifies the queried edge at depth one. These equality bits explicitly supply query binding available from visible inputs. They make depth-one retrieval easier by design; success cannot be attributed solely to learned binding or treated as novel algorithmic reasoning. The model must still learn to use features, and longer-path composition remains untested. All edges remain present and attention remains global, so loop count is not forced to follow graph distance.
- Edge order invariance follows from absence of edge positions plus query readout; verify numerically. Entity renaming is NOT guaranteed invariant because identities are learned; assess it on selection and fresh confirmation.
- Alternative: remove equality features and rely on identity embeddings alone (risks repeating failed binding); local message-passing mask (would impose a propagation constraint on the compute study). Choose global structured representation with explicit visible binding and report that change openly.
- Single model, not another two-arm head comparison. Historical atomic-model failures remain separate references; do not claim parameter-matched causal improvement. Future S3/Latin conditions must use identical architecture, cases, budgets and operator-independent inputs.
- Reuse only029training/selection input traces; no consumed acceptance input. Fresh confirmation is generated/frozen only after the selection candidate is fixed, with prior used groups excluded. No OOD7–12.
- Preparatory job:64distinct questions/32families, horizon4, max1500updates/check50/LR.003; stop if not64/64. Then discard weights/optimizer and run20warmups+500measured cap8steps/batch32/LR.0003 from fresh seed566 initialization. Stop before pilot budget. Both phases log separately within one run.
- After measured calibration, choose one pilot budget, train sampled1–8, select earliest minimum original selection cap8CE; report selected/final with original/renamed/reordered selection and training paired metrics. Preserve raw head outputs through16. Require90%both-correct training and each selection view, then separately confirm on fresh data. No threshold relaxation, automatic second seed, extension or new architecture after failure. No real pilot currently implemented/queued by this preparation milestone.
- Calendar: hard recovery cutoff November21evening; if no confirmed candidate, finish evidence/report/poster and take scope to November23clinic. Poster claim freezeNovember25, artworkNovember27, rehearsalNovember28–29, posterNovember30; report/contribution statementDecember1–5, submission targetDecember6ahead ofDecember7deadline. Halting remains conditional on reliable mixed-depth solver and full prescribed warm-start/proxy checks; CLRS deferred.

## Implementation and checks
- [x] Model: new src/models/structured.py, tests/test_structured.py. Strict token grammar, exact visible equality features, all shared recurrence calls, finite gradients, edge reorder invariance, changed-query response, CPU/MPS compatibility; no historical model edit.
- [x] Runner: new src/structured.py,scripts/structured.py; queue task structured; configs/structured_preflight.yaml,structured_prepare.yaml. Reuse readout input-only helpers, paired optimizer and trace evaluator. Separate experiment identity/source/config gates; no mutation of prior records. Smoke uses configs/smoke.yaml; real phases MPS only. Tests cover actual queued CPU smoke, input tamper/boundaries, failed overfit stops before calibration and calibration reset/counts.
- [x] Preflight/smoke: logged input-only bank validation and bounded CPU smoke, full CPU suite, fresh code review; inspect artifacts/metric copies without inference. Do not reuse old calibration as certification of changed model.
- [x] Queue only032preparation after evidence passes; guarded normal-Terminal launcher. No commit/push or later job. Update notes/log,status,results,data,artifacts and prepare evidence-backed final report outline in parallel with recovery.

Review focus: equality features must not use labels/path metadata; preserve edge incidence beyond flags; fresh calibration weights/optimizer; no smoke escape to real phases; source hashes/configs/ignored nested artifacts must identify the new model correctly.

## Prepared evidence and handoff
- Full suite134tests/129passed/5MPSskips54.827s; targeted10tests/9passed/1skip2.719s. Fresh review found no blocker; duplicated flag expression retained as a minor maintenance risk.
- Logged input preflight20261118-192946-5e36dece and CPU smoke20261118-193014-c293ef5e passed. Read-only verification checked source/input/label hashes, two checkpoints/eight finite traces and metric copies. Only032queued; launcher syntax/hash checks passed. RealMPSpreparation and learning remain untested.
- Final report/poster evidence outline started in final-evidence-outline.md. Existing submitted report untouched; no final output or publication claim.

## Verified032 and activated pilot design
-03220261118-193548-0452b5ec passed:286215parameters,64/64at50updates/horizon4; fresh20warmups+500measured cap8steps at0.04897628033079673seconds/update. No held-out predictions; supplied binding remains explicit.
- Freeze one2000-update/check250/seed566pilot, sampled1–8, fresh weights, original optimizer and same1200train/400selection paired families. Cap8-equivalent training estimate97.95256066159345seconds; measured total pilot/evaluation wall unknown. No extension or alternate seed after observing results.
- New src/structured_pilot.py and scripts/structured_pilot.py reuse the exact calibrated model, run_phase and paired optimizer. Original src/structured.py remains unchanged; only queue routing changes. Historical prerequisites verify every archived source byte and all current numerical sources, admitting only the pinned old dispatcher55b5d49d4ae664950fbc00d8f5309dda2cf81bc50f18406785a5c398d6149659. A fresh pilot CPU smoke certifies the new orchestration/dispatch. No retrospective alteration of032evidence or recalibration needed for unchanged numerical code.
- Selected checkpoint: earliest minimum original selectioncap8CE. Evaluate selected/final separately, trainingcap8 and selection originalcap8/16 plus reordered/renamedcap8. Training-selected constant baseline logged. Selected training and each selection view must reach90%both-correct families; smoke cannot clear gate. Fresh confirmation remains separately gated and unimplemented here.
- Tests first for budget/hardware/smoke boundaries, queued CPU evaluation, candidate threshold, calibration history/timing tampering and stop-before-model stale evidence. Fresh review; logged CPU smoke; full suite; verify032and smoke raw artifacts; queue only033after checks. No actual real pilot during preparation.

## 033 prepared handoff
- Full suite140tests/135passed/5MPSskips50.232s; six targetedpilot tests passed1.074s. Reviewed configuration-semantics correction has an observed red→green regression. No numerical model/training changes after032.
- Logged new pilot-entry CPU smoke20261118-202452-1d780e85, two checkpoints/eight traces/history and metric copies verified without inference. Actual032preparation/source/request/config/raw evidence also reverified. Only033queued; launcher `/private/tmp/csci566-start-structured-pilot.sh` static/hash/report-format checks passed. Real033not run.

## 033 actual result and next gate
-03320261118-202943-68fbf2ce passed the frozen selection gate; selected=final step2000, all1200training and400selection pairs correct in each view. Raw source/checkpoint/trace/history/metric verification passed. Previous “unrun” entries describe historical handoffs.
- Proceed only to separately frozen [fresh confirmation](structured-confirmation-plan.md); supplied binding remains explicit and composition remains untested.
