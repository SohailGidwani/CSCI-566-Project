# Structured representation audit plan

> For agentic workers: use superpowers:executing-plans, tests first and one fresh review. No commit/push in this session.

Goal: finish the authorized post-confirmation representation audit before mixed-depth composition training. Source design: structured-recovery-plan.md and structured-confirmation-plan.md. Confirmed depth-one retrieval alone does not clear composition.

## Design and choices (Sohail via Codex, November 19)
- Reuse existing CPU generator, independent solver, classifier_report, Run logger and audit queue task. Add one focused src/structured_audit.py; route audit configs with representation=structured from src.audit.run_audit. Original numerical model/training/queue code stays unchanged.
- Alternative of rerunning only old token-count audit misses the newly exposed endpoint matches. Alternative of auditing learned embeddings mixes training effects into an input-only screen. Chosen features are deterministic visible representation summaries, without model weights: entity role counts, query-ID one-hots, degree histograms/query degrees, relation counts, endpoint-flag pattern histogram and flag-pattern/relation contingency.
- Four supplied equality flags make a direct queried edge visible. Under the unique-path contract its presence is exactly depth one; this is task structure, not hidden metadata. Report this explicitly. Never claim depth is unobservable. A full 1–6 screen must retain any detected signal; do not remove it from reported results.
- Additionally preregister a separate 2–6 screen, where direct-edge presence is identically absent. This asks whether other shallow cues distinguish multi-edge path lengths. It does NOT erase a failed full-depth screen or certify absence of cues. No training authorization follows automatically from either screen; next composition protocol must address both.
- Real audit: seed566, namespace structured-audit-v1,1200train/1200validation families, balanced depths1–6, disjoint grouped partitions, one query per family, unchanged paired S3/Latin/add/sub inputs and independently checked golds. No confirmation inputs or depth7–12. Model-facing code accepts visible graphs only; depth labels used solely as audit targets.
- Logistic and forest on each domain (four tests): 99 refitted-label permutations,1000family bootstrap samples, Bonferroni p<=0.0125 across all four and lower95%bootstrap bound above domain chance (1/6 or1/5). Controls: actual 32-k distractor count as oracle positive control, kept outside features; direct-edge presence measured as a declared structural indicator. Do not infer an exact loop requirement.
- Generic configs/smoke.yaml:60families/split,19permutations/200bootstrap maximum; cannot clear a training gate. Real audit CPU-light, permitted here; request035 via existing YAML queue. Results saved even if shallow depth cues detected. Execution success is separate from scientific screening results; training_authorized remains false.

## Implementation and verification
- [x] Tests first: feature purity/order invariance/exact flag histogram; direct-edge indicator equals k==1 on valid examples; configuration guards; four-test threshold and insufficient-resolution handling; actual queued CPU smoke with manifests/run note and no solver checkpoint access.
- [x] Implement src/structured_audit.py and minimal audit dispatcher branch; config structured_audit.yaml. Preserve existing audit behavior; no old record changes.
- [x] Fresh review, targeted/full CPU tests, then one logged smoke and request035 full CPU audit. Record all outcomes, including failed screens; no recurrent model or OOD execution.
- [x] Verify manifests, control counts, statistical gate calculations and note copies; update status/results/data/decisions/final outline. Design one bounded matched-operator composition pilot only after inspecting the audit.

## Actual outcome
-03520261119-121842-6ff8f7dd completed/verified. Full1–6 screen failed; conditional2–6 screen passed. Direct-edge control2400/2400, oracle1.0. All outcomes retained in results/data/status. Execution success does not clear an all-depth training gate.
- Fresh review found no blocker; deferred minor boundary-test redundancy recorded in log. Full suite152tests/147passed/5MPS-only skips55.874s. Next composition design is proposed in structured-composition-plan.md; no training queued.
