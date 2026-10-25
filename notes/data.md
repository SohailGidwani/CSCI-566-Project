# Data provenance

- Authoritative tables: `csci566_adaptive_thinking_v3.html`, embedded `project-spec`, version 3.0. Extracted unchanged to `configs/project_spec_v3.json`.
- No OOD manifest generated. Operator validation, generator hashes, and actual audit outcomes will be appended after verification.

## Verified operator arrays · 2026-10-20
- Hash convention: SHA256 of compact JSON array, no whitespace. Arrays live in `src/data/operators.py`, exact match to embedded JSON tested.
- `parallel`: `9320a6d547203efde64f00463214d8607ceb06c73c84642a85d22913702e89df`; properties `{'latin': True, 'associativity_failures': 0, 'reversal_failures': 18}`.
- `sequential`: `ecfe4a4f1bf3db30694252c1d21a8eed31981f4686c55e64dae0f137f23aad83`; properties `{'latin': True, 'associativity_failures': 169, 'reversal_failures': 26}`.
- `add`: `91735a729e706851edee39d87499e9b6cbe3313d3ff9ce274f1f5e4531cd0541`; properties `{'latin': True, 'associativity_failures': 0, 'reversal_failures': 0}`.
- `sub`: `2a245aa35b59b0b2abd0a380401dee31a68114c35999f8e6153a4a1b9ee257b6`; properties `{'latin': True, 'associativity_failures': 144, 'reversal_failures': 24}`.
- Generator `random-dag-query-v1`: sample 32 edges from an ordered 24-node DAG; choose a unique query path of the requested ID depth. Reject wrong partitions/no query, record counts. Random labels, entity renaming, edge order; all four conditions paired.
- Group hash: 24 rounds of directed color refinement, ignoring query, relation labels and entity names. Conservatively merges any indistinguishable nonisomorphic graphs, so collisions can reduce sample diversity but cannot split isomorphic families. Split by hash bucket, before augmentation/condition labels. RNG namespaces disjoint by split.
- Decision (Codex implementation judgment for Sohail): sample topology before query rather than planting a depth-dependent chain, to reduce recognizable distractor blocks. Alternative: planted-path rejection. Audit, not this design choice, determines leakage gate.

## Failed audit · 20261020-224439-a2185456
- `random-dag-query-v1`: both depth classifiers flagged; [full run note](runs/20261020-224439-a2185456.md). Oracle positive control detected the leak. Bag-of-token answer controls not significant at this sample size.
- Acceptance 0.028770079117717572; rejects {'no_query_at_depth': 73862, 'wrong_partition': 7158}. Diagnose depth-conditioned query sampling and query degrees before serious training. OOD untouched.

## Current generator: `degree-matched-flow-v3` · pilot ID audit passed
- Frozen degree seed SHA256 (compact sorted-key JSON): `156bf5ec7fb18d41847119a8bb05eb86cbde50c899e2520d29378322540fc821`. Exact seed edges in `src/data/generator.py`; query degrees fixed to (0,2,2,0), global joint degree sequence fixed. All accepted paths independently solved.
- [Audit 20261020-225621-3532d846](runs/20261020-225621-3532d846.md): 1,200 training and 1,200 held-out families, depths 1–6 balanced, no split overlap; unchanged classifiers/features/gate/bootstrap/permutation counts.
- forest: accuracy 0.1525, bootstrap 95% [0.13164583333333332, 0.17333333333333334], refitted permutation p 0.92; shuffled-label control 0.17166666666666666.
- logistic: accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], refitted permutation p 0.5; shuffled-label control 0.17916666666666667.
- Oracle count positive control: 1.0. Bag-answer and answer-as-depth controls did not flag significance at this sample size; complete values in run note.
- Accepted 2400/169344 attempts, acceptance 0.01417233560090703; rejections {'degree_completion_failed': 0, 'no_query_at_depth': 160087, 'wrong_partition': 6857}. Low acceptance is a performance limit to review before large datasets.
- Limit: degree-constrained, insertion-order-dependent graph ensemble; no uniform-sampling claim, no proof of absence of leakage. OOD depths not generated.
- Earlier v2 audit `20261020-225241-d7595b21` failed during generation at the 10,000-attempt limit; no classifier metrics exist. Failure retained, sampler replaced rather than raising limit.

## Current-source audit repeat · 2026-10-21
- [20261020-235958-61207493](runs/20261020-235958-61207493.md), started before midnight, completed after midnight: unchanged degree-matched-flow-v3, seed, tables, samples, thresholds and counts. Repeated because the original audit snapshot predates final smoke-resolution/device guard fixes; no new data version or tuning.
- Gate passed (`screened`). Logistic accuracy 0.16583333333333333, bootstrap [0.1475,0.18916666666666668], permutation p=0.5; forest 0.1525, bootstrap [0.13164583333333332,0.17333333333333334], p=0.92; oracle 1.0. Same measured statistics as earlier; not independent replication.
- Accepted 2400/169344 attempts, acceptance 0.01417233560090703. Source hash `709c2955017c3457e04ae16afadae1b6a3a9e84ae557919d565590bbd5fceda6`. Current solver/audit/data fingerprints now satisfy the pilot prerequisite. Restricted-ensemble and shallow-screening limits remain; OOD stays sealed.

## Generator speed-up, same data · 2026-10-22 (branch manaswi/generator-speedup, PR pending)
- Unchanged `degree-matched-flow-v3` data; implementation-only change to `_degree_completion` (direct residual network + `preflow_push`). See [decisions](decisions.md).
- Equality evidence on NetworkX 3.7 / Python 3.12.10: scratch fingerprint over 1,800 raw builds (300 per depth 1–6) plus `make_dataset(60, 1–6)` for train/validation/id_test × seeds 566 and 7 → identical to main (`builder=2142101d0de13b8e`, `all=867cfebf087b2be7`). New tests compare 1,200 raw builds and 36 fixed-seed `generate` calls (depths 1–6 × 3 splits × seeds 566/7) against the old builder: visible inputs, all four answers, group IDs, split assignments and full records identical.
- Speed (same scratch batch, 1,080 puzzles): 67.6–69.0 s before, 55.0 s after (~1.2–1.3×). Acceptance unchanged (~1 in 10 raw builds has a unique 0→23 route); alternate routes remain the dominant cost. No audit rerun needed for data equality, but source-hash-gated prerequisites must be refreshed after merge.

## Post-merge audit and environment replay · 2026-10-24
- Fresh full audit [20261024-223415-34ca3a84](runs/20261024-223415-34ca3a84.md), configs/audit.yaml, seed 566, generator `degree-matched-flow-v3`, generator source SHA256 `d338999c74ad88224645f69519a72fba67dec62b37fee8f6d60878de597b700a`. All four tables unchanged. 1200 train and 1200 held-out ID families; no family overlap, labels/invariance passed. Logistic/forest accuracy both 0.16916666666666666, p 0.38; oracle 1.0; pre-registered gate passed. Intervals and limitations are in results.md/run note.
- Generation: accepted 2400 of 167828 attempts, acceptance 0.014300355125485616; no_query_at_depth 158467, wrong_partition 6961, degree_completion_failed 0. Actual CPU wall 177.01141408307012 seconds. Shallow screening still cannot establish absence of structural shortcuts.
- This run used Python 3.13.9, NetworkX 3.5 and scikit-learn 1.7.2. Earlier full audit 20261020-235958-61207493 used Python 3.9.6, NetworkX 3.2.1 and scikit-learn 1.6.1. Config/seed agree, but 722 of 2400 manifest example IDs differ. Do not label this an exact same-sample repeat or interpret timing differences as a controlled speed-up measurement.
- Read-only spot replay of three differing cases (depths 6, 2, 1): old and optimized builders produced identical complete records within each installed environment. Python 3.9.6/NetworkX 3.2.1 matched the older manifest IDs; Python 3.13.9/NetworkX 3.5 matched the new IDs. This demonstrates an environment-dependent replay difference in those cases, not a separation of Python versus NetworkX effects. The same-output optimization tests apply within an environment; frozen manifests and environment capture remain necessary. No sample repair, table change, threshold change or OOD access.
