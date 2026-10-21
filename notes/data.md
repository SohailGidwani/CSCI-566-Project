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
