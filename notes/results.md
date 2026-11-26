# Measured results

Numbers below are copied from logged runs, with pilot/final and split labels. Failed gates are retained. No OOD results.

## Pilot · ID · failed nuisance gate
- [Audit 20261020-224439-a2185456](runs/20261020-224439-a2185456.md): logistic depth accuracy 0.265, bootstrap 95% [0.23916666666666667, 0.29083333333333333], permutation p 0.01; forest 0.2733333333333333, interval [0.24833333333333332, 0.2975], p 0.01. Oracle count positive-control accuracy 1.0. Serious training blocked.

## Pilot · ID · repaired generator audit
- [Audit 20261020-225621-3532d846](runs/20261020-225621-3532d846.md): logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], permutation p 0.5; forest 0.1525, interval [0.13164583333333332, 0.17333333333333334], p 0.92. Oracle accuracy 1.0. Shallow nuisance screening gate passed; no no-leakage guarantee.
- [Current-source repeat 20261020-235958-61207493](runs/20261020-235958-61207493.md): logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], permutation p 0.5; forest 0.1525, interval [0.13164583333333332, 0.17333333333333334], p 0.92. Oracle accuracy 1.0; gate passed. Wall time 320.874201125 seconds, CPU. Unchanged samples/seed/thresholds; repeated for current implementation provenance, not independent statistical replication.
- [Post-merge audit 20261024-223415-34ca3a84](runs/20261024-223415-34ca3a84.md): logistic depth accuracy 0.16916666666666666, bootstrap 95% [0.14833333333333334, 0.19], permutation p 0.38; forest accuracy 0.16916666666666666, bootstrap [0.1483125, 0.19], p 0.38. Oracle accuracy 1.0, label/invariance gate true, leakage gate passed. CPU wall 177.01141408307012 seconds, process peak RSS 500.921875 MB. The Python/NetworkX environment and some manifest examples differ from the earlier audit; this is not a controlled timing comparison or an exact same-sample repeat. See notes/data.md.

## Pilot · ID · compute calibration only
- [Calibration 20261020-225029-c0549fb9](runs/20261020-225029-c0549fb9.md): 500 measured steps after 20 warm-up, width 128, batch 32, cap 8, CPU FP32. Seconds/step 0.15515917483000022; p50 0.15345335449999986, p95 0.17173895835000047; examples/s 206.23981814198692; process peak RSS 616.953125 MB. 265863 parameters. Repeated preloaded v1 batch; no MPS timing or learning claim.
- [MPS calibration 20261020-234554-3b19a205](runs/20261020-234554-3b19a205.md): 500 measured steps after 20 warm-up, width 128, batch 32, cap 8, MPS FP32. Seconds/step 0.056081330488203095; p50 0.05587085400475189, p95 0.05883951039868407; examples/s 570.5998720328383; process peak RSS 451.34375 MB. 265863 parameters. Repeated preloaded batch, synchronized before/after every timed step. Peak accelerator memory unavailable. Python/PyTorch differ from the CPU run; this is not a controlled backend speed comparison or learning result.

## Pilot · ID training set · tiny memorization (original v1 data; superseded by repaired-data check)
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), sequential: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.

## Pilot · ID training set · tiny memorization (current v3 data)
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), sequential: training accuracy 1.0, optimizer steps 150, parameters 20391. Memorization only; see run note for validation forced curves.
- [Post-merge interrupted attempt 20261024-224352-8db316a6](runs/20261024-224352-8db316a6.md): status killed, MPS selected, wall 3.5329624579753727 seconds. KeyboardInterrupt occurred during validation-data generation before model training; metrics.json is empty. Sohail confirmed an accidental interruption. No accuracy or failed learning-gate result is available. Preserved; identical-config retry is request 014.
- [Post-merge retry 20261024-225005-6b4b2551](runs/20261024-225005-6b4b2551.md): both core conditions reached training accuracy 1.0 at 100 steps, with 20391 parameters each; both overfit gates and overall gate passed. MPS FP32, wall 17.892790458048694 seconds, process peak RSS 428.640625 MB. Memorization of the 64-example pool only; it does not resolve the larger pilot's held-out generalization gap.

## Pilot · ID · integration timing
- [Repaired-data smoke 20261020-230230-21f09481](runs/20261020-230230-21f09481.md): complete end-to-end wall time 30.831707791 seconds on CPU; includes generation, both core models and forced-loop validation.
- [MPS smoke 20261020-234525-4cb9a268](runs/20261020-234525-4cb9a268.md): complete end-to-end wall time 23.83728112501558 seconds on MPS; both core conditions, 24 steps each, 20391 parameters. Execution check only.
- [CPU pilot-path smoke 20261020-235545-5212507a](runs/20261020-235545-5212507a.md): complete end-to-end wall time 39.483332625 seconds on CPU; best/final checkpoints and raw forced-loop traces. Uses configs/smoke.yaml, not the real depths-1–4 solver budget; execution check only.
- [Post-merge MPS smoke 20261024-224357-26dc42f1](runs/20261024-224357-26dc42f1.md): wall 17.48071058304049 seconds, process peak RSS 430.6875 MB, 24 steps per core condition, 20391 parameters, gate_passed=true. Backend/execution check only; no solver-learning claim.

## Pilot · ID · first non-halting solver screen (learning gate not cleared)
- [20261021-000948-0b8e5e48](runs/20261021-000948-0b8e5e48.md): MPS FP32, 2000 steps per condition, 265863 parameters; complete wall time 242.1748985410086 seconds, process peak RSS 533.109375 MB. Execution passed; convergence_established=false.
- S3: selected step 250 by minimum ID cap-8 validation CE 1.9152034521102905. Selected-checkpoint training cap-8 accuracy 0.2991666793823242; ID (400 examples) cap-8 accuracy 0.1550000011920929, cap-16 0.15000000596046448. Step-2000 ID validation CE 4.499484062194824; final minibatch CE 0.16491810977458954. These losses describe the final model, not the selected checkpoint.
- Latin: selected step 250 by minimum ID cap-8 validation CE 1.879794955253601. Selected-checkpoint training cap-8 accuracy 0.29750001430511475; ID (400 examples) cap-8 accuracy 0.17000000178813934, cap-16 0.16500000655651093. Step-2000 ID validation CE 4.784692287445068; final minibatch CE 0.05399966612458229.
- Interpretation at the original screen: no reliable held-out learning demonstrated. Falling minibatch loss with rising validation CE was consistent with overfitting; whole-training-pool replay was pending then. The completed diagnostic below resolves that question. Do not proceed to halting based on execution completion.

## Pilot · ID · selected/final checkpoint diagnostic
- [20261024-213605-a0d7347c](runs/20261024-213605-a0d7347c.md): exact source-manifest replay verified, optimizer steps 0, MPS FP32, wall 103.25721583305858 seconds, process peak RSS 322.078125 MB. Evaluated 1200 training and 400 held-out ID examples at depths 1–4 through loop 16. This evaluates existing checkpoints; it is not a new training run.
- S3 final step 2000: training cap-8 accuracy 0.940833330154419, held-out ID cap-8 accuracy 0.17749999463558197; training cap-16 accuracy 0.8316666483879089, ID cap-16 accuracy 0.1550000011920929.
- Latin final step 2000: training cap-8 accuracy 0.9574999809265137, held-out ID cap-8 accuracy 0.20000000298023224; training cap-16 accuracy 0.8816666603088379, ID cap-16 accuracy 0.20749999582767487.
- Interpretation: strong training-pool fit with poor held-out generalization in both conditions. This confirms a large generalization gap; it does not identify dataset size as the sole cause or demonstrate the intended structure/compute contrast. Solver learning remains unmet; halting stays deferred. No depths 7–12 evaluated.

## Pilot · pseudo-OOD depths 5–6 · same selected solver checkpoints
- [20261021-000948-0b8e5e48](runs/20261021-000948-0b8e5e48.md), S3 (200 examples): cap-8 accuracy 0.16500000655651093, cap-16 0.1850000023841858.
- Same run, Latin (200 examples): cap-8 accuracy 0.14499999582767487, cap-16 0.1550000011920929. Reported after ID-only selection; these values do not establish the intended structure contrast or guide the next solver diagnostic. Sealed OOD depths remain untouched.

## Pilot · ID · controlled 10000-example pool (learning gate not cleared)
- [20261026-201158-5295f871](runs/20261026-201158-5295f871.md): MPS FP32, 2000 steps per condition, 265863 parameters, wall 384.77741429102025 seconds, process peak RSS 747.734375 MB. Execution passed; convergence_established=false. Same validation records and sampled training horizons as the original 1200-example screen; larger training pool at fixed updates, not equal epochs.
- S3: selected step 1000 by minimum ID cap-8 CE 1.793341040611267. Selected training cap-8 accuracy 0.1915999948978424; held-out ID cap-8 0.17000000178813934, cap-16 0.17499999701976776. Final step-2000 minibatch CE 1.8227243423461914 describes a different checkpoint.
- Latin: selected step 1000 by minimum ID cap-8 CE 1.8032563924789429. Selected training cap-8 accuracy 0.1624000072479248; held-out ID cap-8 0.16249999403953552, cap-16 0.1599999964237213. Final step-2000 minibatch CE 1.6870871782302856 describes a different checkpoint.
- Interpretation: ID CE is lower than the original screen, but reliable solver learning remains unestablished. The fixed-update larger pool did not resolve the learning problem; this does not establish that more data or more optimization cannot help. Final-checkpoint whole-training-pool accuracy has not been evaluated. Halting remains deferred; depths 7–12 remain sealed.

## Pilot · ID · depth-1 retrieval integration smoke only
- [20261026-210657-3f92149d](runs/20261026-210657-3f92149d.md): CPU FP32, 64 training/24 validation examples, 24 optimizer steps, 20391 parameters; execution passed, wall 3.7700542919919826 seconds, process peak RSS 536.515625 MB. This verifies the new diagnostic path only; it is not evidence of retrieval or composition learning. The subsequent width-128 result appears below.

## Pilot · ID · depth-1 retrieval (learning not established)
- [20261026-211304-27430798](runs/20261026-211304-27430798.md): MPS FP32, 1200 training/400 held-out depth-1 puzzles, one model because all operator targets coincide, 2000 updates, 265863 parameters. Execution passed; wall 105.67827054200461 seconds, process peak RSS 555.0625 MB. No pseudo-OOD or sealed-depth evaluation.
- ID-CE-selected checkpoint step 250: training cap-8 accuracy 0.28333333134651184; held-out ID cap-8 and cap-16 both 0.18000000715255737; selected ID CE 1.8831896781921387.
- Final checkpoint step 2000: whole-training-pool cap-8 accuracy 0.8799999952316284; held-out ID cap-8 0.1850000023841858, ID CE 3.9428937435150146. Global constant class 4, selected using training counts alone, has held-out ID accuracy 0.20250000059604645.
- Interpretation: substantial training-pool fit with poor held-out retrieval, without any multi-edge composition requirement. Neither selected nor final model demonstrates an advantage over the training-selected constant baseline; no significance claim from this single seed. Inspect input binding/generalization before another solver or halting run. This does not identify the root cause or prove the architecture cannot learn.

## Role-normalized failure triad (Aditya tooling)

- See [failure-roles.md](failure-roles.md) for selected vs final vs training-selected constant baselines on the mixed-depth pilot+diagnostic, data10k pilot, and depth-1 retrieval runs. Produced by `summarize_learning_failure` from logged artifacts only; no new model results.

## Pilot · ID · input-binding probe preflight and integration only
- [Input-only preflight 20261026-214036-37fcd712](runs/20261026-214036-37fcd712.md): CPU wall 31.17165366600966 seconds, process peak RSS 278.875 MB; exact replay of 1600 source puzzles and independently checked targets for 640 probe inputs. Zero model executions and optimizer steps. Neural sensitivity remains unmeasured here.
- [CPU integration 20261026-214232-aa4a869b](runs/20261026-214232-aa4a869b.md): wall 2.308047833997989 seconds, process peak RSS 271.734375 MB; 16 cases per split, fixed cap 8, zero optimizer steps, existing width-32 selected/final smoke checkpoints. Execution/provenance checks only; these weak smoke models do not diagnose the real width-128 solver's failure. Real request 017 remains pending.

## Pilot · ID · depth-1 input-binding checkpoint probe
- [017: 20261103-131355-6ce73048](runs/20261103-131355-6ce73048.md): MPS FP32, selected step 250/final step 2000 from retrieval source 20261026-211304-27430798; first 64 training and 64 held-out ID cases, cap 8, zero optimizer updates, exact manifest replay. Execution passed; total wall 31.766644207993522 seconds, process peak RSS 334.6875 MB (not accelerator peak or isolated inference latency). These are subsets, not whole-training/400-case held-out accuracies.

| Checkpoint / subset | Original accuracy | Edge-order prediction agreement | Entity-name prediction agreement | Queried-label new-target accuracy | Queried-label prediction agreement |
|---|---:|---:|---:|---:|---:|
| selected / training | 0.234375 | 0.546875 | 0.765625 | 0.1875 | 0.890625 |
| selected / validation_id | 0.28125 | 0.484375 | 0.71875 | 0.21875 | 0.921875 |
| final / training | 0.90625 | 0.265625 | 0.28125 | 0.0625 | 0.9375 |
| final / validation_id | 0.21875 | 0.25 | 0.421875 | 0.234375 | 0.90625 |

- [Cached-trace verification 20261103-131722-8d8e0889](runs/20261103-131722-8d8e0889.md): CPU only, zero model executions; source hashes/checkpoint IDs/source subset identity/independent targets/finite traces and every paired metric verified. Selected unchanged ID outputs reproduce the source cache exactly on this subset: prediction agreement 1.0, maximum logit difference 0.0.
- Paired final-training counts copied from the verification run: original correct 58/64; queried-label change correct 4/64; prediction unchanged 60/64 despite all new gold targets; among originally correct cases, 54 retain the old prediction. Strong presentation/name sensitivity and weak response to queried-label edits are consistent with memorization, without identifying an exclusive cause.
- Distractor-position confound remains: relevant-versus-distractor response differences do not isolate relevance. One pilot checkpoint pair and small fixed subsets do not establish reliable generalization or a significance claim. Solver-learning gate remains unmet; keep arithmetic training/halting deferred pending a controlled depth-1 binding-ablation proposal. No true OOD evaluated.

## 2026-11-03 · pilot infrastructure only · ID depth1
- Input-only preflight [20261103-152439-b27d762a](runs/20261103-152439-b27d762a.md):1200training/400validation source cases verified,0model executions/0optimizer steps; CPU wall42.13956399995368s, process high-water RSS281.25MB.
- CPU smoke [20261103-152439-eb6ac926](runs/20261103-152439-eb6ac926.md):24updates per arm, width32/4/128,24551parameters each, execution/gate passed. CPU wall21.501821957994252s, process high-water RSS708.296875MB. Selected step8 both arms. These are bounded integration checks, not real pilot learning or accelerator measurements. New128-wide overfit/calibration/pilot results do not exist yet.

- Refreshed CPU smoke [20261103-153003-202ba40a](runs/20261103-153003-202ba40a.md) after checkpoint config guard correction: execution/gate passed, 24 updates per arm, 24551 parameters each; wall20.749159374972805s, process high-water RSS771.3125MB. This replaces the earlier smoke as a prerequisite; earlier raw evidence remains intact. Pilot infrastructure/ID depth1 only, no new learning claim.

## 2026-11-03 · pilot memorization gate · ID depth1 training subset
- MPS FP32 [020:20261103-172328-e082426c](runs/20261103-172328-e082426c.md): pointwise and edge arms each64/64correct (accuracy1.0) at100updates/horizon4 on the same first64source training cases. Each331655parameters, matching initialization/minibatch/horizon history. Pointwise training_seconds4.179273999994621; edge3.5194760418962687. These are training-loop totals, not isolated throughput or scientific compute comparisons.
- Total run wall9.072797375032678s; process high-water RSS502.25MB. Frozen gate passed without budget extension. No held-out accuracy measured here; no generalization or composition-learning claim. Model-specific500-step calibration remains pending.

## 2026-11-03 · pilot runtime calibration · ID depth1 source batch
- [021:20261103-174204-aa5f191a](runs/20261103-174204-aa5f191a.md): both fresh331655parameter arms completed20warmups+500measured synchronized cap8steps,MPS/FP32/batch32,LR.0003,one repeated preloaded training batch. Pointwise seconds_per_step0.05908662722632289,examples_per_second541.5777055175034,measured_wall_seconds29.543313613161445,p95step0.060247439506929366. Edge seconds_per_step0.059369924223981796,examples_per_second538.9934452211069,measured_wall_seconds29.6849621119909,p95step0.06054066391079686.
- Total wall63.53705212508794s; process high-water RSS495.921875MB. Generation/evaluation excluded from measured steps; peak accelerator memory unmeasured. Calibration clears timing prerequisites only. No held-out learning/pilot result exists yet; derived budget estimates are recorded in decisions/design, not as observed results.

## 2026-11-03 · completed local-binding pilot · ID depth1
- [022:20261103-175655-7c556da4](runs/20261103-175655-7c556da4.md): MPS/FP32, seed566, 2000updates per arm/check250, 1200training/400ID cases, 331655parameters each. Selected by IDcap8CE at step250 for both; final step2000. Execution passed; scientific retrieval/composition-learning gate remains unmet. Total wall161.638989625033s; process high-water RSS581.734375MB.

| Arm | Selected train8 | Selected ID8 | Selected ID16 | Final train8 | Final ID8 | Final ID16 |
|---|---:|---:|---:|---:|---:|---:|
| pointwise | 0.27000001072883606 | 0.1850000023841858 | 0.1899999976158142 | 0.862500011920929 | 0.19499999284744263 | 0.1850000023841858 |
| edge | 0.35749998688697815 | 0.20000000298023224 | 0.21250000596046448 | 0.9683333039283752 | 0.19249999523162842 | 0.1875 |

- Shared training-selected constant: class4 from training counts[204,207,175,205,208,201], IDaccuracy0.20250000059604645. Selected IDcap8CE: pointwise1.8606727123260498; edge1.8669826984405518. Neither selected cap8accuracy exceeds the constant baseline. Descriptive edge ID16accuracy is slightly higher; this was not a selection criterion or untouched test.
- Both final checkpoints overfit training while validation CE worsens. Local edge/query context did not resolve held-out retrieval under this fixed budget. No exclusive cause, no model-incapacity conclusion or significance claim; one seed/reused validation/unequal effective function classes limit interpretation.
- [Cached verification:20261103-185900-b892bff9](runs/20261103-185900-b892bff9.md): verified source/config/snapshot/request/checkpoint hashes, independent source/probe labels, full metrics/raw traces, earliest-CE checkpoint selection, training-selected baseline and seeded minibatch/horizon histories. Zero model executions/optimizer steps; CPU wall1.019404915976338s, process high-water RSS266.859375MB. Entry script is archived in its ignored source snapshot with recorded SHA256.
- Cached counts (all denominator64): final edge training queried-label edit correct1, predictions unchanged60, originally correct retaining now-wrong answer59; final pointwise correct4/unchanged55/originally correct retaining44. Original final-training subset correct63(edge)/52(pointwise). Whole-training pool accuracies above use1200cases, not these64case subsets.
- Selected paired IDcap8 counts (denominator400): both correct50, edge-only30, pointwise-only24, neither296. Final: both28, edge-only49, pointwise-only50, neither273. These are descriptive paired counts, not a significance test. No next training request; experiment stops as pre-specified. OOD remains sealed.

- Pilot / ID / infrastructure only: [serialization CPU smoke20261116-230743-7607d256](runs/20261116-230743-7607d256.md),24updates per arm,20391parameters each, execution gate true, retrieval gate false (smoke cannot clear it). No learning conclusion.
- Pilot / ID / input-only: [serialization preflight20261116-230744-1ea1e7a4](runs/20261116-230744-1ea1e7a4.md),1200train/400selection/400acceptance,0model executions/0optimizer steps. No acceptance prediction inspected.

- Pilot / ID training / mechanical overfit: [02320261116-232525-283c2789](runs/20261116-232525-283c2789.md), fixed train_accuracy1.0 at100updates; augmented train_accuracy1.0 at50updates;64examples/horizon4/265863parameters each. Fixed presentations in both arms; no held-out retrieval or computational advantage inference.

- Pilot / ID / calibration only: [02420261116-233722-e3805877](runs/20261116-233722-e3805877.md),20warmups/500measured cap8updates per arm; fixed seconds_per_step=0.05749454259889899, augmented seconds_per_step=0.06245848815212957. Total run wall_seconds=63.94598412499181; peak_process_rss_mb=480.734375. Includes presentation/input transfer/update synchronization; excludes generation/evaluation. No learning or policy-speed claim.

## Serialization pilot025 — pilot / ID

- Source: [20261116-234225-0c2c9075](runs/20261116-234225-0c2c9075.md); execution gate true, retrieval_gate_passed=false. MPS/FP32/seed566,2000updates per arm,265863parameters. Wall_seconds=160.92867504199967; peak_process_rss_mb=541.40625.
- augmented: selected_step=750, selected_ce=1.7311501502990723; training-selected constant selection_accuracy=0.2025.
  - selected: train cap8=0.2525, selection cap8=0.2725, selection cap16=0.2725. Fresh acceptance cap8: edge_order=96/400 (0.24), entity_names=97/400 (0.2425), original=93/400 (0.2325), query_relation=98/400 (0.245).
  - final: train cap8=0.25583333333333336, selection cap8=0.2375, selection cap16=0.2425. Fresh acceptance cap8: edge_order=86/400 (0.215), entity_names=93/400 (0.2325), original=88/400 (0.22), query_relation=100/400 (0.25).
- fixed: selected_step=250, selected_ce=1.8831896781921387; training-selected constant selection_accuracy=0.2025.
  - selected: train cap8=0.2833333333333333, selection cap8=0.18, selection cap16=0.18. Fresh acceptance cap8: edge_order=72/400 (0.18), entity_names=86/400 (0.215), original=80/400 (0.2), query_relation=94/400 (0.235).
  - final: train cap8=0.88, selection cap8=0.185, selection cap16=0.2175. Fresh acceptance cap8: edge_order=80/400 (0.2), entity_names=81/400 (0.2025), original=65/400 (0.1625), query_relation=82/400 (0.205).
- Post-hoc cached analysis [20261116-234829-2acfad67](runs/20261116-234829-2acfad67.md):0model executions/0updates;24traces/4checkpoints verified. Original acceptance plurality baseline accuracy=0.27; training-selected constant accuracy=0.19. Plurality ignores query, takes most frequent visible edge relation and smallest label on ties; descriptive comparator, not a pre-registered selection rule.
- Augmented selected query-edit diagnostics: edited_correct=98, examples=400, original_correct=93, originally_correct_retained_now_wrong=62, unchanged_predictions=339.
- Interpretation: reduced fixed-serialization memorization and modest descriptive held-out improvement, but all acceptance views fail the frozen criterion. Neither convergence, architecture incapacity, exclusive root cause nor adaptive-compute conclusions established. One seed; selection pool reused; acceptance now consumed and cannot be reused for tuning.

- Pilot / ID / infrastructure only: [query-swap CPU smoke20261116-235926-e36dbd20](runs/20261116-235926-e36dbd20.md),54model executions (forward batches),0optimizer steps,192training/96selection eligible fixture cases; untrained model weights unchanged. No learned query-response result.
- Pilot / ID / input-only: [query-swap preflight20261116-235927-9b3a7170](runs/20261116-235927-9b3a7170.md),1200training/400selection eligible,0excluded,0model executions/updates. Real026predictions pending.

## Query-endpoint probe026 — pilot / training and selection ID diagnostic

- Source [20261117-000350-f55e8602](runs/20261117-000350-f55e8602.md): selected025checkpoints, cap8,204forward batch calls,0optimizer steps, weights unchanged. All1200training/400selection cases eligible. Wall_seconds=4.219809000001987; peak_process_rss_mb=307.9375. No acceptance/OOD predictions.
- augmented, selected step750:
  - selection: examples=400, original_accuracy=0.2725, swapped_accuracy=0.175, unchanged_predictions=395, prediction_agreement=0.9875, both_correct=0, originally_correct_retained_now_wrong=107, mean_probability_tv=0.004769735969603062. Replay agreement=1.0, maximum logit difference=0.0.
  - train: examples=1200, original_accuracy=0.2525, swapped_accuracy=0.20166666666666666, unchanged_predictions=1177, prediction_agreement=0.9808333333333333, both_correct=2, originally_correct_retained_now_wrong=294, mean_probability_tv=0.0046698544174432755. Replay agreement=1.0, maximum logit difference=0.0.
- fixed, selected step250:
  - selection: examples=400, original_accuracy=0.18, swapped_accuracy=0.195, unchanged_predictions=391, prediction_agreement=0.9775, both_correct=0, originally_correct_retained_now_wrong=70, mean_probability_tv=0.009068612940609455. Replay agreement=1.0, maximum logit difference=0.0.
  - train: examples=1200, original_accuracy=0.2833333333333333, swapped_accuracy=0.17333333333333334, unchanged_predictions=1172, prediction_agreement=0.9766666666666667, both_correct=1, originally_correct_retained_now_wrong=334, mean_probability_tv=0.009095524437725544. Replay agreement=1.0, maximum logit difference=0.0.
- Interpretation: these selected checkpoints respond weakly to the frozen changed-query intervention; neither arm solves both queries on any selection pair. Exact original replay rules out a replay discrepancy here. Changed query-node structural roles and one selected checkpoint per arm limit causal/general claims; execution success does not clear retrieval or convergence gates.

## 2026-11-17 · Multi-query infrastructure (pilot, ID; no learning claim)
- [Input-only preflight20261117-002313-32d5f418](runs/20261117-002313-32d5f418.md): logged train/selection/acceptance families1200/400/400, query rows2400/800/800; model_executions0,optimizer_steps0,gate_passed true.
- [CPU smoke20261117-002451-d0311ea4](runs/20261117-002451-d0311ea4.md): each arm unique_parameters20391,updates24,presented_rows768; gate_passed true,retrieval_gate_passed false. Small-fixture integration only; these are not real-pilot outcomes.

- [027 20261117-004527-d5ac1266](runs/20261117-004527-d5ac1266.md), pilot ID mechanical training check: each families32,presented_examples64,horizon4,unique_parameters265863,train_accuracy1.0. Single distinct_queries32,updates100; multi distinct_queries64,updates500. Fixed presentations; no held-out result or speed comparison.

- [028 20261117-102014-40f260b9](runs/20261117-102014-40f260b9.md), pilot ID runtime calibration: each warmup_steps20,measured_steps500,cap8,updates520,presented_rows16640. single seconds_per_step0.058277229959494435; multi0.060067140476196074. Timing only; no held-out accuracy or comparative speed claim.

##029multi-query pilot · ID · [20261117-110723-60d6b0a7](runs/20261117-110723-60d6b0a7.md)

- multi: selected_step1500, selected_selection_CE1.7505642175674438; training-selected constant selection0.15375, acceptance0.17375.
  - selected: train_all_queries8=0.25583333333333336, selection8=0.23375, selection16=0.23625; training families both_correct0/1200, unchanged1184.
  - selected acceptance edge_order: correct180/800, both_correct0/400, unchanged_predictions393.
  - selected acceptance entity_names: correct172/800, both_correct1/400, unchanged_predictions391.
  - selected acceptance original: correct173/800, both_correct0/400, unchanged_predictions393.
  - final: train_all_queries8=0.24333333333333335, selection8=0.2275, selection16=0.22875; training families both_correct1/1200, unchanged1183.
  - final acceptance edge_order: correct180/800, both_correct1/400, unchanged_predictions397.
  - final acceptance entity_names: correct181/800, both_correct0/400, unchanged_predictions397.
  - final acceptance original: correct179/800, both_correct0/400, unchanged_predictions398.
- single: selected_step1500, selected_selection_CE1.7585934400558472; training-selected constant selection0.17625, acceptance0.16125.
  - selected: train_all_queries8=0.24625, selection8=0.24375, selection16=0.22875; training families both_correct0/1200, unchanged1183.
  - selected acceptance edge_order: correct187/800, both_correct0/400, unchanged_predictions391.
  - selected acceptance entity_names: correct181/800, both_correct0/400, unchanged_predictions398.
  - selected acceptance original: correct189/800, both_correct2/400, unchanged_predictions392.
  - final: train_all_queries8=0.2375, selection8=0.23375, selection16=0.23125; training families both_correct0/1200, unchanged1188.
  - final acceptance edge_order: correct181/800, both_correct0/400, unchanged_predictions398.
  - final acceptance entity_names: correct174/800, both_correct0/400, unchanged_predictions398.
  - final acceptance original: correct179/800, both_correct1/400, unchanged_predictions397.
- Execution gate true; retrieval gate false. Paired supervision failed to establish reliable retrieval under this budget. Single training-pool evaluation includes unsupervised second queries. One seed; no significance, exclusive-mechanism, model-incapacity or core composition/compute claim.

## Readout preparation evidence · pilot / ID · 2026-11-18
- [Input-only preflight20261118-095214-7b78dcfe](runs/20261118-095214-7b78dcfe.md): train1200families/2400query rows, selection400/800; model_executions0, optimizer_steps0, gate_passed true. No predictions or learning claim.
- [CPU smoke20261118-095244-45cdf4a5](runs/20261118-095244-45cdf4a5.md): constant/query each unique_parameters22439, updates24, presented_rows768; execution gate true, candidate gate false by construction. Bounded integration evidence only; no real readout pilot result.

## Readout preparation · pilot / ID training only · [20261118-100540-6b1dbc7f](runs/20261118-100540-6b1dbc7f.md)
- constant: unique_parameters298631, families32, distinct_queries64, presented_examples64, horizon4, updates200, train_accuracy1.0. Fresh calibration warmup_steps20, measured_steps500, cap8, seconds_per_step0.07008769040496554.
- query: unique_parameters298631, families32, distinct_queries64, presented_examples64, horizon4, updates100, train_accuracy1.0. Fresh calibration warmup_steps20, measured_steps500, cap8, seconds_per_step0.06909633804822807.
- Mechanical overfit and timing evidence only; no held-out learning or between-arm generalization claim.

## Readout pilot031 · pilot / ID train and selection · [20261118-104512-3c19de3c](runs/20261118-104512-3c19de3c.md)
- constant: parameters298631, updates2000, presented_rows64000, selected_step2000, selected_CE1.7431646585464478; training-selected constant class2, selection_accuracy0.15375.
  - selected train: accuracy8=0.25166666666666665, both_correct=1/1200, unchanged_predictions=1190.
  - selected selection edge_order: accuracy8=0.24375, both_correct=1/400, unchanged_predictions=397.
  - selected selection entity_names: accuracy8=0.24, both_correct=0/400, unchanged_predictions=397.
  - selected selection original: accuracy8=0.24, both_correct=0/400, unchanged_predictions=400.
  - selected original selection cap16: accuracy=0.24125, both_correct=0/400.
  - final train: accuracy8=0.25166666666666665, both_correct=1/1200, unchanged_predictions=1190.
  - final selection edge_order: accuracy8=0.24375, both_correct=1/400, unchanged_predictions=397.
  - final selection entity_names: accuracy8=0.24, both_correct=0/400, unchanged_predictions=397.
  - final selection original: accuracy8=0.24, both_correct=0/400, unchanged_predictions=400.
  - final original selection cap16: accuracy=0.24125, both_correct=0/400.
- query: parameters298631, updates2000, presented_rows64000, selected_step1750, selected_CE1.7519404888153076; training-selected constant class2, selection_accuracy0.15375.
  - selected train: accuracy8=0.24625, both_correct=8/1200, unchanged_predictions=1109.
  - selected selection edge_order: accuracy8=0.2375, both_correct=2/400, unchanged_predictions=373.
  - selected selection entity_names: accuracy8=0.225, both_correct=0/400, unchanged_predictions=370.
  - selected selection original: accuracy8=0.2275, both_correct=2/400, unchanged_predictions=379.
  - selected original selection cap16: accuracy=0.22875, both_correct=2/400.
  - final train: accuracy8=0.24416666666666667, both_correct=1/1200, unchanged_predictions=1138.
  - final selection edge_order: accuracy8=0.21875, both_correct=0/400, unchanged_predictions=379.
  - final selection entity_names: accuracy8=0.2325, both_correct=0/400, unchanged_predictions=371.
  - final selection original: accuracy8=0.22875, both_correct=0/400, unchanged_predictions=380.
  - final original selection cap16: accuracy=0.23, both_correct=2/400.
- Execution gate true; both selection candidate gates false; candidate_arm null. No acceptance/OOD predictions. Selection was reused tuning data, not independent confirmation.

## Structured recovery preparation evidence · pilot / ID
- [Input preflight20261118-192946-5e36dece](runs/20261118-192946-5e36dece.md): train1200families/2400query rows, selection400families/800rows; model_executions0,optimizer_steps0,gate_passed true. Input verification only.
- [CPU smoke20261118-193014-c293ef5e](runs/20261118-193014-c293ef5e.md): unique_parameters19335,updates24,presented_rows768,selected_step16,selected_ce1.7748851776123047; execution gate true,candidate gate false by construction. Not real learned retrieval/composition evidence.

## Structured MPS preparation032 · pilot / ID training only · [20261118-193548-0452b5ec](runs/20261118-193548-0452b5ec.md)
- unique_parameters286215, families32, presented_examples64, distinct_queries64, horizon4, updates50, train_accuracy1.0.
- Fresh calibration warmup_steps20, measured_steps500, updates520, cap8, seconds_per_step0.04897628033079673. No held-out predictions; supplied binding and small-set fitting do not establish composition.

## Structured pilot-entry CPU smoke · pilot / ID · [20261118-202452-1d780e85](runs/20261118-202452-1d780e85.md)
- unique_parameters19335,updates24,presented_rows768,selected_step16,selected_ce1.7748851776123047. Execution gate true,candidate gate false by construction. New orchestration integration only; no real recovery result.

### Structured retrieval pilot033 · pilot / ID training and reused selection
- [20261118-202943-68fbf2ce](runs/20261118-202943-68fbf2ce.md): 286215parameters, selected step2000, selected original cap8CE=0.00020138155377935618; selected=final weights.
- selected: training accuracy8=1.0, both_correct=1200/1200; edge_order selection accuracy8=1.0, both_correct=400/400, unchanged=0; entity_names selection accuracy8=1.0, both_correct=400/400, unchanged=0; original selection accuracy8=1.0, both_correct=400/400, unchanged=0.
- final: training accuracy8=1.0, both_correct=1200/1200; edge_order selection accuracy8=1.0, both_correct=400/400, unchanged=0; entity_names selection accuracy8=1.0, both_correct=400/400, unchanged=0; original selection accuracy8=1.0, both_correct=400/400, unchanged=0.
- Original selection cap16 accuracy=1.0; both_correct=400/400. Training-selected constant selection accuracy=0.15375. Actual wall_seconds=77.15186024998548; process peak RSS MB=529.359375. Supplied binding; fresh confirmation and composition not measured.

- Structured confirmation input-only preflight, pilot / ID: [20261118-204200-daf824ac](runs/20261118-204200-daf824ac.md), families=400, optimizer_steps=0, wall_seconds=30.457917457970325, process peak RSS MB=242.90625. model_executions=0; input integrity only.

- Structured confirmation untrained CPU integration smoke, pilot / ID: [20261118-204241-aaa0aafc](runs/20261118-204241-aaa0aafc.md), families=48, optimizer_steps=0, wall_seconds=2.3994179170113057, process peak RSS MB=253.0625. Untrained fixture; confirmation gate false by construction, no candidate-learning evidence.

### Fresh structured confirmation034 · pilot / fresh ID depth1 confirmation
- [20261118-210158-b3642ee4](runs/20261118-210158-b3642ee4.md): frozen selected033checkpoint, cap8, optimizer_steps=0, unchanged weights; fresh confirmation gate=True.
- edge_order: correct=800/800, accuracy=1.0, both_correct=400/400, unchanged_predictions=0.
- entity_names: correct=800/800, accuracy=1.0, both_correct=400/400, unchanged_predictions=0.
- original: correct=800/800, accuracy=1.0, both_correct=400/400, unchanged_predictions=0.
- Actual wall_seconds=2.502619000035338; process peak RSS MB=309.828125. Same400families across views, not1200independent families. Supplied endpoint matching; no composition evidence. Confirmation now consumed.

- [Structured audit CPU smoke20261119-121655-b1fef2f0](runs/20261119-121655-b1fef2f0.md), pilot / ID integration: model_executions=0, optimizer_steps=0, direct-edge control=120/120, oracle accuracy=1.0. Status=inconclusive_smoke; no training gate cleared. Actual wall_seconds=7.408173125004396, process peak RSS MB=371.515625.

### Structured representation audit035 · pilot / ID grouped held-out depth screening
- [20261119-121842-6ff8f7dd](runs/20261119-121842-6ff8f7dd.md):1200train/1200validation families;284visible features,99refitted permutations and1000family bootstraps per screen. Four-test alpha0.0125.
- all_depths/forest: accuracy=0.325, bootstrap_95=[0.30083333333333334, 0.35085416666666663], permutation_p=0.01, held_out_groups=1200.
- all_depths/logistic: accuracy=0.33666666666666667, bootstrap_95=[0.31, 0.3641666666666667], permutation_p=0.01, held_out_groups=1200.
- multi_edge/forest: accuracy=0.186, bootstrap_95=[0.161, 0.20802499999999996], permutation_p=0.82, held_out_groups=1000.
- multi_edge/logistic: accuracy=0.204, bootstrap_95=[0.179, 0.226], permutation_p=0.37, held_out_groups=1000.
- Full1–6 screen passed=False; conditional2–6 screen passed=True. Oracle distractor count accuracy=1.0; direct-edge depth1control=2400/2400. model_executions=0, optimizer_steps=0; training_authorized=False.
- Actual wall_seconds=170.5740218749852; process peak RSS MB=747.328125. Full-depth cues detected; conditional screen does not establish absence of cues. No classifier accuracy above is recurrent-solver answer accuracy.

## 2026-11-20 · composition preparation CPU integration only
- Pilot input-only [20261120-114051-3f929e40](runs/20261120-114051-3f929e40.md):1200train/600validation families; model executions0, optimizer steps0; wall_seconds=92.77528999996139, peak_process_rss_mb=245.703125. No ID/pseudo-OOD predictions.
- Pilot training-only CPU smoke [20261120-114052-2c49da7e](runs/20261120-114052-2c49da7e.md), parallel: 64examples, 24updates, horizon4, train_accuracy=0.921875; fresh calibration measured_steps=24, warmup_steps=1, seconds_per_step=0.022169593631891377. Bounded integration fixture; not the real64-example gate, not MPS budgeting/generalization.
- Pilot training-only CPU smoke [20261120-114052-2c49da7e](runs/20261120-114052-2c49da7e.md), sequential: 64examples, 24updates, horizon4, train_accuracy=0.90625; fresh calibration measured_steps=24, warmup_steps=1, seconds_per_step=0.023106173505463328. Bounded integration fixture; not the real64-example gate, not MPS budgeting/generalization.

## 2026-11-20 · real composition preparation (pilot, training-only)
- [20261120-114700-e2eb96c5](runs/20261120-114700-e2eb96c5.md): MPS/FP32/seed566; wall_seconds=58.636323165963404, peak_process_rss_mb=551.828125; heldout_predictions=0.
- parallel, same [run](runs/20261120-114700-e2eb96c5.md): unique_parameters=286215, examples=64, horizon=4, updates=100, train_accuracy=1.0; fresh warmup_steps=20, measured_steps=500, seconds_per_step=0.04922613375377841. Tiny-set fit/calibration only; no generalization or operator-compute advantage claim.
- sequential, same [run](runs/20261120-114700-e2eb96c5.md): unique_parameters=286215, examples=64, horizon=4, updates=50, train_accuracy=1.0; fresh warmup_steps=20, measured_steps=500, seconds_per_step=0.04751409150566906. Tiny-set fit/calibration only; no generalization or operator-compute advantage claim.

## 2026-11-20 · isolated composition pilot CPU smoke
- Integration-only pilot smoke [20261120-115929-a814cb92](runs/20261120-115929-a814cb92.md): wall_seconds=15.481693833018653, peak_process_rss_mb=429.078125; CPU,24updates/condition. ID/pseudo-OOD labels below refer only to the small disjoint fixture, not the real pilot bank or scientific generalization.
- parallel, same [run](runs/20261120-115929-a814cb92.md): selected_step=16, selected_ce=1.853657841682434, selected fixture IDcap8 accuracy=0.171875, fixture pseudo-OODcap8 accuracy=0.0625.
- sequential, same [run](runs/20261120-115929-a814cb92.md): selected_step=8, selected_ce=1.9369769096374512, selected fixture IDcap8 accuracy=0.234375, fixture pseudo-OODcap8 accuracy=0.15625.

## 2026-11-20 · matched structured composition pilot037 (failed learning gate)
- [037](runs/20261120-121102-80d334cb.md): seed566, MPS/FP32,2000updates percondition, selected step250both by minimum ID1–4cap8CE. candidate_gate_passed=False; wall_seconds=140.66345704102423, peak_process_rss_mb=519.40625. These are pilot results, not final evaluation.
- parallel, [037](runs/20261120-121102-80d334cb.md): selected_step=250, selected_ce=2.019012212753296, training_selected_constant_class=3.
  - selected step250: trainingcap8=0.3925; ID1–4cap8=0.18, cap16=0.185, training-selected constant ID=0.1725; primary composition2–4IDcap8=0.18333333333333332; pseudo-OOD5–6cap8=0.19.
  - selected ID1–4 per-depth cap8: k1=17/100 (accuracy=0.17), k2=26/100 (accuracy=0.26), k3=16/100 (accuracy=0.16), k4=13/100 (accuracy=0.13).
  - selected pseudo-OOD5–6 per-depth cap8: k5=20/100 (accuracy=0.2), k6=18/100 (accuracy=0.18).
  - final step2000: trainingcap8=0.99; ID1–4cap8=0.21, cap16=0.2025, training-selected constant ID=0.1725; primary composition2–4IDcap8=0.2; pseudo-OOD5–6cap8=0.145.
  - final ID1–4 per-depth cap8: k1=24/100 (accuracy=0.24), k2=23/100 (accuracy=0.23), k3=20/100 (accuracy=0.2), k4=17/100 (accuracy=0.17).
  - final pseudo-OOD5–6 per-depth cap8: k5=14/100 (accuracy=0.14), k6=15/100 (accuracy=0.15).
- sequential, [037](runs/20261120-121102-80d334cb.md): selected_step=250, selected_ce=2.05570912361145, training_selected_constant_class=0.
  - selected step250: trainingcap8=0.4041666666666667; ID1–4cap8=0.1875, cap16=0.185, training-selected constant ID=0.17; primary composition2–4IDcap8=0.18; pseudo-OOD5–6cap8=0.175.
  - selected ID1–4 per-depth cap8: k1=21/100 (accuracy=0.21), k2=17/100 (accuracy=0.17), k3=18/100 (accuracy=0.18), k4=19/100 (accuracy=0.19).
  - selected pseudo-OOD5–6 per-depth cap8: k5=22/100 (accuracy=0.22), k6=13/100 (accuracy=0.13).
  - final step2000: trainingcap8=0.9783333333333334; ID1–4cap8=0.1825, cap16=0.1925, training-selected constant ID=0.17; primary composition2–4IDcap8=0.17; pseudo-OOD5–6cap8=0.11.
  - final ID1–4 per-depth cap8: k1=22/100 (accuracy=0.22), k2=16/100 (accuracy=0.16), k3=20/100 (accuracy=0.2), k4=15/100 (accuracy=0.15).
  - final pseudo-OOD5–6 per-depth cap8: k5=12/100 (accuracy=0.12), k6=10/100 (accuracy=0.1).
- Interpretation: near-perfect final training fit with low held-out accuracy; selected and final checkpoints fail reliable composition. Even depth1fails in this fresh mixed-depth setting. One seed/budget, supplied binding, known visible depth1cue, reused tuning data and six prior unit-fixture exposures limit claims. No operator-compute advantage, mathematical lower bound, trained-halting or OOD7–12 result.

- Auxiliary pilot preparation / training-only [20261121-195049-c184a026](runs/20261121-195049-c184a026.md): phase=preflight, CPU, heldout_predictions=0, wall_seconds=0.2569649580400437, peak_process_rss_mb=225.171875. Mechanical evidence only; no ID/pseudo-OOD/OOD model accuracy measured.

- Auxiliary pilot preparation / training-only [20261121-195105-d104f834](runs/20261121-195105-d104f834.md): phase=smoke, CPU, heldout_predictions=0, wall_seconds=7.1999618749832734, peak_process_rss_mb=762.671875. Mechanical evidence only; no ID/pseudo-OOD/OOD model accuracy measured.

- Auxiliary pilot preparation / training-only [20261121-195422-885e9313](runs/20261121-195422-885e9313.md), MPS/FP32/seed566: FAILED64-example overfit gate. S3steps=1500, horizon=4, unique_examples=64, train_accuracy=0.21875, correct_by_loop=[11, 14, 11, 14], wall_seconds=54.26594804204069, peak_process_rss_mb=467.3125. Latin not started; neither calibration nor pilot ran. No ID/pseudo-OOD/OOD accuracy.
- Cached training analysis [20261121-195703-a69d6748](runs/20261121-195703-a69d6748.md), source038: correct=14/64, prediction_counts=[7, 0, 0, 0, 0, 57], training-majority baseline accuracy=0.21875. By length examples/correct={'1': {'correct': 1, 'examples': 6}, '2': {'correct': 6, 'examples': 18}, '3': {'correct': 2, 'examples': 20}, '4': {'correct': 5, 'examples': 20}}. Zero model executions/new predictions; confirms concentration in two predicted classes, not a causal explanation.

- Auxiliary pilot preparation / training-only [20261124-120424-d908daf9](runs/20261124-120424-d908daf9.md): masked phase=preflight, device=cpu, heldout_predictions=0, wall_seconds=0.3909059170400724, peak_process_rss_mb=227.171875. CPU mechanical evidence only; no ID/pseudo-OOD/OOD learning measured.

- Auxiliary pilot preparation / training-only [20261124-120442-30005b7e](runs/20261124-120442-30005b7e.md): masked phase=smoke, device=cpu, heldout_predictions=0, wall_seconds=7.249371625017375, peak_process_rss_mb=758.359375. CPU mechanical evidence only; no ID/pseudo-OOD/OOD learning measured.

- Auxiliary pilot preparation / training-only [20261124-121455-5cfff76c](runs/20261124-121455-5cfff76c.md), MPS/FP32/seed566: both maskedoperators64/64after100updates,horizon4,265863parameters/operator. Fresh calibration20warmups+500measured each: S3seconds_per_step=0.06605679533467627, Latinseconds_per_step=0.0655916212494485. Totalwall_seconds=77.31729116593488, peak_process_rss_mb=577.9375. No held-out predictions; no learning/generalization/halting claim from preparation.

- Auxiliary pilot integration / TRAINING-only fixture [20261124-122524-01c64940](runs/20261124-122524-01c64940.md): CPU,24updates/operator,width32; no confirmation predictions. Wall_seconds=4.686809457954951, peak_process_rss_mb=576.734375. Selection/proxy-shaped fixture rows are training strings, not held-out results. This is plumbing evidence only.

## 040 · masked sequence solver pilot (failed continuation gate)
- Source [20261124-122911-08e5cf20](runs/20261124-122911-08e5cf20.md), verified by cached-array analysis [20261124-124217-b202d41c](runs/20261124-124217-b202d41c.md). MPS/FP32/seed566,265863parameters/operator,8000updates/check250, fresh matched initialization/sampled horizons. Training1050unique/3456presentations; IDselection252(36length3/216length4). Confirmation untouched.
- parallel: selected_step=500, selected_macro_CE=1.4843388795852661, learning_gate=False, opportunity_gate=False.
  - selected: train8=0.4114285714285714, IDselection8=0.3134920634920635(79/252), IDselection16=0.27380952380952384, training-selectedconstant_IDselection=0.12301587301587301. By-length IDselection8correct={'3': 14, '4': 65}; train8={'1': 1.0, '2': 1.0, '3': 0.6597222222222222, '4': 0.3414351851851852}.
  - selected pilot-only pseudo-OOD5/6accuracy8(tuningdata)={'5': 0.25, '6': 0.2}.
  - final: train8=0.8685714285714285, IDselection8=0.46825396825396826(118/252), IDselection16=0.4126984126984127, training-selectedconstant_IDselection=0.12301587301587301. By-length IDselection8correct={'3': 24, '4': 94}; train8={'1': 1.0, '2': 1.0, '3': 1.0, '4': 0.8402777777777778}.
  - final pilot-only pseudo-OOD5/6accuracy8(tuningdata)={'5': 0.25, '6': 0.23}.
- sequential: selected_step=250, selected_macro_CE=1.9097012281417847, learning_gate=False, opportunity_gate=False.
  - selected: train8=0.2019047619047619, IDselection8=0.1626984126984127(41/252), IDselection16=0.15873015873015872, training-selectedconstant_IDselection=0.1746031746031746. By-length IDselection8correct={'3': 4, '4': 37}; train8={'1': 1.0, '2': 0.5, '3': 0.2361111111111111, '4': 0.17824074074074073}.
  - selected pilot-only pseudo-OOD5/6accuracy8(tuningdata)={'5': 0.22, '6': 0.17}.
  - final: train8=0.6247619047619047, IDselection8=0.0873015873015873(22/252), IDselection16=0.09126984126984126, training-selectedconstant_IDselection=0.1746031746031746. By-length IDselection8correct={'3': 3, '4': 19}; train8={'1': 1.0, '2': 0.9722222222222222, '3': 0.9861111111111112, '4': 0.5474537037037037}.
  - final pilot-only pseudo-OOD5/6accuracy8(tuningdata)={'5': 0.19, '6': 0.17}.
- Actual total wall_seconds=706.6096747500123, peak_process_rss_mb=620.4375. Candidate gate=False; no trained stopping or executed early-exit compute. Cached verification had zero model executions/new predictions.

## 2026-11-26 · run 037 by path depth (re-analysis of saved predictions; pilot / ID; TA request)
- [20261126-150358-78135247](runs/20261126-150358-78135247.md) (supersedes 20261126-150111-80100cb1, identical values), `scripts/depth_analysis.py`: zero model executions. Loop-8 predictions from saved 037 traces matched to bank rows by token sequence; per-depth counts recomputed and required to equal the logged `by_depth` counts (they do). Constant class = most frequent training label per rule (S3 class 3, Latin class 0, as recorded); its accuracy at a depth = share of that depth's examples with that gold class; per-depth sums reproduce the logged `constant_accuracy`.
  - S3 selected training: k1 121/300 (constant 55), k2 116/300 (constant 52), k3 123/300 (constant 43), k4 111/300 (constant 57)
  - S3 selected ID held-out: k1 17/100 (constant 15), k2 26/100 (constant 17), k3 16/100 (constant 19), k4 13/100 (constant 18)
  - S3 final training: k1 296/300 (constant 55), k2 299/300 (constant 52), k3 296/300 (constant 43), k4 297/300 (constant 57)
  - S3 final ID held-out: k1 24/100 (constant 15), k2 23/100 (constant 17), k3 20/100 (constant 19), k4 17/100 (constant 18)
  - Latin selected training: k1 115/300 (constant 51), k2 119/300 (constant 56), k3 133/300 (constant 54), k4 118/300 (constant 56)
  - Latin selected ID held-out: k1 21/100 (constant 23), k2 17/100 (constant 17), k3 18/100 (constant 13), k4 19/100 (constant 15)
  - Latin final training: k1 297/300 (constant 51), k2 297/300 (constant 56), k3 288/300 (constant 54), k4 292/300 (constant 56)
  - Latin final ID held-out: k1 22/100 (constant 23), k2 16/100 (constant 17), k3 20/100 (constant 13), k4 15/100 (constant 15)
- Separate depth-one-only model (033 → 034, binding supplied, trained on depth 1 only): 800/800 questions correct on fresh families. Different model and training data; not a matched comparison.
- Reading: final checkpoints fit training at every depth (288–299/300) while held-out stays at 15–24/100, near the constant class at every depth including depth one; Latin final at depth one is 22/100 vs constant 23/100. One seed; ID validation was also used for checkpoint selection; depths 7–12 never evaluated.
