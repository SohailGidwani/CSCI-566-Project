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
