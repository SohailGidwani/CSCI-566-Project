# Measured results

Numbers below are copied from logged runs, with pilot/final and split labels. Failed gates are retained. No OOD results.

## Pilot · ID · failed nuisance gate
- [Audit 20261020-224439-a2185456](runs/20261020-224439-a2185456.md): logistic depth accuracy 0.265, bootstrap 95% [0.23916666666666667, 0.29083333333333333], permutation p 0.01; forest 0.2733333333333333, interval [0.24833333333333332, 0.2975], p 0.01. Oracle count positive-control accuracy 1.0. Serious training blocked.

## Pilot · ID · repaired generator audit
- [Audit 20261020-225621-3532d846](runs/20261020-225621-3532d846.md): logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], permutation p 0.5; forest 0.1525, interval [0.13164583333333332, 0.17333333333333334], p 0.92. Oracle accuracy 1.0. Shallow nuisance screening gate passed; no no-leakage guarantee.
- [Current-source repeat 20261020-235958-61207493](runs/20261020-235958-61207493.md): logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], permutation p 0.5; forest 0.1525, interval [0.13164583333333332, 0.17333333333333334], p 0.92. Oracle accuracy 1.0; gate passed. Wall time 320.874201125 seconds, CPU. Unchanged samples/seed/thresholds; repeated for current implementation provenance, not independent statistical replication.

## Pilot · ID · compute calibration only
- [Calibration 20261020-225029-c0549fb9](runs/20261020-225029-c0549fb9.md): 500 measured steps after 20 warm-up, width 128, batch 32, cap 8, CPU FP32. Seconds/step 0.15515917483000022; p50 0.15345335449999986, p95 0.17173895835000047; examples/s 206.23981814198692; process peak RSS 616.953125 MB. 265863 parameters. Repeated preloaded v1 batch; no MPS timing or learning claim.
- [MPS calibration 20261020-234554-3b19a205](runs/20261020-234554-3b19a205.md): 500 measured steps after 20 warm-up, width 128, batch 32, cap 8, MPS FP32. Seconds/step 0.056081330488203095; p50 0.05587085400475189, p95 0.05883951039868407; examples/s 570.5998720328383; process peak RSS 451.34375 MB. 265863 parameters. Repeated preloaded batch, synchronized before/after every timed step. Peak accelerator memory unavailable. Python/PyTorch differ from the CPU run; this is not a controlled backend speed comparison or learning result.

## Pilot · ID training set · tiny memorization (original v1 data; superseded by repaired-data check)
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), sequential: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.

## Pilot · ID training set · tiny memorization (current v3 data)
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), sequential: training accuracy 1.0, optimizer steps 150, parameters 20391. Memorization only; see run note for validation forced curves.

## Pilot · ID · integration timing
- [Repaired-data smoke 20261020-230230-21f09481](runs/20261020-230230-21f09481.md): complete end-to-end wall time 30.831707791 seconds on CPU; includes generation, both core models and forced-loop validation.
- [MPS smoke 20261020-234525-4cb9a268](runs/20261020-234525-4cb9a268.md): complete end-to-end wall time 23.83728112501558 seconds on MPS; both core conditions, 24 steps each, 20391 parameters. Execution check only.
- [CPU pilot-path smoke 20261020-235545-5212507a](runs/20261020-235545-5212507a.md): complete end-to-end wall time 39.483332625 seconds on CPU; best/final checkpoints and raw forced-loop traces. Uses configs/smoke.yaml, not the real depths-1–4 solver budget; execution check only.

## Pilot · ID · first non-halting solver screen (learning gate not cleared)
- [20261021-000948-0b8e5e48](runs/20261021-000948-0b8e5e48.md): MPS FP32, 2000 steps per condition, 265863 parameters; complete wall time 242.1748985410086 seconds, process peak RSS 533.109375 MB. Execution passed; convergence_established=false.
- S3: selected step 250 by minimum ID cap-8 validation CE 1.9152034521102905. Selected-checkpoint training cap-8 accuracy 0.2991666793823242; ID (400 examples) cap-8 accuracy 0.1550000011920929, cap-16 0.15000000596046448. Step-2000 ID validation CE 4.499484062194824; final minibatch CE 0.16491810977458954. These losses describe the final model, not the selected checkpoint.
- Latin: selected step 250 by minimum ID cap-8 validation CE 1.879794955253601. Selected-checkpoint training cap-8 accuracy 0.29750001430511475; ID (400 examples) cap-8 accuracy 0.17000000178813934, cap-16 0.16500000655651093. Step-2000 ID validation CE 4.784692287445068; final minibatch CE 0.05399966612458229.
- Interpretation: no reliable held-out learning demonstrated. Falling minibatch loss with rising validation CE is consistent with overfitting; final-checkpoint whole-training-pool accuracy has not yet been evaluated. Do not proceed to halting based on execution completion.

## Pilot · pseudo-OOD depths 5–6 · same selected solver checkpoints
- [20261021-000948-0b8e5e48](runs/20261021-000948-0b8e5e48.md), S3 (200 examples): cap-8 accuracy 0.16500000655651093, cap-16 0.1850000023841858.
- Same run, Latin (200 examples): cap-8 accuracy 0.14499999582767487, cap-16 0.1550000011920929. Reported after ID-only selection; these values do not establish the intended structure contrast or guide the next solver diagnostic. Sealed OOD depths remain untouched.
