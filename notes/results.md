# Measured results

Numbers below are copied from logged runs, with pilot/final and split labels. Failed gates are retained. No OOD results.

## Pilot · ID · failed nuisance gate
- [Audit 20261020-224439-a2185456](runs/20261020-224439-a2185456.md): logistic depth accuracy 0.265, bootstrap 95% [0.23916666666666667, 0.29083333333333333], permutation p 0.01; forest 0.2733333333333333, interval [0.24833333333333332, 0.2975], p 0.01. Oracle count positive-control accuracy 1.0. Serious training blocked.

## Pilot · ID · repaired generator audit
- [Audit 20261020-225621-3532d846](runs/20261020-225621-3532d846.md): logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475, 0.18916666666666668], permutation p 0.5; forest 0.1525, interval [0.13164583333333332, 0.17333333333333334], p 0.92. Oracle accuracy 1.0. Shallow nuisance screening gate passed; no no-leakage guarantee.

## Pilot · ID · compute calibration only
- [Calibration 20261020-225029-c0549fb9](runs/20261020-225029-c0549fb9.md): 500 measured steps after 20 warm-up, width 128, batch 32, cap 8, CPU FP32. Seconds/step 0.15515917483000022; p50 0.15345335449999986, p95 0.17173895835000047; examples/s 206.23981814198692; process peak RSS 616.953125 MB. 265863 parameters. Repeated preloaded v1 batch; no MPS timing or learning claim.

## Pilot · ID training set · tiny memorization (original v1 data; superseded by repaired-data check)
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-224906-4c48fdad](runs/20261020-224906-4c48fdad.md), sequential: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.

## Pilot · ID training set · tiny memorization (current v3 data)
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), parallel: training accuracy 1.0, optimizer steps 100, parameters 20391. Memorization only; see run note for validation forced curves.
- [20261020-230301-2940a518](runs/20261020-230301-2940a518.md), sequential: training accuracy 1.0, optimizer steps 150, parameters 20391. Memorization only; see run note for validation forced curves.

## Pilot · ID · integration timing
- [Repaired-data smoke 20261020-230230-21f09481](runs/20261020-230230-21f09481.md): complete end-to-end wall time 30.831707791 seconds on CPU; includes generation, both core models and forced-loop validation.
