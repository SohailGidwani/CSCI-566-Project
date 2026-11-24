# Learning-failure roles (selected / final / training-selected baseline)

Numbers below are produced by `src.evaluate.summarize_learning_failure` from committed run artifacts only. No checkpoints were reloaded and no new training was run. Final minibatch CE is never treated as selected-checkpoint or whole-pool accuracy. Pseudo-OOD remains descriptive and is not used here. Single-seed held-out ID differences are not significance claims.

## Mixed-depth pilot + selected/final diagnostic

- Pilot: [20261021-000948-0b8e5e48](runs/20261021-000948-0b8e5e48.md). Final replay: [20261024-213605-a0d7347c](runs/20261024-213605-a0d7347c.md). Joined via `diagnostic_run_dir` only after `source_run` matches the pilot `run_id`.
- S3 / parallel — selected step 250: train cap-8 0.2991666793823242; ID cap-8 0.1550000011920929; ID cap-16 0.15000000596046448; selection CE 1.9152034521102905. Final step 2000: train cap-8 0.940833330154419; ID cap-8 0.17749999463558197; ID cap-16 0.1550000011920929. Training-selected constant baseline: **missing**.
- Latin / sequential — selected step 250: train cap-8 0.29750001430511475; ID cap-8 0.17000000178813934; ID cap-16 0.16500000655651093; selection CE 1.879794955253601. Final step 2000: train cap-8 0.9574999809265137; ID cap-8 0.20000000298023224; ID cap-16 0.20749999582767487. Training-selected constant baseline: **missing**.
- Interpretation: strong final training-pool fit with poor held-out ID; learning gate unmet. No predictive constant baseline was logged for this pair.

## Data10k mixed-depth pilot

- [20261026-201158-5295f871](runs/20261026-201158-5295f871.md); baselines from committed same-run `analysis.json` (training-selected counts only).
- S3 / parallel — selected step 1000: train cap-8 0.1915999948978424; ID cap-8 0.17000000178813934; ID cap-16 0.17499999701976776; selection CE 1.793341040611267. Final whole-pool accuracy: **unevaluated** (final minibatch CE describes a different checkpoint and is not reported as accuracy here). Training-selected constant class 3 → held-out ID 0.1525000035762787 (selected ID is numerically above this constant; not a significance claim).
- Latin / sequential — selected step 1000: train cap-8 0.1624000072479248; ID cap-8 0.16249999403953552; ID cap-16 0.1599999964237213; selection CE 1.8032563924789429. Final whole-pool accuracy: **unevaluated**. Training-selected constant class 0 → held-out ID 0.20999999344348907 (selected ID does not beat this constant).
- Interpretation: larger fixed-update pool did not establish reliable solver learning.

## Depth-1 retrieval

- [20261026-211304-27430798](runs/20261026-211304-27430798.md); full triad in `metrics.json`.
- Parallel — selected step 250: train cap-8 0.28333333134651184; ID cap-8/cap-16 0.18000000715255737; selection CE 1.8831896781921387. Final step 2000: train cap-8 0.8799999952316284; ID cap-8 0.1850000023841858 (final.id_cap16 not logged as a scalar). Training-selected constant class 4 → held-out ID 0.20250000059604645.
- Interpretation: training-pool fit without held-out retrieval advantage over the training-selected constant; no significance claim. The claim that direct visible-edge lookup matches all 400 held-out labels comes from Sohail’s logged retrieval review of saved tokens, not from `scripts/probe_binding.py`. Binding/generalization of the recurrent solver remains the open investigation.

## Documented CPU visible probe (smoke sizes; not a solver result)

- Command (current): `python -m scripts.probe_binding --config configs/retrieval_smoke.yaml --member 'Aditya Raj Vepamaninti'` (writes through the shared Run logger under `runs/<id>/`).
- Run-logged smoke: [20261027-005125-e263e8ff](runs/20261027-005125-e263e8ff.md). Depth-1 only; 64 train / 24 held-out; direct-edge gate passed on 352 targets.
- Historical pre-logger artifact (no Run timings): [notes/probes/retrieval_smoke/binding_probe.json](probes/retrieval_smoke/binding_probe.json). Retained without inventing missing wall/memory fields.
- Surface logistic/forest held-out accuracy 0.2083 / 0.2917; shuffled-label 0.2083 / 0.2500; positive-control deterministic_argmax and logistic both 1.0. Chance 1/6. Descriptive plumbing/surface check only.

## Structured mixed-depth composition · [037](runs/20261120-121102-80d334cb.md)
- Pilot, fresh matched models and fixed presentations; train1–4, IDselection1–4; pseudo-OOD5–6 onlydiagnostic. Both selected step250by minimumIDcap8CE; finalstep2000reported separately.
- parallel: selected train8=0.3925, ID8=0.18, ID16=0.185; final train8=0.99, ID8=0.21, ID16=0.2025; training-selected constant class3 gives IDaccuracy0.1725.
- sequential: selected train8=0.4041666666666667, ID8=0.1875, ID16=0.185; final train8=0.9783333333333334, ID8=0.1825, ID16=0.1925; training-selected constant class0 gives IDaccuracy0.17.
- Failed per-depth learning gate. More training fit and extended rollouts did not establish held-out composition. Standalone depth1confirmation034 remains valid in its own setting; these models were freshly initialized, so do not call the mixed-depth failure catastrophic forgetting.

## 038 · auxiliary sequence overfit failure (training only)
- [20261121-195422-885e9313](runs/20261121-195422-885e9313.md): one final S3trainingcheckpoint after1500updates,64uniqueexamples,horizon4,14/64correct. No ID-selected role or held-out evaluation exists; do not invent selected/final/IDcomparison. Latin and calibrations blocked.
- Training-only baseline from [20261121-195703-a69d6748](runs/20261121-195703-a69d6748.md): most frequent label in the64trainingexamples is0,14/64correct. Model predicts57class5/7class0, so matching baseline accuracy does not mean identical predictions. Length1lookup1/6correct. No operator comparison, convergence, generalization or computational-depth claim.

## 040 · masked auxiliary sequence pilot
- Source [20261124-122911-08e5cf20](runs/20261124-122911-08e5cf20.md), full cached verification [20261124-124217-b202d41c](runs/20261124-124217-b202d41c.md). Each condition has distinct IDmacroCE-selected and final roles, plus a constant chosen only from unique training-label counts. No retuning using finalaccuracy.
- parallel: selectedstep500train8=0.4114285714285714, IDselection8=0.3134920634920635; finalstep8000train8=0.8685714285714285, IDselection8=0.46825396825396826; training-selectedconstant_IDselection=0.12301587301587301.
- sequential: selectedstep250train8=0.2019047619047619, IDselection8=0.1626984126984127; finalstep8000train8=0.6247619047619047, IDselection8=0.0873015873015873; training-selectedconstant_IDselection=0.1746031746031746.
- Both reliable-learning and opportunity gates failed. S3finalaccuracy increase does not override lower selectedCE; Latinfinal heldout performance degraded. No operator-dependent compute claim. Oracle mean includes16sentinels for never-correct examples and is not a required or learned computation count.
