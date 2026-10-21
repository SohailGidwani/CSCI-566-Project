# Current state · 2026-10-20 · first milestone complete

- Session: Sohail Haresh Gidwani via Codex. Full v3 HTML and embedded JSON read; no pre-existing code/notes.
- Delivered: frozen interfaces/stubs, configs, CPU CI definition, run logger/seeding/environment/source capture, queue, four operators, paired generator/independent solver/grouped splits/encoder, nuisance audit, shared recurrent model, tiny overfit, calibration.
- **Depths 7–12 remain sealed.** No OOD data/results/tuning. Evaluation protocol not frozen. No broad sweeps, CLRS, learned-halting training or main solver pilots started.

## Verified

- `python3 -m unittest discover -v`: **25 tests, 24 passed, 1 MPS skip**, 20.266 seconds in final full run. Critical/important review findings fixed with regressions.
- `env PYTHONPYCACHEPREFIX=/tmp/csci566-pycache python3 -m compileall -q src scripts tests`: passed. Default macOS cache writes were sandbox-denied; no syntax error.
- Four arrays match embedded v3 JSON exactly; Latin/associativity/reversal/S3 permutation/subtraction identity checks pass.
- Data: unique paths, DAG/malformed-input rejection, pairing, renaming/order invariance, family partitions, ID/proxy ranges and metadata boundary tested. Group hashes ignore query, labels, names and order.
- Current generator **degree-matched-flow-v3**: frozen joint degrees and query degrees (0,2,2,0), randomized names/order, constructive max-flow completion, independent path checks. See [data](data.md), [decisions](decisions.md).
- [Current audit](runs/20261020-225621-3532d846.md): 1,200 train and 1,200 held-out ID families. Logistic depth accuracy 0.16583333333333333, bootstrap 95% [0.1475,0.18916666666666668], permutation p=0.5; forest 0.1525, interval [0.13164583333333332,0.17333333333333334], p=0.92. Oracle control 1.0. Gate passed; no absence-of-leakage claim.
- [Current smoke](runs/20261020-230230-21f09481.md): 30.832 seconds CPU end to end; both core models, forced validation curves through loop 16; width 32, 20,391 parameters, one shared block.
- [Current 64-example overfit](runs/20261020-230301-2940a518.md): S3 training accuracy 1.0 at 100 optimizer steps; Latin square 1.0 at 150. Separate models, paired seeds/inputs, fixed four-loop diagnostic. Not evidence of generalization.
- [Calibration](runs/20261020-225029-c0549fb9.md): 500 measured steps after 20 warm-up, width 128/heads 4/FFN 512, batch 32, cap 8, FP32; **0.15515917483000022 seconds/step on CPU**, 265,863 parameters. Repeated preloaded v1 batch; shape timing only, no MPS or learning claim. No full run budget chosen.
- Queue: six done, one failed; no pending/running requests. All ten logged runs, including failures/ablation and the later pre-push smoke, have notes and metrics. The original nine were uploaded; the new verification run remains local.

## Failures and limits

- [v1 audit](runs/20261020-224439-a2185456.md) failed: logistic 0.265, forest 0.2733333333333333, both p=0.01. [Ablation](runs/20261020-224906-7e9ef2aa.md) localized query/global degrees. Original generator restored into historical artifacts only after SHA verification.
- [v2 audit](runs/20261020-225241-d7595b21.md) exhausted 10,000 generation attempts; no classifier metrics. Replaced sampler rather than raising limit. Device/dtype correction retains original values.
- v3 is a restricted degree-constrained ensemble, not uniform DAG sampling. Acceptance: 2400/169344 (0.01417233560090703). Generation efficiency needs review before large datasets. Shallow screening does not rule out structural shortcuts.
- M4 Pro/24 GB verified. PyTorch 2.8.0 cannot access MPS in this sandbox; MPS smoke and accelerator peak memory remain unverified.
- Halting math/loss, confidence/learned exits, warm-start, collapse enforcement, same-checkpoint policies, latency and publication plots are explicit next-stage stubs. Their acceptance gates are not claimed passed.
- CI YAML exists and its CPU commands passed locally; no remote GitHub Actions run yet.
- Git initialization denied (`.git: Operation not permitted`); no repository/SHA exists. Work is uncommitted. Runs record source/config hashes and dirty state; new runs snapshot source. Early runs have hashes plus verified original generator, not complete historical logger snapshots.
- [Artifacts](artifacts.md): browser-confirmed manual upload. Native Chrome shows all 9 run folders plus checksum/guide and “11 uploads complete”. Actual artifact folder: https://drive.google.com/drive/folders/1ES3p3Sx-CvDdcBCc24AHiSsv47A4x7n2. Remote hashes and external viewer permissions not tested; Sohail manages invitations. Local upload snapshot remains unchanged. This semester's report format/page limit still unconfirmed.

## Exact next steps by owner

- **Sohail:** outside sandbox initialize Git and commit source/configs/small metrics/notes together, with no tool attribution; push to run CI and review the restricted ensemble. Check MPS with `python3 -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"`, then queue another `calibrate` request for MPS if available. Next stage: implement guarded main sampled-horizon pilot launcher in `src/train.py`, train depths 1–4 to convergence, benchmark loops 1–16 on ID, then halting. Keep OOD sealed.
- **Manaswi:** review data modules/hashes; improve generation acceptance without losing degree matching, version any change and rerun unchanged audit. Proxy manifests use `make_dataset(...,[1,2,3,4],...,'train')` and `make_dataset(...,[5,6],...,'validation')`; preserve family grouping.
- **Aditya:** review audit failures/success and derive measured ID forced-loop figures from `src/evaluate.py` and metrics. Implement stopping/plot stubs after converged solver exists.
- **Tyler:** maintain logger/queue/notes/CI; use the actual artifact-folder URL in notes/artifacts.md; upload completion and all run folders are browser-confirmed. Remote byte/hash verification remains optional follow-up; local copies already pass SHA256 checks. Confirm report requirements. Prepare MPS timing/latency; arithmetic training and CLRS remain deferred.
- Pick-up: `python3 -m unittest discover -v`; `python3 -m scripts.smoke --config configs/smoke.yaml --member 'Your Name'`. Real requests follow [queue/README.md](../queue/README.md). Full audit: `python3 -m src.audit --config configs/audit.yaml --member 'Your Name'` (CPU, measured about six minutes here).

## Pre-push review · 2026-10-20 23:33 PDT
- Ready to push the first milestone; [full check](prepush-check.md). Tested an isolated copy of Git-eligible files: 24 tests passed, 1 MPS skip; CPU smoke passed in 29.333 seconds; package build verified with supported setuptools. Artifact exclusions and basic secret-pattern checks passed.
- One stale README artifact sentence corrected; no production-code changes. New pre-push smoke run `20261020-233110-9f76f3c6` is logged locally and has not been uploaded. The existing Drive upload snapshot remains unchanged.
- User will initialize/push private GitHub repo. Remote CI/privacy/branch settings are not yet verified. Later-stage functionality remains deliberately unimplemented.
