# Adaptive sequence stopping implementation plan

> For agentic workers: use superpowers:executing-plans for inline implementation, with one fresh final review. User delegated solver/planning choices and requested planning first. No production implementation has started. User explicitly requested STOP after this plan for review; do not beginTask1until thatreview.

**Goal:** Execute the bounded, falsifiable solver→opportunity→learned-stopping study without weakening historical graph gates.
**Architecture:** New masked subclass reuses the old parameter layout; sequence recovery reuses immutable bank/train/calibration helpers. Separate stable stopping math, online policy engine and head-training/evaluation orchestration. No edits to old model/data/038runner.
**Tech stack:** Python, existingPyTorch/NumPy/YAML/scientificstack, MPSforrealjobs, CPUunittest/smokeforCI. No newfrontend/service/dependency.
**Spec:** [adaptive-sequence-design.md](adaptive-sequence-design.md). Exact thresholds, budgets, data memberships, caps, seedlist and claim rules there are binding for every task.

## Global constraints and review focus
- Startnow after plan completion; no arbitrarycalendarwait. Queueonly gate-eligiblephase; noautomaticfollow-up.2hours aggregateMPSbudget andNovember27noonhardstop; no new7–12data/predictions. Failedoutcomes preserved.
- Realwidth128/heads4/FF512,FP32,b32,sharedlayer/inputinjection/noindex. Smokewidth<=32/steps<=32/training-onlyexamples and about2minCPU. Immutableoriginaloperators/checkpoints/bank; data.lengthmetadata nevermodelinput.
- `src/models/halting.py`interfaces already frozen: implement without renaming or adding requiredargs. KL-plus-entropy is confidencebaseline, not a secondtrainedhead. Nojointfinetune/newbackbonestudy.
- Sourceprovenance must cover transitively used numericalkernels and rawarchives. Freeze stage-specific numericalmodules before their evidence runs; a later dispatcher addition may be admitted only by an explicit reviewedhash record, not broadignore. Changed numericaldependencies invalidate relevantpreparation/cache/calibration. Tests/configs and smallrunmetrics/notes traveltogether; no automaticcommit/push inthisphase.
- Reviewfocus1: padding flags/order/keymask onMPS; test batch-specific masks, unchangedparameterinitialization, no all-maskedrow and active-outputinvariance to PADembedding/positionperturbations.
- Reviewfocus2: shortcutroles/finite domains; test train/selection/confirmationdisjointness and training-onlyfixtures; heldoutlookup mislabeling rejected.
- Reviewfocus3: extremehazards/terminalmass; test finitevalues/gradients at±1000,cap1,normalization, exactgeometricmatching, no rawhazardmutation.
- Reviewfocus4: onlineexecution mustnotcompute futurestepsforexitedrows; instrument blockcalls/activebatchsizes and test prefixagreement with fulltrace using fixedRNGstreams and rowreordering.
- Reviewfocus5: smallsample/confirmation integrity; test noRNGpseudo-replication, exactharm-boundzeroevents, lockedpolicyhashes, repeatedconsumptionrejected and uncertaintylabels when claimcriteria fail.

## Task1 · masked solver and preparation (implement first)
Files: new `src/models/masked_sequence.py`, `src/sequence_recovery.py`, `scripts/adaptive_sequence.py`, `configs/sequence_mask_{preflight,prepare}.yaml`, `tests/test_masked_sequence.py`, `tests/test_sequence_recovery.py`; minimal route in `scripts/run_queue.py`. Queue039createdonlyafterCPUevidence.
Interfaces:
- `MaskedSequenceTransformer(RecurrentTransformer)` preserves constructor/state_dictkeys; `step_with_mask(state,e,pad_mask)`→(state,answer_logits,raw_halt_logits); `rollout(tokens,max_steps,force_all=True)`samepublicresultshapesaslegacy. Validatecanonical100slotauxinputandderivepadmaskfromtoken7.
- `run_recovery(config,run,member)` phasespreflight/prepare initially; consumes immutablebank from `src.sequence_diagnostic` and current config. Persist phase-resolvedconfigs, exacttrainingrows, CPs/rawtraces/history and metrics. RealpilotphaserejecteduntilTask2/evidence.
- Reuse `Run`, `train_steps`, `measure`, `calibrate_arm`, bank/manifest/goldverification. Model factory explicitmaskedclass; do notmonkeypatch legacyfactory. Sourcechecks newstage-specificdependencylist.
Steps:
- [x] Write tests before implementation: parameter/stateidentityseed566vslegacy; maskedactiveoutputs invariant toPADpositions' embeddings atcaps1/4; differentmasksperrow; allfrozenencodingrules; lossgradfiniteCPU; MPSconditionalfinitegradienttest.
- [x] RED: `/Users/sohail/miniconda3/bin/python3 -m unittest tests.test_masked_sequence tests.test_sequence_recovery -v`; expect missingmodule/newbehaviorfailure.
- [x] Implement minimumsubclass/runner/configs/queueCLI. Test firstANDsecondoperatorfailstopallcalibration; rejectedphase/hardware/configmutation; old038unchanged; source/CP/banktamperingrejected.
- [x] GREEN targetedtests, fullunittests then loggedconfigs/smoke.yaml end-to-end. Verifyrawmetrics/notehashes. No realheldoutfixturepredictions.
- [x] PreflightCPU only; pin038reference+smokeevidence; prepareguardedMPSlauncher and only039. VerifytwoMPSsmoketests beforequeue. Logactual64fit/500timing; STOPifgatesfail. No pilotbudgetchosenuntilrealcalibration.
Completion artifact: immutablemaskedpreparationevidence with overfit/calitimes or explicitfailedrun. Allnotesupdatedsameworktree. Stopforuser-run handoff onlyif agentMPS unavailable.

## Task2 · paired solver pilot and opportunity screen (conditional)
Files: extend `src/sequence_recovery.py` forpilotbeforeitsfirstpilotrun, `configs/sequence_mask_pilot.yaml`, tests/recovery coverage. Preservepreparationnumericalkernels; if file-levelsourcechecks need fresh evidence after pilotimplementation, explicitlyrerun boundedCPUevidence and verify archivedpreparation kernels rather than accepting arbitraryedits.
Interfaces:
- `resolve_solver_budget(seconds_by_condition)`→frozenU or insufficient-budgeterror, formula inDesignB.
- `summarize_opportunity(logits,targets,lengths)`→fixedcapmetrics,T*,t_i,groupcounts,gate,definitions. Purecachedarrayanalysis, not predictor.
- `run_recovery(...phase='pilot')` usesfrozenbank/positivepreparationgate+budgetrecord; outputsselected/finalCP, train/selection/pseudo traces1..16 andgateJSON; neverconfirmation.
Steps:
- [ ] REDtests: budgetrounding/minimum/cap/nonfinitetime rejection; all1loopcorrectfailsopportunity; halfstableat1/halfstableat3withT*=3passes; never-correctexamplescannotqualifyaslate-stable; constructedmixed-needcasepasses; latewrongflipnotcountedasstable; selectedcheckpointstrictmacroCEearliesttie; finaldistinctrole.
- [ ] ImplementfixedU/check250matchedS3Latintraining withtrainlengthbalancedpresentations. Generictrain_stepscallback usesexplicitmacroselectionCE ratherthanpoolCE; anytrainhelperextension defaultsunchangedandrequiresregressiontests. Preferlocalcallback-evaluator over changingoldtrainbehavior.
- [ ] GREEN CPUtests/smoke, evidencefreeze andsingleMPSrequest. Preservepairedminibatch/horizonhistories andallcheckmetrics; verifyperlengthconvergence/opportunityexactly. Stop if eitheroperatorfails. No headtraining/confirmedpositiveclaim fromselection.
Completion artifact: reliablecandidateCPsandpositiveopportunitygate, orclosedfailed/one-fixed-budget outcome.

## Task3 · stable halting math and frozen-feature head training (conditional)
Files: existing `src/models/halting.py`; new `src/sequence_halting.py`, `tests/test_halting.py`, `tests/test_sequence_halting.py`; separateheadcalibration/headfitconfigs. AddCLIphase dispatch with documenteddependencyidentity.
Interfaces:
- `stop_distribution(halt_logits)`→(stop_mass,log_stop_mass,survival_before_step), all[B,T],tailcollapsed.
- `geometric_prior(alpha,max_steps,device=None)`→[T]tailcollapsedprobabilities.
- `ponder_loss(step_logits,halt_logits,targets,alpha,beta)`→scalarmeanexpectedCE+betaKL.
- `cache_features(model,tokens,cap,path)` saves headfeatures[B,T,2W], answerlogits/rawhead,tokens,source/CPidentity. Onlytrainingcacheconsumedbyoptimizer. Verify cachedheadoutputsreplayrawhaltheads; frozenbackboneweightsunchanged.
- `run_sequence_halting(config,run,member)` head_calibrate/head_fit phases; consumes Task2validatedcandidate+frozenbudget, outputsfresh-headtimingsorfinalbetaCPs. Nojointfinetune. Featurecachegenerationchargedasseparatebackbonecompute.
Steps:
- [ ] RED tests mathasReviewfocus3, expectedmanualtwo-stepCE/KL, gradientsreachheadonly and rawterminalhazardunchangedaftertailcollapse. Cap12training/16rawextensiontestedwithsyntheticfixturewithoutrealheldouts.
- [ ] Implementmathandcacheidentitychecks. Cachedtraininglossmatchesdirectfrozenbackboneloss onsmallCPUfixture; cachetamper/changednumericalsource rejected.
- [ ] GREENtests then500stepfreshheadcalibrationMPS; resolveHbyDesignDformula; freezebeforebetaheadsrun. Trainexact3betas/condition withsameH/initialhead/sampling. Noearlycheckpointsearch. Persistallcandidatesincludingcollapsedones.
Completion artifact: testedprobabilitymath, immutablefrozenbackbone+candidateheads andvalidationhealthmetrics, orfailedgate. Neverlabel fixedconfidenceaslearned.

## Task4 · fair stopping policies and online execution (conditional)
Files: new `src/stopping.py`, `tests/test_stopping.py`; integrate selection in `src/sequence_halting.py`; use existing latencycodepatterns without changinglegacyfixedresultsemantics.
Interfaces:
- `infer_online(model,tokens,policy,cap,uniforms=None)`→predictions,steps,forcedexit,executioncounters. Configuredpolicycontainsfixedbudget/confidencethresholds/CDFtau/controlbudgets; sampledPonderhazardsreadcurrentstateonly. `uniforms`fixedperexampleperstep fromID-keyedRNG forreproducibility; no labels allowed.
- `policy_expectations(answer_logits,stop_mass,targets)`→expectedaccuracy/loops/terminalmass; nofull-traceweightedanswerargmax.
- `select_policies(selection,proxy,candidates)`→frozenpolicyconfigs+allhealthtriggers; DesignD/Egrids/ties/noeligiblecandidatebehavior.
- `budget_control(fixed_correct,budget,lengths=None)`→one/two-pointglobalorlengthconditionalbudgetmixtures maximizingvalidationaccuracy underbudget; nooraclefuturedata. Enumerate16budgets, nooptimizationdependencyneeded.
Steps:
- [ ] RED tests confidenceKLdirection/twoconsecutivechecks/earliest3; CDFthresholdcrossing; stochasticexitdistributionversusexactp; tailforcing; perrowearlyexitblockcounts; fixed/controlpoliciesneverevaluatehaltheadanddonotstorefulltraces; reorder-independentRNG; all-exitedbatchstop; fulltraceprefixagreement.
- [ ] RED tests mixtureoptimumincludingmixturebetterthansinglecap, budgetbound, lengthconditionalgroups, collapsed/allrejectedscreen, zeroIDtailproxycomparisondenominator handling.
- [ ] Implementonlineengine and pureselection/controls; finite-outputchecks. Labelshadow/fulltrace16costseparately. Logs rawsurvivalbefore/after8/12/16 independentofcapforcing.
- [ ] GREEN CPUtests+boundedMPSsmoke. Selectcandidatebeta/policies ONLYfromspecifiedselection/proxy; writefrozenmanifestwithallidentities/seedstreams. Do notconsumeconfirmationyet.
Completion artifact: trueearlyexecution tested, faircontrols andfrozenpolicysettings; noheadlineclaimbeforeTask5.

## Task5 · seed replication, confirmation, uncertainty and report artifacts
Files: confirmation/replicationconfigs; new `scripts/analyze_stopping.py`, `tests/test_stopping_analysis.py`; extendorchestrator/evaluationfileonlyasneeded; notes/results/finaloutline; smallCSV/JSON/figureslater.
Interfaces:
- `analyze_stopping(records,analysis_seed=20261124)`→pairedsequence-unitexpectation/execution/accuracy/CI/safetybounds andclaimtiers. Usesonlyfrozenrecordedsources; nonfinite/missingpolicy/checkpoint/split/seed identitiesareerrors.
- `claim_confirmation(protocol_hash,root)` single-useatomicclaim; failure/killedrunconsumesthereservation. A retryrequiresreviewedresumeprotocol, nevernewheldoutstrings. Allpredeclaredpolicies/seedsinoneconfirmationrun withresumableartifactrecordingonlyifplannedbeforeconsumption.
Steps:
- [ ] Reserve/projectionbudget forseed566confirmation/latency first; trainseed567/568solvers/headswithfrozenU/H/566beta onlyif566gatespassed and BOTHreplicationsfitremainingbudget. Ifnot, skipbothprospectivelyandsingle-seedlabel. Recompute eachreplicateT*/confidence/CDF/controlvalues on itsownselection usingfrozenalgorithm, then freezeallvalues. Reportfailedreplication; noreplacementseed. No newbetagrid. FreezeallCPs/policiesbeforeconfirmation.
- [ ] RED tests noninferiorityboundzero/oneharmfulcases; bootstrapunitsequencesnotdraws/seeds; simultaneousoperatorpairpreservation; nofixedcap1loserselectedonall1loopdata; samecomputecontrolcomparisonrefuseshighercomputeclaim; confirmationsinglerunclaim/reuse/tamper rejection.
- [ ] ImplementandGREENanalysistests; requireunit-testfixtureIDnamespaceexcludedfromactualconfirmation. FullCPU suite/freshfinalreview beforeoneMPSconfirmationrequest.
- [ ] Evaluatefrozencandidatepolicies,computeexactexpectationsand20onlineRNGstreams; separate seed566-onlybatch1/32latency20warmup+100measured BATCHCALLS perpolicy/operator (up to4policies;1920totalcalls), notcomplete-datasetrepetitions, asDesignF. No testbasedsettingchanges.
- [ ] Reportactualgates/results/intervals/seedspread, matchingaccuracy-computecurves, controlcomparisons, countsandlatency. Strongerclaimsbeyondlength/operatorstructureonlyif correspondingcontrolcriteria met. No originalgraphclaimor OOD7–12result.
Completion artifact: one source-bound confirmationpackage andhonestclaimtier (positive/preliminary/inconclusive/failed), updatednotes anddigitalposterreadyfigures.

## Plan self-review and practical handoff
- EveryrealphasehasCP/source/bank/config/hashchecks, CPUtestpath, MPSownership, budgetlimit andfailedrun logging. Numbers inprotocolareprospective thresholds/budgets; notes/results getsobservedmetrics only.
- Stop rulespreventnewarchitecture/optimizer/seedsearch. Arrayanalysisusesnoextramodelruns. Cachetrainingdoesnotfakeonlinecompute. Pointestimatessuccessdoesnotguarantee statisticalconfirmation atn252.
- Plan scopeincludescorrectness/reproducibility/claimtest, notguaranteedpositiveoutcome. Originalbenchmark/haltingcoreincomplete stays disclosed. Posterworkcontinueswithexistingverifiedevidence regardlessofnewstudyoutcome.
- Onlyplanningdocumentsarewrittennow as requested. Stop forSohailreview as explicitlyrequested; afterreviewstartTask1immediately; no needwaitforNovember25. Useguardednormal-TerminalhandoffifrealMPSunavailabletoagent; implementation/test/logworkotherwisecontinuouswithingates. Commit/push throughuserauthorizedworkflow afterreview, not aninferredsideeffectofplanning.

## Execution ledger · November24
- User approved starting after review. Task1 is in progress: masked subclass, preparation runner/CLI/configs/queue route, CPU tests and source-bound preflight/smoke implemented and reviewed. Full182tests175passed/7MPSskips67.198s. No findings deferred.
- CPU evidence: 20261124-120424-d908daf9(preflight),20261124-120442-30005b7e(smoke). Only039eligible; realfit/calibration not run in agent process(MPS unavailable). Hand off `/bin/bash /private/tmp/csci566-start-mask-preparation.sh`. Task1 is not marked complete until actual gates/timing are verified.
- Ruling: use current user workspace and notes/ plan locations, consistent with team protocol and read-only .git boundary. No worktree/commit mutation. Historical numerical checks retain exact record pins and old dispatcher hash while permitting only the newly reviewed queue route.
- Tasks2–5remain inactive pending Task1 outcomes; no speculative halting/pilot implementation or measured-budget invention.

## Execution ledger · Task2 ready November24
- Task1 complete:039verified, both64/64at100updates and fresh20+500MPS calibration. Pinnedrun20261124-121455-5cfff76c. Fixedrule resolves8000updates/operator/check250, cap8pairtrainingestimate1053.1873326729983s (not totalwall).
- Task2 implemented in separate sequence_pilot.py/CLI to preserve039numericalsources. Unique3/4IDmacroCEcallback selects strict-earliestcheckpoint; unchangedtrain_stepsprovides optimization. ExtraIDforwardcost includedintotalwall.
- Freshreview identified projectedcutoffgap, fixed RED→GREENwithguard_work and near-cutoff/exhaustedbudgetregression. Targeted9tests pass; final191tests184pass/7MPSskip66.323s. CPUfixture20261124-122524-01c64940verified; no realheldoutfixtureuse.
- Only040eligible; use `/bin/bash /private/tmp/csci566-start-sequence-pilot.sh`. No actualpilot/halting/confirmationyet; Task2inprogressuntilactualgate/artifactinspection. Nextstagesconditional, no automaticheadtraining fromtinyfit.

## Task2 completed · November24
- Actual040run20261124-122911-08e5cf20,statusok, both8000updatehistories/checkpoints andallmetricsverifiedby20261124-124217-b202d41c. ReliablelearningandopportunitygatesbothFALSEforeachoperator. Stopthisboundedstudy underapproveddesign; Tasks3–5noteligible. No extraimplementation orbudgetextension.
- Read-onlyverification checkedfullsources/archivedconfigs/request/bank/independentgolds, strictmacroCEearliestselection, pairedRNGs, fourCPs/twelve16looptraces, perlength/loop/baseline/CE/margin/flipmetricsandallgates. Actualwall706.6096747500123s/RSS620.4375MB; no newpredictionsduringverification.
