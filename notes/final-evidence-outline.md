# Final report and poster evidence outline

Working outline, not submission-ready. Sohail Haresh Gidwani via Codex, updated November 24. Accountable team review of sources, wording and contributions remains pending. The submitted midterm and appeal artifacts remain unchanged.

Presentation assets: [ten separate measured figures](../poster/figures/README.md), [offline gallery](../poster/figures/index.html), [source pointers](../poster/figures/evidence.csv), [poster assembly plan](poster-plan.md). Sohail will assemble the poster himself. Slot confirmed: November 30, 6–7 PM Pacific. The November 23 clinic passed without team feedback; TA scope guidance is still pending. These delivered figures replace the “to prepare” status below, not the scientific limits. November 25: [poster-sized overview assets](../poster/overview/README.md) added. Poster wording now states that the 034 retrieval model (from 033) trained on depth one only, separate from 037.

## Scientific question and present answer
- Question: does learned recurrent computation respond differently to parallel-friendly and sequential-favoring composition on matched graphs?
- Present answer: unresolved. Fresh depth-one retrieval with supplied endpoint binding was confirmed, but mixed-depth composition did not generalize under the bounded pilot. No mathematical lower bound, guaranteed novelty, trained-halting result or OOD generalization claim.
- Recovery is a declared representation change, not a replacement of failed historical runs. Engineered endpoint matches explicitly supply binding for depth-one queries; any eventual success there will not establish learned entity matching or composition.

## Report structure and evidence map
1. Motivation and related work: adapt the verified midterm literature, recheck each retained citation. Distinguish associativity/parallel algorithms from empirical loop use. Subtraction decoy shows non-associativity alone is insufficient; operator identity is mathematical/control evidence, not an executed trained-control result.
2. Benchmark and implementation:24nodes,32edges, six classes, unique query path, four operator tables; paired graph inputs, independent solver, grouped splits and input-only leakage audit. Use original audited run notes/source versions in notes/data.md. Do not present CPU smoke audits as full-scale clearance or topology-derived oracle distractor counts as visible cues.
3. Original solver: shared recurrent Transformer, input injection, sampled horizon and selected/final roles. Source-bound baseline records are indexed in notes/failure-roles.md. Full-pool training fit and held-out behavior must stay separate from minibatch loss.
4. Query dependence investigation: controlled presentation and same-graph different-query evaluations; selection, consumed acceptance and training pools labeled separately. Evidence sources below.
5. Structured recovery: describe architecture deviation, explicit visible matching features, unchanged global recurrence and data/label contract. Report confirmed depth-one recovery034 and failed matched mixed-depthpilot037 separately; no matched causal standalone-versus-mixed comparison was run.
6. Discussion: distinguish mechanical correctness/small-set memorization from full-training query dependence and held-out composition. State one-seed/fixed-budget/reused-selection limits and competing representation/optimization explanations. Explain why halting/CLRS/OOD were gated, not silently omitted.
7. Reproducibility and contributions: configs/seeds/code identities/checkpoint locations, measured hardware/timing scopes, CI versus real MPS tests. One-page contribution statement requires team agreement; do not infer contribution percentages from this outline.

## Verified run anchors for recent findings
| Evidence | Source | Permitted use |
|---|---|---|
| E025 | [serialization pilot](runs/20261116-234225-0c2c9075.md) | Selected/final comparison and failed fresh acceptance; augmentation result under this budget |
| E026 | [endpoint swap](runs/20261117-000350-f55e8602.md) | Exact original replay and weak response to changed endpoints; role-distribution limitation |
| E029 | [paired-query pilot](runs/20261117-110723-60d6b0a7.md) | Full training/selection/consumed acceptance paired outcomes; supervision did not clear retrieval gate |
| E031 | [readout pilot](runs/20261118-104512-3c19de3c.md) | Failed selection-only screen, including training failure; no untouched acceptance claim |
| E030 | [readout preparation](runs/20261118-100540-6b1dbc7f.md) | Small-set overfit and fresh synchronized step timing only |

E031 exact claim locators in runs/20261118-104512-3c19de3c/metrics.json:
- C031a: phases.pilot.constant.selected.train.both_correct and .families; phases.pilot.query.selected.train.both_correct and .families.
- C031b: phases.pilot.{constant,query}.selected.selection_views.original.{both_correct,families,unchanged_predictions}.
- C031c: phases.pilot.{constant,query}.{selected_step,selected_ce,selection_gate_passed}; candidate_arm and candidate_gate_passed.
- These claims were checked against saved traces by the read-only verifier recorded in notes/log/2026-11-18.md; human manuscript verification remains pending.

## Figures to prepare from recorded data
- Per-experiment selected/final training and held-out accuracy, with exact run IDs and population roles; no cross-experiment matched causal claim.
- Paired-query both-correct and unchanged-prediction counts; graphs are the unit, not800independent rows. Clearly label selection versus acceptance. No invented confidence intervals or significance bars.
- Original100-token architecture and proposed33-record recovery as separate diagrams; explicit visible flags highlighted. Mark recovery empirical status accurately.
- A single provenance/data-flow diagram: paired generation → grouped split → input audit → selected/final checkpoints → raw traces → figures. OOD and halting gates remain closed.

## Poster narrative and defense
- Lead with the question, benchmark/control design and the strongest completed evidence. Include failure and uncertainty plainly.
- Demo may show a deterministic reference solution and saved model predictions side by side; label the solver as a reference, never a successful learned model.
- Every member should explain query pairing, source/target interventions, why marginal accuracy can mask unchanged answers, expected versus executed compute, and why current evidence cannot answer the central hypothesis.
- Prepare a direct answer to TA feedback: fixed-loop solver verification comes before learned halting; proxy/collapse plan stays documented; external benchmark extension is deferred with its rationale, not claimed as completed.

## Delivery checkpoints
- Recovery cutoff November21evening; scope feedback atNovember23clinic.
- Poster claims frozenNovember25, artworkNovember27, individual defense rehearsalNovember28–29, poster/demoNovember30.
- Final analysis/report/contribution statementDecember1–5; target submissionDecember6, official deadlineDecember7at23:59Pacific. Later Piazza requirements still need checking before submission.

## E033 · supplied-binding retrieval recovery (pilot / reused ID selection)
- Source: [033run](runs/20261118-202943-68fbf2ce.md), metrics.phases.pilot.selected.{train,selection_views}; all paired training and three-view selection answers correct, selected step2000. Selected=final weights. Read-only raw verification passed.
- Claim permitted: structured representation with explicit visible endpoint matching supports depth-one retrieval under this seed/budget. Do not claim learned entity matching, a matched causal architecture effect, composition, halting or OOD generalization. Fresh confirmation034 subsequently passed; keep both separate from original atomic-model failures and mixed-depthpilot037.

## E034 · fresh supplied-binding retrieval confirmation
- Source: [034run](runs/20261118-210158-b3642ee4.md), metrics.views.{original,entity_names,edge_order};400/400families both correct per view atcap8. Same400families reused across views,800questions each; no1200-independent-family claim. Fixed033selected checkpoint,zero updates,unchanged weights, prior4000groups excluded; raw verification passed.
- Upgrades E033 from reused selection to one fresh ID depth-one confirmation under supplied endpoint matching. Does not demonstrate learned identity binding, composition, operator-dependent compute, adaptive halting or OOD. Confirmation consumed.

## E035 · structured input depth-cue audit
- Source: [035run](runs/20261119-121842-6ff8f7dd.md), metrics.screens,gate,direct_edge_control,oracle_distractor_count. Full1–6shallow screen failed; conditional2–6passed. Direct queried edge identifiesk1under the unique-path contract. Both outcomes belong in the report.
- Planned presentation: one small table with domain,chance,model accuracy/CI,p-value; distinguish depth-prediction audit from solver answer accuracy. Treatdepth1asretrievalcontrol. No absence-of-leakage, causal attribution to a single feature, or loop lower-bound claim.

## E037 · matched mixed-depth composition (pilot; failed learning gate)
- Source: [037run](runs/20261120-121102-80d334cb.md), metrics.conditions.{parallel,sequential}.{selected,final}.{train,validation_id,pseudo_ood}; .by_depth and .composition_2_4 hold population-specific per-loop metrics. .constant_baseline is selected only from training labels. Both selectedstep250by minimumIDcap8CE; finalstep2000must remain separate.
- Permitted claim: both operators reached high training accuracy while held-out mixed-depth performance stayed low, includingdepth1; extending selected checkpoints to16loops did not establish reliable learning. Failed per-depth gate closes this bounded pilot. This does not answer the original operator-dependent compute question or show a sequential lower bound.
- Include a compact selected/final training-versus-ID table, validationCE curves and separate depth1/depths2–4 panels. Fixed-loop curves are raw16-looptrace prefixes, not separately measured executionlatencies. Pseudo-OOD5–6is pilot diagnostic, never sealedOOD7–12.
- Limits: one seed/budget; engineered binding; failed full-depthaudit/visibledepth1cue; reused tuningdata; six prior tinyunitfixture validation exposures disclosed in data.md. No fresh composition confirmation, trainedhalting, multicondition finalcore1–6, externalbenchmark or OOD experiment was completed.
- Recommended finish: use the verified diagnostic/recovery/failure chain as the final empirical scope, obtain TA feedback, and explain why solver reliability gated stopping-policy claims. Report deferred warm-start/proxy/collapse/extension protocols as planned work, never accomplished mitigation/results.

## E038 · auxiliary sequence preparation failed (training only)
- [20261121-195422-885e9313](runs/20261121-195422-885e9313.md): ordered relations supplied to unchanged atomic recurrent model; S3overfit64failed at1500updates/horizon4(14/64correct). Latin, calibration and pilot never executed. No graph or operator-comparison result.
- [20261121-195703-a69d6748](runs/20261121-195703-a69d6748.md): exact inputs/independent targets/provenance verified from existing artifacts, no new model predictions; baseline14/64, predictions57class5/7class0, length1lookup1/6. Removing navigation was insufficient under this encoding/optimizer/budget; does NOT show that composition itself is the obstacle.94–97paddingpositions and failed lookup limit interpretation; cause remains unestablished.
- Include at most a compact preparation-failure row or limitations paragraph, not a new main-result panel. Strongest completed positive evidence remains fresh supplied-binding depth1retrieval; original operator-dependent compute question unresolved.

## E039–040 · padding mask restores tiny fitting but not reliable composition
- Preparation [039](runs/20261124-121455-5cfff76c.md) reached64/64in100updates each after038unmaskedS3failedtinyfit. One-variable mask intervention under matchedinitialization/input/optimizer/seed; replicated/generalization claim not established by tinyfit.
- Pilot [040](runs/20261124-122911-08e5cf20.md), verification [20261124-124217-b202d41c](runs/20261124-124217-b202d41c.md): selected S3train41.14%/IDselection31.35%, Latintrain20.19%/IDselection16.27%; finalS3train86.86%/IDselection46.83%, Latintrain62.48%/IDselection8.73%. Exact counts and baselines in results.md. Bothlearning/opportunitygates failed. Allresults pilot/reusedIDselection, one seed, proxy5/6tuningdata.
- Permitted claim: masking PADkeys enabled this tiny-set memorization test, but under the frozen8000update budget neither operator met reliable held-outcomposition criteria. S3showed partialheld-outlearning; this does not establish S3/Latincompute differences. Increasing loops8→16did not meet reliability requirements.
- Earliestminimum macroCE selects step500/250. Preservefinalstep8000descriptive results; do not switch tofinalS3basedonaccuracyafterseeingit. CEandaccuracy canmove differently, andfinalmacroCEworsened. Opportunityoracle16sentinels reflectnever-correctcases, not thirteen/fourteenrequiredthinkingsteps.
- Closeplannedadaptivefollow-up beforetraininghaltingheads. No adaptiveallocation, online-exitlatency, seedreplication, freshconfirmation or OOD7–12 result. Head outputs remained identical to untrainedinitialheadweights in allfourCPs. Original research question unresolved.
- Figures worth making: matched038/039tinyfitcurve;040selected/finaltrain-vs-IDbars; perlength3/4andloopcurves. Show correctness/generalization limits rather than a claimedlearned-compute frontier. TAfeedbackonscope remains needed; no newautomaticexperiment.
