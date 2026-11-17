# Midterm report plan · 2026-11-04

## Authority, format and scope

- Owner: Sohail Haresh Gidwani. Sohail approved production after plan review on November4. The [review PDF](../report/midterm.pdf), twelve figure exports and illustrated README are now built; no model run or submission was authorized by report creation. Production status/checks below retain human-review boundaries.
- Professor's instructions supplied by Sohail on November 4: single- or two-column format is acceptable; cover **progress so far, literature review, initial results, and an updated plan for the remainder**. The attached preproposal is an example, not a midterm template. Its two-page limit does not transfer to the midterm.
- The [official syllabus](https://usc-fortis.github.io/CSCI566-F26/syllabus.pdf), course-project table on PDF page 4, confirms those four components and a 10-point group midterm report. The [official schedule](https://usc-fortis.github.io/CSCI566-F26/schedule.html) lists November 9 for this report, November 30 for the poster, and December 7 for the final report; syllabus PDF page 6 sets electronic report deadlines at 23:59 Pacific. Checked November 4.
- Internal target remains a complete draft November 4 night and a verified PDF freeze November 5 night, before November 6. Official midterm deadline: November 9, 2026, 23:59 Pacific.
- Editorial choice revised at Sohail's November 4 request: two columns matching the team's pre-proposal, Times-style black text, centered title/authors, plain abstract and numbered sections. Six main-text pages, one reference page and two appendix pages; nine total after the approved panel/example revision. Keep essential results and both TA responses in the main text. Check Gradescope for any additional limit. No detailed grading rubric has been supplied; completeness cannot guarantee a grade.
- Preserve the working title, “Can a Neural Network Learn How Long to Think?”, with “Midterm Progress Report” as a subtitle. List all four authors in the established order. Do not claim a new successful method in the title or abstract.
- Scientific scope: the matched-graph composition/compute question remains the objective. Current evidence establishes infrastructure, correctness/audit checks and limited-budget learning failures; it does not establish structure-sensitive adaptive computation. Neither improved training fit nor passing execution gates resolves that question.
- [v3 brief](../csci566_adaptive_thinking_v3.html) and [JSON](../configs/project_spec_v3.json) remain the design authority; their embedded JSON matches exactly. Historical “nothing implemented” language and illustrative plots are not current results. Use code/run artifacts for methods actually performed.

## Report structure: the four required components

| Part | Approximate main-text allocation | Content and reader takeaway |
|---|---|---|
| Opening summary and question | 0.4 page | State the controlled question, actual completed work, unresolved solver-learning gate, and present study stage. Abstract drafted last. |
| 1. Progress so far | 1.0–1.2 pages | Task/operator/split controls; implemented model and training procedure; milestone status; explicit changes following both TA comments. |
| 2. Literature review | 0.8–1.0 page | Compare adaptive halting, recurrent computation/input recall, overthinking, and algorithmic benchmarks. Explain the narrow proposed comparison and existing overlap. |
| 3. Initial results and analysis | 2.0–2.3 pages | Current leakage audit, both core conditions and forced loops, selected/final generalization gaps, depth-one retrieval/binding diagnostics, matched local-binding outcome, measured compute. |
| 4. Updated plan, risk mitigation and impact | 0.8–1.0 page | Exact future halting safeguards, benchmark-extension decision, dated gates through the final, limitations and fallback. |
| References / optional appendix | Outside the provisional main-text target | Verified references; detailed per-depth/per-role tables, provenance, hyperparameters and probe definitions. No assumption that the course allows unlimited appendices. |

## TA feedback response map

| TA concern | Concrete answer the report must contain | Evidence/status and location |
|---|---|---|
| Benchmark fixed loops before dynamic heads | Show actual forced answer trajectories through loops 1–16 for both core operators, depth-wise ID accuracy, selected/final roles and cap 8/16. Explain sampled-horizon training versus fixed-exit evaluation. | Existing 009/010/015 records; Part 3, Figure 3 and results table. Benchmarks exist, but solver generalization is not established. Do not call this a converged warm start. |
| Halting may collapse or saturate beyond training depth | Identify solver-learning failure separately from stopping failure. Explain why an inadequately learned solver is not yet a defensible warm-start source. Show the v3 mitigation protocol and trigger/response table below. | Implemented answer solver; halting distribution/loss and online learned/confidence policies remain stubs. Part 1 status and Part 4 future protocol. No halting-health measurements claimed. |
| Calibrate halting regularization on depths 1–6 | Specify pilot train 1–4 / pseudo-OOD 5–6, ID checkpoint selection and validation-only choices for beta, alpha and cap; final selected models train/validate 1–6. | v3 design, not an executed halting calibration. The completed 500-step runtime calibrations are distinct and must not be described as tuning beta. Part 4. |
| Establish impact beyond one synthetic dataset | Separate narrow operator controls from external algorithmic validation; explain what each can answer, dependencies, feasibility and go/no-go criteria. | Four tables verified; add/sub training configs/analysis code prepared but requests 018/019 deferred. No arithmetic neural result or CLRS-derived result exists. Part 4 extension table. |
| Suggested CLRS or multi-step arithmetic | Acknowledge the remaining external-validity gap, give a concrete staged extension, and explain the fixed-input control tradeoff without claiming an extension has run. | Standard CLRS and fixed-size CLRS-derived tasks are different protocols. Modular add/sub remains the same graph family, not a substitute for an established benchmark. Part 2 and Part 4. |

Covering a concern in the report is different from experimentally resolving it. If staff require a measured extension rather than a progress plan, that is an outstanding experimental requirement; wording or attractive diagrams cannot satisfy it.

## Part 1: implemented method and progress

- Task: 24 nodes, 32 directed edges, a unique source-to-target path, six relation classes; 32 shuffled edge triples plus QUERY/source/target/READOUT give exactly 100 atomic tokens. A k-edge path has k labels and k−1 binary fold operations.
- Conditions: S3 associative/order-sensitive and the non-associative Latin-square left fold are the core pair. Addition mod 6 is associative/commutative. Subtraction is a decoy because its left fold equals r1−sum(rest) mod 6. Non-associativity does not prove a neural sequential lower bound; finite-state composition can admit richer representations.
- Describe degree-matched-flow-v3, independent solver/path-count checking, paired inputs and grouped topology-family splits. Depth, gold path, true distractor count, answer and seeds stay outside the model input. True distractor count=32−k is an oracle audit positive control only.
- Report proposed final training/validation depths 1–6 separately from actual core pilot train/ID depths 1–4 and descriptive pseudo-OOD 5–6. Retrieval and local-binding diagnostics are depth 1 only. Depths 7–12 remain sealed and absent from the report.
- Implemented architecture follows src/models/recurrent.py: token+absolute-position embeddings, **h0=0**, original-input projection/injection every loop, one shared pre-norm bidirectional Transformer layer, READOUT normalization and six-class answer head. No recurrence-index embedding. The HTML schematic h0=e is not the implemented initialization; the recorded decision/code takes precedence for performed methods.
- Width 128 / 4 heads / FFN 512 / FP32 / batch 32 for real pilots; tiny smoke/overfit baselines use their separately labeled settings. Report actual instantiated parameter counts from runs; 265863 for the original pilot and 331655 for each local-binding arm. Do not conflate parameter count with executed layers or imply every head received a training signal.
- Non-halting training samples a per-batch horizon uniformly 1–8, independently of graph depth, and optimizes last-step CE. Explain AdamW/LR/weight decay/clipping, seed 566, 2000-update pilot budgets, every-250 validation and earliest minimum-ID-cap8-CE selection. Final checkpoints are diagnostic, not selected retrospectively by accuracy.
- LocalBindingTransformer changes only local input context via the same nominal-size MLP: pointwise repeated-token versus edge/query grouping. Same source cases, initialization, sampled batches/horizons and parameter count; different effective function classes. It is a depth-one encoder diagnostic, not the core S3-versus-Latin experiment or a local message-passing model.
- Status box: data/operators/splits/audit/logger/queue/CI/fixed inference/tiny overfit/runtime calibration/core pilots/diagnostics complete; confidence and learned stopping, probability/loss math, warm-start stages and health monitoring unimplemented/unevaluated. An unused halting MLP/raw output exists in the model; that is not a trained stopping policy.
- Cite actual contributions from merged source/PR/run records. Sohail is responsible for report assembly; do not invent contribution percentages or erase teammate work. Both PR4/PR5 are merged; no draft work depends on waiting for those fixes.

## Part 2: literature review with a comparison, not a paper list

| Primary source | Aspect to discuss/verify in full text | Relationship to this project |
|---|---|---|
| [Graves, ACT](https://arxiv.org/abs/1603.08983) | Learned computation time and its objective | Background; our proposed loss is PonderNet-style, not ACT or an RL reward. |
| [Dehghani et al., Universal Transformers](https://arxiv.org/abs/1807.03819) | Shared recurrent attention and dynamic per-position halting | Established recurrence/halting foundations; our intended stopping is per example. |
| [Banino et al., PonderNet](https://arxiv.org/abs/2107.05407) | Conditional hazards, expected answer loss, geometric-prior KL and inference | Source for the future objective; finite-cap tail handling/warm-start/cap choices are our specified implementation protocol. |
| [Bansal et al., recall and overthinking](https://arxiv.org/abs/2202.05826) | Retaining input during recurrence; degradation under extra iterations | Motivation for injection and forced trajectories, not a guarantee our solver extrapolates. |
| [Fan et al., Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647) | Looped computation, supervision and length-generalization setup | Contrast their training/tasks with our depth-independent horizon sampling and fixed visible input size. |
| [Kohli et al., Loop, Think, & Generalize](https://arxiv.org/abs/2604.07822) | Depth extrapolation, confidence stopping and overthinking | Closest overlap. Our proposed focus is matched operators on per-example graphs, not the first adaptive recurrent model. |
| [Veličković et al., CLRS](https://arxiv.org/abs/2205.15659) and [official library](https://github.com/google-deepmind/clrs) | Algorithm-specific targets/hints, benchmark distributions and size extrapolation | Standardized external validation differs from the core fixed-input protocol; fixed-size derived tasks cannot claim CLRS benchmark scores. |

- Organize into three connected themes: adaptive stopping; recurrent computation/generalization; controlled versus standardized algorithmic evaluation. End each with the specific decision it motivates.
- Metadata/abstract records checked November 4. During drafting verify every technical attribution against the relevant full-text section; fetch exact bibliographic records rather than reconstructing BibTeX from memory. OpenReview's Fan forum hit a browser challenge; use the accessible primary arXiv paper.
- Keep borrowed results separate from our results. No guaranteed novelty, mathematical loop lower bound or claim that poor performance proves model incapacity. Include only references actually discussed.

## Part 3: evidence register and figure plan

Source of truth is each runs/<id>/metrics.json plus its linked notes/runs/<id>.md, config and checkpoint role. notes/results.md / failure-roles.md are navigation aids. Small static figure-data tables must retain exact values, source key, run ID and display rounding. Existing records remain read only.

| Evidence | Source run IDs | Use and limitation |
|---|---|---|
| Repaired generator audit | 20261024-223415-34ca3a84 | Main audit: intervals, permutation/shuffled nulls, answer checks and oracle control. Earlier failed v1 audit 20261020-224439-a2185456 is a short corrective-action example, clearly labeled different generator. |
| Tiny memorization | 20261024-225005-6b4b2551 | Both conditions overfit 64 examples; training-only gate, not generalization. Retain interrupted attempt history without presenting it as training failure. |
| Original core pilot + selected/final replay | 20261021-000948-0b8e5e48 + 20261024-213605-a0d7347c | Both conditions; train/ID selected vs final; forced curves 1–16; depth-wise accuracy. Constant baseline missing for this pair: report missing, do not fill with hindsight. |
| Fixed-update data-volume pilot | 20261026-201158-5295f871 | Larger 10k pool did not establish learning. Use same-run analysis.json for training-selected constants. Final whole-pool accuracy unevaluated; fixed updates differ from fixed epochs. |
| Depth-one retrieval | 20261026-211304-27430798 | Composition removed; selected/final train/ID and training-selected constant. Does not isolate a unique cause. |
| Existing-checkpoint binding probe | 20261103-131355-6ce73048 + cached check 20261103-131722-8d8e0889 | First 64 cases/split; keep accuracy, agreement and changed-target response distinct. Distractor-position confound remains. |
| Matched local-binding pilot | 20261103-175655-7c556da4 + cached check 20261103-185900-b892bff9 | Pointwise/edge selected-final results and failed retrieval improvement; one seed/reused validation. No significance claim. |
| Measured runtime | 20261020-234554-3b19a205 and 20261103-174204-aa5f191a | 20 warmups + 500 synchronized MPS steps; repeated preloaded batch. Add actual pilot wall times with their different scope; no controlled CPU/MPS speedup claim. |

| Display | Required message and design | Placement / provenance |
|---|---|---|
| Figure 1: task/dataflow + architecture | Two compact panels: paired graph→family split→100-token encoding→shared recurrence→fixed evaluation; input injection and feedback arrows, h0=0, audit metadata outside the boundary. Highlighting/path annotations are explanatory only. | Main; editable Mermaid/vector source, checked against generator/encoder/current model. Future stopping visibly separated from implemented path. |
| Figure 2: leakage audit | Dot-and-interval plot for current logistic/forest depth accuracy with 1/6 reference; shuffled controls and separately labeled oracle count. Name bootstrap unit/method and permutation count from the run. | Main; audit metrics. Near-chance probes are evidence against these simple cues, not proof of no leakage. |
| Figure 3: ID forced loops | Two operator panels with depth 1–4 accuracy through loops 1–16 for the selected original checkpoint; mark training cap 8. Show final curves/true-class probability/margin in a compact appendix if useful. | Main; 009 validation_id.accuracy_by_depth / 010 replay. Depth×loop values are already saved in metrics.json; no new inference or interpolation is needed. |
| Table 1: baseline/diagnostic results | Separate mixed-depth and depth-one blocks; train/ID, selected/final, cap8/cap16, training-selected constant, data counts and parameter count. Label missing/unevaluated cells explicitly. | Main; core/data10k/retrieval/022. Include core ID-by-depth cap8/cap16 in main or directly adjacent technical table. |
| Figure 4: binding investigation | Separate accuracy panel for original vs changed-query targets from prediction-agreement panel for edge-order/entity-name changes. Fixed 64-case scopes and checkpoint roles explicit. | Main if legible within target length, otherwise short main takeaway plus appendix. 017 and optional022 probe metrics. No relevance claim from the distractor comparison. |
| Table 2: risk, extension and remaining-work status | Completed versus designed/prepared/deferred; exact trigger actions and go/no-go decisions. No empty empirical halting plots. | Main Part 4; v3 + current implementation/queue status. Runtime numbers can be a small methods table/paragraph. |

- Reuse existing src/plots.py / summarize_learning_failure where suitable; only add the small report-specific rendering needed after plan review. Scripts emit CSV/source manifest plus PDF/SVG and PNG preview. Matplotlib for scientific figures; Mermaid for editable diagrams. Keep source/export files together under a dedicated report directory when creation is authorized.
- Readability: one claim per panel; common scales for comparable panels, meaningful markers/line styles as well as color, no 3D/dual-axis decoration, no smoothing of sparse checkpoints. Inspect actual embedded figures at final page size.
- Existing audit intervals describe sample uncertainty, not training-seed variability. Do not invent seed error bars for seed566 pilots or treat correlated loop evaluations as independent samples. New estimates, if needed, require explicit method/seed/group resampling and a logged CPU-only analysis.
- Separate full training pools (1200/10000), full ID pools (400) and probe subsets (64). Do not replace whole-pool accuracy with minibatch loss, equate prediction agreement with correctness, or label 5–6 as sealed OOD. Avoid optional pseudo-OOD values in the main narrative unless they answer a stated question; never use them retrospectively to select a checkpoint.
- Throughput is synchronized training on repeated preloaded batches, not end-to-end new-puzzle throughput, isolated latency or a learned compute saving. Process RSS is not accelerator peak memory. A full forced trace costs every executed loop; no expected-compute frontier is measured yet.

## Part 4: future halting risk protocol (not results)

- Preconditions: recover reliable held-out solver performance on both core conditions; save depth-wise forced traces 1–16 and select a defensible warm start before training a stopping head. Tiny overfit alone is insufficient. Define the numerical solver-learning acceptance rule before the next pilot; this report plan adopts no retrospective success threshold.
- Test probability/loss math first: S1=1; pt=St*lambda_t for t<T; pT=ST; geometric gt=alpha*(1−alpha)^(t−1) for t<T and gT=(1−alpha)^(T−1). Optimize sum_t pt*CE(qt,y)+beta*KL(p||g), without adding a separate expected-step penalty to the core objective. Validate normalization, stable extreme logits and gradients.
- Explain the finite-cap risk: at alpha=.2 the prior terminal mass is .8^7≈21.0% at cap8 and .8^11≈8.6% at cap12. These are analytic prior values, not measured head behavior; a prior target does not guarantee realized cap-hit rates. Terminal forcing removes a direct hazard-learning signal at the last step and does not train hazards beyond the cap.
- Warm-start stages: first freeze the converged backbone and train only the stopping head; verify backbone checksums. Optional joint fine-tune uses 0.1× LR. Compare against fixed and KL+entropy exits on the same learned checkpoint, then separate practical end-to-end comparisons. From-scratch learned halting remains a labeled one-seed ablation, not a replacement baseline.
- Use cap12 or per-batch uniform8–12 for halting; sampled-horizon non-halting training stays cap8. Pilot beta candidates=.001/.01/.1, initial alpha=.2; tune settings using train1–4/ID validation and the 5–6 proxy, never7–12. Freeze all final settings before final1–6 training/evaluation selection and sealed evaluation.

| v3 trigger | Specified response, to finalize before halting runs |
|---|---|
| Loop1 stop mass >.80 on depth≥4 ID validation | Lower beta; inspect loop1 answer quality and initialization/warm start. |
| Cap-hit >.30 | Raise alpha or use the allowed longer training cap; inspect pre-forcing survival. |
| Pseudo-OOD cap-hit >2× ID cap-hit | Prefer randomized cap; report extrapolation risk. |

- Thresholds/responses originate in v3; they are specified, not demonstrated as implemented monitoring. Freeze exact aggregation/denominators, zero-ID-cap-hit ratio handling, alpha alternatives, bounded response order and stopping/retry budget before the first halting run. No unbounded rescue sweep or silent threshold change; deviations go in decisions.md.
- Always retain raw hazards beyond the training cap; derive forced terminal mass only for the current rollout. Log pre-forcing survival at loops8/12/16, stop-mass histograms, cap-hit and every trigger/response. Evaluate caps8/16; distinguish recurrence extrapolation from path-depth extrapolation.
- Primary learned inference samples conditional Bernoulli hazards; deterministic CDF-threshold inference is a separate validation-selected companion. Confidence uses KL(qt||qprev) plus entropy, starting at t2 with two consecutive passes. Online exits must match forced-trace reconstructed exits and actually skip later block calls at batch1.
- Report expected loops, actual executed blocks and measured latency/throughput separately. Offline mixtures and expected-accuracy estimates consume full traces; do not credit them with early-exit compute. Use “early collapse”/“cap saturation”; this supervised PonderNet-style objective is not RL.

## Impact and extension decision

| Track | Question and concrete deliverable | Status / go-no-go |
|---|---|---|
| Modular add/sub on the same graphs | Test commutativity and the non-associative-but-reducible subtraction decoy; paired label semantics and later accuracy/compute comparisons. | Tables verified; configs/analyze_decoy code prepared;018/019deferred. Run only after solver learning and explicit queue approval. This improves internal validity, not established-benchmark external validity. |
| Fixed-size CLRS-derived BFS/DFS | Test stopping on established algorithm families with a separately specified node-state processor, target semantics/tie-breaking, exact symbolic references, disjoint generators and three stopping policies. | Go/no-go after the decisive three-seed core comparison, functioning halting and measured adapter budget. Scope/adapter/hint policy and calibration must be approved first. No implementation or scores yet. |
| Full standard CLRS / independent arithmetic benchmark | Standardized external validity would require its actual protocol and separately budgeted adapters/evaluation; it cannot silently replace the controlled graph experiment. | Not adopted in the v3 core; no claimed benchmark result. A standalone arithmetic benchmark is an alternative future scope decision, not what current Z6 configs implement. |

- The [official CLRS library](https://github.com/google-deepmind/clrs/blob/master/README.md) supplies algorithm-specific inputs/outputs, optional hint trajectories and a JAX example; its canonical table uses size16train/eval and size64test. That size shift changes the fixed100token input control. This is a scientific scope tradeoff, not proof that a separate CLRS study is impossible.
- Fixed-size BFS/DFS would be described as **CLRS-derived**, with deviations/hint usage explicit; no CLRS leaderboard equivalence or theorem that one condition forces more neural loops. If no-go, report the unmet external-validity limitation and rationale rather than claim arithmetic controls fulfilled the TA's benchmark suggestion.

## Updated schedule through the final

All future experiments below are conditional proposals, not new run authorization; heavy jobs remain Sohail M4 Pro queue work.

| Date | Owner | Deliverable / gate |
|---|---|---|
| Nov4day/night | Sohail | Review this plan, assemble evidence/figure source tables, produce the four-component draft. No need to wait for a successful new model. |
| Nov5 | Sohail | Verify numbers/citations/feedback coverage; inspect every rendered page, resolve layout and freeze PDF by night. |
| Nov6–9 | Sohail | Buffer for corrections and group review/submission checks. Submit by Nov9at23:59Pacific; retain exact submitted artifact. |
| Nov6–12 | Sohail | Freeze one justified follow-up to the unresolved depth1solver issue, its held-out acceptance rule and calibrated bounded budget; test before any queued run. If it fails, review scope/root-cause evidence rather than automatically add halting. |
| Nov13–19, only after solver gate | Sohail | Probability/gradient/online-exit tests, full non-halting forced baseline, frozen-backbone warm-start and proxy-selected stopping settings; trigger logs. Otherwise continue a documented solver investigation. |
| Nov20–24, only after stable pilot | Sohail | Final protocol/settings/manifests freeze; paired three-seed core comparisons, same-checkpoint policies and measured execution. OOD7–12 only after the separate final protocol gate; no midterm OOD. |
| Nov25–27, only after core gate | Sohail | Arithmetic controls first if affordable; explicit CLRS-derived go/no-go and separately calibrated request if feasible. No-go is retained as a limitation, not hidden. |
| Nov28–30 | Sohail | Freeze poster/demo evidence and prepare team explanations; poster session Nov30. No last-minute extension required for the poster. |
| Dec1–6 | Sohail | Final analysis, limitations, verified references and reproducibility handoff; freeze final PDF Dec6. |
| Dec7 | Sohail | Final report submission by23:59Pacific; exact artifact retained. |

## Production tasks and acceptance before creating/submitting the report

- Planning review: a fresh read-only builder check found no important unanswered planning questions; Sohail then approved report production on November4. Subsequent source checks and whole-change review passed. Author scientific review and any extra Gradescope constraints remain pending; this is not a submission-ready certification.
- [x] Sohail approved production, then requested the pre-proposal's restrained academic style. Revised to two-column6main pages plus references/twoappendix pages,9total; separate panels/worked example added, captions tightened and redundant accuracy bars moved to appendix.
- [ ] Check Gradescope for additional submission constraints and complete author scientific/contribution review before submission.
- [x] Freeze a report evidence cutoff/manifest with run IDs, metric keys, source hashes and checkpoint/split/cap/denominator labels. Keep missing historical values missing. No raw run note/metrics or Drive-bundle rewrites.
- [x] Generate source-bound figures/tables with existing tooling first; log the static artifact build. No new inference, training or experiment to fill empty report sections.
- [x] Draft the four required components, then write the abstract and check every TA concern against an explicit main-text location. No invented results or copy of the brief's future-tense method paragraph as performed work.
- [ ] Verify technical citations in full text and actual bibliographic records. Scientific-writing/visualization tooling provenance includes [Scientific Agent Skills](https://arxiv.org/abs/2609.00065), with the verified current author/year record, if material to the delivered report; it is not evidence for the model's scientific claims. Follow actual course disclosure requirements without inventing them.
- [x] Automated source checks plus prior fresh-review spot checks:251scientific/export values retained;3new numeric exports record Sohail-supplied normal-Terminal verification (87passed/0skips/40.402s,includingMPS). All254values checked against source records; unit verification is separate from experiment results. Audit intervals are not seed error bars; failed learning is not halting collapse; local binding is not CLRS/local propagation. Author scientific review remains pending.
- [x] Render the complete PDF and inspect all9pages for labels, clipping, placement, references, numbering and metadata. Retained editable source, vector exports, figure data and render command/environment. Text is searchable; equations use vector outlines with source/HTML alternatives. Not submission-ready before author review.
- [x] Update root README with all5actual figures, source-linked measured findings, current status, CPU/CI, queue ownership and artifact/rebuild instructions. Verify links/images and summary values.
- [ ] Final coverage check: progress + literature + initial results + updated plan; both TA comments addressed with evidence/status; v3must-show items present; no OOD7–12 or illustrative results; all authors/contributions accurate. Full marks remain the graders' decision.
- [ ] Commit report artifacts/necessary small code changes and notes together after review; no AI/tool attribution in commit messages or PR descriptions. No automatic push, PR comment or submission from this planning turn.

Retained history: both PR4/PR5 are merged at main85ecc087468c8e1f0b58e4c10945c37a25745847;022and cached verification are published,018/019remain under queue/deferred/, no top-level request is pending. Old push/comment/integration helpers are completed and must not be rerun. Drive upload status remains in artifacts.md; this plan does not assert new uploads.

## Approved final editorial pass · November 4

- Sohail approved all recommendations from the23:07layout review. Work inline in the existing authorized report checkout; report-only edits, no Git metadata action, queue request or model execution. Existing notes are the plan/ledger; scientific claims retain their original source IDs. One fresh final review follows the completed artifact.
- [x] Export six standalone vector/PNG panels from the same retained data, preserving the three composite README figures. Keep forced S3/Latin panels adjacent with common axes; binding accuracy/agreement and local loss become column figures; local accuracy bars move to the appendix. Touch report/build.py/render.py/style.css/check.py and manuscript references/captions together.
- [x] Add a hand-specified illustrative graph, explicitly not a benchmark sample/result. Path labels1,2,4; independently verify both left folds against src/data/operators.py. Retain its metadata separately from measured evidence.csv/values.json. Architecture/audit remain full width.
- [x] Tighten captions/repeated engineering text, keep detailed calibration/reproduction in the appendix, and add a clearly proposed serialization-augmentation diagnostic with prospective90%accuracy rules. Store proposal status/decision in report/ and notes/decisions.md; no claim of preregistration or execution and no automatic halting/OOD transition.
- [x] Extend report/check.py before implementation; observe missing-assets RED, then build/source/whitespace checks GREEN. Compare all254pre-existing records by name/full precision, inspect every rendered page, and obtain one fresh whole-change review. Update README/report README/status/log with actual outputs. Keep Review draft; no automatic commit/push.
- Review focus: changed-target query edits must use changed gold labels; gold-path highlighting in the schematic must not be described as model input; standalone panels must keep denominators/checkpoint/cap scopes; single-column fonts/captions must be readable; proposed thresholds must not enter measured results or clear the solver gate.

- Final verification:20261105-001328-51129808,254unchanged source-bound records,12exports,9pages. Fresh reviewer found noCritical/Important issue; its minor stranded heading was fixed with a PDF page-co-location regression. All9pages reviewed; changed pages rechecked. Review draft remains; author feedback, final edits and publication are pending.

## Final label removal · November 16

- Sohail explicitly requested removal of “Review draft” before manual submission. Removed the visible title-page label, preserved the November5report date/evidence cutoff and all scientific text/values, and updated current README labels. Earlier draft/review entries above describe historical states.
- Static build20261116-083315-b96a6ca1passed:254source-bound values,12exports,9pages,0model executions/updates. Title page visually checked; pages2–9pixel-identical to the committed PDF. Final file: `report/midterm.pdf`. No submission, push or additional author sign-off is inferred.
