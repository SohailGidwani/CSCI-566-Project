# Can a Neural Network Learn How Long to Think?

**CSCI 566 · Structure-sensitive recurrent computation**

Sohail Haresh Gidwani (lead), Manaswi Kalyan, Aditya Raj Vepamaninti and Tyler Davis.

We study whether useful recurrent computation responds differently to parallel-friendly and sequential-favoring composition on matched graph inputs. The graph, query, relation labels and visible input length are paired across conditions; the answer-generating operator changes.

**Current stage — November 5, 2026:** the controlled testbed, correctness checks, leakage audit, non-halting pilots and binding diagnostics are implemented. Pilots reveal strong training fit with poor held-out generalization. Learned halting and external validation remain gated future work. **Depths 7–12 stay sealed.**

[Midterm report (review PDF)](report/midterm.pdf) · [Report sources and rebuild instructions](report/README.md) · [Measured results](notes/results.md) · [Current status](notes/status.md) · [Remaining plan](notes/midterm-plan.md)

Midterm deadline: **November 9, 2026, 11:59 pm Pacific**. The report covers progress, literature review, initial results and the updated plan, with explicit responses to the TA feedback on halting stability and benchmark extensions. It remains for author review before submission.

## A worked puzzle

![Illustrative graph with query s to t and path labels 1, 2, 4. The same path yields S3 class 3 and Latin class 4.](report/figures/puzzle_example.svg)

This hand-specified schematic is **not a generated benchmark sample or a measured result**. Solid edges highlight the answer path for the reader; gold paths never enter model inputs. The real dataset always has 24 nodes, 32 edges and 100 atomic tokens. [Symbolically checked example](report/illustrative_example.json).

## Dataflow and model

![Paired graph data flows through grouped splits and a 100-token encoder to one shared recurrent Transformer layer. Original input is injected every loop; audit metadata is excluded and stopping remains future work.](report/figures/architecture.svg)

Every recurrence reuses the same pre-norm Transformer layer with original-input injection. The initial state is zero; token/absolute-position embedding is pointwise. There is no loop-index embedding or per-example depth-informed budget. Real pilots use width 128, 4 heads, FFN 512, FP32 and batch 32. Non-halting training samples one horizon uniformly from 1–8 per batch and optimizes final-step cross-entropy.

The local-binding diagnostic adds the same-size MLP in two arms: pointwise context versus visible edge/query grouping. It keeps 100 atomic tokens and global attention. It is a depth-one encoder experiment, distinct from the core operator comparison and a neighbor-only message-passing model.

## What the evidence says

| Experiment / condition | Selected ID @8 | Final train @8 | Final ID @8 |
|---|---:|---:|---:|
| Original core / S3 | 15.50% | 94.08% | 17.75% |
| Original core / Latin square | 17.00% | 95.75% | 20.00% |
| Depth-one local MLP / pointwise | 18.50% | 86.25% | 19.50% |
| Depth-one local MLP / edge-query | 20.00% | 96.83% | 19.25% |

All rows are seed-566 pilots, selected by minimum cap-8 ID validation CE. Core rows use depths 1–4; local-MLP rows use depth 1 only. Each has 1,200 training and 400 ID cases. Selected and final refer to different checkpoints. The local experiment's training-selected constant achieves **20.25% ID accuracy**; neither selected local arm exceeds it. These are exploratory findings on reused validation, without seed-variability or significance claims.

Sources: [core checkpoint replay](notes/runs/20261024-213605-a0d7347c.md) and [matched local-binding pilot](notes/runs/20261103-175655-7c556da4.md). The [report](report/midterm.pdf) also covers the fixed-update 10k-pool pilot, original depth-one retrieval and paired perturbation probes. Tiny 64-example memorization checks pass; reliable held-out reasoning remains unresolved. There is no mathematical loop lower-bound or method-novelty claim.

### Forced loops before learned halting

![For both core operators, held-out accuracy remains weak across sixteen forced loops. Curves separate depths one through four; the training cap is eight and uniform chance is one sixth.](report/figures/forced_loops.svg)

These selected-checkpoint curves use 100 ID cases per depth and condition. Every trace executes all 16 loops. Extra recurrence does not consistently rescue the solver, so the checkpoints are not treated as converged warm-start sources. Fixed-rollout evaluation is implemented; confidence and learned exits are not yet trained/evaluated.

### Shallow leakage screening

![Logistic regression and random forest classify depth near chance, while the excluded oracle distractor-count control predicts it perfectly. Intervals are held-out graph-family bootstrap intervals.](report/figures/audit.svg)

The repaired `degree-matched-flow-v3` audit uses 1,200 training and 1,200 held-out families over depths 1–6. Both shallow classifiers score 16.92%, with 95% bootstrap intervals spanning uniform chance (16.67%). Passing these probes screens the tested features; it does not prove absence of all shortcuts. The oracle count equals `32 - depth`, so it is a deliberate positive control and never a permitted model feature. [Full audit](notes/runs/20261024-223415-34ca3a84.md).

### Binding and the local-context intervention

![On fixed 64-case subsets, queried-label edits change the correct answer but often leave the final model's prediction unchanged. Accuracy and prediction agreement are plotted separately.](report/figures/binding.svg)

Order/name edits preserve the gold label; queried-relation edits change it. High prediction agreement after the latter is undesirable. These fixed subsets do not replace whole-pool accuracy, and the distractor-position confound prevents an isolated relevance claim. [Binding probe](notes/runs/20261103-131355-6ce73048.md).

![In the matched local-binding experiment, validation cross-entropy rises as minibatch cross-entropy falls. Whole-pool training fit improves while held-out retrieval stays weak.](report/figures/learning.svg)

The intervention did not resolve held-out retrieval under the fixed budget. Empirical plots are exported from retained metrics. The worked puzzle is a separately labeled schematic, not an experimental result. [Full-precision values and source pointers](report/evidence.csv) · [Input hashes](report/source_manifest.json) · [Editable diagram](report/architecture.mmd).

## Data contract and operators

Each puzzle has **24 nodes, 32 directed edges, one unique query path, exactly 100 atomic tokens and six classes**. Encode 32 shuffled `[source, relation, target]` triples followed by `[QUERY, source, target, READOUT]`. Targets and audit metadata remain separate; the model accepts only `int64 [batch,100]` token tensors.

| Rule | Role | Structure |
|---|---|---|
| S3 permutation composition | Core | Associative and order-sensitive; balanced regrouping is possible. |
| Fixed Latin-square left fold | Core | Non-associative; “sequential-favoring” is an empirical description. |
| Addition mod 6 | Prepared arithmetic control | Associative and commutative. |
| Subtraction mod 6 | Prepared decoy | Non-associative, but its fold is `r1 - sum(rest) mod 6`. |

All four tables and the subtraction identity are verified. Arithmetic neural training remains deferred. Topology-family splits ignore entity names, edge order, queries and labels, keeping variants together. The pilot trains/selects checkpoints on depths 1–4; depths 5–6 are a separate pseudo-OOD proxy. The final design uses train/validation depths 1–6 and sealed evaluation depths 7–12.

Authoritative design: [v3 brief](csci566_adaptive_thinking_v3.html) and [unchanged JSON](configs/project_spec_v3.json). Their future methods and illustrative plots are a specification, not experimental evidence. Generator/table hashes and environment-dependent replay limitations are in [notes/data.md](notes/data.md).

## Setup, tests and CPU smoke

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m unittest discover -v
python -m scripts.smoke --config configs/smoke.yaml --member 'Manaswi Kalyan'
```

Replace the example member name with your own. Smoke is bounded to width 32, 192 training examples and 24 optimizer steps per core condition, with automatic device selection and CPU fallback. The separate tiny memorization gate uses four fixed loops. Tests require no GPU; optional MPS-specific checks may skip on CPU-only machines.

Latest normal-Terminal verification supplied by Sohail (November 4): **87 tests passed in 40.402 seconds, with no skips**, including the MPS forward/backward smoke. Most suite fixtures use CPU; this verifies implementation behavior, not model generalization. [Recorded test summary](report/test_verification.json).

[GitHub Actions](https://github.com/SohailGidwani/CSCI-566-Project/actions) runs the full CPU test suite on every push and pull request. A local pass does not assert that a remote Actions job passed. Report rendering is an optional artifact workflow with its own checks; it adds no GPU or PDF-renderer requirement to CI.

## Run ownership and queue

Read [notes/README.md](notes/README.md), [notes/status.md](notes/status.md) and the latest daily log before starting. Log under your own name, save exact commands/configs/seeds and retain failed runs. Full-scale data generation and leakage audits may run on any team laptop:

```sh
python -m src.audit --config configs/audit.yaml --member 'Aditya Raj Vepamaninti'
```

Real training, calibration, latency and at-scale model evaluation run **only on Sohail's verified M4 Pro** through approved YAML requests:

```sh
python -m scripts.run_queue --member 'Sohail Haresh Gidwani' --limit 1
```

This claims the next pending request; it is not a command to replay a completed experiment. Currently no real request is pending, and arithmetic 018/019 remain in `queue/deferred/`. See [queue format and failure recovery](queue/README.md). A hard process kill can leave a claimed request/running note; inspect and reconcile it before retrying. Run IDs and request names cannot be reused.

Each `runs/<id>/` retains resolved config, source/config hashes, environment, status and metrics; [notes/runs/](notes/runs/) records purpose, interpretation, timing and memory scope. Process high-water RSS is not accelerator peak memory. Repeated-batch training calibration is not end-to-end puzzle throughput. Expected halting loops, executed blocks and latency must be reported separately once stopping exists.

## Artifacts and reproduction

Checkpoints, datasets, large traces, manifests, source snapshots and Drive-upload staging folders are Git-ignored. The shared **CSCI-566-Structure-Compute/artifacts/** Drive folder holds those larger artifacts for teammates; Git holds code, small metrics, summaries, notes and report figures. Uploads are manual, with actual locations/status recorded in [notes/artifacts.md](notes/artifacts.md). Preserve historical runs and frozen upload bundles.

The report also provides [standalone vector panels and placement details](report/README.md#figure-placement). Its [next solver diagnostic](report/solver_followup_proposal.json) is a proposal, not an active run.

For report regeneration, use the existing Python environment and follow [report/README.md](report/README.md):

```sh
python3 -m report.build
python3 -m report.check
```

The builder performs **zero model executions**. It exports matching PDF/SVG/PNG figures, source-bound CSV/JSON, the HTML/PDF report and ignored page previews, with an additive build run note. Review the rendered pages and scientific claims before submission. Optional renderer dependencies stay separate from the training environment.

Next scientific gates: reliable held-out non-halting learning, full forced benchmarks, then warm-start halting with validation/proxy-selected settings and collapse monitoring. Same-checkpoint policy comparisons precede claims about stopping benefits. Addition/subtraction and any CLRS-derived extension follow core evidence gates; their preparation is not a benchmark result. See the [remaining plan](notes/midterm-plan.md).
