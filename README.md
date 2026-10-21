# Structure-sensitive recurrent computation · CSCI 566

Team: Sohail Haresh Gidwani (lead), Manaswi Kalyan, Aditya Raj Vepamaninti, Tyler Davis.
Midterm due **9 November 2026, 11:59 pm Pacific**.

Read [notes/status.md](notes/status.md) and [notes/README.md](notes/README.md) first. The authoritative design is [the v3 HTML](csci566_adaptive_thinking_v3.html); its unmodified JSON is [configs/project_spec_v3.json](configs/project_spec_v3.json).

This repository supplies paired graph data, independent symbolic checks, a shallow leakage audit, run infrastructure, a tiny shared recurrent solver and an evidence-gated non-halting pilot. Learned halting, confidence exits, warm-start training and publication figures remain explicit stubs for the next evidence gate. No mathematical loop lower bound or method novelty is claimed.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m unittest discover -v
python -m scripts.smoke --config configs/smoke.yaml --member 'Your Name'
```

Smoke is bounded to width 32, 192 training examples and 24 optimizer steps per core condition, with CPU fallback. Tests use `unittest`, require no GPU, and run in GitHub Actions on every push and pull request. A local test pass does not claim the remote Actions job ran.

```sh
# CPU-light full audit, allowed on any team laptop:
python -m src.audit --config configs/audit.yaml --member 'Aditya Raj Vepamaninti'

# Only Sohail's verified M4 Pro executes pending real jobs:
python -m scripts.run_queue --member 'Sohail Haresh Gidwani' --limit 1
```

Queue format and supported tasks: [queue/README.md](queue/README.md). Failed requests retain their run records. A hard process kill leaves a `running` note and claimed request; reconcile it before retrying. For failures that Python can catch, status and traceback are recorded automatically. Request names and run IDs cannot be reused.

Data contract: 24 nodes, 32 directed edges, one unique query path, exactly 100 atomic tokens, six classes. One visible input is paired with all four operator answers. Metadata and targets are separate. The encoder rejects extra keys; the model accepts only `int64 [B,100]` tensors. Topology-family hashes ignore entity names, edge order, queries, and labels; split membership is invariant under all those variants. The pilot proxy uses train depths 1–4 and validation depths 5–6. **Depths 7–12 cannot be generated or evaluated by this milestone.**

Model signatures are frozen in [notes/milestone-plan.md](notes/milestone-plan.md). Each recurrence applies the same pre-norm Transformer layer with original input injection. Initial state is zero; token/position embedding is pointwise. No loop-index embedding or per-example depth budget exists. The smoke baseline samples one horizon uniformly from 1–8 per batch and uses final-step CE. The tiny memorization diagnostic uses a fixed four-loop horizon, separately in each core condition.

Each `runs/<id>/` holds the resolved config, source/config hashes, environment, status and metrics. New runs also snapshot source files, including uncommitted changes. `notes/runs/<id>.md` copies metrics and records interpretation, wall time and process peak RSS. CPU RSS includes imports/earlier runs in that process; it is not an accelerator-memory measurement. Full forced traces execute every loop up to the cap. Expected halting compute is not implemented or reported as a saving.

The first real pilot uses configs/pilot.yaml and queue request 009. It trains on depths 1–4 and selects the checkpoint by cap-8 ID validation cross-entropy. Depths 5–6 are reported as pseudo-OOD after selection, separately from ID. See [pilot plan](notes/pilot-plan.md) for the measured budget rationale. A completed screening job does not establish convergence.

Checkpoints, datasets, full traces, manifests, source snapshots and `drive-upload/` are ignored. The shared Drive location and upload verification are recorded in [notes/artifacts.md](notes/artifacts.md). Small metrics, summaries, and matching notes should be committed together when Git is available; commits and PRs must have no tool/AI attribution.

The first random-DAG generator failed its nuisance gate. The revised degree-matched generator and its limitations are documented in [notes/decisions.md](notes/decisions.md). Refer to [logged results](notes/results.md) for measured gates; no illustrative figures are experimental results.
