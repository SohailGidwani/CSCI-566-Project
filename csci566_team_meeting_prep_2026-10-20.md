# CSCI 566: Team Meeting Prep (Oct 20)

Oct 20, 2026 · Sohail Haresh Gidwani

Companion file: `csci566_adaptive_thinking_v3.html` (full spec, agent handoff, acceptance checklist).

## Agenda (6:00 pm, about 60 minutes)

We leave tonight with three things: agreement on the v3 changes, an owner for every workstream, and internal dates for the midterm report due **Monday Nov 9, before 11:59 pm**.

| Time | Item | Goal |
| --- | --- | --- |
| 6:00 | Where we are | Nothing is implemented yet. We have the pre-proposal and the v2 brief only, so the midterm plan starts from zero. |
| 6:10 | Project refresher | Everyone can explain the project in two sentences (sections below). |
| 6:20 | TA feedback and v3 changes | Agree or push back on each change. |
| 6:35 | Midterm plan | Agree on what the midterm report must show and what it must not. |
| 6:45 | Work split | Confirm owners, swap based on skills and availability. |
| 6:55 | Logistics | Repo, channel, weekly check-in time, who runs training where. |

**Decisions to record before leaving**

- [ ] v3 changes accepted (or which ones are rejected, and why)
- [ ] Owner per workstream confirmed
- [ ] Midterm requirements checked on the course page (format, page limit, required sections)
- [ ] Internal draft date (proposed Fri Nov 6) and freeze date (proposed Sun Nov 8)
- [ ] Weekly check-in day and time
- [ ] Where code lives and who has push access

## What we are doing

We are testing whether a small neural network learns to spend more thinking time on problems that are structurally harder, not just longer.

The network is a recurrent Transformer: one Transformer layer applied over and over to its own output. Each extra application is one more "loop" of thinking. A small halting head reads the current state and decides whether to stop or keep looping.

The task: given a graph of 24 nodes and 32 labeled edges, follow the unique path from a source to a target and combine the edge labels along the way into one answer (one of 6 classes). We use two combining rules on the exact same graphs:

- **Parallel-friendly (S3 group):** the rule is associative, so labels can be combined in any grouping, like adding numbers in a tree. In principle, a k-step path can be finished in about log2(k) rounds.
- **Sequential-favoring (non-associative table):** grouping changes the answer, so the obvious method is left to right, one label at a time, roughly k-1 steps.

**The core question:** at the same path length, does the learned halting head use more loops for the sequential rule than for the parallel one? And does that pattern hold on longer paths (7 to 12) than it ever saw in training (1 to 6)?

Two supporting questions: does learned stopping beat simple rules (fixed loop counts, or stopping when the answer stops changing)? Does running too many loops make answers worse ("overthinking")?

What we are **not** claiming: that any Transformer needs a minimum number of loops, or that the model "understands difficulty." This is a controlled measurement study.

## How we are doing it

Four pieces, built in this order. Each one has a pass/fail check before the next starts.

1. **Data generator (the foundation).** Random directed acyclic graphs with exactly one source-to-target path of length k. Fixed size (24 nodes, 32 edges, exactly 100 tokens) so input length never hints at k. Node names and edge order are shuffled per example. Hidden metadata (k, the gold path) never reaches the model. Before training, cheap classifiers (logistic regression, random forest) try to guess k from surface features; if they beat chance, the generator leaks and gets fixed.
2. **Recurrent model.** Embed the 100 tokens once, then apply one shared Transformer layer repeatedly. Each loop re-injects the original input embedding so the problem never gets forgotten. The model is never told which loop it is on. Width 128, 4 heads, PyTorch, Apple MPS (M4 Pro) or CPU.
3. **Three stopping rules.**
   1. *Fixed:* always run T loops (T from 1 to 16).
   2. *Confidence:* stop when the prediction stops changing and is confident (low KL between steps, low entropy).
   3. *Learned (PonderNet-style):* a halting head outputs a stop probability per loop; training minimizes expected answer loss plus a penalty that keeps the stopping distribution near a geometric prior.
4. **Evaluation.** Accuracy and loops used per depth and per rule; accuracy vs compute curves; "overthinking" curves from forcing 1 to 16 loops; cap-hit rate; real latency. Three training seeds for final comparisons. Depths 7 to 12 are only opened once, after all settings are frozen using depths 1 to 6.

The v3 HTML brief has the full spec, tensor shapes, loss pseudocode, the agent handoff, and the acceptance checklist.

## What the TA's comments mean

We got 4.75/5. The TA raised one technical risk and one scope concern. The first is a real weakness in our spec; the second deserves a scoped answer, not full adoption.

### Comment 1: "learned halting may be unstable on unseen depths"

**In plain words:** the learned stop head is trained only on paths of length 1 to 6. On lengths 7 to 12, it sees hidden states it never saw in training. Two things commonly go wrong:

- **Early collapse:** the head learns to stop at loop 1 almost always, so nothing adaptive happens.
- **Cap saturation:** the head almost never says stop, so every hard example runs until the loop limit. "Adaptive" then just means "always max."

**The TA's fix:** tune the halting penalty strength (beta) carefully on depths 1 to 6, and fully benchmark plain fixed-loop models before training the halting head.

**What we found when checking our own spec:** our setup makes cap saturation more likely. With prior alpha = 0.2 and a training cap of 8, the prior itself puts **21% of stopping mass at the cap** (0.8^7). Training therefore encourages about one in five examples to never halt on their own. And the head never gets a halting gradient for states past loop 7. At evaluation cap 16 on long paths, that mass flows into untrained territory. This is exactly the failure the TA predicted.

Small wording note: the TA says "reward collapse." PonderNet is not reinforcement learning, so there is no reward. The failure modes are real; we just name them precisely (early collapse, cap saturation). We don't argue terminology with the TA.

### Comment 2: "synthetic-only limits impact; try CLRS or multi-step arithmetic"

**In plain words:** a single made-up graph task is a narrow base for claims. The TA wants evidence on a recognized benchmark.

**Why full CLRS is the wrong move:**

- CLRS tests generalization to **bigger graphs** (train small, test large). That breaks our fixed 100-token input, which is the control that makes path depth the only thing changing.
- It needs a message-passing processor, per-algorithm output formats, and hint supervision. DeepMind's reference code is JAX; we are PyTorch.
- It has 30 algorithms. That is a different semester.

**Why ignoring it is also wrong:** the same concern will come back at the final report. A scoped answer protects that grade.

## Changes we are making (v3)

Six changes. The first four answer Comment 1, the last two answer Comment 2.

### For Comment 1 (halting stability)

1. **Warm-start the halting head.** Train the non-halting recurrent solver first and run its full forced-loop benchmark (1 to 16 loops). Then attach the halting head with the backbone frozen, and optionally fine-tune jointly at a lower learning rate. This is the TA's literal suggestion. It costs almost nothing: the non-halting solver was already in our run budget. From-scratch halting becomes a single-seed ablation.
2. **Shrink the prior's tail at the cap.** Train halting runs with cap 12 (tail drops from 21% to 8.6%) or a per-batch random cap from 8 to 12. Pick between them in the pilot. Cost: about 1.5x compute for halting runs only.
3. **Proxy extrapolation for tuning.** In pilots only, train on depths 1 to 4 and treat 5 to 6 as "fake OOD" to choose beta, alpha, and the cap setup. Final models still train on 1 to 6. Depths 7 to 12 stay sealed. This gives evidence about extrapolation-time halting without peeking.
4. **Pre-registered collapse triggers.** Written before the runs: more than 80% of stop mass at loop 1 on depth 4+ validation = early collapse; cap-hit above 30% = saturation. Each trigger has a fixed response (lower beta, adjust alpha, use warm-start). Also always log the not-yet-halted mass at loops 8, 12, 16.

### For Comment 2 (beyond one synthetic task)

5. **Tier 1, do it: two arithmetic rules as drop-in tables.** Add addition mod 6 (associative) and subtraction mod 6. Subtraction is the clever one: it is non-associative, but a left-to-right chain equals a minus (the sum of the rest), so it secretly has a parallel shortcut. It is a **decoy**. If the model's compute tracks real structure, subtraction should look like addition, not like our sequential table. If it looks sequential, the model reacts to surface non-associativity. Zero new infrastructure: same graphs, same model, two new 6x6 tables (verified: both are Latin squares; addition passes all 216 associativity checks, subtraction fails 144).
6. **Tier 2, stretch: CLRS-derived BFS vs DFS, replacing CLUTRR.** BFS spreads in parallel; DFS is inherently sequential, which mirrors our thesis. We generate the tasks ourselves at fixed graph size and reuse the local message-passing model already specified as a diagnostic. We call it "tasks derived from CLRS," not "the CLRS benchmark." Go/no-go after the three-seed core runs.

### What we tell the TA

One paragraph for the midterm report: halting is warm-started from a fully benchmarked non-halting solver, tuned with a within-distribution proxy split, and watched by pre-registered collapse checks. We add modular addition and subtraction to test whether compute follows true structure or surface properties, and as a stretch goal evaluate fixed-size BFS and DFS tasks derived from CLRS. We do not adopt full CLRS because its size-extrapolation protocol conflicts with our fixed-input control.

## Old plan (v2) vs modified plan (v3)

The research question, dataset, model, and evaluation are unchanged. What changes is how the halting head is trained and tuned, plus a wider set of composition rules, plus how the team records its work.

| Area | v2 (pre-proposal) | v3 (after TA feedback) | Why |
| --- | --- | --- | --- |
| Halting training | Learned halting trained end-to-end from scratch | Warm-start from the converged non-halting solver: frozen backbone first, then optional joint fine-tune. From-scratch kept as a 1-seed ablation | Separates "halting hurt the solver" from "halting picked bad exits"; TA's direct suggestion |
| Halting training cap | 8 | 12, or random 8 to 12 per batch (chosen in pilot); non-halting runs stay at 8 | Prior tail at the cap drops from 21% to 8.6%; reduces cap saturation on long paths |
| Hyperparameter selection | ID validation on depths 1 to 6 | Same, plus a pilot-only proxy split (train 1 to 4, check 5 to 6) for halting settings | Evidence about extrapolation behavior without touching sealed depths 7 to 12 |
| Failure detection | Inspect histograms informally | Pre-registered collapse and saturation thresholds with fixed responses; log survival mass at loops 8, 12, 16 | Prevents tuning-until-it-works |
| Composition rules | 2: S3 group, non-associative table | 4: adds addition mod 6 and subtraction mod 6 (decoy) | Tests whether compute follows real structure or surface non-associativity |
| External validation | CLUTRR, optional | CLRS-derived BFS vs DFS at fixed size, stretch goal | Answers the TA's CLRS suggestion; reuses existing diagnostic model; CLUTRR needs a whole new NL pipeline |
| Run budget (core) | 2 conditions x 2 regimes x 3 seeds = 12 | Same 12, plus add/sub conditions (1 seed first, 3 if the contrast is interesting) | Halting runs cost about 1.5x due to the larger cap |
| Team record keeping | Not specified | `notes/` folder plus `AGENTS.md` / `CLAUDE.md` in the repo; every human or agent session updates it | Anyone can continue anyone's work; results are traceable to runs |
| Compute | Not specified | Only Sohail's M4 Pro runs real jobs; others develop on laptop CPU with smoke configs and request runs through `queue/` | Only one capable machine on the team |
| Next deadline | Sep 14 pre-proposal (done, 4.75/5) | **Midterm report: Monday Nov 9, before 11:59 pm** | |

## Midterm report: Nov 9, before 11:59 pm

We have 20 days and nothing built, so the midterm should prove the foundation works and show first real numbers on depths 1 to 6. Learned halting results are a bonus, not the bar.

Past CSCI 566 syllabi describe the mid-report as a summary of current research progress. **Someone must check this semester's page tonight** for format, page limit, and required sections.

### Must show (real, measured)

- Revised research question and a short response to the TA's feedback (paragraph above)
- Working data generator: 4 operator tables verified, uniqueness checks, example instances
- Leakage audit results: depth-prediction accuracy vs 16.7% chance, with intervals, plus the positive control catching the planted leak
- Fixed recurrent solver learns both main conditions: overfit check, then ID accuracy by depth on 1 to 6
- Forced-loop curves (accuracy vs loops 1 to 16) on ID depths, both conditions
- Measured throughput from the 500-step calibration, and the resulting run budget
- Plan from midterm to final

### Nice to have

- Confidence-stopping results on the same checkpoints (cheap once traces exist)
- Warm-start halting pilot with the proxy split: stop-mass histograms, cap 8 vs 12
- Addition/subtraction decoy pilot, 1 seed

### Must not include

- Any result on depths 7 to 12 (sealed until the protocol is frozen)
- Illustrative charts from the brief presented as data
- Claims the evidence doesn't support yet

### Three-week plan

| Week | Engineering | Exit check |
| --- | --- | --- |
| Oct 21 to Oct 26 | Sohail's repo skeleton (Oct 21 to 22) with `AGENTS.md` / `CLAUDE.md` and `notes/`; run infrastructure, CI, and run queue; 4 operator tables + tests; generator, independent solver, path-count check; 100-token encoder; grouped splits; leakage audit. In parallel: model skeleton and halting-loss math with unit tests | Generator passes Gate A; audit report exists |
| Oct 27 to Nov 2 | Overfit 64 examples; 500-step calibration; fixed recurrent pilot (depths 1 to 4, then 1 to 6) for both main conditions; sampled-horizon non-halting solver; forced-loop traces; confidence rule on traces | Solver learns both conditions or we know why not |
| Nov 3 to Nov 9 | Warm-start halting pilot with proxy split; figures from logs; report writing | Draft Fri Nov 6, internal freeze Sun Nov 8, submit Mon Nov 9 by evening |

**Biggest risk:** the sequential condition may not learn within two weeks. If so, the midterm reports it honestly with the diagnostics (overfit result, forced-loop curve) and the fix we are trying. That is still a solid progress report.

## Proposed work split

Only Sohail has a machine that can train models (M4 Pro). So Sohail builds the repo skeleton that everyone builds on, owns the model, halting, and training code, and runs every heavy job. Everyone else writes and tests their module on their own laptop CPU using tiny "smoke" configs, and sends real runs to Sohail through a run queue. Data generation and the leakage audit are light enough to run at full scale on any laptop. Tyler asked for more than report work, so he owns the experiment infrastructure, the run queue, the runtime-measurement code, and the arithmetic control track; report editing is shared.

| Person | Owns (code) | Week 1 output | Weeks 2 to 3 | Runs on | Midterm report section |
| --- | --- | --- | --- | --- | --- |
| **Sohail** (lead, ~45%) | Repo skeleton and interfaces; `models/recurrent.py`, `models/halting.py`, `train.py`; warm-start pipeline; agent sessions; code review; executes the run queue | **Oct 21 to 22:** repo with folder structure, stub modules with frozen signatures, `AGENTS.md` / `CLAUDE.md`, `notes/` skeleton, smoke config. By Oct 26: model on dummy tokens, halting-loss tests | Overfit check; fixed recurrent pilot; sampled-horizon solver; warm-start halting pilot; runs everyone's queued jobs | M4 Pro: all training, calibration, evaluation at scale | Method; final edit with Tyler |
| **Manaswi** | Data: `operators.py` (4 tables + property tests), `generator.py`, independent solver, path-count check, `encode.py`, grouped splits | Generator passes Gate A: unique paths, exactly 100 tokens, labels match the independent solver | Proxy-split manifests; dataset statistics; generator fixes if the audit finds leakage | Own laptop, full scale (pure Python) | Dataset and generator |
| **Aditya** | `audit.py` (leakage classifiers, positive control, invariance checks), then `evaluate.py` (forced traces, confidence rule, metrics) and `plots.py` | Leakage audit runs on Manaswi's data and reports accuracy vs 16.7% chance with intervals | Evaluation and plotting code built against smoke runs and fake trace files; real figures from Sohail's run outputs | Own laptop: audit at full scale (scikit-learn); evaluation code on smoke runs | Leakage audit and results figures |
| **Tyler** | On top of the skeleton: run logger, seeding, environment capture, CI (GitHub Actions runs tests on every push, no device needed); the run queue; owner of the `notes/` protocol; `scripts/calibrate.py` and the latency benchmark code; arithmetic control track (configs and the decoy analysis script); CLRS-derived go/no-go note | By Oct 24: run logger, CI green on smoke tests, run-queue format and runner script, notes templates | Calibration and latency code ready for Sohail to run (week 2); add/sub configs and decoy analysis queued for Sohail (week 3) | Own laptop + CI; his scripts execute on Sohail's M4 Pro | Intro, related work, runtime and budget, response to feedback; final edit with Sohail |

**How the split stays unblocked**

- **Sohail's skeleton lands Oct 21 to 22.** Stubs with frozen function signatures let everyone start the same day, against the same interfaces.
- **Every module ships a smoke config** (tiny width, a few hundred examples, a few dozen steps) that runs in under about 2 minutes on a laptop CPU. That is how teammates without a strong machine develop and test.
- **Run queue:** a teammate who needs a real run adds a request file (config, purpose, owner, expected time) to `queue/` and logs it in `notes/`. Sohail runs the queue, usually overnight, and commits metrics and a run note marked "ran by Sohail for <owner>". Checkpoints and large traces stay out of git and are shared through one agreed drive folder.
- Tyler's infrastructure lands by Oct 24, before the first real runs, so every run has a config, a seed, a run directory, and a notes entry.
- Data is the critical path in week 1. If the generator slips past Oct 26, Sohail pairs on it before anything else.
- **The `notes/` folder is the team's shared memory.** Every work session, human or AI agent, ends by updating it: what was built, what was run, exact commands, results, and what's next. Tyler reviews notes in every PR.
- Everyone writes their own report section from their own module. Sohail and Tyler do the final edit on Sun Nov 8.
- One merge rule: nothing lands on main without passing CI, a notes update, and Sohail's review.
- **Compute risk:** one machine is a bottleneck. The week-2 calibration tells us whether the 12-run budget fits. If it doesn't, the fallback is a free or cheap cloud GPU notebook for some runs, decided then, not now.

**Open questions for the team:** who has the most PyTorch experience (could pair with Sohail on training)? Who has statistics background (bootstrap intervals in the audit and results)? Which shared drive folder holds checkpoints and large traces?

## The `notes/` protocol (summary)

Full rules and templates are in section 08 of the v3 brief, and inside the agent handoff prompt.

```
AGENTS.md            # read by Codex
CLAUDE.md            # read by Claude Code (same content)
queue/               # run requests for Sohail's M4 Pro (one YAML per request)
notes/
  README.md          # how notes work; index
  status.md          # living current state: what works, what's broken, next steps, owners, blockers
  log/YYYY-MM-DD.md  # append-only session log
  runs/<run_id>.md   # one note per run, including failed runs
  results.md         # only numbers copied from logged runs, labeled and linked
  decisions.md       # dated decisions and every deviation from the brief
  data.md            # generator versions, table hashes, audit outcomes
```

- Start of session: read `README.md`, `status.md`, and the latest log. Agents ask which member they are working for.
- During: log every meaningful change; write a run note for every run, including crashes.
- End of session: rewrite `status.md` so the next person can continue without asking anyone.
- Notes go in the same commit as the code or run they describe. No number goes in `results.md` unless it came from a logged run.

## Glossary

| Term | Meaning in this project |
| --- | --- |
| Depth k | Number of edges on the source-to-target path. Training uses 1 to 6; OOD test uses 7 to 12 |
| Loop t | One application of the shared Transformer layer. Not the same as k |
| Associative | (a o b) o c = a o (b o c). Grouping doesn't matter, so labels can be combined in a parallel tree |
| Left fold | Combine strictly left to right: ((r1 o r2) o r3) o ... |
| Input injection | Re-adding the original input embedding at every loop so the model never loses the problem |
| Hazard (lambda_t) | The halting head's probability of stopping at loop t, given it hasn't stopped yet |
| Stop mass (p_t) | Probability of stopping exactly at loop t. Sums to 1 across loops |
| Geometric prior | The target stopping distribution the halting loss pulls toward; alpha controls its shape |
| Beta | Strength of that pull. Too high: stops early; too low: halting drifts |
| Cap | Maximum loops allowed. Training cap 8 (12 for halting in v3); evaluation caps 8 and 16 |
| Cap-hit rate | Fraction of examples that never halt and run to the cap |
| Overthinking | Accuracy that peaks and then drops as loops continue |
| Leakage | A surface cue (not reasoning) that reveals depth or the answer |
| ID / OOD | In-distribution (depths 1 to 6) / out-of-distribution (depths 7 to 12) |
| Warm-start | Train the solver without halting first, then add the halting head |
| Proxy split | Pilot-only: train on 1 to 4, check 5 to 6 as a stand-in for real OOD |
| Decoy (subtraction mod 6) | Non-associative on the surface but secretly parallel-reducible |
| `notes/` | The repo folder where every session records what was built, run, and found |
