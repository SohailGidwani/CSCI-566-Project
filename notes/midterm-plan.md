# Midterm finish plan · 2026-11-03

- Sohail's requested target: finish before November 6; plan to freeze the report on Thursday November 5 night. The v3 official deadline remains November 9, 2026, 23:59 Pacific. Confirm the course's page limit/template/submission rules; they are not specified in the brief.
- Scope: report implemented infrastructure, measured ID solver pilots, the leakage audit and the binding failure. The structure-versus-compute hypotheses remain open. A new successful model is not a prerequisite for starting or finishing the draft. No claim about grading sufficiency without the course rubric.
- Authority: configs/project_spec_v3.json midterm_must_show / midterm_must_not_include; user advanced the internal finish target. Do not copy the HTML's illustrative charts or its future-method paragraph as completed work.

## Required content and owners

1. **Sohail — question, method and feedback response.** Explain the matched-graph structure question and controls, with no mathematical loop bound or method-novelty claim. Describe implemented non-halting recurrence, input injection, shared parameters, absent loop-index embedding, sampled horizons and ID checkpoint selection. Describe warm-start halting/proxy selection/collapse triggers as future work, since those methods are not implemented or evaluated yet.
2. **Manaswi — data and correctness.** Document 24 nodes/32 edges/100 atomic tokens/six classes, unique source-target path, four verified tables and subtraction's reduction, paired visible inputs, grouped splits and metadata exclusion. Pilot train/ID depths are 1–4; 5–6 are descriptive pseudo-OOD if reported; 7–12 stay sealed. Cite actual table hashes, generator version and logged checks. Finish PR #4's missing reproduction/evidence or omit its unlogged cross-environment causal claims; that PR need not block the draft.
3. **Aditya — audit table/figure.** Use logged audit 20261024-223415-34ca3a84: depth logistic/forest results, bootstrap intervals, permutation null/shuffled labels and oracle distractor-count positive control. Summarize answer-label checks. The oracle count is not a permitted input feature; passing these probes does not prove absence of all shortcuts.
4. **Aditya — baseline results and forced-loop figures.** Show both S3/Latin conditions, train versus ID, selected versus final checkpoints, cap 8 versus 16 and measured ID depth-wise curves through loops 1–16. Include accuracy and, where space permits, true-class probability/logit margin. Source runs: original 009 + diagnostic 010 and fixed-update data10k 015. Label 015 final whole-pool accuracy as unevaluated. Keep selection by ID CE and clarify that equal update budgets do not mean equal epochs.
5. **Aditya with Sohail — retrieval/binding investigation.** Show depth-one run 016 and fixed-subset probe 017 (20261103-131355-6ce73048), verified by cached-only analysis 20261103-131722-8d8e0889. Distinguish accuracy from prediction agreement and selected from final roles; disclose 64-case subsets and changed versus unchanged targets. Report order/name sensitivity and weak queried-label response, not an exclusive architecture diagnosis. State the distractor-position confound and single-seed limitations.
6. **Tyler — measured compute and reproducibility.** Use 500-step MPS calibration 20261020-234554-3b19a205 plus actual pilot/diagnostic wall times, hardware/environment, FP32, batch/cap, seeds, run IDs, logger/queue and CPU CI. Calibration throughput is synchronized training on a repeated preloaded batch, excluding generation/evaluation; it is not end-to-end unique-puzzle throughput. CPU random-weight latency smoke is integration evidence only; no trained-checkpoint MPS latency or accelerator peak measurement exists. No new benchmark required just for the report.
7. **All, assembled by Sohail — limitations and path to final.** Explain the unresolved learning gate. Next investigate one controlled depth-one binding/encoding ablation, then recover reliable non-halting learning before warm-start halting and policy comparisons. Addition/subtraction training remains a proposed control track; CLRS is a later stretch. OOD evaluation requires the separately frozen final protocol. Include actual contributions and a verified bibliography.

## Schedule and acceptance

| When | Owner | Concrete deliverable |
|---|---|---|
| Nov 3 | Sohail | Save/push 017 and cached-verification small records, queue outcome and session notes together; confirm CI. Tyler's queue-deferral comment is posted. Confirm rubric and start the draft now. |
| Nov 3–4 | Manaswi | Data/operator/split description and logged correctness evidence; resolve or clearly limit PR #4 evidence claims. |
| Nov 4 | Aditya | Audit figure/table, both-condition ID forced-loop curves, selected/final train-ID table, and 016/017 diagnostic figure/captions from saved outputs. |
| Nov 4 | Tyler | Defer active 018/019 under queue/deferred/, update next-run instructions, push revised PR with passing CPU CI, and provide runtime/reproducibility paragraph. |
| Nov 4 night | Sohail + all | Full draft with measured figures, captions, limitations, future-work plan and references. Writing must not wait for a new successful model. |
| Nov 5 | All; Sohail final review | Check every number against linked run records; verify split/checkpoint/cap labels, citations, page rules, contributions and final rendered PDF. Freeze November 5 night. |

Optional only: one pre-specified depth-one binding/encoding ablation if the design, CPU smoke/overfit and applicable fresh 500-step calibration are ready in time. Freeze any optional result by November 4 evening; include its actual success or failure. Do not let it delay the report or start arithmetic sweeps/halting/CLRS/OOD work to fill missing result sections.

## Evidence and artifact handoff

- Core sources and exact measured values: notes/results.md and its linked run notes; original small metrics/config/environment/run JSONs. Preserve raw logs/checkpoints/traces and frozen upload batches.
- Push measured small records and notes; upload ignored checkpoints/traces/manifests/source snapshots to the shared Drive manually, with the actual location/status recorded. No new upload is assumed completed.
- Figures must be generated from logged measurements, carry run IDs and checkpoint/split/cap/sample scope, and remain reproducible. Expected halting compute and savings are not results yet; forced traces execute the full cap.
- Main currently has no pending request. Tyler's unmerged branch contains 018/019; moving them under queue/deferred/ makes them proposals outside the runner's top-level YAML glob. Do not alter general queue failure semantics for this change.
- Completed comment handoff: Sohail posted https://github.com/SohailGidwani/CSCI-566-Project/pull/5#issuecomment-6615880993 (receipt /private/tmp/csci566-tyler-midterm-comment-receipt.json). It targets reviewed PR #5 head 6f3e272a3e7200dbf7b2d9f41b8959e50eaebd7c. Do not rerun the old comment command. Publish the measured records/notes with `/bin/bash /private/tmp/csci566-push-midterm-evidence.sh`, then confirm CI.
