# Team memory

- Start: read this file, [status](status.md), and the latest `log/YYYY-MM-DD.md`. Ask which member the session serves. Use that member's name and “via Codex” or “via Claude Code” in logs.
- After meaningful changes append time, member, files, exact commands and outcomes, commit SHA, and next step to the daily log. Never rewrite earlier entries.
- Every audit, training, evaluation, calibration, failed, or killed run gets `runs/<run_id>.md`. Include purpose, owner, status, exact command, resolved config path, commit, seed, device, dtype, wall time, peak memory, metrics copied from `runs/<run_id>/metrics.json`, interpretation, and follow-ups.
- [results](results.md): measured numbers only, linked to run notes and labeled pilot/final and ID/pseudo-OOD/OOD. Never copy illustrative charts. No OOD results before protocol freeze. [failure-roles.md](failure-roles.md): selected/final/training-selected-baseline triad for learning failures.
- [decisions](decisions.md): dated deviations, reasons, alternatives, decision maker. [data](data.md): generator versions, table hashes, and audit outcomes.
- [artifacts](artifacts.md): recommended shared-drive layout and actual upload status.
- Arithmetic control/decoy comparison: [Z6 add/sub plan](arithmetic-plan.md).
- Midterm methods text: [hardware/runtime/reproducibility paragraph](midterm-runtime-paragraph.md).
- Midterm artifact: [PDF](../report/midterm.pdf), [editable sources and rebuild checks](../report/README.md), [illustrated project README](../README.md). Sohail authorized removal of the draft label on November 16; report generation does not clear the solver-learning gate.
- Current zero-update investigation: [query-endpoint swap](query-swap-plan.md), selected025checkpoints on training/selection inputs only.
- Auxiliary evidence: [ordered-sequence diagnostic](sequence-diagnostic-plan.md), 038 failed tiny fitting; masked recovery 039 passed tiny fit and calibration, but pilot 040 failed learning/opportunity gates. No further job is active.
- Closed graph branch: [structured-edge recovery](structured-recovery-plan.md), 034[fresh confirmation](structured-confirmation-plan.md) passed; [representation audit](structured-audit-plan.md) complete (full-depth cue retained; conditional2–6screen passed). [Composition protocol](structured-composition-plan.md) pilot037verified and closed after failedlearninggate; queueempty, finalanalysis/report/poster next. Explicit visible query binding, global recurrence; recovery cutoffNovember21. Final [evidence outline](final-evidence-outline.md) started.
- Previous solver outcome: [bounded readout comparison](readout-plan.md),031verified; both candidate gates failed and that branch is closed.
- Completed solver follow-up: [matched multi-query training](multi-query-plan.md),029failed the paired retrieval gate; acceptance consumed.
- Completed presentation follow-up: [serialization diagnostic](serialization-plan.md), fixed versus fresh presentation with a separate frozen ID acceptance bank.
- Implementation ledgers: [first milestone](milestone-plan.md), [bounded solver pilot](pilot-plan.md), [solver diagnostic](solver-diagnostic-plan.md), [depth-1 retrieval](retrieval-plan.md), [input-binding investigation](binding-plan.md), [midterm finish plan](midterm-plan.md), [approved local binding ablation](binding-ablation-design.md), [implementation plan](binding-ablation-plan.md).
- Direct stopping study closed after040failedlearning/opportunitygates: [design](adaptive-sequence-design.md), [implementation plan](adaptive-sequence-implementation-plan.md). 039tinyfit/calibrationpassed;040failedheldoutlearning, so no halting/confirmation/replication active. Queue empty.
- Poster: **v2 (chosen)** [poster/poster_v2.pdf](../poster/poster_v2.pdf) ([design](poster-v2-design.md), [plan](poster-v2-plan.md), `python3 -m scripts.build_poster_v2`); white version [poster/poster.pdf](../poster/poster.pdf) (wording `poster/poster_text.yaml`, `python3 -m scripts.build_poster`); [requirements](poster-requirements.md), [MacBook assembly plan](poster-plan.md) (revised November 25: 14-inch MacBook Pro, 16 × 10 in canvas, ~95-word budget), [poster-sized overview assets](../poster/overview/README.md) and [standalone measured figures / source pointers](../poster/figures/README.md). Sohail will assemble it; team slot November 30, 6–7 PM Pacific; teammates available for review. Sohail reports the TA email was sent November 24; reply pending.
- End: rewrite status with verified state, problems, exact next steps per owner, open questions, and blockers.
- Commit code, small metrics/summaries, and notes together. No merge without full CPU tests, notes, and Sohail's review. Never add tool/AI attribution to commit messages or PR descriptions.
- Checkpoints and large traces are ignored. Copy to the agreed shared drive and record the actual location; until supplied, mark location pending. Never invent an upload or a commit SHA.
- Real jobs are YAML requests in `queue/`; only Sohail's M4 Pro executes training, calibration, latency, or at-scale evaluation. CPU smoke tests work everywhere. Full-scale generation and audits are CPU-light and allowed anywhere.
- Depths 7–12 remain sealed. Pilot proxy: train 1–4, pseudo-OOD 5–6; final training/validation: 1–6. The first milestone cannot unseal OOD.

Run-note template (automatically filled by the run logger):

```text
Purpose / Owner / Ran by / Status
Command / Config / Commit + dirty state + source hash / Seed
Device / dtype / wall seconds / peak RSS (and measurement scope)
Metrics copied verbatim from metrics.json
Interpretation / Follow-ups / Shared-drive location
```
