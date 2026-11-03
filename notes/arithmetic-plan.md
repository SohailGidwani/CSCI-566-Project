# Z6 arithmetic controls and decoy comparison

- Requests 018/019 are proposed independent 2,000-step non-halting controls for `add` and `sub`, both seed 566 and trained/evaluated on the same paired generator banks. Each would select its checkpoint by its own cap-8 ID validation cross-entropy on depths 1–4. Depths 5–6 would be descriptive pseudo-OOD after selection; depths 7–12 remain sealed.
- Both configs inherit the 10,000-example training pool and other fixed settings from the completed data-volume pilot. This is a control track, not a new core-condition comparison. Fresh models are trained separately; no shared checkpoint or optimizer state is implied.
- The configs and implementation remain preparation; request YAMLs are under `queue/deferred/` so the default runner cannot claim them. Do not promote or execute them until the team explicitly approves after selecting the next binding experiment. If later approved, the existing logger, checks and Sohail M4 Pro ownership apply.
- The optional `scripts/analyze_decoy.py` compares paired selected-checkpoint accuracy if both runs are approved and completed. No results are claimed before actual run notes/metrics exist.
- The spec's decoy compute metric is expected adaptive compute (`sub - add`). Non-halting pilots do not produce that quantity; it requires future same-checkpoint adaptive-policy evaluation under the frozen protocol. No depth 7–12 inputs or inference are part of this prep.

## Current disposition · 2026-11-03

- Request 017 has completed locally; its binding findings remain unresolved. Select the next binding experiment before considering the arithmetic track.
- The 018/019 request files live in `queue/deferred/`. Do not promote or execute them until the team explicitly approves the training after choosing the next binding experiment.
