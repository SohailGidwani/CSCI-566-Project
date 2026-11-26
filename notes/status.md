# Current state · November 25, 2026 · poster plan revised; overview assets built

## Immediate handoff

- Working for **Sohail Haresh Gidwani (via Claude Code)**. **Commit `b571681` (poster-overview assets) failed GitHub CI** (run 45708967872): the new poster-asset test hit clipped chart text under Linux/matplotlib 3.11.2. Fixed in `6d9165b2ecd9d0f91f86ccb4c96404bfa25c92ec` by a version-independent chart layout and a 0.12 in text-margin guard; **CI on 6d9165b passed** (run 45710117905, 3 m 26 s). See the November 25 log. The November 24 poster/CI checkpoint **was committed and pushed**: `513c6de500d34cce9cec3add77edd2529e6179c6` ("Fix CPU CI fixture and add measured poster figures"). Evidence: `/private/tmp/csci566-poster-ci-retry-receipt.json` reports `pushed: true` on base `47198030…`, and `origin/main` = `513c6de`. GitHub Actions "CPU tests" on that push: **success**, run 45545271833, 3 m 5 s (checked with `gh run list` on November 25). The previous commit's CI failure (`4719803`, run 45490553384) is resolved. The `gh` CLI works in this environment.
- **Poster plan revised** ([poster-plan.md](poster-plan.md)) after checking every main-page number against raw `runs/20261120-121102-80d334cb/metrics.json` (037) and [results](results.md):
  - The retrieval callout now says it comes from a **separate depth-one-only model** (033 config trains/validates on depth 1). Run 037, the Figure 01 model, got 17–24/100 at depth one.
  - Baselines added: 037 selected held-out 18.00% / 18.75% vs constant-class 17.25% / 17.00%. In 040, Latin selected 16.27% is below its 17.46% baseline; S3 31.35% vs 12.30%.
  - Word budget measured at about 95 words: a scratch fit-check on the 16 × 10 canvas showed 150–200 words cannot fit at 22 pt.
- **Display confirmed:** 14-inch MacBook Pro (M4 Pro), 3024 × 1964, about 11.9 inches wide, so a 16 × 10 inch canvas shows at ~0.74×. Canvas: 16 × 10 in (PowerPoint) or 1152 × 720 pt (Keynote). Whether full-screen fills the area below the notch without cropping is expected but **untested**.
- **New overview assets** in [poster/overview/](../poster/overview/README.md): `overview_graph_result` (037, same 28 source pointers as Figure 01, no built-in title/footnote, constant-class baseline drawn), `operator_example` (frozen-table worked example showing S3 regrouping gives the same answer while Latin's changes 4 → 5) and `model_sketch` (structured model, not the atomic one). Text ≥ 20 pt (chart) / ≥ 18 pt (diagrams) when placed at 100%, at least 0.12 in from each asset's edge. Built by `scripts/poster_assets.py`; zero model executions; it never touches `poster/figures/`.
- Teammates confirmed available for review (Sohail, November 25). **TA Jiate Li replied November 25** asking for the current report; feedback promised by November 26. Prepared [2-page progress update](../report/progress_update/progress_update.pdf) (build 20261125-161844-d17d214c; every number filled from run metrics) to send with `report/midterm.pdf`. Reply drafted in chat; sending is Sohail's action. **No finished poster generated**; Sohail assembles it after discussion.
- Both operators failed the approved 040 learning and stopping-opportunity gates. Queue empty. No new training, continuation, seed rescue, learned halting, confirmation or OOD job. Do not rerun consumed launchers.

## Verification (November 25)

- RED: `python3 -m unittest tests.test_poster_assets -v` → 3 errors (module missing) before the builder existed. GREEN: 3 tests pass. They cover: worked-example values match the frozen tables and `report/illustrative_example.json`; text below the minimum size is rejected; the overview chart's (pointer, value) set equals Figure 01's rows in `poster/figures/evidence.csv`; LF-only CSV; check rejects a tampered PNG.
- Latest build [20261125-140244-49518988](runs/20261125-140244-49518988.md) (after the CI fix): 3 assets, 28 source-bound values, CPU. Superseded same-day builds kept: 20261125-135053-f9ca3350, 20261125-135206-2d39e586, 20261125-135220-f7b7f9c7, 20261125-135322-6d1da518. The first build, 20261125-135035-c9ae189a, had its untracked run directory and note **deleted by the agent** before review (layout iteration). Disclosed in the log; nothing else depended on it.
- `python3 -m scripts.poster_assets --check` and `python3 -m scripts.final_figures --check` both pass. The 10-figure gallery and its 503 values are unchanged.
- Full suite: **198 tests, all passed, 0 skipped, 71.653 s**. MPS was available in this session, so the seven MPS-only unit tests ran and passed. This is unit-test evidence, not training evidence.

## Protected boundaries and established controls

- Sequence bank: 1,050 unique training strings, ID selection 252 (36 at k3, 216 at k4), pseudo-OOD 200 at k5/6, reserved confirmation 252, all untouched. **OOD depths 7–12 sealed.**
- 038 unmasked S3 failed the 64-example fit (14/64); 039 masked S3/Latin reached 64/64 after 100 updates. Masking restored the fitting test, not generalization.
- 034 fresh supplied-binding depth-one retrieval: 800/800 questions in 400 families per view, from the depth-one-only 033 checkpoint. It does not establish learned entity matching, mixed-depth composition or adaptive stopping.
- 037 mixed-depth supplied-binding pilot failed its selected learning gates despite 99.0% / 97.8% final training accuracy. 035 full-depth 1–6 structured screen failed (visible direct-edge k1 cue); the conditional 2–6 screen passed only for the tested features/sample.
- Original question (operator-dependent learned computation on matched graphs) remains unresolved. Halting losses and learned exits are unimplemented. No trained arithmetic controls, CLRS result, seed replication or compute-latency frontier.

## Exact next steps by owner

- **Sohail:** discuss and assemble the overview from [poster-plan.md](poster-plan.md) and `poster/overview/`, test slideshow mode and group readability on the MacBook, arrange a stand and charger. Await the TA reply. Preserve/upload ignored `source/` snapshots with actual Drive status ([artifacts](artifacts.md)).
- **Aditya / Sohail:** review every displayed count, checkpoint role and caption, including the new whole-percent overview labels and the "separate depth-one model" callout.
- **Manaswi / Sohail:** data/operator/split appendix and the worked example (illustrative label, frozen-table values).
- **Tyler / Sohail:** provenance/runtime wording (CPU vs MPS, expected vs executed compute as definitions only); confirm no deferred job was activated.
- **All:** individual defense of the five questions in the plan. Artwork/review November 27, rehearsal November 28–29, session November 30, 6–7 PM, SGM 124. Final report December 1–5, target December 6, deadline December 7. Check the final-report rubric and any poster-file upload requirement.
