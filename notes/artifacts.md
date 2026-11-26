# Shared artifacts

- Project folder (viewer link supplied by Sohail): https://drive.google.com/drive/folders/1M6J7Fy9HRAJQqug43n-GdUzVrUYatHBo
- Actual `artifacts` folder, opened in Chrome: https://drive.google.com/drive/folders/1ES3p3Sx-CvDdcBCc24AHiSsv47A4x7n2
- Status: **browser-confirmed upload completion**. Drive showed “11 uploads complete”; all 9 expected run folders, `SHA256SUMS.txt`, and `UPLOAD.md` were visible.
- Verification used Chrome’s native app interface in the existing signed-in USC owner session. Browser-tab automation and the web fetch had failed earlier; native Chrome works.
- Limits: remote file bytes/checksums and external viewer/teammate access were not tested. No sharing or permission settings were changed. Sohail manages teammate invitations directly by email.

## Layout and provenance
- Each uploaded run lives at `artifacts/<run_id>/`; the original 9 local run records and run notes point to the actual artifact parent URL.
- Local `drive-upload/` is a frozen, git-ignored upload snapshot: 174 hash-verified files, 8 checkpoints, 7,421,379 bytes (7.08 MiB), plus checksum index/guide. It includes failed runs, run notes, configs, environment, metrics, existing traces/manifests/source snapshots. Early source snapshots are partial as documented.
- Uploaded metadata reflects the snapshot taken before the link was recorded. Current location/verification updates are in local `runs/*/run.json` and `notes/runs/*.md`; no re-upload is required just to preserve the original snapshot.
- Original files and the upload checksum index remain unchanged. Local copy verification does not constitute remote hash verification.
- Five later runs remain local and await manual upload: `20261020-233110-9f76f3c6` (pre-push smoke), `20261020-234525-4cb9a268` (MPS smoke), `20261020-234554-3b19a205` (MPS calibration), `20261020-235545-5212507a` (CPU pilot-path smoke), `20261020-235958-61207493` (current-source audit repeat). Do not infer these are in the original frozen upload snapshot. Large artifacts remain git-ignored.
- Two additional local runs also await upload: `20261021-000948-0b8e5e48` (MPS solver pilot) and `20261021-002027-3c894db5` (CPU checkpoint diagnostic smoke); seven later runs total. No new upload or remote checksum verification claimed.
- Latest push-readiness smoke `20261021-011250-59631da4` is local too: eight later runs await upload. It ran in an isolated Git-eligible checkout; full run/note/source snapshot copied back with recorded provenance intact. The temporary checkout had no Git metadata, so its unavailable commit field is intentional.
- Manaswi's onboarding smoke `20261021-155908-94931851` (MacBook Air M4, MPS via device auto) is local only and not in either upload bundle; location pending.
- Manaswi's dataset statistics run `20261024-194130-1f8dcd6f` (CPU, no checkpoints) is local only; location pending.
- Tyler's CPU latency smoke `20261028-170214-4dc35673` is local and awaits manual upload. It records bounded batch-1/batch-2 CPU smoke timings only; it is not an MPS latency result.

## Prepared next upload · 2026-10-21
- Local `drive-upload-next/` contains exactly the eight newer run folders listed above plus `SHA256SUMS-20261021.txt` and `UPLOAD-20261021.md`: ten top-level items. Drag those contents into the existing Drive `artifacts` folder so run IDs sit directly under it.
- Payload: 353 files, 14 checkpoint files, 21,758,796 bytes (20.750804901123047 MiB); guide and checksum index are additional support files. Complete run folders include raw traces/manifests/source snapshots when present, configs, environment, metrics, provenance and a copied run note.
- Every payload copy matches its original SHA256; checksum index reverified. Original `drive-upload/` snapshot remains byte-identical. `.gitignore` excludes both upload bundles; metrics bytes unchanged when updating pending-location metadata.
- This is local preparation only. No new cloud upload or remote hash verification has happened. Confirm upload completion before marking the eight runs uploaded. Working code/configs/tests and small metrics/notes belong in GitHub.

## Connection history
- The Google Drive plugin is disabled by the USC administrator; it remains unavailable. No Google Drive desktop mount was present.
- Sohail uploaded by drag and drop. The browser-native read-only check confirms the folder listing and completion notification; no connector is required for that check.

## 2026-11-03 · binding probe artifacts awaiting manual upload
- New real MPS run `20261103-131355-6ce73048` and CPU cached-verification run `20261103-131722-8d8e0889` are local; manual Drive upload remains pending. Preserve original source checkpoints in 20261026-211304-27430798. New 017 traces/source snapshot and verification source/entry script stay ignored; small configs/environment/metrics/run records and notes belong in Git. No existing uploaded snapshot or raw run metadata was rewritten for upload bookkeeping.

## 2026-11-03 · local binding CPU artifacts pending manual upload
- New preflight20261103-152439-b27d762a has ignored exact bank.pt/manifest/source snapshot; smoke20261103-152439-eb6ac926 has ignored selected/final arm checkpoints, full/probe traces and source snapshot. Keep original run folders; upload them under artifacts/<run_id>/ when saving this batch. Actual cloud upload remains pending. No frozen earlier upload directory/raw metadata rewritten.

- Refreshed CPU smoke20261103-153003-202ba40a is also pending manual upload. Keep the earlier smoke as executed history; only the refreshed run certifies the final implementation. Do not overwrite either run or previous upload bundles.

- New MPS overfit020run20261103-172328-e082426c awaits manual upload under artifacts/20261103-172328-e082426c/. Preserve its ignored pointwise-last/edge-last checkpoints, overfit traces and source snapshot. Small run/config/environment/metrics/request records and run note belong with the next code/notes commit. Raw records/uploaded snapshots are unchanged.

- New021calibration20261103-174204-aa5f191a awaits manual upload under artifacts/20261103-174204-aa5f191a/. Retain its source snapshot and complete small records/run note. It stores no model checkpoints or traces; calibration weights are discarded. No prior raw record or frozen upload directory rewritten.

- New022pilot20261103-175655-7c556da4 and cached verification20261103-185900-b892bff9 await manual upload under artifacts/<run_id>/. Preserve pilot's four checkpoints/16trace files/source snapshot and verification's source snapshot/entry script. Entry SHA256a46eec090fda8b6267f956a56c913c23c0930032ce9a9ef0043b7707517bc0cc. Small records/notes belong in Git; raw records and earlier frozen upload bundles remain unchanged.
- Manaswi's 2026-11-04 CPU data checks `20261104-100304-fcaf94c7` (binding variants) and `20261104-100350-22921a33` (cross-environment replay; per-environment raw outputs in git-ignored traces/) are local only; location pending.

- Sohail CPU input-only checker smoke20261104-125013-5b0e68b5awaits manual upload under artifacts/<run_id>/. Normal-Terminal integration restores its ignored source snapshot to main; the plain prototype had no Git metadata, so unavailable commit provenance remains explicit. Historical records/bundles unchanged.

- 20261116-230743-7607d256 serialization CPU smoke: ignored checkpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-230743-7607d256/; upload/location verification pending.
- 20261116-230744-1ea1e7a4 serialization input freeze: ignored bank.pt,manifest.jsonl,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-230744-1ea1e7a4/; upload/location verification pending. Preserve exact bytes.

- 20261116-232525-283c2789 serialization MPS overfit: ignored checkpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-232525-283c2789/; manual upload/location verification pending.

- 20261116-233722-e3805877 serialization MPS calibration: ignored source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-233722-e3805877/; upload/location verification pending. Small metrics include both500-element timing arrays; no retained trained checkpoint.

- 20261116-234225-0c2c9075 serialization pilot: ignored checkpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-234225-0c2c9075/; manual upload/path verification pending.
- 20261116-234829-2acfad67 cached analysis: ignored source/ includes verify_and_analyze_025.py plus snapshot → suggested CSCI-566-Structure-Compute/artifacts/20261116-234829-2acfad67/; upload/path verification pending. Original025artifacts untouched.

- 20261116-235926-e36dbd20 query-swap evidence: ignoredcheckpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-235926-e36dbd20/; upload/path verification pending.

- 20261116-235927-9b3a7170 query-swap evidence: ignoredbank.pt,manifest.jsonl,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261116-235927-9b3a7170/; upload/path verification pending.

- 20261117-000350-f55e8602 real query-endpoint probe: ignored traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-000350-f55e8602/; manual upload/path verification pending. Selected025checkpoints are referenced, not overwritten.

- 20261117-002313-32d5f418 multi-query input preflight: ignored bank.pt,manifest.jsonl,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-002313-32d5f418/; manual upload/path verification pending.
- 20261117-002451-d0311ea4 multi-query CPU smoke: ignored checkpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-002451-d0311ea4/; manual upload/path verification pending.

- 20261117-004527-d5ac1266 paired-query MPS overfit: ignored checkpoints/,traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-004527-d5ac1266/; manual upload/path verification pending.

- 20261117-102014-40f260b9 multi-query MPS calibration: ignored traces/ (two training histories) and source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-102014-40f260b9/; manual upload/path verification pending. No model checkpoints retained.

- 20261117-110723-60d6b0a7 multi-query MPS pilot: ignored checkpoints/ (four),traces/ (20rollout files plus two histories),source/ → suggested CSCI-566-Structure-Compute/artifacts/20261117-110723-60d6b0a7/; manual upload/path verification pending.

- 20261118-095214-7b78dcfe readout preflight: ignored inputs.pt,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-095214-7b78dcfe/; manual upload/path verification pending.
- 20261118-095244-45cdf4a5 readout CPU smoke: ignored smoke/{constant,query}/checkpoints/, smoke/{constant,query}/traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-095244-45cdf4a5/; manual upload/path verification pending. Preserve each arm’s resolved config.yaml beside those artifacts.

- 20261118-100540-6b1dbc7f readout MPS preparation: ignored overfit/{constant,query}/checkpoints/, overfit/{constant,query}/traces/, calibrate/{constant,query}/traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-100540-6b1dbc7f/; upload/path verification pending. Preserve resolved per-phase/arm config.yaml. Calibration retains histories, not checkpoints.

- 20261118-104512-3c19de3c readout MPS pilot: ignored pilot/{constant,query}/checkpoints/ (four), pilot/{constant,query}/traces/ (16rollout files plus two histories),source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-104512-3c19de3c/; manual upload/path verification pending. Preserve per-arm resolved config.yaml.

- 20261118-192946-5e36dece structured input preflight: ignored inputs.pt,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-192946-5e36dece/; manual upload/path verification pending.
- 20261118-193014-c293ef5e structured CPU smoke: ignored smoke/checkpoints/,smoke/traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-193014-c293ef5e/; manual upload/path verification pending. Keep resolved smoke/config.yaml beside them.

- 20261118-193548-0452b5ec structured MPS preparation: ignored overfit/checkpoints/,overfit/traces/,calibrate/traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-193548-0452b5ec/; manual upload/path verification pending. Preserve overfit/config.yaml and calibrate/config.yaml. Calibration keeps history, no checkpoint.

- 20261118-202452-1d780e85 structured pilot-entry CPU smoke: ignored smoke/checkpoints/,smoke/traces/,source/ → suggested CSCI-566-Structure-Compute/artifacts/20261118-202452-1d780e85/; manual upload/path verification pending. Preserve smoke/config.yaml.

## 2026-11-18 · structured selection and fresh-confirmation preparation
- `20261118-202943-68fbf2ce`: ignored source snapshots and available checkpoint/trace/input files await manual upload to `CSCI-566-Structure-Compute/artifacts/20261118-202943-68fbf2ce/`. Metrics/config/environment/run note remain small Git evidence. Upload not verified.
- `20261118-204200-daf824ac`: ignored source snapshots and available checkpoint/trace/input files await manual upload to `CSCI-566-Structure-Compute/artifacts/20261118-204200-daf824ac/`. Metrics/config/environment/run note remain small Git evidence. Upload not verified.
- `20261118-204241-aaa0aafc`: ignored source snapshots and available checkpoint/trace/input files await manual upload to `CSCI-566-Structure-Compute/artifacts/20261118-204241-aaa0aafc/`. Metrics/config/environment/run note remain small Git evidence. Upload not verified.

## 2026-11-19 · confirmed retrieval and audit smoke
- `20261118-210158-b3642ee4`: ignored source snapshots and available raw traces/manifests await manual upload to `CSCI-566-Structure-Compute/artifacts/20261118-210158-b3642ee4/`. Upload not verified; keep small run metrics/config/environment and run notes in Git.
- `20261119-121655-b1fef2f0`: ignored source snapshots and available raw traces/manifests await manual upload to `CSCI-566-Structure-Compute/artifacts/20261119-121655-b1fef2f0/`. Upload not verified; keep small run metrics/config/environment and run notes in Git.
- `20261119-121842-6ff8f7dd`: ignored audit manifest and source snapshot await manual upload to `CSCI-566-Structure-Compute/artifacts/20261119-121842-6ff8f7dd/`. Small metrics/config/environment/run note stay in Git; upload not verified.

- 20261120-114051-3f929e40: ignored bank.pt,manifest.jsonl,source/ and (smoke) checkpoints/,traces/; destination `CSCI-566-Structure-Compute/artifacts/20261120-114051-3f929e40/`; pending manual upload, not verified. Small metrics/configs/run notes retained locally.

- 20261120-114052-2c49da7e: ignored bank.pt,manifest.jsonl,source/ and (smoke) checkpoints/,traces/; destination `CSCI-566-Structure-Compute/artifacts/20261120-114052-2c49da7e/`; pending manual upload, not verified. Small metrics/configs/run notes retained locally.

- 20261120-114700-e2eb96c5: ignored bank/checkpoints/traces/source snapshot; destination `CSCI-566-Structure-Compute/artifacts/20261120-114700-e2eb96c5/`; pending manual upload. Small configs/metrics/run note retained; no upload claim.

- 20261120-115929-a814cb92: ignored bank/checkpoints/traces/source snapshot; destination `CSCI-566-Structure-Compute/artifacts/20261120-115929-a814cb92/`; pending manual upload. Small configs/metrics/run note retained; no upload claim.

- 20261120-121102-80d334cb: ignored bank.pt,checkpoints/,traces/,source/; destination `CSCI-566-Structure-Compute/artifacts/20261120-121102-80d334cb/`; pending manual upload, not verified. Keep all selected/final checkpoints and twelve raw traces, including failed-learning evidence.

- 20261121-195049-c184a026: sequence bank.pt, manifest.jsonl, source snapshot and (smoke) checkpoints/traces await manual upload to `CSCI-566-Structure-Compute/artifacts/20261121-195049-c184a026/`. Upload not verified; small summaries/configs/run note stay in Git.

- 20261121-195105-d104f834: sequence bank.pt, manifest.jsonl, source snapshot and (smoke) checkpoints/traces await manual upload to `CSCI-566-Structure-Compute/artifacts/20261121-195105-d104f834/`. Upload not verified; small summaries/configs/run note stay in Git.

- 20261121-195422-885e9313: preserve failed038checkpoint/history/rawtrace/bank and source snapshot where present. Manual Drive destination `CSCI-566-Structure-Compute/artifacts/20261121-195422-885e9313/`; upload unverified. Small metrics/config/environment/notes and cached-analysis script stay in Git.

- 20261121-195703-a69d6748: preserve failed038checkpoint/history/rawtrace/bank and source snapshot where present. Manual Drive destination `CSCI-566-Structure-Compute/artifacts/20261121-195703-a69d6748/`; upload unverified. Small metrics/config/environment/notes and cached-analysis script stay in Git.

- 20261124-120424-d908daf9: ignored bank.pt, manifest.jsonl, source/ and (smoke) checkpoints/traces await manual upload to `CSCI-566-Structure-Compute/artifacts/20261124-120424-d908daf9/`. Upload unverified. Preserve all files; small configs/environment/metrics/run notes stay in Git.

- 20261124-120442-30005b7e: ignored bank.pt, manifest.jsonl, source/ and (smoke) checkpoints/traces await manual upload to `CSCI-566-Structure-Compute/artifacts/20261124-120442-30005b7e/`. Upload unverified. Preserve all files; small configs/environment/metrics/run notes stay in Git.

- 20261124-121455-5cfff76c: preserve bank/manifest, fourcheckpoints, tinyfitrawtraces/histories and sourcearchive. ManualDrive destination `CSCI-566-Structure-Compute/artifacts/20261124-121455-5cfff76c/`; upload unverified. Keep smallmetrics/config/environment/request/phaseconfigs/run note inGit.

- 20261124-122524-01c64940: masked-pilot CPU fixturebank, fourselected/finalCPs, twelve16looptraces, twohistories and sourcearchive await manualupload to `CSCI-566-Structure-Compute/artifacts/20261124-122524-01c64940/`. Upload unverified; smallsummary/config/environment/run note retained inGit.

- 20261124-122911-08e5cf20: preserve original bank, allselected/finalCPs/rawtraces/histories/sourcearchive wherepresent; cachedverification includesanalysis.py. ManualDrive destination `CSCI-566-Structure-Compute/artifacts/20261124-122911-08e5cf20/`; upload unverified. Smallmetrics/config/environment/request/runnotes remainGiteligible.

- 20261124-124217-b202d41c: preserve original bank, allselected/finalCPs/rawtraces/histories/sourcearchive wherepresent; cachedverification includesanalysis.py. ManualDrive destination `CSCI-566-Structure-Compute/artifacts/20261124-124217-b202d41c/`; upload unverified. Smallmetrics/config/environment/request/runnotes remainGiteligible.

- November 24 poster-support builds: `poster/figures/` holds ten small PNG/PDF/SVG charts, CSV source pointers, hashes and offline gallery; these are Git artifacts, not a new scientific dataset. Run/source records: 20261124-133731-965e0577 (failed layout build retained), 20261124-134107-4a0569e9 (intermediate), 20261124-134139-206ee340 (latest exports). Ignored `source/` snapshots remain local; suggested Drive destination `CSCI-566-Structure-Compute/artifacts/<run_id>/`, manual upload unverified. Local workflow smoke 20261124-134341-28f7968a also retains ignored checkpoint/source files; it is bounded CPU test evidence only. No old upload bundle or source experiment was modified.
- Latest figure export supersedes the intermediate builds above: **20261124-134630-5e28bde2**, after changing only the plotting-cache directory to Python’s portable temporary directory. Generated PNG/PDF/SVG data/layout unchanged. Source archive remains local, proposed manual destination `CSCI-566-Structure-Compute/artifacts/20261124-134630-5e28bde2/`; no upload performed or verified.
- CSV export correction build **20261124-201027-dd94db0c** supersedes the prior figure export: explicit LF CSV, identical 503 values and plot PNGs, refreshed output metadata hashes. Small build record/metrics and figures go in Git. Ignored source snapshot remains local; suggested Drive destination `CSCI-566-Structure-Compute/artifacts/20261124-201027-dd94db0c/`, upload unverified. Original scientific artifacts unchanged.
- November 25 poster-overview builds: `poster/overview/` holds three small PNG/PDF/SVG assets, CSV source pointers and a manifest (Git artifacts). Later rebuilds for the poster: 20261125-162919-6fe86607 (chart 4.3 in tall) and **20261125-163023-f99819b2** (latest; legend label "Held-out validation"); 20261125-140244-49518988 (CI layout fix) is superseded but retained; superseded same-day builds 20261125-135053-f9ca3350, 20261125-135206-2d39e586, 20261125-135220-f7b7f9c7 and 20261125-135322-6d1da518 are retained. 20261125-135035-c9ae189a was deleted locally before review (see the November 25 log). Ignored `source/` snapshots remain local, suggested destination `CSCI-566-Structure-Compute/artifacts/<run_id>/`, upload unverified.
- November 25 poster: `poster/poster.pdf` (one 16 × 10 in page), `poster/poster_preview.png`, `poster/poster_manifest.json`, wording `poster/poster_text.yaml`. Build runs 20261125-162932-b07038e3 (superseded) and **20261125-163035-99adfca4** (latest). Progress update for the TA: `report/progress_update/` (builds 20261125-161403-97c0324f failed/retained, 20261125-161522-e3677382 superseded, 20261125-161844-d17d214c latest). All small Git artifacts; ignored `source/` snapshots remain local, upload unverified.
- November 25 poster v2: `poster/poster_v2.pdf` (3 pages), `poster/poster_v2_page{1,2,3}.png`, `poster/poster_v2_manifest.json`, wording `poster/poster_v2_text.yaml`. Builds 20261125-210658-5c265976 (chart labels collided with the caption; superseded), 20261125-210732-4af227a7 (backup cards hid their images; superseded), **20261125-210802-25b19eec** (latest). White poster rebuilt as 20261125-210816-2250d675 after the shared builder gained themes (preview byte-identical). Small Git artifacts; `source/` snapshots local, upload unverified.
- CI-fix rebuilds: white poster **20261125-212308-7fbea725**, poster v2 **20261125-212309-2e8d88b7** (latest; supersede 20261125-210816-2250d675 and 20261125-210802-25b19eec, retained).
- November 26: `poster/depth/` (depth_037.json + report chart PNG/PDF/SVG) from builds 20261126-145556-31202e03 (failed: trace wiring bug, retained), 20261126-145621-f7441138 and 20261126-150100-d968aa8b (superseded), **20261126-150111-80100cb1** (latest). Poster v2 TA revision builds 20261126-150101-558e8248, 20261126-150112-c67c5108 (superseded), **20261126-150137-f91975fb** (latest). `bank.pt`/`traces/` remain Git-ignored local inputs; the analysis check recomputes from them where present.
- Latest after the SVG whitespace fix: depth analysis **20261126-150358-78135247**, poster v2 **20261126-150359-f2e84229**; 20261126-150111-80100cb1 and 20261126-150137-f91975fb superseded and retained.
- After the measurement fix: white poster **20261126-151056-8a2b16ee**, poster v2 **20261126-151058-948284bc** (latest; 20261126-150359-f2e84229 superseded and retained).
