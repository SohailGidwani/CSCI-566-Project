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
