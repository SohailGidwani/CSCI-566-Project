# Midterm report: GitHub evidence

Collected November 16, 2026 for Sohail Haresh Gidwani. Repository: [SohailGidwani/CSCI-566-Project](https://github.com/SohailGidwani/CSCI-566-Project) (**private; verifier needs access**).

**Finding:** the November 5 commit contains the complete-content, nine-page midterm report. A GitHub push-triggered Actions record independently corroborates its remote availability on November 5. The current manuscript differs only by removal of “Review draft.” This evidence does not establish a Gradescope submission.

## Screenshots

These are genuine authenticated GitHub captures taken **now**, not historical screenshots. No cropping, annotations, compositing or pixel edits were applied. The capture tool delivered JPEG bytes; unchanged originals are retained in `originals/`. The requested PNG copies are lossless format conversions with **exactly identical decoded RGB pixels**; hashes and checks are in [verification.json](verification.json).

1. [01_github_commit_history.png](01_github_commit_history.png): project breadcrumb, November 5/November 4 commit headings, messages and SHAs. These are Git commit dates, not push timestamps. [History](https://github.com/SohailGidwani/CSCI-566-Project/commits/2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456/).
2. [02_github_commit_details.png](02_github_commit_details.png): full SHA in the address bar, commit message, parent and changed `report/midterm.pdf` / `report/midterm.tex`. GitHub’s ordinary “midterm” file filter makes these visible. The visible relative time is not an independent push date. [Commit](https://github.com/SohailGidwani/CSCI-566-Project/commit/2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456).
3. [03_github_historical_report.png](03_github_historical_report.png): GitHub’s rendering of the PDF at that exact SHA, including authors, abstract, results and figure. Its historical “Review draft” label is preserved. [Historical PDF](https://github.com/SohailGidwani/CSCI-566-Project/blob/2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456/report/midterm.pdf).

## Timeline — PST (UTC−08:00)

| Time | What the evidence establishes |
|---|---|
| **Nov 4, 2026, 5:53:17 PM** | Earliest report PDF in reachable Git history: `26f08cde143d74ba890ee1c869d65e4035a0fc03`, **Add midterm review report and reproducible figures**. Eight pages; all four required report components. Author and committer timestamps both `2026-11-04T17:53:17-08:00` (UTC: Nov 5, 01:53:17). These are user-supplied Git metadata. |
| **Nov 5, 2026, 12:34:41 AM** | `2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456`, **Refine midterm figures and solver follow-up plan**. Nine pages. Author and committer timestamps both `2026-11-05T00:34:41-08:00` (UTC: 08:34:41). |
| **Nov 5, 2026, 12:34 AM — minute precision** | Authenticated [GitHub Actions run #54 / ID 41995557785](https://github.com/SohailGidwani/CSCI-566-Project/actions/runs/41995557785) explicitly says **Triggered via push**, identifies SHA `2c3e781`, branch `main`, and **Success**. Its timestamp’s native accessibility title reads **Nov 5, 2026, 12:34 AM PST**. This GitHub-hosted event corroborates remote availability that day, independently of the Git author/committer dates. It does not establish the exact second of the earliest-ever push. |
| **Nov 15, 2026, 11:59 PM** | Extended deadline supplied by Sohail; not independently certified here. Older repository text still gives the original November 9 deadline. |
| **Nov 16, 2026** | Current banner-free working copy compared with the November 5 report. It is uncommitted in the examined checkout; `HEAD` remains `2c3e781`. No scientific content or numerical results were added in this edit. |

## Exact historical report and comparison

The [earliest commit](https://github.com/SohailGidwani/CSCI-566-Project/commit/26f08cde143d74ba890ee1c869d65e4035a0fc03) added the PDF, TeX, references, numeric exports and build/render scripts. November 5 changed layout/figures and elaborated the worked example and prospective plan; those two historical versions are not byte-identical. Both contain progress, literature review, initial results and updated plan.

The [November 5 TeX](https://github.com/SohailGidwani/CSCI-566-Project/blob/2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456/report/midterm.tex) equals the current source after removing the single string ` Review draft.`. Extracted PDF text also matches after that removal and whitespace normalization. All **254** numeric records and CSV/TeX numeric exports are byte-identical across November 4, November 5 and the current copy.

[historical_report_2026-11-05.pdf](historical_report_2026-11-05.pdf) is extracted byte-for-byte with `git show 2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456:report/midterm.pdf`, **not rebuilt**: 224,068 bytes; nine pages; Git blob `6a8050bc5f15c54a238ce77f4649b4adca8c6779`; SHA-256 `7eca0e5b5af6f72d316f65e3eb3bd4e0a0399011cc75154eb78a6015b0b586b4`. The current PDF has a different hash because its draft label was removed; do not claim byte identity.

## Verification and limits

Open the existing Actions run, confirm “Triggered via push” and the commit, and hover its relative time for the calendar timestamp. [github_actions_run_41995557785.txt](github_actions_run_41995557785.txt) is the unaltered native accessibility transcript, **not an API response or screenshot**. Command-line GitHub API access failed; authenticated Chrome succeeded. [local_git_evidence.txt](local_git_evidence.txt) and [verification.json](verification.json) retain read-only commands, timestamps and comparison results. SHA256SUMS.txt provides package integrity checks, not historical timestamp certification.

“Complete” means a populated midterm report containing the requested components; the historical review label does not establish collective author sign-off or completion of all proposed research. Exact first-push seconds, a Gradescope receipt and the deadline extension were not independently established. Existing files/history were untouched; no commit, push, visibility change, message or submission occurred. Only this evidence folder was created. Session: Sohail Haresh Gidwani, via Codex; existing team notes were left untouched as requested.

## Suggested email paragraph

Professor Zhao, I apologize for missing the November 15, 11:59 PM Pacific Gradescope deadline. I have attached evidence of the report already in our private GitHub repository: commit `2c3e781d4fa0e6f5fc6c79842e99ee569d9f6456` contains the nine-page report, and GitHub Actions records a push-triggered run for that exact commit on November 5 at 12:34 AM PST. The current manuscript differs only by removal of the “Review draft” label; its content and numerical results are otherwise unchanged. I can provide repository access for verification. I understand this does not replace the missed Gradescope submission, and I would be grateful if you would consider allowing a late submission.

Final integrity check: 608 pre-existing tracked/untracked files, HEAD, refs and pre-existing working changes match the start-of-investigation baseline. Only submission_evidence/ was added.
