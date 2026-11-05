# Midterm progress report

[Read the PDF](midterm.pdf) · [Read the HTML](midterm.html) · [Editable TeX](midterm.tex) · [References](references.bib)

This is the November 5, 2026 **review draft** for Sohail Haresh Gidwani, Manaswi Kalyan, Aditya Raj Vepamaninti and Tyler Davis. It covers progress, literature, initial results and the remaining plan, including both TA comments. The two-column format follows the team's pre-proposal: compact centered title/authors, Times-style black text, a plain abstract and numbered sections. Color is reserved for data distinctions in plots. Author review is still required before submission; the preproposal's two-page limit is not a midterm rule.

## Rebuild and check

From the repository root, with the existing project Python environment:

```sh
python3 -m report.build
python3 -m report.check
```

The build uses Python 3.10+, Matplotlib, Pandoc, WeasyPrint and Poppler (`pdftoppm`, `pdfinfo`, `pdftotext`). It reads existing metric JSONs, exports twelve vector/PNG figures (including six standalone panels and one explicitly illustrative schematic) and local SVG equations, resolves the bibliography, renders the PDF and page previews, and creates an additive run record. **It never loads a checkpoint, generates benchmark puzzles or runs a model.** The hand-specified worked example is checked symbolically against the frozen tables and is separate from measured results.

The current Mac build uses WeasyPrint 67.0 and tinycss2 1.5.1. Its base environment has an incompatible older tinycss2, so the renderer reads the compatible package from the existing Conda cache in its own process. It does not install or replace packages in the training environment. If that cache is unavailable, provide the versions in [requirements.txt](requirements.txt) in a separate report environment. Pandoc and Poppler are system tools. TeX compilation is not required: the partial local TeX cache lacks fonts; Pandoc plus SVG math preserves the editable TeX source without downloading fonts.

## Evidence and outputs

| File | Purpose |
|---|---|
| [source_manifest.json](source_manifest.json) | Exact input-file hashes, source run IDs and report-source hashes. |
| [evidence.csv](evidence.csv) / [values.json](values.json) | Full-precision copied values, source JSON pointers, display scaling/rounding and the explicitly derived budget estimate. |
| [values.tex](values.tex) | Generated numeric macros used by the manuscript. |
| [build_record.json](build_record.json) | Latest successful build run ID, command and PDF hash. |
| [render_environment.json](render_environment.json) | Renderer/dependency versions, equation sources and local-only asset policy. |
| [test_verification.json](test_verification.json) | Sohail-supplied normal-Terminal suite result: 87 passed, zero skips, 40.402 s, including the MPS smoke. Implementation verification, separate from scientific runs. |
| [figures/](figures/) | Twelve matching PDF/SVG/PNG exports: six standalone panels, three retained composites, architecture, audit and a worked schematic. |
| [illustrative_example.json](illustrative_example.json) | Hand-specified example and table-derived labels; explicitly not a benchmark sample or experiment result. |
| [solver_followup_proposal.json](solver_followup_proposal.json) | Proposed serialization diagnostic and prospective thresholds; not implemented, calibrated, queued or run. |
| [architecture.mmd](architecture.mmd) | Editable Mermaid equivalent of the vector dataflow/model schematic. |
| `.build/preview/` | Ignored page PNGs for visual review; generated on each build. |

The architecture's paper vector is rendered locally by Matplotlib; no Mermaid CLI is required. Figure CSV data and the editable schematic are retained. PDF equations use vector outlines; their original notation and accessible alternatives remain in the TeX/HTML. Automated source checks do not establish scientific, accessibility or grading certification.

## Scope that must survive edits

- Core pilots: train/ID depths 1–4; descriptive proxy depths 5–6 are distinct from sealed OOD 7–12. Depth-one retrieval/binding experiments are separate diagnostics.
- Keep selected/final checkpoints, cap 8/16, whole pools and 64-case probe subsets distinct. Selection uses ID CE; a minibatch loss is not whole-pool accuracy.
- Audit intervals quantify held-out graph-family uncertainty, not variability across neural training seeds. Neural pilots use one seed.
- Non-halting learning remains unresolved. Confidence/learned stopping, halting-penalty calibration and external benchmark results are not completed work.
- Calibrated throughput on repeated preloaded batches is not end-to-end puzzle throughput or an early-exit speedup. Process RSS is not accelerator peak memory.
- Never rewrite historical `runs/` or frozen Drive bundles when editing the report. Rebuild into `report/`; the logger creates a new report-build record, including failures.

## Figure placement

The PDF has six main pages, one reference page and two technical appendix pages. It uses standalone vectors at column width; the operator curves remain adjacent with identical scales.

| Panels | PDF placement |
|---|---|
| [Worked puzzle](figures/puzzle_example.svg) | Figure 1; explicitly illustrative. |
| [S3 loops](figures/forced_s3.svg) / [Latin loops](figures/forced_latin.svg) | Figure 4(a)/(b), adjacent with matching axes. |
| [Target accuracy](figures/binding_accuracy.svg) / [Prediction agreement](figures/binding_agreement.svg) | Figures 5/6, beside their separate explanations. |
| [Local loss](figures/learning_loss.svg) / [Local accuracy](figures/learning_accuracy.svg) | Figure 7 in main text / Figure S1 in appendix. |

The three composite plots remain available for the project README. All 254 pre-existing numeric records retain their original values, pointers and display formats. Proposed 90% acceptance rules belong to the future protocol; they are not performance measurements or authorization to train a halting head.
