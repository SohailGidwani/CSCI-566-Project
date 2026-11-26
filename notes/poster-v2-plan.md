# Poster v2 Implementation Plan

> Executed natively in this session (Sohail asked for the file to exist). Steps use checkbox syntax.

**Goal:** Build `poster/poster_v2.pdf`: a dark, question-first poster (page 1) plus two backup pages, with every number from run records.

**Architecture:** New module `scripts/build_poster_v2.py` reusing `scripts/build_poster.py` (`Layout`, `words`, `dig`, `overlaps`, `image`, `ink_left`) and `scripts.final_figures.Evidence`. `Layout` gains a theme (style colors, background, leading, italic) and a contrast guard; the white poster's output must not change. Wording in `poster/poster_v2_text.yaml`.

**Tech Stack:** Python 3.11+, Matplotlib (PdfPages), PyYAML, Pillow, pypdf.

**Spec:** [notes/poster-v2-design.md](poster-v2-design.md)

## Global Constraints

- Page 16 × 10 in (1152 × 720 pt); text ≥ 20 pt; assets at 100%; no text overflow or box overlap.
- Text contrast vs its background ≥ 4.5:1 (WCAG relative luminance).
- Every number from run metrics via placeholders; claims checked against recorded gates (034 pass, 037 fail, 037 halting head untrained, 035 full-depth fail, both 040 learning gates fail).
- `poster/poster.pdf` and its manifest stay byte-identical.
- No company logo, name or brand assets.

## Review Focus

- Light-theme poster unchanged after `Layout` gains a theme: rebuild and compare PDF/PNG hashes to the manifest (`build_poster --check`).
- Low-contrast color slipping in (e.g. gray caption on near-black): test that a failing pair raises.
- The dark chart drifting from Figure 01's values: test its (pointer, value) set equals Figure 01's rows in `poster/figures/evidence.csv`.
- Backup-page claims ("already correct after one loop", other two views 400/400): assert from 034 metrics.
- Wording edits that overflow: the build must fail rather than shrink type.

---

### Task 1: Theme and contrast guard in `Layout`

**Files:** Modify `scripts/build_poster.py`; Test `tests/test_build_poster.py`

**Interfaces:** Produces `contrast(fg: str, bg: str) -> float`; `Layout(fig, styles=STYLES, bg='#FFFFFF')`; `Layout.block(..., leading=1.22)`; style entries may carry `style='italic'`.

- [ ] Test `test_low_contrast_text_is_rejected`: `contrast('#FFFFFF','#000000')==21` (±0.01); `Layout(fig,bg='#1D1C1A').block` with a style colored `#3A3936` raises `ValueError('contrast')`.
- [ ] Run it; expect failure (no `contrast`).
- [ ] Implement; `block` checks each used style color (and `color`) against `self.bg`, minimum 4.5.
- [ ] Run poster tests; `python3 -m scripts.build_poster --check` must still PASS (builder hash changes → rebuild white poster and confirm PDF/PNG bytes identical to the previous manifest's output hashes).

### Task 2: v2 builder, three pages

**Files:** Create `scripts/build_poster_v2.py`, `poster/poster_v2_text.yaml`; Test `tests/test_build_poster_v2.py`

**Interfaces:** Consumes Task 1. Produces `build_v2(out_dir, e=None, root=ROOT) -> dict` (manifest), `check_v2(root=ROOT, out_dir=None)`, CLI `python3 -m scripts.build_poster_v2 [--check]` → `poster/poster_v2.pdf`, `poster/poster_v2_page{1,2,3}.png`, `poster/poster_v2_manifest.json`.

- [ ] Tests: real build gives 3 pages of 1152 × 720 pt; chart (pointer,value) set equals Figure 01 rows; min text ≥ 20; `r_orig` text '400'; unknown placeholder raises.
- [ ] Run; expect import failure.
- [ ] Implement page 1 (question, loops graphic, lede, "Did it?", answer, dark chart, caption, worked, end), page 2 (worked example + model sketch on white panels, task facts), page 3 (400/400 callout, views, one loop, caveats with 037 depth-one count).
- [ ] Run tests; build; inspect every page PNG; fix layout via the guards.

### Task 3: Records

- [ ] Full suite; all `--check`s; update poster-plan, status, README index, artifacts, daily log; commit/push only when Sohail asks.
