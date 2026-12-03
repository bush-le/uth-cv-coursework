# Implementation Plan: Topic 11 LaTeX Report Publication Overhaul

## Batch 1: Spec, Plan & Asset Preservation
- [x] Create design spec at `docs/specs/2026-12-03-latex-report-publication-overhaul.md`
- [x] Preserve unique `report/media/` assets (`fig41`, `fig46`, `fig47`, `fig48`, `uth_logo.png`) in scratch before regeneration

## Batch 2: Reproducible Figure Generator (`scripts/build_report_figures.py`)
- [x] Implement `scripts/build_report_figures.py` reading live data from `coursework_metrics.py`, `experiments/`, and `data/`
- [x] Generate all 36 figures (`fig01`–`fig36`: Vector PDFs for plots, JPEG q=92 for photographic galleries/UI) with `assert_no_text_overlap`
- [x] Visually inspect all newly generated figures to confirm 0 overlapping text and 0 data errors

## Batch 3: Publication-Grade `report/report.tex`
- [x] Rewrite `report/report.tex` with `tcolorbox`, `tikz` (3 diagrams), `algpseudocode` (3 algorithms), ~20 equations, 13 chapters + 4 appendices, 26 citations
- [x] Update `report/README.md` and `report/render_report.ipynb` (cleaning `.loa` too)

## Batch 4: XeLaTeX 3-Pass Compilation, Full-Page Visual Audit & Verification
- [x] Compile 3 passes with `xelatex` and verify 0 errors, 0 undefined refs/cites, minimal Overfull hbox
- [x] Render all PDF pages to PNG contact sheets and visually inspect every sheet
- [x] Clean auxiliary files, check `pdfinfo`, and run `make test-smoke`
