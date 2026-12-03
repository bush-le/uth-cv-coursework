# Design Spec: Publication-Grade Overhaul of Topic 11 LaTeX Report

- **Date**: 2026-12-03
- **Scope**: `report/report.tex`, `report/media/`, `scripts/build_report_figures.py`, `report/README.md`, `report/render_report.ipynb`
- **Constraints**: Unlimited page count; strictly grounded in live `src/`, `configs/`, `experiments/`, `data/`, and `docs/reports/` artifacts; zero unrelated modifications to `src/` or `configs/`.

## Key Fixes & Upgrades
1. **LaTeX Typography & Layout**:
   - Eliminate all `[H]` hard-float placements (use `[htbp]` + `\FloatBarrier` and tuned float fractions).
   - Fix `babel[vietnamese]` caption overrides inside `\addto\captionsvietnamese`.
   - Upgrade to `tcolorbox`, `tikz` (3 vector architecture/data-flow diagrams), `algorithm`/`algpseudocode` (3 formal pseudocode blocks), `siunitx`, `subcaption`, `listings`.
   - Preserve exact UTH Cover Page metadata and Group 4 table.
2. **Figures (`report/media/`)**:
   - Replace overlapping/contradictory PNG plots with reproducible **Vector PDF** plots and **JPEG q=92** photographic galleries via `scripts/build_report_figures.py`.
   - Enforce automated text bounding-box overlap detection (`assert_no_text_overlap`).
   - Reconcile all verified ground-truth numbers:
     - DINOv2 ViT-S/14 exact param count: `22.057.729` total (`20.280.576` frozen = `91,94%`; `1.777.153` trainable = `8,06%`).
     - AL Round 2 planned quota (`928 / 533 / 439`) vs realized raw (`897 / 540 / 463`).
     - FFHQ gender split: manifest `N=2.000` (`52,45% / 47,55%`) vs local disk `N=1.168` (`50,68% / 49,32%`).
     - Uncertainty windows: SD 1.5 AL `±0.10` vs RV5.1 6K OOD `±0.15`.
     - `TemperatureScaler` (`T=3,5048` R1, `T=2,4273` R2) scoped to Active Mining vs raw `T=1,0` inference.
     - Linear Laplacian Sharpness `Var(∇²I)*1000` (fixing old `log σ²` label).
     - Honest XAI interpretation noting ViT border/register token behavior (`Y=505`) alongside facial sensitivity.
3. **Technical Depth**:
   - ~20 formal mathematical equations cross-referenced via `\eqref`.
   - Deep forensic analysis (600-sample anatomical scan, CurationGate Type I/II error analysis, 29–36px smoothstep 36.8%–43.9% PSD loss, Universal 20.4K domain-gap spectral/compression analysis, eKYC FPR operating points, 519ms Streamlit latency profiling, 269-test breakdown, 25–30 academic citations).
