# Methodological Critique of the December 2026 *Ad Crucem News* / Clintel Audit of MBH98 and MBH99

An independent technical comment and code-level re-audit of Tim Wood's December 2026 *Ad Crucem News* / Clintel essay (*"Auditing the Infamous Climate Change Temperature Hockey Stick"*) and its accompanying technical archive (`MBH-hockey-stick-audit.zip`), verified directly against the Penn State Data Commons MBH98/MBH99 archives, NOAA/NCEI metadata, and Wahl & Ammann (2007).

## Contents

- `main.pdf` — Compiled 15-page paper (Abstract, Introduction, Materials & Protocol, Primary-Source Misreadings, Statistical/Methodological/Code Defects, Discussion, References, and Supplementary Appendices A–C).
- `main.tex` & `references.bib` — LaTeX source and BibTeX bibliography.
- `figures/` — Vector PDF figures (`fig1_mc_controls.pdf`, `fig2_weights_and_steps.pdf`, `fig3_verif_and_local.pdf`).
- `generate_figures.py` — Reproducible verification script (vectorized $N=1{,}000$ Monte Carlo controls, exact AD 1400 calibration weights, AD 1400–1600 stepwise exclusions, Step 1820 regional skill partitioning, and local-temperature bug fixes).
- `audit_verification_metrics.json` — Precomputed numerical outputs backing all tables and figures.

## Recompiling the PDF

```bash
tectonic -X compile main.tex
```

(Or compile with `xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex`.)
