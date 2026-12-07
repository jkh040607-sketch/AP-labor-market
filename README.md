# Asset Pricing & Labor Market Event Risk (Course Paper & Presentation)

**Authors:** Kaihong Ji (季楷泓), Jiake Liu (刘佳科), and Ze Lan (蓝泽)

Pure-Python replication, unified *Scarring Channel* empirical extensions (`1967–2026`), cross-sectional equity pricing tests, structural general-equilibrium counterfactuals, compiled English Course Paper, and Presentation Slides based on:
> **Schmidt, L. D. W. (2025).** *Climbing and falling off the ladder: Asset pricing implications of labor market event risk.* **Journal of Financial Economics**, 172, 104131.

---

## Repository Structure

- [`course_paper/`](./course_paper/) — **Final 16-Page English Course Paper & 30-Slide Presentation Decks (30-Min Talk + 15-Min Q&A)**
  - [`course_paper/Schmidt2025_Course_Paper.pdf`](./course_paper/Schmidt2025_Course_Paper.pdf) & [`Schmidt2025_Course_Paper.tex`](./course_paper/Schmidt2025_Course_Paper.tex) — 16-page English paper (*"Not All Job Losses Fall Off the Ladder: Human-Capital Scarring, Cross-Sectional Vulnerability, and Social Insurance in Labor-Based Asset Pricing"*).
  - [`course_paper/Schmidt2025_Presentation_Slides.pdf`](./course_paper/Schmidt2025_Presentation_Slides.pdf) & [`Schmidt2025_Presentation_Slides.tex`](./course_paper/Schmidt2025_Presentation_Slides.tex) — 30-slide (24 Main Slides + 6 Q&A Appendix Backup Slides `A1–A6`) 16:9 Widescreen LaTeX Beamer seminar presentation PDF (paced for 30-minute talk: 10 min each for Kaihong Ji, Jiake Liu, and Ze Lan + 15-minute Q&A).
  - [`course_paper/Schmidt2025_Presentation.pptx`](./course_paper/Schmidt2025_Presentation.pptx) & [`build_pptx.py`](./course_paper/build_pptx.py) — Native editable 30-slide PowerPoint `.pptx` deck (24 Main + 6 Backup) with minute-by-minute Presenter View Speaker Notes on every slide.
  - [`course_paper/Presentation_30min_Script_and_15min_QA_Guide.md`](./course_paper/Presentation_30min_Script_and_15min_QA_Guide.md) — Complete minute-by-minute 30-minute English speaking script + 15-minute Q&A defense playbook (10 anticipated professor/seminar questions mapped to Backup Slides `A1–A6`).
- [`extensions/`](./extensions/) — **Route A Extensions Suite (1967–2026 Empirical, Cross-Sectional & Structural Closed Loop)**
  - [`extensions/build_extension_dataset.py`](./extensions/build_extension_dataset.py) — Automated public data fetcher & splicer (FRED `IC4WSA`, `CE16OV`, CPS Permanent vs. Temporary Job Loss `LNS13026638`/`LNS13026637`, JOLTS `JTSLDR`/`JTSQUR`, Ken French Factors & 17/30 Industry / 25 Size×BM / Beta Portfolios, and updated Welch-Goyal predictors through 2025–2026; overlap correlation with Schmidt's 1967–2013 series = `0.999960`).
  - [`extensions/ext1_timeseries_oos_covid.py`](./extensions/ext1_timeseries_oos_covid.py) — **Extension I**: Post-sample update (`2013–2026`), secular UI drift & April 2020 COVID-19 leverage diagnostics (`+27.3σ`), CPS Permanent vs. Temporary separation & JOLTS Quits horse races, and expanding-window out-of-sample predictability ($R^2_{OS}$) & mean-variance asset allocation ($\Delta\text{CER}$).
  - [`extensions/ext2_cross_section_pricing.py`](./extensions/ext2_cross_section_pricing.py) — **Extension II**: Heterogeneous predictability across Size×B/M, Market Beta, and Industries, plus two-pass Fama-MacBeth regressions with Shanken (1992) EIV corrections and Lewellen-Nagel-Shanken (2010) nested cross-section diagnostics.
  - [`extensions/ext3_structural_counterfactuals.py`](./extensions/ext3_structural_counterfactuals.py) — **Extension III**: General-equilibrium Chebyshev projection counterfactuals (`50,000` parallel Numba simulations per economy) quantifying CARES-style fiscal UI tail buffering ($|\mu_b|$) vs. acyclical turnover ($\lambda_0$) and countercyclical technological/AI displacement ($|\lambda_1|$).
  - [`extensions/run_all_extensions.py`](./extensions/run_all_extensions.py) — One-click runner for all extensions.
- [`python_replication/`](./python_replication/) — **100% Pure-Python + Numba Full Paper Replication** (replaces MATLAB + Stata; runs all 5 stages end-to-end in ~53 seconds vs. ~92 minutes on a 42-CPU MATLAB server, matching all 14 official reference `.tex` tables with **0-byte diff**).
  - [`python_replication/run_all.py`](./python_replication/run_all.py) — One-click full replication runner and automated byte-level verifier.
- [`original_package/replication_package/`](./original_package/replication_package/) — Official Mendeley Data replication package (`DOI: 10.17632/4kwh3zzrrz.2`, CC BY 4.0) preserved read-only as source data and verification ground truth.

---

## Quick Start

```bash
# 1. Run and verify full pure-Python replication of Schmidt (2025) (~53s)
/opt/anaconda3/bin/python python_replication/run_all.py

# 2. Run all three Extensions (1967–2026 empirical, cross-section, and structural counterfactuals)
/opt/anaconda3/bin/python extensions/run_all_extensions.py --skip-download

# 3. Compile English Course Paper PDF
cd course_paper && pdflatex Schmidt2025_Course_Paper.tex && pdflatex Schmidt2025_Course_Paper.tex
```
