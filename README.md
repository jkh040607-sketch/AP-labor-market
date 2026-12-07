# Asset Pricing & Labor Market Event Risk (Course Paper Project)

Replication and extensions of:
> **Schmidt, L. D. W. (2025).** *Climbing and falling off the ladder: Asset pricing implications of labor market event risk.* **Journal of Financial Economics**, 172, 104131.

---

## Repository Structure

- [`python_replication/`](./python_replication/) — **100% Pure-Python + Numba Replication Pipeline** (replaces MATLAB + Stata; runs all 5 stages end-to-end in ~53 seconds and matches all 14 official reference `.tex` tables with **0-byte diff**).
  - [`python_replication/run_all.py`](./python_replication/run_all.py) — One-click full pipeline runner and automated byte-level verifier.
  - [`python_replication/Results/`](./python_replication/Results/) — All 17 generated LaTeX tables (`table1.tex`–`table5.tex`, `tableA1.tex`–`tableA11.tex`) and 11 vector PDF figures (`figure1`–`figure6`, `figureA1`–`figureA3`).
  - [`python_replication/README.md`](./python_replication/README.md) — Detailed module-to-table mapping and usage instructions.
- [`original_package/replication_package/`](./original_package/replication_package/) — Official Mendeley Data replication package (`DOI: 10.17632/4kwh3zzrrz.2`, CC BY 4.0) preserved read-only as source data and verification ground truth.
- [`Readme.pdf`](./Readme.pdf) — Official replication documentation by Lawrence D. W. Schmidt.

## Quick Start

```bash
python python_replication/run_all.py
```
