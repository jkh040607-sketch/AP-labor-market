#!/usr/bin/env python3
"""Master Runner for All Course Paper Extensions (Route A: E1 + E2 + E4) on Schmidt (2025, JFE).

Usage:
    /opt/anaconda3/bin/python extensions/run_all_extensions.py
    /opt/anaconda3/bin/python extensions/run_all_extensions.py --skip-download
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all extensions for Schmidt (2025, JFE) Course Paper.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing cached CSVs in extensions/data/ without re-downloading from FRED/French.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()

    if not args.skip_download or not (THIS_DIR / "data" / "extended_monthly_panel.csv").exists():
        import build_extension_dataset
        print("\n" + "=" * 72)
        print("Step 0: Downloading & Harmonizing Public Datasets (1926–2026)")
        print("=" * 72)
        build_extension_dataset.main()

    import ext1_timeseries_oos_covid
    import ext2_cross_section_pricing
    import ext3_structural_counterfactuals

    for label, mod in [
        ("Extension E1 (2013–2026 Update, Permanent vs. Temporary Mechanism & OOS Allocation)", ext1_timeseries_oos_covid),
        ("Extension E2 (Cross-Sectional Industry/Factor Predictability & Fama-MacBeth Pricing)", ext2_cross_section_pricing),
        ("Extension E4 (Structural Model Counterfactuals: Fiscal UI Buffering vs. AI Displacement)", ext3_structural_counterfactuals),
    ]:
        print("\n" + "=" * 72)
        print(f"Running {label}")
        print("=" * 72)
        ts = time.perf_counter()
        mod.main()
        print(f"--> Finished {label} in {time.perf_counter() - ts:.2f}s")

    print(f"\nAll Extension suites completed in {time.perf_counter() - t0:.2f}s total.")


if __name__ == "__main__":
    main()
