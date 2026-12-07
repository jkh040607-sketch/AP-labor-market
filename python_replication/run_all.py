#!/usr/bin/env python3
"""Master Pure-Python Replication Runner & Verifier for:
Schmidt, L. D. W. (2025). "Climbing and falling off the ladder: Asset pricing
implications of labor market event risk." Journal of Financial Economics, 172, 104131.

Usage:
    /opt/anaconda3/bin/python python_replication/run_all.py
    /opt/anaconda3/bin/python python_replication/run_all.py --num-sims 5000   # fast test
    /opt/anaconda3/bin/python python_replication/run_all.py --verify-only
"""

from __future__ import annotations

import argparse
import difflib
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

REF_RESULTS_DIR = THIS_DIR.parent / "original_package" / "replication_package" / "Results"
OUT_RESULTS_DIR = THIS_DIR / "Results"

EXPECTED_TEX_FILES = [
    "table1.tex",
    "table2.tex",
    "table3.tex",
    "table4.tex",
    "table5.tex",
    "tableA1.tex",
    "tableA2.tex",
    "tableA4.tex",
    "tableA5.tex",
    "tableA6.tex",
    "tableA7.tex",
    "tableA8.tex",
    "tableA9.tex",
    "tableA10panelA.tex",
    "tableA10panelB.tex",
    "tableA10panelC.tex",
    "tableA11.tex",
]

EXPECTED_PDF_FILES = [
    "figure1panelA.pdf",
    "figure1panelB.pdf",
    "figure1panelC.pdf",
    "figure2.pdf",
    "figure3.pdf",
    "figure4.pdf",
    "figure5.pdf",
    "figure6.pdf",
    "figureA1.pdf",
    "figureA2.pdf",
    "figureA3.pdf",
]


def verify_outputs() -> bool:
    print("\n" + "=" * 72)
    print("Verifying Generated Tables & Figures vs. Official Reference Package")
    print("=" * 72)

    all_ok = True
    matched_ref = 0
    total_ref = 0

    for tex_name in EXPECTED_TEX_FILES:
        out_path = OUT_RESULTS_DIR / tex_name
        ref_path = REF_RESULTS_DIR / tex_name
        if not out_path.exists() or out_path.stat().st_size == 0:
            print(f"  [MISSING] {tex_name}")
            all_ok = False
            continue

        if ref_path.exists():
            total_ref += 1
            out_txt = out_path.read_text(encoding="utf-8").splitlines()
            ref_txt = ref_path.read_text(encoding="utf-8").splitlines()
            if out_txt == ref_txt:
                matched_ref += 1
                print(f"  [EXACT MATCH] {tex_name:<20} (0-byte diff vs. author reference)")
            else:
                all_ok = False
                diff = list(difflib.unified_diff(ref_txt, out_txt, fromfile="ref", tofile="py", lineterm=""))
                print(f"  [DIFF]        {tex_name:<20} ({len(diff)} diff lines)")
                for line in diff[:12]:
                    print("      " + line)
        else:
            print(f"  [GENERATED]   {tex_name:<20} ({out_path.stat().st_size} bytes; projection simulation output)")

    print("-" * 72)
    for pdf_name in EXPECTED_PDF_FILES:
        out_path = OUT_RESULTS_DIR / pdf_name
        if not out_path.exists() or out_path.stat().st_size == 0:
            print(f"  [MISSING] {pdf_name}")
            all_ok = False
        else:
            print(f"  [GENERATED]   {pdf_name:<20} ({out_path.stat().st_size:,} bytes)")

    print("-" * 72)
    print(
        f"Summary: {matched_ref}/{total_ref} author reference .tex tables matched byte-for-byte; "
        f"{len(EXPECTED_TEX_FILES)} tables & {len(EXPECTED_PDF_FILES)} figures checked."
    )
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full pure-Python replication of Schmidt (2025, JFE).")
    parser.add_argument(
        "--num-sims",
        type=int,
        default=50000,
        help="Monte Carlo simulations per setup in Part 3C (default: 50000 = 400,000 total).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing outputs in python_replication/Results/ without re-running.",
    )
    args = parser.parse_args()

    if not args.verify_only:
        t0 = time.perf_counter()

        import part1_skewness_moments
        import part2_empirical_stata
        import part3a_emp_graphs_irf
        import part3b_idrisk_calib
        import part3c_projection_model

        steps = [
            ("Step 1 (a_matlab_pt1.m -> Figure 1, Tables A4-A5)", part1_skewness_moments.main),
            ("Step 2 (b_stata.do -> Tables 5, A6, A9, A10)", part2_empirical_stata.main),
            ("Step 3A (misc/*.m -> Figures 2, 5, 6, A1)", part3a_emp_graphs_irf.main),
            ("Step 3B (idio_and_perma_risk_dist.m -> Figures 3-4, Tables 1,3,A1,A2,A7,A8)", part3b_idrisk_calib.main),
            (
                f"Step 3C (run_solution.m -> Figures A2-A3, Tables 2,4,A11; sims={args.num_sims})",
                lambda: part3c_projection_model.run_projection_model(
                    num_sims=args.num_sims, seed=2025, verbose=True
                ),
            ),
        ]

        for label, fn in steps:
            print("\n" + "=" * 72)
            print(f"Running {label}")
            print("=" * 72)
            ts = time.perf_counter()
            fn()
            print(f"--> Finished {label} in {time.perf_counter() - ts:.2f}s")

        print(f"\nAll 5 replication stages completed in {time.perf_counter() - t0:.2f}s total.")

    ok = verify_outputs()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
