"""Part 3c: Heterogeneous-Agent Incomplete-Markets Asset Pricing Projection Solution & Simulation.

Pure-Python replication of `projection_solution/run_solution.m` from:
Lawrence D. W. Schmidt (2025, JFE), "Climbing and Falling Off the Ladder:
Asset Pricing Implications of Labor Market Event Risk".

Generates:
- `Results/table2.tex`
- `Results/table4.tex`
- `Results/tableA11.tex`
- `Results/figureA2.pdf`
- `Results/figureA3.pdf`
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from utils.texify import texify
from projection.nwspgr import nwspgr
from projection.setup_grid import setup_grid
from projection.solver import solve_for_valuation_ratios
from projection.simulation import run_simulation


def verify_quadrature_moments() -> dict[str, Any]:
    """Verify 4D level-5 Smolyak Gauss-Hermite ('GQN') quadrature weights and moments up to order 9."""
    nodes, weights = nwspgr("GQN", 4, 5)
    weight_sum = float(np.sum(weights))

    def normal_1d_moment(p: int) -> float:
        if p % 2 == 1:
            return 0.0
        if p == 0:
            return 1.0
        # (p - 1)!!
        val = 1
        for m in range(1, p, 2):
            val *= m
        return float(val)

    max_moment_err = 0.0
    for a0 in range(10):
        for a1 in range(10 - a0):
            for a2 in range(10 - a0 - a1):
                for a3 in range(10 - a0 - a1 - a2):
                    monomial = (
                        (nodes[:, 0] ** a0)
                        * (nodes[:, 1] ** a1)
                        * (nodes[:, 2] ** a2)
                        * (nodes[:, 3] ** a3)
                    )
                    quad_val = float(weights @ monomial)
                    exact_val = (
                        normal_1d_moment(a0)
                        * normal_1d_moment(a1)
                        * normal_1d_moment(a2)
                        * normal_1d_moment(a3)
                    )
                    err = abs(quad_val - exact_val)
                    if err > max_moment_err:
                        max_moment_err = err

    return {
        "num_nodes": int(nodes.shape[0]),
        "weight_sum": weight_sum,
        "weight_sum_err": abs(weight_sum - 1.0),
        "max_moment_err_deg9": max_moment_err,
    }


def _build_init_grid_options(
    representative_agent: int, simulation_case: int
) -> dict[str, Any]:
    """Build parameter dictionary matching `run_solution.m` lines 57-138."""
    opts: dict[str, Any] = {}

    if representative_agent == 0:
        opts["delta"] = 0.9745
    elif representative_agent == 1 and simulation_case <= 2:
        opts["delta"] = 0.996
    else:
        opts["delta"] = 0.992

    opts["gamma"] = 11
    opts["psi"] = 2

    opts["mu_c"] = 0.02 / 4.0
    opts["mu_d"] = 0.0075 / 4.0

    if simulation_case == 4:
        opts["phi_c"] = 0.0
        opts["phi_d"] = 0.025
    else:
        opts["phi_c"] = 0.000366
        opts["phi_d"] = 0.025

    opts["rho_x"] = 0.8847
    opts["rho_sigma"] = 0.9446

    opts["mu_b_bar"] = -0.18
    opts["mu_b_slope_x"] = 0.0
    opts["mu_b_slope_cgth"] = 0.0

    opts["sigma_b_bar"] = 0.115
    opts["sigma_b_slope_x"] = 0.0
    opts["sigma_b_slope_cgth"] = 0.0

    if representative_agent == 0:
        opts["lambda_0"] = 0.0065
        opts["lambda_1"] = -0.0026
        opts["lambda_slope_cgth"] = 0.0
    else:
        opts["lambda_0"] = 0.0
        opts["lambda_1"] = 0.0
        opts["lambda_slope_cgth"] = 0.0

    opts["varphi_c"] = 0.0125
    opts["varphi_d"] = 0.045
    opts["varphi_x"] = math.sqrt(1.0 - opts["rho_x"] ** 2)
    opts["varphi_sigma"] = 0.1674

    if simulation_case == 2:
        opts["pi_c"] = 2.5
        opts["pi_x"] = 0.0
        opts["pi_sigma"] = 0.0
    else:
        opts["pi_c"] = 2.5
        opts["pi_x"] = 0.04
        opts["pi_sigma"] = -0.0896

    opts["chi"] = -0.66

    opts["x_grid_min"] = -4.0
    opts["x_grid_max"] = 4.0
    opts["sigma_grid_min"] = 0.0
    opts["sigma_grid_max"] = 3.0
    opts["approx_pol_degree"] = 4
    opts["num_grid_points"] = 31

    opts["diag_mode"] = False
    opts["nonnegative_lambda"] = False
    opts["simulation_case"] = simulation_case
    opts["representative_agent"] = representative_agent
    opts["bspline"] = False

    return opts


def run_projection_model(
    num_sims: int = 50000,
    seed: int = 2025,
    results_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 8 model configurations, projection solutions, simulations, tables, and figures."""
    t_total_start = time.perf_counter()
    out_dir = Path(results_dir) if results_dir is not None else (THIS_DIR / "Results")
    out_dir.mkdir(parents=True, exist_ok=True)

    quad_check = verify_quadrature_moments()
    if verbose:
        print(
            f"[Projection] 4D Smolyak GQN(k=5): {quad_check['num_nodes']} nodes, "
            f"sum(w)={quad_check['weight_sum']:.16f}, "
            f"max deg<=9 moment error={quad_check['max_moment_err_deg9']:.3e}"
        )

    dn1 = {0: "incomplete_market", 1: "representative_agent"}
    dn2 = {1: "baseline", 2: "no_covariance", 3: "less_cf_vol", 4: "iid_cons"}

    rng = np.random.default_rng(seed)
    all_sim_tables: dict[str, dict[str, list[list[str]]]] = {}
    table4_cols: dict[str, list[list[str]]] = {
        "incomplete_market": [],
        "representative_agent": [],
    }
    estimate_cols: list[list[str]] = []

    table2: list[list[str]] | None = None
    tableA11: list[list[str]] | None = None
    figureA2: Path | None = None
    figureA3: Path | None = None

    config_diagnostics: dict[str, dict[str, Any]] = {}
    t_solve_total = 0.0
    t_sim_total = 0.0

    for representative_agent in (0, 1):
        mkt_key = dn1[representative_agent]
        all_sim_tables[mkt_key] = {}

        for simulation_case in (1, 2, 3, 4):
            case_key = dn2[simulation_case]
            cfg_label = f"{mkt_key}/{case_key}"

            t0 = time.perf_counter()
            init_opts = _build_init_grid_options(representative_agent, simulation_case)
            grid_opts = setup_grid(init_opts, results_dir=out_dir)
            if "table2" in grid_opts:
                table2 = grid_opts["table2"]

            grid_opts["diag_plots"] = True
            grid_opts["diag_mode"] = True
            verify_jac = representative_agent == 0 and simulation_case == 1

            (
                _log_vc,
                _log_pd_r_vc,
                _log_pd_rf_vc,
                _level_r_vc,
                _level_rf_vc,
                fig_a2_tmp,
                fig_a3_tmp,
                grid_opts_with_coeffs,
            ) = solve_for_valuation_ratios(
                grid_opts,
                results_dir=out_dir,
                verify_jacobians=verify_jac,
            )
            dt_solve = time.perf_counter() - t0
            t_solve_total += dt_solve

            t1 = time.perf_counter()
            grid_opts_with_coeffs["representative_agent"] = representative_agent
            sim_table, sim_diag = run_simulation(
                grid_opts_with_coeffs,
                num_sims=num_sims,
                rng=rng,
                return_diagnostics=True,
            )  # type: ignore[misc]
            dt_sim = time.perf_counter() - t1
            t_sim_total += dt_sim

            all_sim_tables[mkt_key][case_key] = sim_table
            diag_entry = dict(grid_opts_with_coeffs["diagnostics"])
            diag_entry["solve_sec"] = dt_solve
            diag_entry["sim_sec"] = dt_sim
            diag_entry["max_vc_wc_sim_median_diff"] = sim_diag["max_vc_wc_median_diff"]
            config_diagnostics[cfg_label] = diag_entry

            if verbose:
                ep_med = sim_table[1][2]
                rm_std = sim_table[2][2]
                rf_med = sim_table[3][2]
                print(
                    f"[Projection] {cfg_label:<36s} | solve={dt_solve:5.2f}s, sim({num_sims})={dt_sim:5.2f}s | "
                    f"E[Rm-Rf]={ep_med:>5s}%, std(Rm)={rm_std:>5s}%, E[Rf]={rf_med:>5s}% | "
                    f"max|pd_vc-pd_wc|={diag_entry['max_diff_log_pd_r']:.2e}"
                )

            if simulation_case == 1 and representative_agent == 0:
                texify(out_dir / "tableA11.tex", sim_table)
                tableA11 = sim_table
                figureA2 = fig_a2_tmp
                figureA3 = fig_a3_tmp

            # Extract column 3 (0-based index 2: 'Median') for Table 4
            col_vals = [row[2] for row in sim_table]
            col_vals[0] = case_key
            table4_cols[mkt_key].append(col_vals)
            estimate_cols = [[row[0], row[1]] for row in sim_table]

    # Assemble Table 4 matching `run_solution.m` lines 180-223
    inc_matrix = list(map(list, zip(*table4_cols["incomplete_market"])))  # 15 x 4
    ra_matrix = list(map(list, zip(*table4_cols["representative_agent"])))  # 15 x 4

    table4_final: list[list[str]] = []
    # Header row
    table4_final.append(["Moment", "Estimate", "Markets", *inc_matrix[0]])

    # Rows 2..8 (0-based 1..7): Asset pricing moments (interleaved Inc & RA)
    for r_idx in range(1, 8):
        table4_final.append([*estimate_cols[r_idx], "Inc", *inc_matrix[r_idx]])
        table4_final.append(["", "", "RA", *ra_matrix[r_idx]])

    # Rows 9..15 (0-based 8..14): Macro cash-flow moments ('Both', from incomplete_market)
    for r_idx in range(8, 15):
        table4_final.append([*estimate_cols[r_idx], "Both", *inc_matrix[r_idx]])

    texify(out_dir / "table4.tex", table4_final)

    total_sec = time.perf_counter() - t_total_start
    if verbose:
        print(
            f"[Projection] Done in {total_sec:.2f}s "
            f"(total solve={t_solve_total:.2f}s, total sim={t_sim_total:.2f}s)."
        )

    return {
        "table2": table2,
        "table4": table4_final,
        "tableA11": tableA11,
        "figureA2": figureA2,
        "figureA3": figureA3,
        "all_simulations": all_sim_tables,
        "quadrature_check": quad_check,
        "diagnostics": config_diagnostics,
        "runtimes": {
            "total_sec": total_sec,
            "solve_sec": t_solve_total,
            "sim_sec": t_sim_total,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Schmidt (2025, JFE) heterogeneous-agent projection solution & simulation."
    )
    parser.add_argument(
        "--num-sims",
        type=int,
        default=50000,
        help="Number of Monte Carlo simulations per configuration (default: 50000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2025,
        help="Master random seed (default: 2025).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Output Results directory (default: python_replication/Results).",
    )
    args = parser.parse_args()
    run_projection_model(
        num_sims=args.num_sims,
        seed=args.seed,
        results_dir=args.results_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
