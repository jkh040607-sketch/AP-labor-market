"""Extension Module E4: Structural Incomplete-Markets Asset Pricing Counterfactuals.

Connects the empirical findings on fiscal tail-risk buffering (2020 CARES Act UI
supplements) and countercyclical high-skill displacement risk (post-2022 tech/AI
layoffs) back to the heterogeneous-agent incomplete-markets projection model of:
Lawrence D. W. Schmidt (2025, JFE), "Climbing and Falling Off the Ladder:
Asset Pricing Implications of Labor Market Event Risk".

Reuses the verified 2D Chebyshev collocation + 4D level-5 Smolyak Gauss-Hermite
solver (solving both VC and WC recursions to verify theoretical equivalence) and
parallel Numba 50,000-history Monte Carlo engine (`seed = 2025` common random
numbers across all specifications) from `python_replication/projection/`.

Outputs:
- `extensions/results/table_ext4_counterfactuals.tex`
- `extensions/results/ext4_counterfactuals_summary.csv`
- `extensions/results/fig_ext4_safety_net_vs_ai.pdf`
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
PY_REP_DIR = REPO_ROOT / "python_replication"
RESULTS_DIR = THIS_DIR / "results"

if str(PY_REP_DIR) not in sys.path:
    sys.path.insert(0, str(PY_REP_DIR))

from projection.model_funcs import FROM_QUARTERLY_TO_ANNUAL_PERCENT  # noqa: E402
from projection.setup_grid import setup_grid  # noqa: E402
from projection.simulation import (  # noqa: E402
    _cheb_1d_into,
    _cholesky_4x4_mul,
    _mean_std_acf1,
    _pearson_corr,
    run_simulation,
)
from projection.solver import solve_for_valuation_ratios  # noqa: E402


# =============================================================================
# Extended Parallel Numba Kernel for Auxiliary Moments (Predictability R^2 & SR)
# =============================================================================


@njit(parallel=True, fastmath=False)
def _simulate_aux_moments_kernel(
    z_draws: np.ndarray,
    mu_c: float,
    mu_d: float,
    phi_c: float,
    phi_d: float,
    rho_x: float,
    rho_sigma: float,
    vcv: np.ndarray,
    x_min: float,
    x_max: float,
    s2_min: float,
    s2_max: float,
    deg: int,
    c_pd_vc_r: np.ndarray,
    c_pd_vc_rf: np.ndarray,
    c_cond_ep: np.ndarray,
    burnin_1based: int,
    out_aux: np.ndarray,
) -> None:
    """Compute auxiliary annual asset-pricing & predictability moments on the exact same draws.

    Columns of `out_aux[i, :]`:
      0: ep_avg (%)               -- check bit-exact match against `run_simulation`
      1: rm_std (%)               -- check bit-exact match against `run_simulation`
      2: sharpe_sim               -- within-sample Sharpe ratio ep_avg / rm_std
      3: r2_1yr_pd_pct (%)        -- 100 * R^2 of (R_{m,t+1} - R_{f,t+1}) on log pd_t
      4: r2_1yr_x_pct (%)         -- 100 * R^2 of (R_{m,t+1} - R_{f,t+1}) on year-end x_t
      5: slope_1yr_pd             -- OLS slope beta of (R_{m,t+1} - R_{f,t+1}) on log pd_t
      6: cond_ep_std_pct (%)      -- within-sample annualized std of conditional E_t[R_m - R_f]
    """
    batch_sims = z_draws.shape[0]
    periods = z_draws.shape[1] + 1
    q_per_yr = 4
    n_years = periods // q_per_yr
    b_start = burnin_1based - 1
    q_b_start = b_start * q_per_yr

    inv_x_span = 2.0 / (x_max - x_min)
    inv_s2_span = 2.0 / (s2_max - s2_min)
    n_1d = deg + 1

    for i in prange(batch_sims):
        c_q = np.empty(periods, dtype=np.float64)
        d_q = np.empty(periods, dtype=np.float64)
        x_q = np.empty(periods, dtype=np.float64)
        s2_q = np.empty(periods, dtype=np.float64)

        c_q[0] = 0.0
        d_q[0] = 0.0
        x_q[0] = 0.0
        s2_q[0] = 1.0

        cov_mat = np.empty((4, 4), dtype=np.float64)
        for t in range(1, periods):
            x_prev = x_q[t - 1]
            s2_prev = s2_q[t - 1]
            s2_eff = s2_prev if s2_prev > 1e-5 else 1e-5
            for r in range(4):
                for col in range(4):
                    cov_mat[r, col] = s2_eff * vcv[r, col]

            sh0, sh1, sh2, sh3 = _cholesky_4x4_mul(
                cov_mat,
                z_draws[i, t - 1, 0],
                z_draws[i, t - 1, 1],
                z_draws[i, t - 1, 2],
                z_draws[i, t - 1, 3],
            )
            c_q[t] = mu_c + phi_c * x_prev + sh0
            d_q[t] = mu_d + phi_d * x_prev + sh1
            x_q[t] = rho_x * x_prev + sh2
            s2_q[t] = (1.0 - rho_sigma) + rho_sigma * s2_prev + sh3

        pd_r = np.empty(periods, dtype=np.float64)
        pd_rf = np.empty(periods, dtype=np.float64)
        cond_ep_q = np.empty(periods, dtype=np.float64)

        tx = np.empty(n_1d, dtype=np.float64)
        ty = np.empty(n_1d, dtype=np.float64)

        for t in range(periods):
            x_std = (x_q[t] - x_min) * inv_x_span - 1.0
            y_std = (s2_q[t] - s2_min) * inv_s2_span - 1.0
            _cheb_1d_into(x_std, deg, tx)
            _cheb_1d_into(y_std, deg, ty)

            acc_r = 0.0
            acc_rf = 0.0
            acc_ep = 0.0
            idx = 0
            for iy in range(n_1d):
                ty_val = ty[iy]
                for ix in range(n_1d):
                    b_val = tx[ix] * ty_val
                    acc_r += b_val * c_pd_vc_r[idx]
                    acc_rf += b_val * c_pd_vc_rf[idx]
                    acc_ep += b_val * c_cond_ep[idx]
                    idx += 1

            pd_r[t] = acc_r
            pd_rf[t] = acc_rf
            cond_ep_q[t] = acc_ep

        pd_r_yearly = np.empty(n_years, dtype=np.float64)
        x_yearly = np.empty(n_years, dtype=np.float64)
        R_yr = np.empty(n_years, dtype=np.float64)
        Rf_yr = np.empty(n_years, dtype=np.float64)
        ep_yr = np.empty(n_years, dtype=np.float64)

        d_cum = 0.0
        for yr in range(n_years):
            d_sum = 0.0
            r_sum = 0.0
            rf_sum = 0.0
            base = yr * q_per_yr
            for q in range(q_per_yr):
                t_idx = base + q
                d_cum += d_q[t_idx]
                d_sum += math.exp(d_cum)
                if t_idx > 0:
                    r_sum += (
                        math.log(math.exp(pd_r[t_idx]) + 1.0)
                        - pd_r[t_idx - 1]
                        + d_q[t_idx]
                    )
                    rf_sum += -pd_rf[t_idx - 1]
            q4 = base + 3
            pd_r_yearly[yr] = pd_r[q4] + d_cum - math.log(d_sum)
            x_yearly[yr] = x_q[q4]

            R_val = 100.0 * (math.exp(r_sum) - 1.0)
            Rf_val = 100.0 * (math.exp(rf_sum) - 1.0)
            R_yr[yr] = R_val
            Rf_yr[yr] = Rf_val
            ep_yr[yr] = R_val - Rf_val

        ep_avg, _, _ = _mean_std_acf1(ep_yr, b_start, n_years)
        _, rm_std, _ = _mean_std_acf1(R_yr, b_start, n_years)
        sharpe_val = ep_avg / rm_std if rm_std > 0.0 else 0.0

        # 1-year predictive regressions on post-burn-in annual observations:
        # predictor at t = b_start .. n_years-2, excess return at t+1 = b_start+1 .. n_years-1
        n_reg = (n_years - 1) - b_start
        pred_pd = pd_r_yearly[b_start : n_years - 1]
        pred_x = x_yearly[b_start : n_years - 1]
        fut_ep = ep_yr[b_start + 1 : n_years]

        corr_pd = _pearson_corr(pred_pd, fut_ep, 0, n_reg)
        corr_x = _pearson_corr(pred_x, fut_ep, 0, n_reg)

        _, pd_reg_std, _ = _mean_std_acf1(pred_pd, 0, n_reg)
        _, ep_reg_std, _ = _mean_std_acf1(fut_ep, 0, n_reg)
        slope_pd = (
            corr_pd * (ep_reg_std / pd_reg_std) if pd_reg_std > 0.0 else 0.0
        )

        _, cond_ep_std, _ = _mean_std_acf1(cond_ep_q, q_b_start, periods)

        out_aux[i, 0] = ep_avg
        out_aux[i, 1] = rm_std
        out_aux[i, 2] = sharpe_val
        out_aux[i, 3] = 100.0 * corr_pd * corr_pd
        out_aux[i, 4] = 100.0 * corr_x * corr_x
        out_aux[i, 5] = slope_pd
        out_aux[i, 6] = cond_ep_std


# =============================================================================
# Model Specification Definitions & Solver/Simulator Wrapper
# =============================================================================


@dataclass(frozen=True)
class CounterfactualSpec:
    spec_id: str
    group: str
    tex_label: str
    csv_label: str
    delta: float = 0.9745
    gamma: float = 11.0
    psi: float = 2.0
    lambda_0: float = 0.0065
    lambda_1: float = -0.0026
    mu_b_bar: float = -0.18
    sigma_b_bar: float = 0.115
    representative_agent: int = 0


def build_base_options(spec: CounterfactualSpec) -> dict[str, Any]:
    """Construct projection grid dictionary matching `part3c_projection_model.py`."""
    rho_x = 0.8847
    return {
        "delta": spec.delta,
        "gamma": spec.gamma,
        "psi": spec.psi,
        "mu_c": 0.02 / 4.0,
        "mu_d": 0.0075 / 4.0,
        "phi_c": 0.000366,
        "phi_d": 0.025,
        "rho_x": rho_x,
        "rho_sigma": 0.9446,
        "mu_b_bar": spec.mu_b_bar,
        "mu_b_slope_x": 0.0,
        "mu_b_slope_cgth": 0.0,
        "sigma_b_bar": spec.sigma_b_bar,
        "sigma_b_slope_x": 0.0,
        "sigma_b_slope_cgth": 0.0,
        "lambda_0": spec.lambda_0,
        "lambda_1": spec.lambda_1,
        "lambda_slope_cgth": 0.0,
        "varphi_c": 0.0125,
        "varphi_d": 0.045,
        "varphi_x": math.sqrt(1.0 - rho_x**2),
        "varphi_sigma": 0.1674,
        "pi_c": 2.5,
        "pi_x": 0.04,
        "pi_sigma": -0.0896,
        "chi": -0.66,
        "x_grid_min": -4.0,
        "x_grid_max": 4.0,
        "sigma_grid_min": 0.0,
        "sigma_grid_max": 3.0,
        "approx_pol_degree": 4,
        "num_grid_points": 31,
        "diag_mode": True,
        "diag_plots": False,
        "nonnegative_lambda": False,
        "simulation_case": 1,
        "representative_agent": spec.representative_agent,
        "bspline": False,
    }


def solve_and_simulate_spec(
    spec: CounterfactualSpec,
    num_sims: int = 50000,
    seed: int = 2025,
    periods: int = 344,
    burnin: int = 30,
    batch_size: int = 10000,
    allow_pd_transversality_breach: bool = False,
) -> dict[str, Any]:
    """Solve VC & WC projection collocation and run 50,000-path simulation with CRN `seed`."""
    t0 = time.perf_counter()
    init_opts = build_base_options(spec)
    grid_opts = setup_grid(init_opts, results_dir=None)
    grid_opts["diag_mode"] = True
    grid_opts["diag_plots"] = False

    (
        _log_vc,
        _log_pd_r_vc,
        _log_pd_rf_vc,
        level_r_vc,
        level_rf_vc,
        _fig_a2,
        _fig_a3,
        solved_opts,
    ) = solve_for_valuation_ratios(
        grid_opts,
        results_dir=None,
        verify_jacobians=False,
    )
    dt_solve = time.perf_counter() - t0

    diag = solved_opts["diagnostics"]
    max_ee_sdf = max(
        diag["max_ee_vc"],
        diag["max_ee_wc"],
        diag["max_ee_pd_vc_rf"],
        diag["max_ee_pd_wc_rf"],
    )
    max_ee_pd = max(
        diag["max_ee_pd_vc_r"],
        diag["max_ee_pd_wc_r"],
    )
    if max_ee_sdf >= 1e-9 or (not allow_pd_transversality_breach and max_ee_pd >= 1e-6):
        raise RuntimeError(
            f"Euler residual threshold exceeded for {spec.spec_id}: "
            f"max_ee_sdf={max_ee_sdf:.3e}, max_ee_pd={max_ee_pd:.3e}"
        )

    # 1. Official verified simulation pass using `projection.simulation.run_simulation`
    t1 = time.perf_counter()
    rng_main = np.random.default_rng(seed)
    _sim_table, sim_diag = run_simulation(
        solved_opts,
        num_sims=num_sims,
        periods=periods,
        burnin=burnin,
        rng=rng_main,
        batch_size=batch_size,
        return_diagnostics=True,
    )  # type: ignore[misc]

    # 2. Auxiliary pass on identical common-random-number sequence (`seed`)
    cond_ep_colloc = FROM_QUARTERLY_TO_ANNUAL_PERCENT * (level_r_vc - level_rf_vc)
    c_cond_ep, *_ = np.linalg.lstsq(
        np.asarray(solved_opts["cheb_terms_curr"], dtype=np.float64),
        cond_ep_colloc,
        rcond=None,
    )
    c_cond_ep = np.ascontiguousarray(c_cond_ep.reshape(-1), dtype=np.float64)

    c_pd_vc_r = np.asarray(solved_opts["coeffs_pd_vc_r"], dtype=np.float64).reshape(-1)
    c_pd_vc_rf = np.asarray(solved_opts["coeffs_pd_vc_rf"], dtype=np.float64).reshape(-1)
    vcv = np.array(solved_opts["VCV"], dtype=np.float64, copy=True)

    aux_stats = np.empty((num_sims, 7), dtype=np.float64)
    rng_aux = np.random.default_rng(seed)
    offset = 0
    while offset < num_sims:
        cur_batch = min(batch_size, num_sims - offset)
        z_draws = rng_aux.standard_normal((cur_batch, periods - 1, 4))
        _simulate_aux_moments_kernel(
            z_draws,
            float(solved_opts["mu_c"]),
            float(solved_opts["mu_d"]),
            float(solved_opts["phi_c"]),
            float(solved_opts["phi_d"]),
            float(solved_opts["rho_x"]),
            float(solved_opts["rho_sigma"]),
            vcv,
            float(solved_opts["x_min"]),
            float(solved_opts["x_max"]),
            float(solved_opts["sigma2_min"]),
            float(solved_opts["sigma2_max"]),
            int(solved_opts["approx_pol_degree"]),
            c_pd_vc_r,
            c_pd_vc_rf,
            c_cond_ep,
            burnin,
            aux_stats[offset : offset + cur_batch],
        )
        offset += cur_batch
    dt_sim = time.perf_counter() - t1

    vc_med = sim_diag["vc_medians"]
    aux_med = np.quantile(aux_stats, 0.5, axis=0, method="hazen")
    aux_mean = np.mean(aux_stats, axis=0)

    # Verify exact RNG and moment parity with `projection.simulation.run_simulation`
    if abs(vc_med[0] - float(aux_med[0])) > 1e-11 or abs(vc_med[1] - float(aux_med[1])) > 1e-11:
        raise RuntimeError(
            f"RNG parity mismatch in {spec.spec_id}: "
            f"vc_med=({vc_med[0]}, {vc_med[1]}) vs aux_med=({aux_med[0]}, {aux_med[1]})"
        )

    ep_med = float(vc_med[0])
    rm_std_med = float(vc_med[1])
    rf_med = float(vc_med[2])
    rf_std_med = float(vc_med[3])
    pd_med = float(vc_med[4])
    pd_std_med = float(vc_med[5])
    pd_ac1_med = float(vc_med[6])
    sharpe_ratio_of_medians = ep_med / rm_std_med

    return {
        "spec_id": spec.spec_id,
        "group": spec.group,
        "tex_label": spec.tex_label,
        "csv_label": spec.csv_label,
        "delta": spec.delta,
        "gamma": spec.gamma,
        "psi": spec.psi,
        "lambda_0": spec.lambda_0,
        "lambda_1": spec.lambda_1,
        "mu_b": spec.mu_b_bar,
        "sigma_b": spec.sigma_b_bar,
        "ep_pct": ep_med,
        "rm_std_pct": rm_std_med,
        "sharpe_ratio": sharpe_ratio_of_medians,
        "sharpe_sim_med": float(aux_med[2]),
        "rf_pct": rf_med,
        "rf_std_pct": rf_std_med,
        "pd_mean": pd_med,
        "pd_std": pd_std_med,
        "pd_ac1": pd_ac1_med,
        "pred_r2_1yr_pd_med_pct": float(aux_med[3]),
        "pred_r2_1yr_pd_mean_pct": float(aux_mean[3]),
        "pred_r2_1yr_x_med_pct": float(aux_med[4]),
        "pred_r2_1yr_x_mean_pct": float(aux_mean[4]),
        "pred_slope_1yr_pd_med": float(aux_med[5]),
        "cond_ep_std_med_pct": float(aux_med[6]),
        "max_ee_vc": float(diag["max_ee_vc"]),
        "max_ee_wc": float(diag["max_ee_wc"]),
        "max_ee_pd_vc_r": float(diag["max_ee_pd_vc_r"]),
        "max_ee_pd_wc_r": float(diag["max_ee_pd_wc_r"]),
        "max_diff_log_pd_r": float(diag["max_diff_log_pd_r"]),
        "max_diff_log_sdf": float(diag["max_diff_log_sdf"]),
        "max_vc_wc_sim_median_diff": float(sim_diag["max_vc_wc_median_diff"]),
        "solve_sec": dt_solve,
        "sim_sec": dt_sim,
    }


def get_table_specifications() -> list[CounterfactualSpec]:
    """Return the 9 structural model configurations (Rows 2-10 of Table E4)."""
    return [
        # Benchmarks
        CounterfactualSpec(
            spec_id="baseline_im",
            group="Benchmarks",
            tex_label=r"2. Baseline Incomplete Markets ($\mu_b=-0.18,\;\lambda_1=-0.0026$)",
            csv_label="Baseline Incomplete Markets",
            delta=0.9745,
            lambda_0=0.0065,
            lambda_1=-0.0026,
            mu_b_bar=-0.18,
            sigma_b_bar=0.115,
            representative_agent=0,
        ),
        CounterfactualSpec(
            spec_id="rep_agent",
            group="Benchmarks",
            tex_label=r"3. Representative Agent ($\lambda_0=0,\;\lambda_1=0,\;\delta=0.996$)",
            csv_label="Representative Agent",
            delta=0.9960,
            lambda_0=0.0,
            lambda_1=0.0,
            mu_b_bar=-0.18,
            sigma_b_bar=0.115,
            representative_agent=1,
        ),
        # Group A: Social Insurance & Fiscal Tail-Risk Buffering (CARES Act UI Supplements)
        CounterfactualSpec(
            spec_id="cares_strong_50pct",
            group="Group A: Fiscal Tail-Risk Buffering",
            tex_label=r"4. Strong UI Tail Insurance ($50\%$ Loss Replacement: $\mu_b=-0.09,\;\sigma_b=0.0575$)",
            csv_label="Strong UI Tail Insurance (50% Loss Replacement)",
            mu_b_bar=-0.09,
            sigma_b_bar=0.0575,
        ),
        CounterfactualSpec(
            spec_id="cares_moderate_33pct",
            group="Group A: Fiscal Tail-Risk Buffering",
            tex_label=r"5. Moderate UI Buffering ($33\%$ Mean Replacement: $\mu_b=-0.12,\;\sigma_b=0.115$)",
            csv_label="Moderate UI Buffering (33% Mean Replacement)",
            mu_b_bar=-0.12,
            sigma_b_bar=0.115,
        ),
        CounterfactualSpec(
            spec_id="weak_safety_net",
            group="Group A: Fiscal Tail-Risk Buffering",
            tex_label=r"6. Weak Safety Net / Severe Scarring ($\mu_b=-0.20,\;\sigma_b=0.115$)",
            csv_label="Weak Safety Net / Severe Scarring (mu_b=-0.20)",
            mu_b_bar=-0.20,
            sigma_b_bar=0.115,
        ),
        # Group B: Cyclicality vs. Level of Displacement Risk (Acyclical vs. Countercyclical AI/Tech Layoffs)
        CounterfactualSpec(
            spec_id="acyclical_risk",
            group="Group B: Displacement Cyclicality vs. Level",
            tex_label=r"7. Acyclical Labor Disaster Risk ($\lambda_0=0.0065,\;\lambda_1=0,\;\delta=0.973$)",
            csv_label="Acyclical Labor Disaster Risk (lambda_1=0, delta=0.973)",
            delta=0.9730,
            lambda_0=0.0065,
            lambda_1=0.0,
        ),
        CounterfactualSpec(
            spec_id="high_acyclical_turnover",
            group="Group B: Displacement Cyclicality vs. Level",
            tex_label=r"8. High Acyclical Turnover ($+30\%\;\lambda_0=0.00845,\;\lambda_1=-0.0026$)",
            csv_label="High Acyclical Turnover (+30% lambda_0)",
            lambda_0=0.00845,
            lambda_1=-0.0026,
        ),
        CounterfactualSpec(
            spec_id="amplified_countercyclical_ai",
            group="Group B: Displacement Cyclicality vs. Level",
            tex_label=r"9. Amplified Countercyclical Displacement ($1.5\times|\lambda_1|:\;\lambda_1=-0.0039$)",
            csv_label="Amplified Countercyclical Displacement (1.5x |lambda_1|)",
            lambda_0=0.0065,
            lambda_1=-0.0039,
        ),
        CounterfactualSpec(
            spec_id="amplified_tail_dispersion",
            group="Group B: Displacement Cyclicality vs. Level",
            tex_label=r"10. Amplified Tail Dispersion ($+13\%\;\sigma_b=0.130,\;\mu_b=-0.18$)",
            csv_label="Amplified Tail Dispersion (+13% sigma_b)",
            mu_b_bar=-0.18,
            sigma_b_bar=0.130,
        ),
    ]


def get_data_benchmark_row() -> dict[str, Any]:
    """Empirical 1967-2012 U.S. benchmark row matching Schmidt (2025, Tables 4 & 5)."""
    ep = 7.09
    s_rm = 20.28
    return {
        "spec_id": "data_1967_2012",
        "group": "Benchmarks",
        "tex_label": r"1. U.S. Data Benchmark (1967--2012)",
        "csv_label": "Data (1967-2012 Benchmark)",
        "delta": np.nan,
        "gamma": np.nan,
        "psi": np.nan,
        "lambda_0": np.nan,
        "lambda_1": np.nan,
        "mu_b": np.nan,
        "sigma_b": np.nan,
        "ep_pct": ep,
        "rm_std_pct": s_rm,
        "sharpe_ratio": ep / s_rm,
        "sharpe_sim_med": ep / s_rm,
        "rf_pct": 0.57,
        "rf_std_pct": 2.86,
        "pd_mean": 3.36,
        "pd_std": 0.45,
        "pd_ac1": 0.87,
        # Schmidt (2025) Table 5, Col. (3): 12-month excess market return R^2 x 100
        # for log dividend-price ratio (`gw_dy` = 3.12%) and initial claims (`initial_claims_ratio` = 6.37%)
        "pred_r2_1yr_pd_med_pct": 3.12,
        "pred_r2_1yr_pd_mean_pct": 3.12,
        "pred_r2_1yr_x_med_pct": 6.37,
        "pred_r2_1yr_x_mean_pct": 6.37,
        "pred_slope_1yr_pd_med": np.nan,
        "cond_ep_std_med_pct": np.nan,
        "max_ee_vc": np.nan,
        "max_ee_wc": np.nan,
        "max_ee_pd_vc_r": np.nan,
        "max_ee_pd_wc_r": np.nan,
        "max_diff_log_pd_r": np.nan,
        "max_diff_log_sdf": np.nan,
        "max_vc_wc_sim_median_diff": np.nan,
        "solve_sec": 0.0,
        "sim_sec": 0.0,
    }


# =============================================================================
# CSV & Standalone JFE-Style LaTeX Tabular Exports
# =============================================================================


def _fmt(val: float, decimals: int = 2) -> str:
    if np.isnan(val):
        return "--"
    s = f"{val:.{decimals}f}"
    zero_neg = "-0." + ("0" * decimals)
    if s == zero_neg:
        s = "0." + ("0" * decimals)
    return s


def _fmt_tex(val: float, decimals: int = 2) -> str:
    s = _fmt(val, decimals=decimals)
    if s.startswith("-"):
        return f"$-${s[1:]}"
    return s


def write_summary_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Write full numerical results and solver convergence diagnostics to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "spec_id",
        "group",
        "csv_label",
        "delta",
        "gamma",
        "psi",
        "lambda_0",
        "lambda_1",
        "mu_b",
        "sigma_b",
        "ep_pct",
        "rm_std_pct",
        "sharpe_ratio",
        "sharpe_sim_med",
        "rf_pct",
        "rf_std_pct",
        "pd_mean",
        "pd_std",
        "pd_ac1",
        "pred_r2_1yr_pd_med_pct",
        "pred_r2_1yr_pd_mean_pct",
        "pred_r2_1yr_x_med_pct",
        "pred_r2_1yr_x_mean_pct",
        "pred_slope_1yr_pd_med",
        "cond_ep_std_med_pct",
        "max_ee_vc",
        "max_ee_wc",
        "max_ee_pd_vc_r",
        "max_ee_pd_wc_r",
        "max_diff_log_pd_r",
        "max_diff_log_sdf",
        "max_vc_wc_sim_median_diff",
        "solve_sec",
        "sim_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_row = {k: r.get(k, "") for k in fieldnames}
            writer.writerow(out_row)


def write_latex_tabular(rows: list[dict[str, Any]], tex_path: Path) -> None:
    """Write standalone-ready JFE-style LaTeX `tabular` for direct `\\input{...}`."""
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        r"{\providecommand{\toprule}{\hline\hline}",
        r"\providecommand{\midrule}{\hline}",
        r"\providecommand{\bottomrule}{\hline\hline}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        (
            r"Specification & $E[R_m - R_f]$ & $\sigma(R_m)$ & Sharpe & "
            r"$E[R_f]$ & $\sigma(R_f)$ & $E[pd]$ & $\sigma(pd)$ & $R^2_{1\text{yr}}$ \\"
        ),
        (
            r" & (\%) & (\%) & Ratio & "
            r"(\%) & (\%) & (log) & (log) & (\%) \\"
        ),
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel A: Empirical Data \& Structural Benchmarks}} \\[2pt]",
    ]

    def _row_line(r: dict[str, Any]) -> str:
        return (
            f"{r['tex_label']} & "
            f"{_fmt_tex(r['ep_pct'])} & "
            f"{_fmt_tex(r['rm_std_pct'])} & "
            f"{_fmt_tex(r['sharpe_ratio'])} & "
            f"{_fmt_tex(r['rf_pct'])} & "
            f"{_fmt_tex(r['rf_std_pct'])} & "
            f"{_fmt_tex(r['pd_mean'])} & "
            f"{_fmt_tex(r['pd_std'])} & "
            f"{_fmt_tex(r['pred_r2_1yr_pd_med_pct'])} \\\\"
        )

    for r in rows[0:3]:
        lines.append(_row_line(r))

    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{9}{l}{\textit{Panel B: Social Insurance \& Fiscal Tail-Risk Buffering (CARES-Style UI Counterfactuals)}} \\[2pt]"
    )
    for r in rows[3:6]:
        lines.append(_row_line(r))

    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{9}{l}{\textit{Panel C: Displacement Cyclicality vs.\ Level (Acyclical Turnover vs.\ Countercyclical AI/Tech Layoffs)}} \\[2pt]"
    )
    for r in rows[6:10]:
        lines.append(_row_line(r))

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
        ]
    )
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 2-Panel Publication Vector Figure (`fig_ext4_safety_net_vs_ai.pdf`)
# =============================================================================


def _configure_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Palatino", "Palatino Linotype", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def run_parameter_sweeps_and_plot(
    fig_path: Path,
    num_sims: int = 50000,
    seed: int = 2025,
    verbose: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Run smooth parameter sweeps for |mu_b| and |lambda_1| and generate 2-panel vector PDF."""
    _configure_pub_style()
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    # Panel A grid: |mu_b| in [0.06, 0.24]
    # Note: for fixed delta=0.9745, finite equity valuation (E[R_m] > E[Delta d]) holds for |mu_b| <= 0.207;
    # for |mu_b| > 0.207, precautionary bond demand pushes E[R_f] below -4.5% (transversality limit P/D -> inf),
    # while the SDF and risk-free bond Euler equations continue to converge to < 2e-10.
    abs_mu_b_finite = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.19, 0.20, 0.205]
    abs_mu_b_tail = [0.22, 0.24]
    sweep_a_results: list[dict[str, Any]] = []
    for m_abs in abs_mu_b_finite:
        sp = CounterfactualSpec(
            spec_id=f"sweep_mub_{m_abs:.3f}",
            group="Sweep A",
            tex_label="",
            csv_label=f"|mu_b|={m_abs:.3f}",
            mu_b_bar=-m_abs,
            sigma_b_bar=0.115,
            lambda_0=0.0065,
            lambda_1=-0.0026,
        )
        res = solve_and_simulate_spec(sp, num_sims=num_sims, seed=seed)
        res["transversality_valid"] = True
        sweep_a_results.append(res)
        if verbose:
            print(
                f"  [Sweep A] |mu_b|={m_abs:5.3f} -> E[Rm-Rf]={res['ep_pct']:5.2f}%, "
                f"E[Rf]={res['rf_pct']:6.2f}%, max_ee_wc={res['max_ee_wc']:.2e}"
            )

    sweep_a_rf_tail: list[dict[str, Any]] = []
    for m_abs in abs_mu_b_tail:
        sp = CounterfactualSpec(
            spec_id=f"sweep_mub_{m_abs:.3f}",
            group="Sweep A (Rf tail)",
            tex_label="",
            csv_label=f"|mu_b|={m_abs:.3f}",
            mu_b_bar=-m_abs,
            sigma_b_bar=0.115,
            lambda_0=0.0065,
            lambda_1=-0.0026,
        )
        res = solve_and_simulate_spec(
            sp,
            num_sims=num_sims,
            seed=seed,
            allow_pd_transversality_breach=True,
        )
        res["transversality_valid"] = False
        sweep_a_rf_tail.append(res)
        if verbose:
            print(
                f"  [Sweep A] |mu_b|={m_abs:5.3f} (transversality tail) -> "
                f"E[Rf]={res['rf_pct']:6.2f}%, max_ee_wc={res['max_ee_wc']:.2e}"
            )

    # Panel B grid: |lambda_1| in [0.0000, 0.0040]
    # At fixed delta=0.9745, |lambda_1| >= 0.0002 satisfies finite equity valuation (max_ee_pd < 3e-7);
    # at |lambda_1| = 0.0000, delta=0.9730 (Schmidt run_solution.m transversality convention) gives exact acyclical limit.
    sp_b0 = CounterfactualSpec(
        spec_id="sweep_l1_0.0000",
        group="Sweep B",
        tex_label="",
        csv_label="|lambda_1|=0.0000",
        delta=0.9730,
        mu_b_bar=-0.18,
        sigma_b_bar=0.115,
        lambda_0=0.0065,
        lambda_1=0.0,
    )
    res_b0 = solve_and_simulate_spec(sp_b0, num_sims=num_sims, seed=seed)
    sweep_b_results: list[dict[str, Any]] = [res_b0]
    if verbose:
        print(
            f"  [Sweep B] |lambda_1|=0.0000 (delta=0.973) -> E[Rm-Rf]={res_b0['ep_pct']:5.2f}%, "
            f"sigma(Rf)={res_b0['rf_std_pct']:5.2f}%, max_ee_wc={res_b0['max_ee_wc']:.2e}"
        )

    abs_l1_grid = [
        0.0002,
        0.0005,
        0.0010,
        0.0015,
        0.0020,
        0.0026,
        0.0030,
        0.0035,
        0.0039,
        0.0040,
    ]
    for l1_abs in abs_l1_grid:
        sp = CounterfactualSpec(
            spec_id=f"sweep_l1_{l1_abs:.4f}",
            group="Sweep B",
            tex_label="",
            csv_label=f"|lambda_1|={l1_abs:.4f}",
            mu_b_bar=-0.18,
            sigma_b_bar=0.115,
            lambda_0=0.0065,
            lambda_1=-l1_abs,
        )
        res = solve_and_simulate_spec(sp, num_sims=num_sims, seed=seed)
        sweep_b_results.append(res)
        if verbose:
            print(
                f"  [Sweep B] |lambda_1|={l1_abs:6.4f} -> E[Rm-Rf]={res['ep_pct']:5.2f}%, "
                f"sigma(Rf)={res['rf_std_pct']:5.2f}%, max_ee_wc={res['max_ee_wc']:.2e}"
            )

    # Plot 2-Panel Vector PDF
    navy = "#0B2E59"
    crimson = "#A62828"
    teal = "#186A4B"
    slate = "#4A5568"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.55))
    fig.patch.set_facecolor("white")

    # -------------------------------------------------------------------------
    # Panel A: Mean Disaster Consumption Drop |mu_b|
    # -------------------------------------------------------------------------
    x_a = np.array([abs(r["mu_b"]) for r in sweep_a_results])
    ep_a = np.array([r["ep_pct"] for r in sweep_a_results])
    rf_a = np.array([r["rf_pct"] for r in sweep_a_results])

    x_a_full = np.array([abs(r["mu_b"]) for r in (sweep_a_results[-1:] + sweep_a_rf_tail)])
    rf_a_full = np.array([r["rf_pct"] for r in (sweep_a_results[-1:] + sweep_a_rf_tail)])

    ax1_r = ax1.twinx()

    # Shade Gordon-growth transversality region |mu_b| > 0.207 (where E[R_m] <= E[Delta d] at fixed delta)
    ax1.axvspan(0.207, 0.248, color="#E2E8F0", alpha=0.55, zorder=1)
    ax1.axvline(0.207, color="#718096", linestyle=":", linewidth=1.05, zorder=2)

    (ln1_ep,) = ax1.plot(
        x_a,
        ep_a,
        color=navy,
        linestyle="-",
        linewidth=2.1,
        marker="o",
        markersize=5.0,
        label=r"Equity Premium $E[R_m - R_f]$ (left)",
        zorder=4,
    )
    (ln1_rf,) = ax1_r.plot(
        x_a,
        rf_a,
        color=crimson,
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=4.6,
        label=r"Risk-Free Rate $E[R_f]$ (right)",
        zorder=4,
    )
    ax1_r.plot(
        x_a_full,
        rf_a_full,
        color=crimson,
        linestyle=":",
        linewidth=1.7,
        marker="s",
        markersize=4.2,
        markerfacecolor="white",
        zorder=4,
    )

    ax1_r.axhline(0.0, color="#D8A0A0", linewidth=0.8, linestyle=":", zorder=1)

    # Vertical reference lines: CARES-style buffered regime (|mu_b|=0.12) & Baseline (|mu_b|=0.18)
    ax1.axvline(0.12, color=teal, linestyle="--", linewidth=1.15, alpha=0.88, zorder=2)
    ax1.axvline(0.18, color=slate, linestyle="--", linewidth=1.15, alpha=0.90, zorder=2)

    ax1.set_xlim(0.052, 0.248)
    ax1.set_ylim(3.1, 9.6)
    ax1_r.set_ylim(-13.5, 16.0)

    ax1.set_xticks([0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24])
    ax1.set_xlabel(r"Mean Disaster Consumption Drop $|\mu_b|$")
    ax1.set_ylabel(r"Equity Premium $E[R_m - R_f]$ (% p.a.)", color=navy)
    ax1_r.set_ylabel(r"Risk-Free Rate $E[R_f]$ (% p.a.)", color=crimson)
    ax1.tick_params(axis="y", colors=navy)
    ax1_r.tick_params(axis="y", colors=crimson)
    ax1.set_title("Panel A. Fiscal Tail-Risk Buffering (UI Insurance)", fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", linewidth=0.55, color="0.84", zorder=0)

    # Clean non-overlapping regime callouts
    ax1.text(
        0.116,
        6.35,
        "CARES-Style\nUI Buffer\n" + r"($|\mu_b|=0.12$)",
        color=teal,
        fontsize=8.1,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax1.text(
        0.176,
        3.45,
        "Baseline\n" + r"($|\mu_b|=0.18$)",
        color=slate,
        fontsize=8.1,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax1.text(
        0.2275,
        9.22,
        "P/D\nLimit\n" + r"($|\mu_b|>0.207$)",
        color="#4A5568",
        fontsize=7.6,
        ha="center",
        va="top",
    )

    ax1.legend(
        [ln1_ep, ln1_rf],
        [ln1_ep.get_label(), ln1_rf.get_label()],
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="0.78",
        framealpha=0.95,
    )

    # -------------------------------------------------------------------------
    # Panel B: Countercyclical Jump Sensitivity |lambda_1|
    # -------------------------------------------------------------------------
    x_b = np.array([abs(r["lambda_1"]) * 1000.0 for r in sweep_b_results])
    x_b_raw = np.array([abs(r["lambda_1"]) for r in sweep_b_results])
    ep_b = np.array([r["ep_pct"] for r in sweep_b_results])
    srf_b = np.array([r["rf_std_pct"] for r in sweep_b_results])

    ax2_r = ax2.twinx()

    (ln2_ep,) = ax2.plot(
        x_b_raw,
        ep_b,
        color=navy,
        linestyle="-",
        linewidth=2.1,
        marker="o",
        markersize=5.2,
        label=r"Equity Premium $E[R_m - R_f]$ (left)",
        zorder=4,
    )
    (ln2_srf,) = ax2_r.plot(
        x_b_raw,
        srf_b,
        color=teal,
        linestyle="--",
        linewidth=2.0,
        marker="^",
        markersize=5.4,
        label=r"Interest-Rate Vol. $\sigma(R_f)$ (right)",
        zorder=4,
    )

    # Vertical reference lines: Acyclical (0.0), Baseline (0.0026), Amplified AI/Tech (0.0039)
    ax2.axvline(0.0000, color="0.55", linestyle=":", linewidth=1.1, zorder=2)
    ax2.axvline(0.0026, color=slate, linestyle="--", linewidth=1.15, alpha=0.90, zorder=2)
    ax2.axvline(0.0039, color=crimson, linestyle="--", linewidth=1.15, alpha=0.88, zorder=2)

    ax2.set_xlim(-0.00022, 0.00422)
    ax2.set_ylim(2.3, 9.6)
    ax2_r.set_ylim(0.0, 6.2)

    ax2.set_xticks([0.000, 0.001, 0.002, 0.003, 0.004])
    ax2.set_xticklabels(["0", "0.001", "0.002", "0.003", "0.004"])
    ax2.set_xlabel(r"Countercyclical Jump Sensitivity $|\lambda_1|$")
    ax2.set_ylabel(r"Equity Premium $E[R_m - R_f]$ (% p.a.)", color=navy)
    ax2_r.set_ylabel(r"Risk-Free Rate Volatility $\sigma(R_f)$ (% p.a.)", color=teal)
    ax2.tick_params(axis="y", colors=navy)
    ax2_r.tick_params(axis="y", colors=teal)
    ax2.set_title("Panel B. Countercyclical Displacement Risk", fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", linewidth=0.55, color="0.84", zorder=0)

    ax2.text(
        0.00008,
        5.65,
        "Acyclical\n" + r"($\lambda_1=0$)",
        color="0.32",
        fontsize=8.2,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax2.text(
        0.00252,
        2.85,
        "Baseline\n" + r"($|\lambda_1|=0.0026$)",
        color=slate,
        fontsize=8.2,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax2.text(
        0.00382,
        5.25,
        r"$1.5\times|\lambda_1|$" + "\nAmplified\n(0.0039)",
        color=crimson,
        fontsize=8.2,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.90),
    )

    ax2.legend(
        [ln2_ep, ln2_srf],
        [ln2_ep.get_label(), ln2_srf.get_label()],
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="0.78",
        framealpha=0.94,
    )

    fig.subplots_adjust(left=0.065, right=0.935, top=0.88, bottom=0.14, wspace=0.34)
    fig.savefig(fig_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    _ = x_b
    return {"panel_a": sweep_a_results, "panel_b": sweep_b_results}


# =============================================================================
# Main Execution Entrypoint
# =============================================================================


def run_extension_e4(
    num_sims: int = 50000,
    seed: int = 2025,
    results_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all Extension E4 counterfactuals, parameter sweeps, tables, and figures."""
    t_start = time.perf_counter()
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = [get_data_benchmark_row()]
    specs = get_table_specifications()

    if verbose:
        print(
            f"[Ext E4] Running {len(specs)} structural counterfactuals "
            f"(num_sims={num_sims}, seed={seed}, VC+WC verification)..."
        )

    for sp in specs:
        res = solve_and_simulate_spec(sp, num_sims=num_sims, seed=seed)
        rows.append(res)
        if verbose:
            print(
                f"  [{res['spec_id']:<28s}] "
                f"EP={res['ep_pct']:5.2f}%, s(Rm)={res['rm_std_pct']:5.2f}%, "
                f"SR={res['sharpe_ratio']:4.2f}, Rf={res['rf_pct']:5.2f}%, "
                f"s(Rf)={res['rf_std_pct']:4.2f}%, pd={res['pd_mean']:4.2f}, "
                f"R2_pd(mean/med)={res['pred_r2_1yr_pd_mean_pct']:4.2f}%/{res['pred_r2_1yr_pd_med_pct']:4.2f}% | "
                f"max_ee_wc={res['max_ee_wc']:.2e}, pd_diff={res['max_diff_log_pd_r']:.2e}"
            )

    csv_path = out_dir / "ext4_counterfactuals_summary.csv"
    tex_path = out_dir / "table_ext4_counterfactuals.tex"
    fig_path = out_dir / "fig_ext4_safety_net_vs_ai.pdf"

    write_summary_csv(rows, csv_path)
    write_latex_tabular(rows, tex_path)

    if verbose:
        print("[Ext E4] Running 2-panel smooth parameter sweeps (num_sims=50,000, seed=2025)...")
    sweeps = run_parameter_sweeps_and_plot(
        fig_path=fig_path,
        num_sims=num_sims,
        seed=seed,
        verbose=verbose,
    )

    dt_total = time.perf_counter() - t_start
    if verbose:
        print(f"[Ext E4] Completed all solves, simulations, table, CSV, and figure in {dt_total:.2f}s.")

    return {
        "table_rows": rows,
        "sweeps": sweeps,
        "csv_path": csv_path,
        "tex_path": tex_path,
        "fig_path": fig_path,
        "total_sec": dt_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extension E4: Structural incomplete-markets counterfactuals (Schmidt, 2025 JFE)."
    )
    parser.add_argument("--num-sims", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()
    run_extension_e4(
        num_sims=args.num_sims,
        seed=args.seed,
        results_dir=args.results_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
