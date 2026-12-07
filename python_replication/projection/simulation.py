"""High-performance Numba-accelerated Monte Carlo simulation of the projection model.

Faithful port of `run_simulation.m`.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from numba import njit, prange


@njit(inline="always")
def _cheb_1d_into(z: float, deg: int, out: np.ndarray) -> None:
    """Evaluate 1D Chebyshev basis T_0..T_deg at `z` matching `cheb_poly_2D.m`."""
    if abs(z) < 1.0:
        th = math.acos(z)
        for k in range(deg + 1):
            out[k] = math.cos(k * th)
    elif z >= 1.0:
        th = math.acosh(z)
        for k in range(deg + 1):
            out[k] = math.cosh(k * th)
    else:
        th = math.acosh(-z)
        sign = 1.0
        for k in range(deg + 1):
            out[k] = sign * math.cosh(k * th)
            sign = -sign


@njit(inline="always")
def _cholesky_4x4_mul(
    m: np.ndarray,
    z0: float,
    z1: float,
    z2: float,
    z3: float,
) -> tuple[float, float, float, float]:
    """Unrolled 4x4 Cholesky factorization L of SPD matrix `m` and product `L @ z`."""
    l00 = math.sqrt(m[0, 0])
    inv00 = 1.0 / l00
    l10 = m[1, 0] * inv00
    l20 = m[2, 0] * inv00
    l30 = m[3, 0] * inv00

    l11 = math.sqrt(m[1, 1] - l10 * l10)
    inv11 = 1.0 / l11
    l21 = (m[2, 1] - l20 * l10) * inv11
    l31 = (m[3, 1] - l30 * l10) * inv11

    l22 = math.sqrt(m[2, 2] - l20 * l20 - l21 * l21)
    inv22 = 1.0 / l22
    l32 = (m[3, 2] - l30 * l20 - l31 * l21) * inv22

    l33 = math.sqrt(m[3, 3] - l30 * l30 - l31 * l31 - l32 * l32)

    s0 = l00 * z0
    s1 = l10 * z0 + l11 * z1
    s2 = l20 * z0 + l21 * z1 + l22 * z2
    s3 = l30 * z0 + l31 * z1 + l32 * z2 + l33 * z3
    return s0, s1, s2, s3


@njit(inline="always")
def _mean_std_acf1(arr: np.ndarray, start: int, end: int) -> tuple[float, float, float]:
    """Compute sample mean, sample std (ddof=1), and MATLAB Box-Jenkins lag-1 ACF on `arr[start:end]`."""
    n = end - start
    s = 0.0
    for k in range(start, end):
        s += arr[k]
    m = s / n

    den = 0.0
    num = 0.0
    for k in range(start, end):
        dk = arr[k] - m
        den += dk * dk
        if k < end - 1:
            num += dk * (arr[k + 1] - m)

    std_val = math.sqrt(den / (n - 1))
    acf1 = num / den if den > 0.0 else 0.0
    return m, std_val, acf1


@njit(inline="always")
def _pearson_corr(a: np.ndarray, b: np.ndarray, start: int, end: int) -> float:
    """Compute Pearson sample correlation on `a[start:end]` and `b[start:end]`."""
    n = end - start
    sa = 0.0
    sb = 0.0
    for k in range(start, end):
        sa += a[k]
        sb += b[k]
    ma = sa / n
    mb = sb / n

    cov = 0.0
    va = 0.0
    vb = 0.0
    for k in range(start, end):
        da = a[k] - ma
        db = b[k] - mb
        cov += da * db
        va += da * da
        vb += db * db
    denom = math.sqrt(va * vb)
    return cov / denom if denom > 0.0 else 0.0


@njit(parallel=True, fastmath=False)
def _simulate_batch_kernel(
    z_draws: np.ndarray,
    mu_c: float,
    mu_d: float,
    phi_c: float,
    phi_d: float,
    rho_x: float,
    rho_sigma: float,
    vcv: np.ndarray,
    vcv_homo: np.ndarray,
    replace_sigma: int,
    x_min: float,
    x_max: float,
    s2_min: float,
    s2_max: float,
    deg: int,
    c_pd_vc_r: np.ndarray,
    c_pd_vc_rf: np.ndarray,
    c_pd_wc_r: np.ndarray,
    c_pd_wc_rf: np.ndarray,
    burnin_1based: int,
    out_vc_stats: np.ndarray,
    out_wc_stats: np.ndarray,
) -> None:
    """Parallel Numba simulation loop over `batch_sims` independent histories.

    Populates `out_vc_stats[i, 0..13]` and `out_wc_stats[i, 0..6]` for each simulation `i`:
      0: equity_premium_avg
      1: market_return_std
      2: risk_free_avg
      3: risk_free_std
      4: pd_avg
      5: pd_std
      6: pd_acf1
      7: cons_avg
      8: cons_std
      9: cons_acf1
     10: div_avg
     11: div_std
     12: div_acf1
     13: corr_cons_div
    """
    batch_sims = z_draws.shape[0]
    periods = z_draws.shape[1] + 1
    q_per_yr = 4
    n_years = periods // q_per_yr
    b_start = burnin_1based - 1  # MATLAB `burnin:end` (1-based) -> `burnin-1:` (0-based)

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
                    cov_mat[r, col] = s2_eff * vcv[r, col] + vcv_homo[r, col]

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

        # Evaluate Chebyshev polynomials for VC and WC log price-dividend ratios
        pd_r = np.empty(periods, dtype=np.float64)
        pd_rf = np.empty(periods, dtype=np.float64)
        pd_r_wc = np.empty(periods, dtype=np.float64)
        pd_rf_wc = np.empty(periods, dtype=np.float64)

        tx = np.empty(n_1d, dtype=np.float64)
        ty = np.empty(n_1d, dtype=np.float64)

        for t in range(periods):
            sig_val = s2_q[t]
            if replace_sigma == 1 and sig_val < 1e-5:
                sig_val = 1e-5
            x_std = (x_q[t] - x_min) * inv_x_span - 1.0
            y_std = (sig_val - s2_min) * inv_s2_span - 1.0
            _cheb_1d_into(x_std, deg, tx)
            _cheb_1d_into(y_std, deg, ty)

            acc_r = 0.0
            acc_rf = 0.0
            acc_r_wc = 0.0
            acc_rf_wc = 0.0
            idx = 0
            # Column-major vec(tx * ty'): iy outer, ix inner
            for iy in range(n_1d):
                ty_val = ty[iy]
                for ix in range(n_1d):
                    b_val = tx[ix] * ty_val
                    acc_r += b_val * c_pd_vc_r[idx]
                    acc_rf += b_val * c_pd_vc_rf[idx]
                    acc_r_wc += b_val * c_pd_wc_r[idx]
                    acc_rf_wc += b_val * c_pd_wc_rf[idx]
                    idx += 1

            pd_r[t] = acc_r
            pd_rf[t] = acc_rf
            pd_r_wc[t] = acc_r_wc
            pd_rf_wc[t] = acc_rf_wc

        # Consumption & dividend levels, annual sums, and annual log PD ratios
        c_yearly = np.empty(n_years, dtype=np.float64)
        d_yearly = np.empty(n_years, dtype=np.float64)
        pd_r_yearly = np.empty(n_years, dtype=np.float64)
        pd_r_yearly_wc = np.empty(n_years, dtype=np.float64)

        c_cum = 0.0
        d_cum = 0.0
        for yr in range(n_years):
            c_sum = 0.0
            d_sum = 0.0
            base = yr * q_per_yr
            for q in range(q_per_yr):
                t_idx = base + q
                c_cum += c_q[t_idx]
                d_cum += d_q[t_idx]
                c_sum += math.exp(c_cum)
                d_sum += math.exp(d_cum)
            c_yearly[yr] = math.log(c_sum)
            d_yearly[yr] = math.log(d_sum)
            q4 = base + 3
            # d_cum at q == 3 is d_final_level_log(4*(yr+1))
            pd_r_yearly[yr] = pd_r[q4] + d_cum - d_yearly[yr]
            pd_r_yearly_wc[yr] = pd_r_wc[q4] + d_cum - d_yearly[yr]

        c_diff = np.empty(n_years - 1, dtype=np.float64)
        d_diff = np.empty(n_years - 1, dtype=np.float64)
        for yr in range(n_years - 1):
            c_diff[yr] = c_yearly[yr + 1] - c_yearly[yr]
            d_diff[yr] = d_yearly[yr + 1] - d_yearly[yr]

        # Quarterly returns -> annual simple percentage returns
        R_yr = np.empty(n_years, dtype=np.float64)
        Rf_yr = np.empty(n_years, dtype=np.float64)
        ep_yr = np.empty(n_years, dtype=np.float64)

        R_wc_yr = np.empty(n_years, dtype=np.float64)
        Rf_wc_yr = np.empty(n_years, dtype=np.float64)
        ep_wc_yr = np.empty(n_years, dtype=np.float64)

        for yr in range(n_years):
            base = yr * q_per_yr
            r_sum = 0.0
            rf_sum = 0.0
            r_wc_sum = 0.0
            rf_wc_sum = 0.0
            for q in range(q_per_yr):
                t_idx = base + q
                if t_idx > 0:
                    r_sum += math.log(math.exp(pd_r[t_idx]) + 1.0) - pd_r[t_idx - 1] + d_q[t_idx]
                    rf_sum += -pd_rf[t_idx - 1]
                    r_wc_sum += (
                        math.log(math.exp(pd_r_wc[t_idx]) + 1.0)
                        - pd_r_wc[t_idx - 1]
                        + d_q[t_idx]
                    )
                    rf_wc_sum += -pd_rf_wc[t_idx - 1]
            R_val = 100.0 * (math.exp(r_sum) - 1.0)
            Rf_val = 100.0 * (math.exp(rf_sum) - 1.0)
            R_yr[yr] = R_val
            Rf_yr[yr] = Rf_val
            ep_yr[yr] = R_val - Rf_val

            R_wc_val = 100.0 * (math.exp(r_wc_sum) - 1.0)
            Rf_wc_val = 100.0 * (math.exp(rf_wc_sum) - 1.0)
            R_wc_yr[yr] = R_wc_val
            Rf_wc_yr[yr] = Rf_wc_val
            ep_wc_yr[yr] = R_wc_val - Rf_wc_val

        # Summary statistics on post-burn-in slices
        ep_avg, _, _ = _mean_std_acf1(ep_yr, b_start, n_years)
        _, rm_std, _ = _mean_std_acf1(R_yr, b_start, n_years)
        rf_avg, rf_std, _ = _mean_std_acf1(Rf_yr, b_start, n_years)
        pd_avg, pd_std, pd_acf1 = _mean_std_acf1(pd_r_yearly, b_start, n_years)

        ep_wc_avg, _, _ = _mean_std_acf1(ep_wc_yr, b_start, n_years)
        _, rm_wc_std, _ = _mean_std_acf1(R_wc_yr, b_start, n_years)
        rf_wc_avg, rf_wc_std, _ = _mean_std_acf1(Rf_wc_yr, b_start, n_years)
        pd_wc_avg, pd_wc_std, pd_wc_acf1 = _mean_std_acf1(
            pd_r_yearly_wc, b_start, n_years
        )

        c_mean, c_std, c_acf1 = _mean_std_acf1(c_diff, b_start, n_years - 1)
        d_mean, d_std, d_acf1 = _mean_std_acf1(d_diff, b_start, n_years - 1)
        corr_cd = _pearson_corr(c_diff, d_diff, b_start, n_years - 1)

        out_vc_stats[i, 0] = ep_avg
        out_vc_stats[i, 1] = rm_std
        out_vc_stats[i, 2] = rf_avg
        out_vc_stats[i, 3] = rf_std
        out_vc_stats[i, 4] = pd_avg
        out_vc_stats[i, 5] = pd_std
        out_vc_stats[i, 6] = pd_acf1
        out_vc_stats[i, 7] = 100.0 * c_mean
        out_vc_stats[i, 8] = 100.0 * c_std
        out_vc_stats[i, 9] = c_acf1
        out_vc_stats[i, 10] = 100.0 * d_mean
        out_vc_stats[i, 11] = 100.0 * d_std
        out_vc_stats[i, 12] = d_acf1
        out_vc_stats[i, 13] = corr_cd

        out_wc_stats[i, 0] = ep_wc_avg
        out_wc_stats[i, 1] = rm_wc_std
        out_wc_stats[i, 2] = rf_wc_avg
        out_wc_stats[i, 3] = rf_wc_std
        out_wc_stats[i, 4] = pd_wc_avg
        out_wc_stats[i, 5] = pd_wc_std
        out_wc_stats[i, 6] = pd_wc_acf1


def _fmt_2f(val: float) -> str:
    """Format matching MATLAB `num2str(val, '%10.2f')` (which strips leading spaces on scalars)."""
    s = f"{float(val):.2f}"
    return "0.00" if s == "-0.00" else s


def run_simulation(
    grid_options: dict[str, Any],
    num_sims: int = 50000,
    periods: int = 344,
    burnin: int = 30,
    rng: np.random.Generator | None = None,
    batch_size: int = 10000,
    return_diagnostics: bool = False,
) -> list[list[str]] | tuple[list[list[str]], dict[str, Any]]:
    """Port of `run_simulation.m` accelerated with parallel Numba."""
    if rng is None:
        rng = np.random.default_rng(2025)

    vcv = np.array(grid_options["VCV"], dtype=np.float64, copy=True)
    vcv_homo = np.zeros((4, 4), dtype=np.float64)
    sim_case = int(grid_options["simulation_case"])
    if sim_case in (3, 4):
        # Exact lines 57-66 of `run_simulation.m`
        vcv[0, 1] = 0.0
        vcv[1, 0] = 0.0
        vcv[0, 0] = 0.0
        vcv[1, 1] = (
            float(grid_options["pi_x"]) ** 2 * float(grid_options["varphi_x"]) ** 2
            + float(grid_options["varphi_sigma"])
            * float(grid_options["pi_sigma"]) ** 2
        )
        varphi_c = float(grid_options["varphi_c"])
        varphi_d = float(grid_options["varphi_d"])
        pi_c = float(grid_options["pi_c"])
        vcv_homo[0, 0] = varphi_c**2
        vcv_homo[0, 1] = pi_c * (varphi_c**2)
        vcv_homo[1, 0] = pi_c * (varphi_c**2)
        vcv_homo[1, 1] = (pi_c**2) * (varphi_c**2) + (varphi_d**2)

    c_pd_vc_r = np.asarray(grid_options["coeffs_pd_vc_r"], dtype=np.float64).reshape(-1)
    c_pd_vc_rf = np.asarray(grid_options["coeffs_pd_vc_rf"], dtype=np.float64).reshape(-1)
    c_pd_wc_r = np.asarray(
        grid_options.get("coeffs_pd_wc_r", c_pd_vc_r), dtype=np.float64
    ).reshape(-1)
    c_pd_wc_rf = np.asarray(
        grid_options.get("coeffs_pd_wc_rf", c_pd_vc_rf), dtype=np.float64
    ).reshape(-1)

    vc_stats = np.empty((num_sims, 14), dtype=np.float64)
    wc_stats = np.empty((num_sims, 7), dtype=np.float64)

    mu_c = float(grid_options["mu_c"])
    mu_d = float(grid_options["mu_d"])
    phi_c = float(grid_options["phi_c"])
    phi_d = float(grid_options["phi_d"])
    rho_x = float(grid_options["rho_x"])
    rho_sigma = float(grid_options["rho_sigma"])
    x_min = float(grid_options["x_min"])
    x_max = float(grid_options["x_max"])
    s2_min = float(grid_options["sigma2_min"])
    s2_max = float(grid_options["sigma2_max"])
    deg = int(grid_options["approx_pol_degree"])

    offset = 0
    while offset < num_sims:
        cur_batch = min(batch_size, num_sims - offset)
        z_draws = rng.standard_normal((cur_batch, periods - 1, 4))
        _simulate_batch_kernel(
            z_draws,
            mu_c,
            mu_d,
            phi_c,
            phi_d,
            rho_x,
            rho_sigma,
            vcv,
            vcv_homo,
            0,  # replace_sigma = 0
            x_min,
            x_max,
            s2_min,
            s2_max,
            deg,
            c_pd_vc_r,
            c_pd_vc_rf,
            c_pd_wc_r,
            c_pd_wc_rf,
            burnin,
            vc_stats[offset : offset + cur_batch],
            wc_stats[offset : offset + cur_batch],
        )
        offset += cur_batch

    q_probs = [0.025, 0.05, 0.25, 0.75, 0.95, 0.975]
    # MATLAB `quantile` uses Hazen plotting positions ((i - 0.5) / n)
    medians = np.quantile(vc_stats, 0.5, axis=0, method="hazen")
    quantiles = np.quantile(vc_stats, q_probs, axis=0, method="hazen").T  # (14, 6)

    wc_medians = np.quantile(wc_stats, 0.5, axis=0, method="hazen")

    first_column = [
        "Moment",
        r"$E[R_m-R_f]$",
        r"$\sigma(R_m)$",
        r"$E[R_f]$",
        r"$\sigma(R_f)$",
        r"$E[pd]$",
        r"$\sigma(pd)$",
        r"$AC1(pd)$",
        r"$E[\Delta c]$",
        r"$\sigma(\Delta c)$",
        r"$AC1(\Delta c)$",
        r"$E[\Delta d]$",
        r"$\sigma(\Delta d)$",
        r"$AC1(\Delta d)$",
        r"$Corr(\Delta c, \Delta d)$",
    ]
    second_column = [
        "Data",
        7.09,
        20.28,
        0.57,
        2.86,
        3.36,
        0.45,
        0.87,
        1.93,
        2.16,
        0.45,
        1.15,
        11.05,
        0.21,
        0.55,
    ]
    headers = ["2.5%", "5%", "25%", "75%", "95%", "97.5%"]

    sim_results_table: list[list[str]] = []
    sim_results_table.append([first_column[0], str(second_column[0]), "Median", *headers])
    for idx in range(14):
        row = [
            first_column[idx + 1],
            _fmt_2f(float(second_column[idx + 1])),
            _fmt_2f(float(medians[idx])),
            *(_fmt_2f(float(quantiles[idx, q])) for q in range(6)),
        ]
        sim_results_table.append(row)

    if not return_diagnostics:
        return sim_results_table

    sim_diag = {
        "vc_medians": medians.tolist(),
        "wc_medians": wc_medians.tolist(),
        "max_vc_wc_median_diff": float(np.max(np.abs(medians[:7] - wc_medians))),
    }
    return sim_results_table, sim_diag
