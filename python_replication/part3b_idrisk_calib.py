"""Port of idrisk_calib/idio_and_perma_risk_dist.m.

Generates:
- Results/table1.tex
- Results/table3.tex
- Results/tableA1.tex
- Results/tableA2.tex
- Results/tableA7.tex
- Results/tableA8.tex
- Results/figure3.pdf
- Results/figure4.pdf
"""

from __future__ import annotations

from dataclasses import replace
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from idrisk.calib_moments import (
    ModelParams,
    get_ma_coeffs_trans,
    get_target_moments_v1,
    getmoments_3state_poissgammix2,
    parse_params_v3,
)
from idrisk.excel_io import (
    matlab_num2str,
    matlab_round,
    read_excel_range_cells,
    read_excel_range_numeric,
    read_excel_table,
)
from idrisk.fourier import getQ_poissgamgam2_mix
from part1_skewness_moments import (
    RECESSION_DATES,
    _add_recession_shading,
    _configure_matplotlib,
    _style_axes,
    run_part1,
)
from utils.texify import texify


def _format_cell_grid(
    grid: list[list[Any]],
    round_digits: int | None = None,
) -> list[list[str]]:
    """Convert raw openpyxl cell matrix to strings matching MATLAB readcell + round + num2str."""
    out: list[list[str]] = []
    for row in grid:
        out_row: list[str] = []
        for val in row:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                out_row.append("")
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                num = float(val)
                if round_digits is not None:
                    num = float(matlab_round(num, round_digits))
                out_row.append(matlab_num2str(num))
            else:
                out_row.append(str(val))
        out.append(out_row)
    return out


def _simulate_regime_density_mc(
    agg_changes: np.ndarray,
    intensities_bg: np.ndarray,
    p_tilde: ModelParams,
    ma_p_coeffs_1yr_notrans: np.ndarray,
    ma_p_coeffs_3yr: np.ndarray,
    ma_p_coeffs_5yr: np.ndarray,
    support_grid: np.ndarray,
    ma_length: int,
    omega_end_sim: float,
    max_x_sim: float,
    N_sim: int,
    nsim: int,
    rng: np.random.Generator,
    batch_size: int = 500,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Vectorized 10,000-draw Monte Carlo simulation of annual permanent income growth densities."""
    n_obs = agg_changes.shape[0]
    win_len = 7 + ma_length
    # Sample with replacement: shape (win_len, nsim)
    sampled_idx = rng.integers(0, n_obs, size=(win_len, nsim))

    sampled_means = ma_p_coeffs_1yr_notrans @ agg_changes[sampled_idx]  # (nsim,)
    # In MATLAB: tmp_intensity(:, 1, 1) = fitted_intensities_*(indtmp, 2) (good)
    #            tmp_intensity(:, 1, 2) = fitted_intensities_*(indtmp, 1) (bad)
    int_all = np.zeros((win_len, nsim, 2), dtype=np.float64)
    int_all[:, :, 0] = intensities_bg[sampled_idx, 1]
    int_all[:, :, 1] = intensities_bg[sampled_idx, 0]

    pdf_sum = np.zeros(support_grid.shape[0], dtype=np.float64)
    cdf_sum = np.zeros(support_grid.shape[0], dtype=np.float64)
    empty_q = np.array([], dtype=np.float64)

    for start in range(0, nsim, batch_size):
        end = min(start + batch_size, nsim)
        bsz = end - start
        int_batch = int_all[:, start:end, :]
        means_batch = sampled_means[start:end]

        _, _, _, sig_list, _, _, cdfs_list, pdfs_list = getQ_poissgamgam2_mix(
            int_batch,
            None,
            None,
            p_tilde,
            empty_q,
            omega_end_sim,
            max_x_sim,
            N_sim,
            ma_length,
            ma_p_coeffs_1yr_notrans,
            ma_p_coeffs_3yr,
            ma_p_coeffs_5yr,
            compute_densities=True,
        )
        sig_b = sig_list[0]  # (bsz,)
        pdf_b = pdfs_list[0] / sig_b[None, :]  # (N_sim, bsz)
        cdf_b = cdfs_list[0]  # (N_sim, bsz)

        # xtmp(:, b) = sig_b * linspace(-max_x_sim, max_x_sim, N_sim) + means_batch[b]
        x0 = -max_x_sim * sig_b + means_batch  # (bsz,)
        dx_b = sig_b * (2.0 * max_x_sim) / float(N_sim - 1)  # (bsz,)

        frac = (support_grid[:, None] - x0[None, :]) / dx_b[None, :]  # (n_supp, bsz)
        idx0 = np.clip(np.floor(frac).astype(np.int64), 0, N_sim - 2)
        weight = frac - idx0
        cols = np.arange(bsz, dtype=np.int64)[None, :]

        pdf_interp = pdf_b[idx0, cols] + (pdf_b[idx0 + 1, cols] - pdf_b[idx0, cols]) * weight
        cdf_interp = cdf_b[idx0, cols] + (cdf_b[idx0 + 1, cols] - cdf_b[idx0, cols]) * weight

        pdf_sum += np.sum(pdf_interp, axis=1)
        cdf_sum += np.sum(cdf_interp, axis=1)

    return pdf_sum / float(nsim), cdf_sum / float(nsim), float(np.mean(sampled_means))


def run_part3b(base_dir: Path | None = None, nsim: int = 10000, seed: int = 2025) -> dict[str, Any]:
    """Execute full Part 3b pipeline (idrisk_calib/idio_and_perma_risk_dist.m)."""
    root = Path(base_dir) if base_dir is not None else THIS_DIR
    dpath = root / "Data"
    rpath = root / "Results"
    ipath = root / "Intermediates"
    rpath.mkdir(parents=True, exist_ok=True)
    ipath.mkdir(parents=True, exist_ok=True)

    hd_pkl = ipath / "HD_post_v2.pkl"
    if hd_pkl.exists():
        with open(hd_pkl, "rb") as f:
            hd = pickle.load(f)
    else:
        hd = run_part1(root)

    combo_linidx2 = hd["combo_linidx2"]
    combo_linidx2_full = hd["combo_linidx2_full"]
    time_idx = hd["time_idx"]
    full_sample = hd["full_sample"]
    in_sample = hd["in_sample"]
    in_sample0 = hd["in_sample0"]
    year_gos = hd["year_gos"]

    # MATLAB std(combo_linidx2) uses ddof=1
    std_linidx2 = float(np.std(combo_linidx2, ddof=1))
    linidx_qtrly = combo_linidx2 / std_linidx2
    linidx_qtrly_fullsample = combo_linidx2_full / std_linidx2
    time_idx_unobs = time_idx[full_sample]

    recession_ind = np.isin(year_gos, [1979, 1989, 1999, 2006])
    expansion_ind = np.isin(year_gos, [1983, 1984, 1993, 1994, 2002])
    recession_ind_1yr = np.isin(
        year_gos, [1980, 1981, 1982, 1990, 1991, 2000, 2001, 2007, 2008, 2009]
    )
    expansion_ind_1yr = ~recession_ind_1yr

    bus_cycle_ind_5yr = np.column_stack([recession_ind[:-4], expansion_ind[:-4]])
    bus_cycle_ind_1yr = np.column_stack([recession_ind_1yr, expansion_ind_1yr])

    # 1. Fourier inversion at calibrated parameters
    params1 = np.array(
        [-2.0166, -2.0020, -0.0099, -4.3820, -0.5108, 0.4055, 0.0, 9.2103, 9.2103, -1.0498, -0.7985],
        dtype=np.float64,
    )
    ma_length = 2

    (
        target_moments,
        fitted_quantiles_5yr,
        fitted_intensities,
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        p,
    ) = getmoments_3state_poissgammix2(
        params1,
        linidx_qtrly,
        bus_cycle_ind_1yr,
        bus_cycle_ind_5yr,
        ma_length=ma_length,
        parse_params_fcn=parse_params_v3,
        target_mom_fcn=get_target_moments_v1,
        trim_both=1,
    )

    # 2. Compare fitted time series with data and tabulate Table 1 & Table A.7
    calibration_targets = read_excel_range_numeric(
        dpath / "Guvenen_Ozkan_Song_data.xlsx", "calibration_targets", "C2:C20"
    ).ravel()
    calibration_targets[5] = calibration_targets[5] - calibration_targets[4]

    gos_small = read_excel_table(dpath / "Guvenen_Ozkan_Song_data.xlsx", "GOS_data_small")
    year_gos_s = gos_small["year_gos"]
    xs_mean_1yr = gos_small["xs_mean_1yr"]
    xs_mean_3yr = gos_small["xs_mean_3yr"]
    xs_mean_5yr = gos_small["xs_mean_5yr"]
    p10_1yr, p50_1yr, p90_1yr = gos_small["p10_1yr"], gos_small["p50_1yr"], gos_small["p90_1yr"]
    p10_3yr, p50_3yr, p90_3yr = gos_small["p10_3yr"], gos_small["p50_3yr"], gos_small["p90_3yr"]
    p10_5yr, p50_5yr, p90_5yr = gos_small["p10_5yr"], gos_small["p50_5yr"], gos_small["p90_5yr"]

    n_yrs = len(year_gos_s)
    calibration_targets_time = np.zeros((n_yrs, 3, 3), dtype=np.float64)

    def _zscore_cols(mat: np.ndarray) -> np.ndarray:
        m = np.nanmean(mat, axis=0, keepdims=True)
        s = np.nanstd(mat, axis=0, ddof=1, keepdims=True)
        return (mat - m) / s

    calibration_targets_time[:, :, 0] = _zscore_cols(
        np.column_stack([xs_mean_1yr - p50_1yr, xs_mean_3yr - p50_3yr, xs_mean_5yr - p50_5yr])
    )
    calibration_targets_time[:, :, 1] = _zscore_cols(
        np.column_stack([p90_1yr - p50_1yr, p90_3yr - p50_3yr, p90_5yr - p50_5yr])
    )
    calibration_targets_time[:, :, 2] = _zscore_cols(
        np.column_stack([p50_1yr - p10_1yr, p50_3yr - p10_3yr, p50_5yr - p10_5yr])
    )

    def _std_diff(series: np.ndarray, target: np.ndarray) -> float:
        z = (series - np.mean(series)) / np.std(series, ddof=1)
        return float(np.std(z - target, ddof=1))

    obj2 = np.zeros(12, dtype=np.float64)
    # Mean - median
    obj2[0] = _std_diff(-fitted_quantiles_1yr[:, 2], calibration_targets_time[:, 0, 0])
    obj2[1] = _std_diff(-fitted_quantiles_3yr[:, 2], calibration_targets_time[:-2, 1, 0])
    obj2[2] = _std_diff(-fitted_quantiles_5yr[:, 2], calibration_targets_time[:-4, 2, 0])
    # Right tail (90-50)
    obj2[3] = _std_diff(
        fitted_quantiles_1yr[:, 4] - fitted_quantiles_1yr[:, 2], calibration_targets_time[:, 0, 1]
    )
    obj2[4] = _std_diff(
        fitted_quantiles_3yr[:, 4] - fitted_quantiles_3yr[:, 2], calibration_targets_time[:-2, 1, 1]
    )
    obj2[5] = _std_diff(
        fitted_quantiles_5yr[:, 4] - fitted_quantiles_5yr[:, 2], calibration_targets_time[:-4, 2, 1]
    )
    # Left tail (50-10)
    obj2[6] = _std_diff(
        fitted_quantiles_1yr[:, 2] - fitted_quantiles_1yr[:, 0], calibration_targets_time[:, 0, 2]
    )
    obj2[7] = _std_diff(
        fitted_quantiles_3yr[:, 2] - fitted_quantiles_3yr[:, 0], calibration_targets_time[:-2, 1, 2]
    )
    obj2[8] = _std_diff(
        fitted_quantiles_5yr[:, 2] - fitted_quantiles_5yr[:, 0], calibration_targets_time[:-4, 2, 2]
    )

    # Kelley's skewness
    t_left = np.column_stack([p50_1yr - p10_1yr, p50_3yr - p10_3yr, p50_5yr - p10_5yr])
    t_right = np.column_stack([p90_1yr - p50_1yr, p90_3yr - p50_3yr, p90_5yr - p50_5yr])
    kskew_targets = _zscore_cols((t_right - t_left) / (t_left + t_right))

    for h_idx, (fq, targ) in enumerate(
        [
            (fitted_quantiles_1yr, kskew_targets[:, 0]),
            (fitted_quantiles_3yr, kskew_targets[:-2, 1]),
            (fitted_quantiles_5yr, kskew_targets[:-4, 2]),
        ]
    ):
        fl = fq[:, 2] - fq[:, 0]
        fr = fq[:, 4] - fq[:, 2]
        obj2[9 + h_idx] = _std_diff((fr - fl) / (fl + fr), targ)

    r2s = 1.0 - (obj2 ** 2)

    # Table A.7
    param_est_table = [
        [
            r"$\lambda_{0g}$",
            f"{matlab_num2str(100.0 * p.lambda_0g, '% 10.2f')}\\%",
            "Average quarterly intensity of large positive shocks",
        ],
        [
            r"$\lambda_{0b}$",
            f"{matlab_num2str(100.0 * p.lambda_0b, '% 10.2f')}\\%",
            "Average quarterly intensity of large negative shocks",
        ],
        [
            r"$\lambda_{1}$",
            f"{matlab_num2str(100.0 * p.lambda_1b, '% 10.2f')}\\%",
            "Sensitivity of quarterly intensity of large shocks to a one standard",
        ],
        [
            "",
            "",
            "deviation shock to business cycle factor",
        ],
        [
            r"$\mu_s$",
            f"{matlab_num2str(100.0 * p.mu_g, '% 10.1f')}\\%",
            "Absolute value of average change in log wages given a large shock",
        ],
        [
            r"$\sigma_s$",
            f"{matlab_num2str(100.0 * p.sigma_g, '% 10.1f')}\\%",
            "Standard deviation of a large shock to wages",
        ],
        [
            r"$\sigma_n$",
            f"{matlab_num2str(100.0 * abs(p.sigma_n), '% 10.2f')}\\%",
            "Standard deviation of quarterly state-independent permanent shock",
        ],
        [
            r"$\sigma_\epsilon$",
            f"{matlab_num2str(100.0 * abs(p.sigma_e), '% 10.1f')}\\%",
            "Standard deviation of annual state-independent temporary shock",
        ],
        [
            r"$\rho$",
            f"{matlab_num2str(100.0 * abs(p.phi_ma), '% 10.0f')}\\%",
            "State-dependent mean of transitory shock (MA parameter)",
        ],
    ]
    texify(rpath / "tableA7.tex", param_est_table)

    # Table 1
    goodness_of_fit_table: list[list[str]] = [["" for _ in range(8)] for _ in range(16)]
    goodness_of_fit_table[0][5] = "Mean - 50 Percentile"
    goodness_of_fit_table[3][5] = "50-10 Percentile Spread"
    goodness_of_fit_table[6][5] = "90-50 Percentile Spread"
    goodness_of_fit_table[9][5] = "Kelley skewness"
    for j in range(12):
        goodness_of_fit_table[j][7] = matlab_num2str(r2s[j], "% 10.3f")
        rem = (j + 1) % 3
        if rem == 1:
            goodness_of_fit_table[j][6] = "1 yr"
        elif rem == 2:
            goodness_of_fit_table[j][6] = "3 yr"
        else:
            goodness_of_fit_table[j][6] = "5 yr"

    cf = np.column_stack([target_moments, calibration_targets])
    cross_section_stats = np.vstack(
        [
            cf[8:10, :],
            cf[9, :] - cf[8, :],
            cf[10:12, :],
            cf[11, :] - cf[10, :],
            cf[[12, 13, 14, 15, 18], :],
            cf[0, :],
            cf[4, :] / 100.0,
            cf[4, :] / 100.0 + cf[5, :] / 100.0,
            cf[5, :] / 100.0,
            cf[6, :] + 3.0,
        ]
    )
    cross_section_labels = [
        "50-10 Percentile Spread",
        " ",
        " ",
        "90-50 Percentile Spread",
        " ",
        " ",
        "50-25 Percentile Spread",
        "75-50 Percentile Spread",
        "95-50 Percentile Spread",
        "99-50 Percentile Spread",
        "90-10 Percentile Spread",
        "Standard Deviation",
        "Skewness (Moment)",
        " ",
        " ",
        "Kurtosis",
    ]
    periods = [
        "5 yr E",
        "5 yr R",
        "5 yr R-E",
        "5 yr E",
        "5 yr R",
        "5 yr R-E",
        "5 yr R-E",
        "5 yr R-E",
        "5 yr R-E",
        "5 yr R-E",
        "1 yr E",
        "5 yr E",
        "5 yr E",
        "5 yr R",
        "5 yr R-E",
        "5 yr",
    ]
    for j in range(16):
        goodness_of_fit_table[j][0] = cross_section_labels[j]
        goodness_of_fit_table[j][1] = periods[j]
        goodness_of_fit_table[j][2] = matlab_num2str(cross_section_stats[j, 1], "% 10.2f")
        goodness_of_fit_table[j][3] = matlab_num2str(cross_section_stats[j, 0], "% 10.2f")

    texify(rpath / "table1.tex", goodness_of_fit_table)

    # 3. Figure 3: Poisson intensities and quantile level curves
    intensities_g_fullsample = np.maximum(p.lambda_0g + linidx_qtrly_fullsample * p.lambda_1g, 0.0)
    intensities_b_fullsample = np.maximum(
        p.lambda_0b - (intensities_g_fullsample - p.lambda_0g), 0.0
    )
    intensities_g_fullsample = p.lambda_0g - (intensities_b_fullsample - p.lambda_0b)
    fitted_intensities_fullsample = np.column_stack(
        [intensities_b_fullsample, intensities_g_fullsample]
    )

    ma_p_coeffs_1yr, ma_p_coeffs_3yr, ma_p_coeffs_5yr = get_ma_coeffs_trans(p.phi_ma, ma_length)

    offset = max(ma_length - 1, 0)
    L_full = len(linidx_qtrly_fullsample)
    n_prep = L_full - (7 + offset)
    intensities_prep_vec = np.zeros((7 + ma_length, n_prep, 2), dtype=np.float64)
    for j_1based in range(1, L_full + 1):
        if j_1based > 7 + offset:
            col = j_1based - 7 - offset - 1
            s0 = j_1based - 1
            idx_win = np.arange(s0, s0 - (7 + ma_length), -1, dtype=np.int64)
            intensities_prep_vec[:, col, 0] = intensities_g_fullsample[idx_win]
            intensities_prep_vec[:, col, 1] = intensities_b_fullsample[idx_win]

    qind_fig3 = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975], dtype=np.float64)
    omega_end = 20.0
    max_x = 9.0
    N_base = 1024
    graph_qtiles_1yr, _, _, _, _, _, _, _ = getQ_poissgamgam2_mix(
        intensities_prep_vec,
        None,
        None,
        p,
        qind_fig3,
        omega_end,
        max_x,
        N_base,
        ma_length,
        ma_p_coeffs_1yr,
        ma_p_coeffs_3yr,
        ma_p_coeffs_5yr,
    )

    _configure_matplotlib()
    fig3, (ax3_a, ax3_b) = plt.subplots(2, 1, figsize=(8.2, 7.3))
    plt.subplots_adjust(hspace=0.32)

    l_bad, = ax3_a.plot(
        time_idx_unobs,
        fitted_intensities_fullsample[:, 0],
        color=(0.0, 0.0, 0.5),
        linestyle="-",
        linewidth=2.0,
        label="Bad",
        zorder=3,
    )
    l_good, = ax3_a.plot(
        time_idx_unobs,
        fitted_intensities_fullsample[:, 1],
        color=(0.6, 0.6, 0.6),
        linestyle="-.",
        linewidth=2.0,
        label="Good",
        zorder=3,
    )
    l_bad_untrunc, = ax3_a.plot(
        time_idx_unobs,
        p.lambda_0b - linidx_qtrly_fullsample * p.lambda_1b,
        color=(0.0, 0.0, 0.5),
        linestyle=":",
        linewidth=2.0,
        label="Bad (not truncated)",
        zorder=3,
    )
    _style_axes(ax3_a, (1962.0, 2012.0), (0.0, 0.0275))
    ax3_a.set_xticks(np.arange(1965, 2015, 5))
    ax3_a.set_yticks(np.round(np.arange(0.0, 0.026, 0.005), 4))
    _add_recession_shading(ax3_a, (1962.0, 2012.0))
    ax3_a.set_ylabel("Quarterly intensity")
    ax3_a.set_title("Panel A: Quarterly poisson intensities for large shocks", fontweight="bold")
    leg3_a = ax3_a.legend(
        handles=[l_bad, l_good, l_bad_untrunc],
        loc="upper left",
        ncol=3,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.8,
        columnspacing=1.2,
    )
    leg3_a.get_frame().set_linewidth(0.6)

    t_fig3_b = time_idx_unobs[5:-3]
    med_q = graph_qtiles_1yr[:, 4]
    specs_b = [
        (3, 5, "Q25/75", (0.0, 0.0, 0.5), "-"),
        (2, 6, "Q10/90", (0.6, 0.6, 0.6), "-"),
        (1, 7, "Q5/95", (0.0, 0.0, 0.5), ":"),
        (0, 8, "Q2.5/97.5", (0.6, 0.6, 0.6), ":"),
    ]
    handles_b = []
    for low_i, high_i, label_q, col_q, ls_q in specs_b:
        h_line, = ax3_b.plot(
            t_fig3_b,
            graph_qtiles_1yr[:, low_i] - med_q,
            color=col_q,
            linestyle=ls_q,
            linewidth=2.0,
            label=label_q,
            zorder=3,
        )
        ax3_b.plot(
            t_fig3_b,
            graph_qtiles_1yr[:, high_i] - med_q,
            color=col_q,
            linestyle=ls_q,
            linewidth=2.0,
            zorder=3,
        )
        handles_b.append(h_line)

    ax3_b.plot(t_fig3_b, np.zeros_like(t_fig3_b), color=(0.0, 0.0, 0.0), linewidth=0.8, zorder=2)
    _style_axes(ax3_b, (1962.0, 2012.0), (-0.95, 0.65))
    ax3_b.set_xticks(np.arange(1965, 2015, 5))
    ax3_b.set_yticks(np.round(np.arange(-0.8, 0.65, 0.2), 2))
    _add_recession_shading(ax3_b, (1962.0, 2012.0))
    ax3_b.set_ylabel("Annual wage growth rates (relative to median)", fontsize=9.5)
    ax3_b.set_title(
        "Panel B: Implied cross-sectional distributions of annual wage growth (F12M / L12M)",
        fontweight="bold",
    )
    leg3_b = ax3_b.legend(
        handles=handles_b,
        loc="lower left",
        ncol=4,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.8,
        columnspacing=1.2,
    )
    leg3_b.get_frame().set_linewidth(0.6)

    fig3.savefig(rpath / "figure3.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig3)

    # 4. Figure 4: 10,000 Monte Carlo simulated log density of permanent income growth
    wx = read_excel_table(dpath / "Wu and Xia factors.xlsx", "wu_xia_factors.csv")
    real_comp_gth = wx["real_comp_gth"]
    nber_rec_flag = wx["nber_rec_flag"]

    subset_idx = np.concatenate([in_sample0, in_sample])
    comp_gth_subset = real_comp_gth[subset_idx]

    n_5yr = fitted_quantiles_5yr.shape[0]
    real_comp_gth_wma5 = np.zeros(n_5yr, dtype=np.float64)
    for j_1based in range(1, n_5yr + 1):
        qtridx_1based = 4 * (j_1based + 4) + 4 + offset
        s0 = qtridx_1based - 1
        win = np.arange(s0, s0 - (23 + ma_length), -1, dtype=np.int64)
        real_comp_gth_wma5[j_1based - 1] = float(comp_gth_subset[win] @ ma_p_coeffs_5yr)

    med_level_targets = (
        read_excel_range_numeric(dpath / "Guvenen_Ozkan_Song_data.xlsx", "Summary table", "F3:F4")
        .ravel()
        / 100.0
    )
    exp_5_mask = bus_cycle_ind_5yr[:, 1].astype(bool)
    rec_5_mask = bus_cycle_ind_5yr[:, 0].astype(bool)
    med_reg_yy = med_level_targets - np.array(
        [
            np.mean(fitted_quantiles_5yr[exp_5_mask, 2]),
            np.mean(fitted_quantiles_5yr[rec_5_mask, 2]),
        ]
    )
    med_reg_xx = np.column_stack(
        [
            np.full(2, np.sum(ma_p_coeffs_5yr)),
            np.array(
                [
                    np.mean(real_comp_gth_wma5[exp_5_mask]),
                    np.mean(real_comp_gth_wma5[rec_5_mask]),
                ]
            ),
        ]
    )
    med_beta_coeffs = np.linalg.solve(med_reg_xx, med_reg_yy)

    nber_rec_flag_subset = nber_rec_flag[subset_idx]
    agg_wage_changes = med_beta_coeffs[0] + med_beta_coeffs[1] * comp_gth_subset
    rec_q_mask = nber_rec_flag_subset == 1.0
    exp_q_mask = nber_rec_flag_subset == 0.0

    fitted_intensities_rec = fitted_intensities[rec_q_mask, :]
    agg_wage_changes_rec = agg_wage_changes[rec_q_mask]
    fitted_intensities_exp = fitted_intensities[exp_q_mask, :]
    agg_wage_changes_exp = agg_wage_changes[exp_q_mask]

    support_density_graph2 = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.01), 10)
    p_tilde = replace(p, sigma_e=0.0, phi_ma=0.0)
    ma_p_coeffs_1yr_notrans = np.concatenate(
        [
            np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25], dtype=np.float64),
            np.zeros(ma_length, dtype=np.float64),
        ]
    )

    rng = np.random.default_rng(seed)
    t_mc_start = time.perf_counter()
    sim_densities_all, _, agg_mean_all = _simulate_regime_density_mc(
        agg_wage_changes,
        fitted_intensities,
        p_tilde,
        ma_p_coeffs_1yr_notrans,
        ma_p_coeffs_3yr,
        ma_p_coeffs_5yr,
        support_density_graph2,
        ma_length,
        omega_end_sim=10.0 * omega_end,
        max_x_sim=max_x * 1.5,
        N_sim=N_base * 16,
        nsim=nsim,
        rng=rng,
    )
    sim_densities_exp, _, agg_mean_exp = _simulate_regime_density_mc(
        agg_wage_changes_exp,
        fitted_intensities_exp,
        p_tilde,
        ma_p_coeffs_1yr_notrans,
        ma_p_coeffs_3yr,
        ma_p_coeffs_5yr,
        support_density_graph2,
        ma_length,
        omega_end_sim=10.0 * omega_end,
        max_x_sim=max_x * 1.5,
        N_sim=N_base * 16,
        nsim=nsim,
        rng=rng,
    )
    sim_densities_rec, _, agg_mean_rec = _simulate_regime_density_mc(
        agg_wage_changes_rec,
        fitted_intensities_rec,
        p_tilde,
        ma_p_coeffs_1yr_notrans,
        ma_p_coeffs_3yr,
        ma_p_coeffs_5yr,
        support_density_graph2,
        ma_length,
        omega_end_sim=10.0 * omega_end,
        max_x_sim=max_x * 1.5,
        N_sim=N_base * 16,
        nsim=nsim,
        rng=rng,
    )
    mc_elapsed = time.perf_counter() - t_mc_start
    agg_means = np.array([agg_mean_all, agg_mean_exp, agg_mean_rec], dtype=np.float64)

    fig4, ax4 = plt.subplots(figsize=(8.0, 4.1))
    l_exp, = ax4.plot(
        support_density_graph2,
        np.log(sim_densities_exp),
        color=(0.0, 0.0, 0.5),
        linestyle="-",
        linewidth=3.0,
        label="Expansions",
        zorder=3,
    )
    l_rec, = ax4.plot(
        support_density_graph2,
        np.log(sim_densities_rec),
        color=(0.5, 0.0, 0.0),
        linestyle="-.",
        linewidth=3.0,
        label="Recessions",
        zorder=3,
    )
    ax4.axvline(agg_means[1], color=(0.0, 0.0, 0.5), linestyle="--", linewidth=1.5, zorder=2)
    ax4.axvline(agg_means[2], color=(0.5, 0.0, 0.0), linestyle="--", linewidth=1.5, zorder=2)

    _style_axes(ax4, (-1.0, 1.0), (-6.0, 3.0))
    ax4.set_xticks(np.round(np.arange(-1.0, 1.01, 0.2), 2))
    ax4.set_yticks(np.arange(-6, 4, 1))
    ax4.set_xlabel("Annual log income growth")
    ax4.set_ylabel("Log density")
    ax4.text(
        agg_means[1] + 0.02,
        -5.3,
        r"$\leftarrow$ Change in mean",
        fontsize=10,
        color=(0.5, 0.0, 0.0),
    )
    leg4 = ax4.legend(
        handles=[l_exp, l_rec],
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.8,
    )
    leg4.get_frame().set_linewidth(0.6)
    fig4.savefig(rpath / "figure4.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig4)

    # 5. Summary statistics tables: Table 3, Table A.1, Table A.2, Table A.8
    calib_comparison = _format_cell_grid(
        read_excel_range_cells(dpath / "state_vector_comparison_table.xlsx", "Sheet1", "A1:D14"),
        round_digits=None,
    )
    texify(rpath / "table3.tex", calib_comparison)

    summ_stats_short = _format_cell_grid(
        read_excel_range_cells(dpath / "Guvenen_Ozkan_Song_data.xlsx", "Summary table (2)", "B2:I17"),
        round_digits=2,
    )
    texify(rpath / "tableA1.tex", summ_stats_short)

    summ_stats_wide = _format_cell_grid(
        read_excel_range_cells(dpath / "Guvenen_Ozkan_Song_data.xlsx", "Summary table", "B2:I25"),
        round_digits=2,
    )
    texify(rpath / "tableA2.tex", summ_stats_wide)

    nondiv_income = _format_cell_grid(
        read_excel_range_cells(dpath / "PikettySaezCalcs.xlsx", "LS calcs", "P109:V122"),
        round_digits=1,
    )
    texify(rpath / "tableA8.tex", nondiv_income)

    return {
        "target_moments": target_moments,
        "calibration_targets": calibration_targets,
        "r2s": r2s,
        "params": p,
        "agg_means": agg_means,
        "sim_densities_exp": sim_densities_exp,
        "sim_densities_rec": sim_densities_rec,
        "sim_densities_all": sim_densities_all,
        "mc_elapsed_sec": mc_elapsed,
    }


def main() -> None:
    res = run_part3b()
    print(f"[Part 3b] Done. 10,000 x 3 MC simulations completed in {res['mc_elapsed_sec']:.2f}s")
    print(f"[Part 3b] Time-series R2s: {np.round(res['r2s'], 3)}")
    print(f"[Part 3b] Simulated mean log growth (All, Exp, Rec): {np.round(res['agg_means'], 4)}")


if __name__ == "__main__":
    main()
