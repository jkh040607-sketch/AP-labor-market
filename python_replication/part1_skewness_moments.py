"""Port of a_matlab_pt1.m and idrisk_calib/skewness_fit_and_moments.m.

Generates:
- Intermediates/skew_indices_hd2.csv
- Intermediates/HD_post_v2.pkl
- Results/tableA4.tex
- Results/tableA5.tex
- Results/figure1panelA.pdf, figure1panelB.pdf, figure1panelC.pdf
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as scipy_beta

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from idrisk.excel_io import (
    matlab_num2str,
    matlab_round,
    read_excel_range_numeric,
    read_excel_table,
)
from idrisk.skewness_midas import (
    estimate_3prf,
    get_midas_ma_coeffs,
    skewreg_midas_obj,
)
from utils.texify import csvwrite_with_headers, texify


RECESSION_DATES = np.array(
    [
        [1926 + 10 / 12, 1927 + 11 / 12],
        [1929 + 8 / 12, 1933 + 3 / 12],
        [1937 + 5 / 12, 1938 + 6 / 12],
        [1945 + 2 / 12, 1945 + 10 / 12],
        [1948 + 11 / 12, 1949 + 10 / 12],
        [1953 + 7 / 12, 1954 + 5 / 12],
        [1957 + 8 / 12, 1958 + 4 / 12],
        [1960 + 4 / 12, 1961 + 2 / 12],
        [1969 + 12 / 12, 1970 + 11 / 12],
        [1973 + 11 / 12, 1975 + 3 / 12],
        [1980 + 1 / 12, 1980 + 7 / 12],
        [1981 + 7 / 12, 1982 + 11 / 12],
        [1990 + 7 / 12, 1991 + 3 / 12],
        [2001 + 3 / 12, 2001 + 11 / 12],
        [2007 + 12 / 12, 2009 + 6 / 12],
    ],
    dtype=np.float64,
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    )


def _add_recession_shading(ax: plt.Axes, xlim: tuple[float, float]) -> None:
    for start, finish in RECESSION_DATES:
        if finish < xlim[0] or start > xlim[1]:
            continue
        ax.axvspan(
            max(start, xlim[0]),
            min(finish, xlim[1]),
            facecolor=(0.75, 0.85, 1.0),
            edgecolor="none",
            zorder=0,
        )


def _style_axes(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#d9d9d9", linestyle="-", linewidth=0.6)
    ax.xaxis.grid(False)
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        length=4,
        width=0.7,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)


def build_lag_trans_matrix() -> tuple[np.ndarray, list[list[str]]]:
    """Build 8 x 46 MIDAS lag transformation matrix and Table A.4 cell array."""
    cols: list[np.ndarray] = []
    midas_maxlag = 8
    for j in range(1, 5):
        new_vec = np.concatenate([np.ones(j), np.zeros(midas_maxlag - j)])
        if j < 4:
            cols.append(new_vec.copy())
        if j > 1:
            vec2 = new_vec.copy()
            vec2[: j - 1] = 0.0
            cols.append(vec2)

    alphas = [0.1, 1.0, 3.0, 5.0]
    betas = [9.0, 7.0, 5.0, 3.0, 1.0]
    abcissae1 = np.arange(1, 9, dtype=np.float64) / 9.0
    abcissae2 = np.arange(1, 5, dtype=np.float64) / 5.0

    for a in alphas:
        for b in betas:
            tmp1 = scipy_beta.pdf(abcissae1, a, b)
            tmp2 = scipy_beta.pdf(abcissae2, a, b)
            tmp1 = tmp1 / np.sum(tmp1)
            tmp2 = tmp2 / np.sum(tmp2)
            cols.append(np.concatenate([tmp2, np.zeros(4, dtype=np.float64)]))
            cols.append(tmp1)

    lag_trans_matrix = np.column_stack(cols)  # (8, 46)

    lag_trans_matrix_out: list[list[str]] = []
    tmp1_pending: list[str] = []
    for j_zero in range(lag_trans_matrix.shape[1]):
        j_one = j_zero + 1
        tmp = lag_trans_matrix[:, j_zero]
        if j_one <= 6:
            r1 = [str(int(v)) for v in matlab_round(100.0 * tmp[:4], 0)]
            lag_trans_matrix_out.append(r1 + [""] * 9)
        elif j_one % 2 == 1:
            tmp1_pending = [str(int(v)) for v in matlab_round(100.0 * tmp[:4], 0)]
        else:
            r2 = [str(int(v)) for v in matlab_round(100.0 * tmp, 0)]
            lag_trans_matrix_out.append(tmp1_pending + [""] + r2)

    return lag_trans_matrix, lag_trans_matrix_out


def _build_window_index_arrays(t1_len: int, ma_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute 0-based index matrices matching lines 331-337 of skewness_fit_and_moments.m.

    Returns
    -------
    idx1 : int array of shape (33, 7 + ma_length)
    idx5 : int array of shape (29, 23 + ma_length)
    """
    offset = ma_length - 1
    idx1_rows = []
    idx5_rows = []
    for t in range(1, t1_len + 1):
        # MATLAB 1-based: (4*t + 4 + offset) : -1 : (4*t - 3)
        s1 = 4 * t + 4 + offset - 1
        e1 = 4 * t - 3 - 1
        idx1_rows.append(np.arange(s1, e1 - 1, -1, dtype=np.int64))
        if t < t1_len - 3:
            s5 = 4 * t + 20 + offset - 1
            e5 = 4 * t - 3 - 1
            idx5_rows.append(np.arange(s5, e5 - 1, -1, dtype=np.int64))
    return np.vstack(idx1_rows), np.vstack(idx5_rows)


def _populate_xx_from_xsp(x_sp: np.ndarray, t1_len: int, ma_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of XX_1, XX_5 population for skewreg_midas_obj."""
    idx1, idx5 = _build_window_index_arrays(t1_len, ma_length)
    if x_sp.ndim == 1:
        x_sp = x_sp[None, :]
    n_pred = x_sp.shape[0]
    XX_1 = np.zeros((t1_len, 7 + ma_length, n_pred), dtype=np.float64)
    XX_5 = np.zeros((t1_len, 23 + ma_length, n_pred), dtype=np.float64)
    for j in range(n_pred):
        xtmp = x_sp[j, :]
        XX_1[:, :, j] = xtmp[idx1]
        XX_5[: t1_len - 4, :, j] = xtmp[idx5]
    return XX_1, XX_5


def run_part1(base_dir: Path | None = None) -> dict[str, Any]:
    """Execute full Part 1 pipeline (a_matlab_pt1.m / skewness_fit_and_moments.m)."""
    root = Path(base_dir) if base_dir is not None else THIS_DIR
    dpath = root / "Data"
    rpath = root / "Results"
    ipath = root / "Intermediates"
    rpath.mkdir(parents=True, exist_ok=True)
    ipath.mkdir(parents=True, exist_ok=True)

    # 1. Read GOS_data_small2
    gos = read_excel_table(dpath / "Guvenen_Ozkan_Song_data.xlsx", "GOS_data_small2")
    year_gos = gos["year_gos"]
    s_9050_1yr = gos["s_9050_1yr"]
    s_5010_1yr = gos["s_5010_1yr"]
    sd_1yr = gos["sd_1yr"]
    skew_1yr = gos["skew_1yr"]
    s_9050_5yr = gos["s_9050_5yr"]
    s_5010_5yr = gos["s_5010_5yr"]
    sd_5yr = gos["sd_5yr"]
    skew_5yr = gos["skew_5yr"]

    thirdmom_1yr = skew_1yr * (sd_1yr ** 1.5)
    thirdmom_5yr = skew_5yr * (sd_5yr ** 1.5)
    std_thirdmom_5yr = (thirdmom_5yr - np.nanmean(thirdmom_5yr)) / np.nanstd(thirdmom_5yr, ddof=1)
    std_thirdmom_1yr = (thirdmom_1yr - np.mean(thirdmom_1yr)) / np.std(thirdmom_1yr, ddof=1)

    sk90_5yr = (s_9050_5yr - s_5010_5yr) / (s_9050_5yr + s_5010_5yr)
    sk90_1yr = (s_9050_1yr - s_5010_1yr) / (s_9050_1yr + s_5010_1yr)
    s_9010_1yr = s_9050_1yr + s_5010_1yr
    std_sk90_5yr = (sk90_5yr - np.nanmean(sk90_5yr)) / np.nanstd(sk90_5yr, ddof=1)
    std_sk90_1yr = (sk90_1yr - np.nanmean(sk90_1yr)) / np.nanstd(sk90_1yr, ddof=1)
    std_s_9010_1yr = (s_9010_1yr - np.nanmean(s_9010_1yr)) / np.nanstd(s_9010_1yr, ddof=1)

    # 2. Lag transformation matrix & Table A.4
    lag_trans_matrix, lag_trans_matrix_out = build_lag_trans_matrix()
    texify(rpath / "tableA4.tex", lag_trans_matrix_out)

    # 3. Read Wu and Xia factors (quarterly and monthly MA)
    wx = read_excel_table(dpath / "Wu and Xia factors.xlsx", "wu_xia_factors.csv")
    yy = wx["yy"]
    qq = wx["qq"]
    time_idx = yy + qq / 4.0 - 1.0 / 8.0

    in_sample = np.where((time_idx > 1978.0) & (time_idx < 2012.0))[0]
    time_trend = (in_sample - in_sample[0]) / float(in_sample[-1] - in_sample[0])

    nvar = 109
    ntrans = lag_trans_matrix.shape[1]
    ma_length = 2
    in_sample0 = np.arange(in_sample[0] - (ma_length - 1), in_sample[0], dtype=np.int64)
    ntrim = 50
    full_sample = np.arange(7, len(time_idx), dtype=np.int64)  # MATLAB 8:length(time_idx)

    wx_ma = read_excel_table(dpath / "Wu and Xia factors.xlsx", "wu_xia_factors_ma.csv")
    yy_ma = wx_ma["yy_ma"]
    mm_ma = wx_ma["mm_ma"]
    time_idx_ma = yy_ma + mm_ma / 12.0 - 1.0 / 24.0
    full_sample_ma = np.arange(21, len(time_idx_ma), dtype=np.int64)  # MATLAB 22:length(time_idx_ma)
    lag_trans_matrix_ma = np.kron(lag_trans_matrix, np.array([[1.0], [0.0], [0.0]]))[:-2, :]

    midas_transformed_vars = np.zeros((len(in_sample), ntrans, nvar), dtype=np.float64)
    midas_transformed_vars_full = np.zeros((len(full_sample), ntrans, nvar), dtype=np.float64)
    midas_transformed_vars0 = np.zeros((len(in_sample0), ntrans, nvar), dtype=np.float64)
    midas_transformed_vars_fullma = np.zeros((len(full_sample_ma), ntrans, nvar), dtype=np.float64)

    for j in range(nvar):
        vj = wx[f"v{j + 1}"]
        xx_tmp = np.column_stack([vj[in_sample - kk] for kk in range(8)])
        xxf_tmp = np.column_stack([vj[full_sample - kk] for kk in range(8)])
        xx0_tmp = np.column_stack([vj[in_sample0 - kk] for kk in range(8)])

        midas_transformed_vars[:, :, j] = xx_tmp @ lag_trans_matrix
        midas_transformed_vars_full[:, :, j] = xxf_tmp @ lag_trans_matrix
        midas_transformed_vars0[:, :, j] = xx0_tmp @ lag_trans_matrix

        v_maj = wx_ma[f"v_ma{j + 1}"]
        xx_tmp_ma = np.column_stack([v_maj[full_sample_ma - kk] for kk in range(22)])
        midas_transformed_vars_fullma[:, :, j] = xx_tmp_ma @ lag_trans_matrix_ma

    # 4. Targets & categories
    targets_1yr = np.column_stack([s_5010_1yr, s_9050_1yr, sd_1yr ** 2, skew_1yr * (sd_1yr ** 1.5)])
    targets_5yr = np.column_stack(
        [
            s_5010_5yr[:-4],
            s_9050_5yr[:-4],
            sd_5yr[:-4] ** 2,
            skew_5yr[:-4] * (sd_5yr[:-4] ** 1.5),
        ]
    )
    t1_len = targets_1yr.shape[0]  # 33
    t5_len = targets_5yr.shape[0]  # 29

    vcategories = read_excel_range_numeric(
        dpath / "Wu and Xia factors.xlsx", "wu_xia_categories", "A2:A110"
    ).ravel().astype(int)
    ncat = int(np.max(vcategories))

    rho_grid = np.round(np.arange(0.0, 0.85 + 1e-9, 0.005), 10)
    n_rho = len(rho_grid)
    combo_ssr = np.zeros(n_rho, dtype=np.float64)
    combo_ssr2 = np.zeros(n_rho, dtype=np.float64)
    combo_r2 = np.zeros((n_rho, 2), dtype=np.float64)
    sub_combo_r2 = np.zeros((ncat, 2, n_rho), dtype=np.float64)
    all_subindices: list[np.ndarray] = []

    Y_ols = np.concatenate([targets_1yr[:, 3], targets_5yr[:, 3]])  # length 62
    Y_ols_dm = Y_ols.copy()
    Y_ols_dm[:t1_len] = Y_ols[:t1_len] - np.mean(Y_ols[:t1_len])
    Y_ols_dm[t1_len:] = Y_ols[t1_len:] - np.mean(Y_ols[t1_len:])

    # Pre-stack x_sp_all of shape (137, ntrans, nvar) and slice windows once for fast vectorized evaluation!
    x_sp_all = np.concatenate([midas_transformed_vars0, midas_transformed_vars], axis=0)  # (137, 46, 109)
    idx1, idx5 = _build_window_index_arrays(t1_len, ma_length)
    # X1_all: (33, 9, 46, 109), X5_all: (29, 25, 46, 109)
    X1_all = x_sp_all[idx1, :, :]
    X5_all = x_sp_all[idx5, :, :]

    sst_1 = float(np.sum(Y_ols_dm[:t1_len] ** 2))
    sst_5 = float(np.sum(Y_ols_dm[t1_len:] ** 2))

    # Note: for regression Y_ols on [d_1yr, d_5yr, Z], by Frisch-Waugh-Lovell theorem,
    # demeaning Z separately within [0:33] and [33:62] gives the EXACT same slope beta_3 and residuals,
    # while we can also solve the 3-column lstsq or exact 2-group demeaned OLS!
    # Let's check: solving 3-column OLS [ones_1, ones_5, z] \ Y_ols for each column:
    # Let's verify FWL algebra:
    # With intercepts c1 on 1..33 and c2 on 34..62:
    # c1 = mean(Y1) - b * mean(Z1), c2 = mean(Y5) - b * mean(Z5),
    # b = sum(Z_dm * Y_ols_dm) / sum(Z_dm^2)!
    # Let's use exact lstsq / exact normal equations and verify both match to 1e-16.
    y1_mean = float(np.mean(Y_ols[:t1_len]))
    y5_mean = float(np.mean(Y_ols[t1_len:]))

    x_sp_mean = np.mean(x_sp_all, axis=0)  # (46, 109)
    x_sp_centered = x_sp_all - x_sp_mean[None, :, :]  # (137, 46, 109)
    x_full_centered = midas_transformed_vars_full - x_sp_mean[None, :, :]  # (T_full, 46, 109)

    for kk, rho_curr in enumerate(rho_grid):
        ma_c1, ma_c5, _, _ = get_midas_ma_coeffs(float(rho_curr), ma_length)
        w1 = ma_c1 ** 3  # (9,)
        w5 = ma_c5 ** 3  # (25,)

        # Z1_all: (33, 46, 109), Z5_all: (29, 46, 109)
        Z1_all = np.tensordot(X1_all, w1, axes=([1], [0]))
        Z5_all = np.tensordot(X5_all, w5, axes=([1], [0]))
        Z_all = np.concatenate([Z1_all, Z5_all], axis=0)  # (62, 46, 109)

        Z_dm = Z_all.copy()
        z1_mean = np.mean(Z1_all, axis=0, keepdims=True)
        z5_mean = np.mean(Z5_all, axis=0, keepdims=True)
        Z_dm[:t1_len, :, :] -= z1_mean
        Z_dm[t1_len:, :, :] -= z5_mean

        # Slope params_tmp(end) for each (h, kkk)
        denom = np.sum(Z_dm ** 2, axis=0)  # (46, 109)
        numer = np.tensordot(Y_ols_dm, Z_dm, axes=([0], [0]))  # (46, 109)
        slopes = numer / denom  # (46, 109), transpose is all_params (109, 46)

        c1 = y1_mean - slopes * z1_mean[0]
        c2 = y5_mean - slopes * z5_mean[0]
        fitted_1 = c1[None, :, :] + Z1_all * slopes[None, :, :]
        fitted_5 = c2[None, :, :] + Z5_all * slopes[None, :, :]
        res1 = Y_ols[:t1_len, None, None] - fitted_1
        res5 = Y_ols[t1_len:, None, None] - fitted_5
        all_ssr = (np.sum(res1 ** 2, axis=0) + np.sum(res5 ** 2, axis=0)).T  # (109, 46)
        all_params = slopes.T  # (109, 46)

        # Best MIDAS transformation per variable (sortrows ascending on ssr)
        best_midas_ind = np.argmin(all_ssr, axis=1)  # (109,)
        var_arange = np.arange(nvar)
        best_ssr = all_ssr[var_arange, best_midas_ind]
        best_params = all_params[var_arange, best_midas_ind]

        best_ZZ = Z_all[:, best_midas_ind, var_arange] * best_params[None, :]  # (62, 109)
        best_linidx = x_sp_centered[:, best_midas_ind, var_arange] * best_params[None, :]  # (137, 109)

        # Rank individual forecasting variables
        ranks = np.argsort(best_ssr, kind="mergesort")
        combo_weights = 1.0 / best_ssr
        combo_weights[ranks[-ntrim:]] = 0.0
        combo_weights = combo_weights / np.sum(combo_weights)
        combo_linidx_k = best_linidx @ combo_weights  # (137,)

        XX_1, XX_5 = _populate_xx_from_xsp(combo_linidx_k, t1_len, ma_length)
        _, _, Z_1, Z_5, _, _ = skewreg_midas_obj(
            np.array([0.0, 0.0, 0.0, rho_curr]), ma_length, Y_ols[None, :], XX_1, XX_5
        )
        ZZ = np.vstack(
            [
                np.column_stack([np.ones(t1_len), np.zeros(t1_len), Z_1]),
                np.column_stack([np.zeros(t5_len), np.ones(t5_len), Z_5[:t5_len, :]]),
            ]
        )
        params_tmp, _, _, _ = np.linalg.lstsq(ZZ, Y_ols, rcond=None)
        resids1 = Y_ols - ZZ @ params_tmp
        combo_ssr[kk] = float(np.sum(resids1 ** 2))

        best_ZZ_dm = best_ZZ.copy()
        best_ZZ_dm[:t1_len, :] -= np.mean(best_ZZ_dm[:t1_len, :], axis=0, keepdims=True)
        best_ZZ_dm[t1_len:, :] -= np.mean(best_ZZ_dm[t1_len:, :], axis=0, keepdims=True)

        forecasts, _, _ = estimate_3prf(Y_ols_dm, best_ZZ_dm, 1)
        combo_ssr2[kk] = float(np.sum((Y_ols_dm - forecasts) ** 2))
        combo_r2[kk, 0] = 1.0 - float(np.sum(resids1[:t1_len] ** 2)) / sst_1
        combo_r2[kk, 1] = 1.0 - float(np.sum(resids1[t1_len:] ** 2)) / sst_5

        subindices_k = np.zeros((best_linidx.shape[0], ncat), dtype=np.float64)
        r2_tmp = np.zeros((ncat, 2), dtype=np.float64)
        for cat_id in range(1, ncat + 1):
            mask = vcategories == cat_id
            cw_cat = 1.0 / best_ssr[mask]
            cl_cat = best_linidx[:, mask] @ cw_cat
            XX_1c, XX_5c = _populate_xx_from_xsp(cl_cat, t1_len, ma_length)
            _, _, Z_1c, Z_5c, _, _ = skewreg_midas_obj(
                np.array([0.0, 0.0, 0.0, rho_curr]), ma_length, Y_ols[None, :], XX_1c, XX_5c
            )
            ZZ_c = np.vstack(
                [
                    np.column_stack([np.ones(t1_len), np.zeros(t1_len), Z_1c]),
                    np.column_stack([np.zeros(t5_len), np.ones(t5_len), Z_5c[:t5_len, :]]),
                ]
            )
            p_cat, _, _, _ = np.linalg.lstsq(ZZ_c, Y_ols, rcond=None)
            res_cat = Y_ols - ZZ_c @ p_cat
            subindices_k[:, cat_id - 1] = cl_cat * p_cat[-1]
            r2_tmp[cat_id - 1, 0] = 1.0 - float(np.sum(res_cat[:t1_len] ** 2)) / sst_1
            r2_tmp[cat_id - 1, 1] = 1.0 - float(np.sum(res_cat[t1_len:] ** 2)) / sst_5

        sub_combo_r2[:, :, kk] = r2_tmp
        all_subindices.append(subindices_k)

    # 5. Select best-fitting rho and rerun exact block for best rho
    best_rho_idx = int(np.argmin(combo_ssr2))
    rho_curr = float(rho_grid[best_rho_idx])

    all_params = np.zeros((nvar, ntrans), dtype=np.float64)
    all_ssr = np.zeros((nvar, ntrans), dtype=np.float64)
    best_params = np.zeros(nvar, dtype=np.float64)
    best_ssr = np.zeros(nvar, dtype=np.float64)
    best_midas_ind = np.zeros(nvar, dtype=np.int64)
    best_ZZ = np.zeros((len(Y_ols), nvar), dtype=np.float64)
    best_linidx = np.zeros((len(in_sample) + ma_length - 1, nvar), dtype=np.float64)
    best_linidx_full = np.zeros((len(full_sample), nvar), dtype=np.float64)
    best_linidx_fullma = np.zeros((len(full_sample_ma), nvar), dtype=np.float64)

    for kkk in range(nvar):
        all_ZZ_k = np.zeros((len(Y_ols), ntrans), dtype=np.float64)
        all_linidx_k = np.zeros((len(in_sample) + ma_length - 1, ntrans), dtype=np.float64)
        all_linidx_full_k = np.zeros((len(full_sample), ntrans), dtype=np.float64)
        all_linidx_fullma_k = np.zeros((len(full_sample_ma), ntrans), dtype=np.float64)

        for h in range(ntrans):
            x_sp = np.concatenate(
                [midas_transformed_vars0[:, h, kkk], midas_transformed_vars[:, h, kkk]]
            )
            XX_1, XX_5 = _populate_xx_from_xsp(x_sp, t1_len, ma_length)
            _, _, Z_1, Z_5, _, _ = skewreg_midas_obj(
                np.array([0.0, 0.0, 0.0, rho_curr]), ma_length, Y_ols[None, :], XX_1, XX_5
            )
            ZZ_h = np.vstack(
                [
                    np.column_stack([np.ones(t1_len), np.zeros(t1_len), Z_1]),
                    np.column_stack([np.zeros(t5_len), np.ones(t5_len), Z_5[:t5_len, :]]),
                ]
            )
            all_ZZ_k[:, h] = ZZ_h[:, -1]
            params_tmp, _, _, _ = np.linalg.lstsq(ZZ_h, Y_ols, rcond=None)
            slope = float(params_tmp[-1])
            all_params[kkk, h] = slope
            all_ssr[kkk, h] = float(np.sum((Y_ols - ZZ_h @ params_tmp) ** 2))

            lin_in = x_sp * slope
            lin_mean = float(np.mean(lin_in))
            all_linidx_full_k[:, h] = midas_transformed_vars_full[:, h, kkk] * slope - lin_mean
            all_linidx_fullma_k[:, h] = midas_transformed_vars_fullma[:, h, kkk] * slope - lin_mean
            all_linidx_k[:, h] = lin_in - lin_mean

        best_h = int(np.argmin(all_ssr[kkk, :]))
        best_midas_ind[kkk] = best_h
        best_params[kkk] = all_params[kkk, best_h]
        best_ssr[kkk] = all_ssr[kkk, best_h]
        best_ZZ[:, kkk] = best_params[kkk] * all_ZZ_k[:, best_h]
        best_linidx[:, kkk] = all_linidx_k[:, best_h]
        best_linidx_full[:, kkk] = all_linidx_full_k[:, best_h]
        best_linidx_fullma[:, kkk] = all_linidx_fullma_k[:, best_h]

    ranks = np.argsort(best_ssr, kind="mergesort")
    combo_weights = 1.0 / best_ssr
    combo_weights[ranks[-ntrim:]] = 0.0
    combo_weights = combo_weights / np.sum(combo_weights)
    combo_linidx_raw = best_linidx @ combo_weights

    XX_1, XX_5 = _populate_xx_from_xsp(combo_linidx_raw, t1_len, ma_length)
    _, _, Z_1, Z_5, graph_ma_1yr, graph_ma_5yr = skewreg_midas_obj(
        np.array([0.0, 0.0, 0.0, rho_curr]), ma_length, Y_ols[None, :], XX_1, XX_5
    )
    ZZ_combo1 = np.vstack(
        [
            np.column_stack([np.ones(t1_len), np.zeros(t1_len), Z_1]),
            np.column_stack([np.zeros(t5_len), np.ones(t5_len), Z_5[:t5_len, :]]),
        ]
    )
    params_combo1, _, _, _ = np.linalg.lstsq(ZZ_combo1, Y_ols, rcond=None)
    scale_combo1 = float(params_combo1[-1])

    combo_linidx = best_linidx @ combo_weights * scale_combo1
    combo_linidx_full = best_linidx_full @ combo_weights * scale_combo1
    combo_linidx_fullma = best_linidx_fullma @ combo_weights * scale_combo1

    best_ZZ_dm = best_ZZ.copy()
    best_ZZ_dm[:t1_len, :] -= np.mean(best_ZZ_dm[:t1_len, :], axis=0, keepdims=True)
    best_ZZ_dm[t1_len:, :] -= np.mean(best_ZZ_dm[t1_len:, :], axis=0, keepdims=True)

    forecasts, pointests, avarests = estimate_3prf(Y_ols_dm, best_ZZ_dm, 1)
    combo_linidx2_raw = best_linidx @ pointests.alpha

    XX_1_2, XX_5_2 = _populate_xx_from_xsp(combo_linidx2_raw, t1_len, ma_length)
    _, _, Z_1_2, Z_5_2, graph_ma_1yr, graph_ma_5yr = skewreg_midas_obj(
        np.array([0.0, 0.0, 0.0, rho_curr]), ma_length, Y_ols[None, :], XX_1_2, XX_5_2
    )
    ZZ = np.vstack(
        [
            np.column_stack([np.ones(t1_len), np.zeros(t1_len), Z_1_2]),
            np.column_stack([np.zeros(t5_len), np.ones(t5_len), Z_5_2[:t5_len, :]]),
        ]
    )
    scaling_params_linidx2, _, _, _ = np.linalg.lstsq(ZZ, Y_ols, rcond=None)
    resids2 = Y_ols - ZZ @ scaling_params_linidx2
    combo_r2_2 = np.array(
        [
            1.0 - float(np.sum(resids2[:t1_len] ** 2)) / sst_1,
            1.0 - float(np.sum(resids2[t1_len:] ** 2)) / sst_5,
        ]
    )

    scale_3prf = float(scaling_params_linidx2[-1])
    combo_linidx2 = best_linidx @ pointests.alpha * scale_3prf
    combo_linidx2_full = best_linidx_full @ pointests.alpha * scale_3prf
    combo_linidx2_fullma = best_linidx_fullma @ pointests.alpha * scale_3prf
    weights_3prf = pointests.alpha * scale_3prf

    # 6. Table A.5
    catlabels = [
        "Real output and income",
        "Employment and hours",
        "Consumption",
        "Housing starts and sales",
        "Real inventories, orders, and unfilled orders",
        "Stock returns and predictability state variables",
        "Exchange rates",
        "Interest rates",
        "Money and credit quantity aggregates",
        "Price indices",
        "Average hourly earnings",
        "Consumer expectations",
    ]
    r2_subindices = sub_combo_r2[:, :, best_rho_idx]
    subindices = all_subindices[best_rho_idx]
    subindices_corrs = np.array(
        [float(np.corrcoef(subindices[:, j], combo_linidx2)[0, 1]) for j in range(ncat)],
        dtype=np.float64,
    )
    taborder = np.argsort(-subindices_corrs, kind="mergesort")

    performance_table: list[list[str]] = [["" for _ in range(5)] for _ in range(ncat + 3)]
    performance_table[0] = [
        "All variables (3PRF)",
        str(nvar),
        matlab_num2str(100.0 * combo_r2_2[0], "% 10.1f"),
        matlab_num2str(100.0 * combo_r2_2[1], "% 10.1f"),
        matlab_num2str(100.0, "% 10.1f"),
    ]
    performance_table[2] = [
        "All variables (Combination)",
        str(nvar),
        matlab_num2str(100.0 * combo_r2[best_rho_idx, 0], "% 10.1f"),
        matlab_num2str(100.0 * combo_r2[best_rho_idx, 1], "% 10.1f"),
        matlab_num2str(100.0 * float(np.corrcoef(combo_linidx, combo_linidx2)[0, 1]), "% 10.1f"),
    ]
    for j in range(ncat):
        idx = int(taborder[j])
        performance_table[3 + j] = [
            catlabels[idx],
            str(int(np.sum(vcategories == (idx + 1)))),
            matlab_num2str(100.0 * r2_subindices[idx, 0], "% 10.1f"),
            matlab_num2str(100.0 * r2_subindices[idx, 1], "% 10.1f"),
            matlab_num2str(100.0 * subindices_corrs[idx], "% 10.1f"),
        ]

    texify(rpath / "tableA5.tex", performance_table)

    # 7. Write Intermediates: skew_indices_hd2.csv and HD_post_v2.pkl
    csv_matrix = np.column_stack(
        [yy[full_sample], qq[full_sample], combo_linidx_full, combo_linidx2_full]
    )
    csvwrite_with_headers(
        ipath / "skew_indices_hd2.csv",
        csv_matrix.tolist(),
        ["yy", "qq", "combo_ind_1", "combo_ind_2"],
        fmt="%.6f",
    )

    hd_post_state: dict[str, Any] = {
        "year_gos": year_gos,
        "s_9050_1yr": s_9050_1yr,
        "s_5010_1yr": s_5010_1yr,
        "sd_1yr": sd_1yr,
        "skew_1yr": skew_1yr,
        "s_9050_5yr": s_9050_5yr,
        "s_5010_5yr": s_5010_5yr,
        "sd_5yr": sd_5yr,
        "skew_5yr": skew_5yr,
        "thirdmom_1yr": thirdmom_1yr,
        "thirdmom_5yr": thirdmom_5yr,
        "std_thirdmom_1yr": std_thirdmom_1yr,
        "std_thirdmom_5yr": std_thirdmom_5yr,
        "std_sk90_1yr": std_sk90_1yr,
        "std_sk90_5yr": std_sk90_5yr,
        "std_s_9010_1yr": std_s_9010_1yr,
        "recession_dates": RECESSION_DATES,
        "lag_trans_matrix": lag_trans_matrix,
        "lag_trans_matrix_out": lag_trans_matrix_out,
        "yy": yy,
        "qq": qq,
        "time_idx": time_idx,
        "time_trend": time_trend,
        "in_sample": in_sample,
        "in_sample0": in_sample0,
        "full_sample": full_sample,
        "yy_ma": yy_ma,
        "mm_ma": mm_ma,
        "time_idx_ma": time_idx_ma,
        "full_sample_ma": full_sample_ma,
        "ma_length": ma_length,
        "rho_grid": rho_grid,
        "rho_curr": rho_curr,
        "combo_ssr": combo_ssr,
        "combo_ssr2": combo_ssr2,
        "combo_r2": combo_r2,
        "combo_r2_2": combo_r2_2,
        "Y_ols": Y_ols,
        "Y_ols_dm": Y_ols_dm,
        "ZZ": ZZ,
        "scaling_params_linidx2": scaling_params_linidx2,
        "combo_linidx": combo_linidx,
        "combo_linidx_full": combo_linidx_full,
        "combo_linidx_fullma": combo_linidx_fullma,
        "combo_linidx2": combo_linidx2,
        "combo_linidx2_full": combo_linidx2_full,
        "combo_linidx2_fullma": combo_linidx2_fullma,
        "best_linidx": best_linidx,
        "best_linidx_full": best_linidx_full,
        "best_linidx_fullma": best_linidx_fullma,
        "best_ssr": best_ssr,
        "best_params": best_params,
        "best_midas_ind": best_midas_ind,
        "ranks": ranks,
        "weights_3prf": weights_3prf,
        "performance_table_sorted": performance_table,
    }
    with open(ipath / "HD_post_v2.pkl", "wb") as f:
        pickle.dump(hd_post_state, f)

    # 8. Generate Figure 1 Panels A, B, C
    _configure_matplotlib()
    t_full = time_idx[full_sample]

    # Figure 1 Panel A (corresponds to subplot(3,1,1:2) in 9.25 x 6.75 figure)
    fig_a, ax_a = plt.subplots(figsize=(7.9, 4.05))
    nline = 40
    # MATLAB plots ranks(nline:-1:1), with j=1..nline setting color on plot1(nline-j+1)
    # so plot order from bottom to top is ranks[39], ranks[38], ..., ranks[0]
    for idx_in_plot, rank_pos in enumerate(range(nline - 1, -1, -1)):
        j_one = nline - idx_in_plot  # j in MATLAB: j=40 for first line (ranks[39]), j=1 for last line (ranks[0])
        alph = (j_one - 1) / float(nline) / 1.15
        col = tuple(0.3 * (1.0 - alph) + 1.0 * alph for _ in range(3))
        ax_a.plot(
            t_full,
            best_linidx_full[:, ranks[rank_pos]],
            color=col,
            linestyle="-",
            linewidth=0.7,
            zorder=2,
        )

    line_3prf, = ax_a.plot(
        t_full,
        combo_linidx2_full,
        color=(0.0, 0.0, 0.5),
        linestyle=":",
        linewidth=2.0,
        label="3PRF",
        zorder=4,
    )
    line_combo, = ax_a.plot(
        t_full,
        combo_linidx_full,
        color=(0.0, 0.0, 0.5),
        linestyle=":",
        linewidth=1.0,
        marker="s",
        markersize=4.5,
        markerfacecolor="none",
        markeredgecolor=(0.0, 0.0, 0.5),
        markeredgewidth=0.9,
        label="Combination",
        zorder=5,
    )
    _style_axes(ax_a, (1962.0, 2013.0), (-0.06, 0.04))
    _add_recession_shading(ax_a, (1962.0, 2013.0))
    ax_a.set_xlabel("Year")
    ax_a.set_ylabel("Fitted $3^{\\mathrm{rd}}$ central moment, demeaned")
    leg_a = ax_a.legend(
        handles=[line_3prf, line_combo],
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.8,
    )
    leg_a.get_frame().set_linewidth(0.6)
    fig_a.savefig(rpath / "figure1panelA.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_a)

    # Figure 1 Panel B (corresponds to subplot(3,2,5) in 9.25 x 6.75 figure)
    fitted_all = ZZ @ scaling_params_linidx2
    fig_b, ax_b = plt.subplots(figsize=(3.55, 1.75))
    x_1yr = year_gos + 1.0
    line_act_b, = ax_b.plot(
        x_1yr,
        Y_ols[:t1_len],
        color=(0.0, 0.0, 0.5),
        linestyle="-",
        linewidth=3.0,
        label="Actual",
        zorder=3,
    )
    line_fit_b, = ax_b.plot(
        x_1yr,
        fitted_all[:t1_len],
        color=(0.6, 0.6, 0.6),
        linestyle="none",
        marker="o",
        markersize=7.0,
        markerfacecolor="none",
        markeredgecolor=(0.6, 0.6, 0.6),
        markeredgewidth=1.25,
        label="Fitted",
        zorder=4,
    )
    _style_axes(ax_b, (1979.0, 2011.0), (-0.45, 0.0))
    _add_recession_shading(ax_b, (1979.0, 2011.0))
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel("$3^{\\mathrm{rd}}$ central moment")
    leg_b = ax_b.legend(
        handles=[line_act_b, line_fit_b],
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        handlelength=2.6,
    )
    leg_b.get_frame().set_linewidth(0.6)
    fig_b.savefig(rpath / "figure1panelB.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_b)

    # Figure 1 Panel C (corresponds to subplot(3,2,6) in 9.25 x 6.75 figure)
    fig_c, ax_c = plt.subplots(figsize=(3.55, 1.75))
    x_5yr = year_gos[:t5_len] + 5.0
    ax_c.plot(
        x_5yr,
        Y_ols[t1_len:],
        color=(0.0, 0.0, 0.5),
        linestyle="-",
        linewidth=3.0,
        label="Actual",
        zorder=3,
    )
    ax_c.plot(
        x_5yr,
        fitted_all[t1_len:],
        color=(0.6, 0.6, 0.6),
        linestyle="none",
        marker="o",
        markersize=7.0,
        markerfacecolor="none",
        markeredgecolor=(0.6, 0.6, 0.6),
        markeredgewidth=1.25,
        label="Fitted",
        zorder=4,
    )
    _style_axes(ax_c, (1979.0, 2011.0), (-0.4, 0.05))
    _add_recession_shading(ax_c, (1979.0, 2011.0))
    ax_c.set_xlabel("Year")
    ax_c.set_ylabel("$3^{\\mathrm{rd}}$ central moment")
    fig_c.savefig(rpath / "figure1panelC.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig_c)

    return hd_post_state


def main() -> None:
    state = run_part1()
    print(f"[Part 1] Done. Optimal rho = {state['rho_curr']:.3f}")
    print(
        f"[Part 1] 3PRF R2 (1yr, 5yr) = "
        f"({100 * state['combo_r2_2'][0]:.2f}%, {100 * state['combo_r2_2'][1]:.2f}%)"
    )


if __name__ == "__main__":
    main()
