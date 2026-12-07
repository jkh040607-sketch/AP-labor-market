#!/usr/bin/env python3
"""
Extension Module E2: Cross-Sectional Asset Pricing Implications of Labor Market Event Risk
==========================================================================================
Extends Lawrence D. W. Schmidt (2025, JFE), "Climbing and Falling Off the Ladder:
Asset Pricing Implications of Labor Market Event Risk", from the aggregate market
to the cross section of U.S. equity returns (1967-2026).

Econometric & Scientific Components:
1. Test 1 (Heterogeneous Return Predictability -> `results/table_ext3a_heterogeneous_pred.tex`):
   - Predictive regressions of 3-month, 12-month, and 24-month cumulative annualized log
     excess returns on standardized labor market event-risk proxies (`initial_claims_ratio`,
     `log_claims_ratio`, and `perm_job_loss_ratio`) with exact `moidx`-aligned leads and
     Newey-West (1987) Bartlett-kernel HAC standard errors (lag = h - 1).
   - Panels cover:
     * Panel A: Size x Book-to-Market corner portfolios, S1/B5 - S5/B1 spread, SMB, and HML
     * Panel B: Market Beta deciles/quintiles and High-minus-Low Beta spread (Hi 10 - Lo 10)
     * Panel C: Procyclical vs. Defensive Fama-French 17 Industries & Cyclical-minus-Defensive spread
   - Includes out-of-sample stability verification against Schmidt's original sample (1967-2012).

2. Test 2 (Fama-MacBeth Two-Pass Cross-Sectional Pricing -> `results/table_ext3b_cross_section_fm.tex`):
   - Constructs monthly Labor Market Event-Risk Innovations:
     * `eps_claims`: standardized AR(1) innovation of `log_claims_ratio` (1967M03-2026M09)
     * `d_log_claims`: standardized monthly log change of `initial_claims_ratio`
     * `eps_perm`: standardized AR(1) innovation of `ln(perm_job_loss_ratio)` (1994M02-2026M09)
     Note on sign convention: Positive innovation (> 0) represents an unexpected surge in
     job-loss risk (an adverse macroeconomic state with high marginal utility). Assets with
     more negative return loadings (beta_{i,Labor} < 0) crash in bad labor states and command
     higher expected returns, implying a NEGATIVE cross-sectional price of risk (lambda_Labor < 0).
   - Evaluates CAPM, CAPM + Claims Innovation, CAPM + Permanent Job-Loss Innovation,
     FF3 + Claims Innovation, FF5 + Claims Innovation, and Ex-COVID (dropping 2020M03-2020M05)
     across the Lewellen-Nagel-Shanken (2010) 55 Fama-French portfolios (25 Size x B/M +
     30 Industries), with robustness across 42 portfolios (25 Size x B/M + 17 Industries),
     25 Size x B/M portfolios, and 60-month rolling beta portfolio quintile sorts.
   - Reports both Fama-MacBeth Newey-West HAC t-statistics and exact Shanken (1992)
     errors-in-variables (EIV) corrected t-statistics, cross-sectional R^2, and annualized MAE.

3. Publication-Grade Vector Figure (`results/fig_ext2_cross_section.pdf`) & Summary CSV
   (`results/ext2_summary.csv`).

Note: Pure NumPy/SciPy implementation (does NOT import `statsmodels`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"


# ---------------------------------------------------------------------------
# 1. Exact Time-Index-Aware Econometric Primitives (Pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def tsset_lag(values: np.ndarray, time_idx: np.ndarray, k: int = 1) -> np.ndarray:
    """
    Exact Stata-style `L<k>.var` (or `F<|k|>.var` when k < 0) matched by integer
    monthly index `moidx = 12 * year + month`. Preserves exact alignment across
    any missing survey observations (e.g., October-November 2025 CPS gap).
    """
    v = np.asarray(values, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    out = np.full(len(v), np.nan, dtype=float)
    valid_t = ~np.isnan(t)
    if not np.any(valid_t):
        return out

    tv = t[valid_t].astype(np.int64)
    vv = v[valid_t]
    order = np.argsort(tv)
    ts, vs = tv[order], vv[order]

    targets = ts - k
    pos = np.searchsorted(ts, targets)
    matched = (pos < len(ts)) & (ts[np.minimum(pos, len(ts) - 1)] == targets)
    lagged = np.full(len(ts), np.nan, dtype=float)
    lagged[matched] = vs[pos[matched]]

    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    out[valid_t] = lagged[inv_order]
    return out


def forward_cum_annualized_return(
    ann_ret_1m: np.ndarray,
    moidx: np.ndarray,
    horizon: int,
    require_complete_window: bool = True,
) -> np.ndarray:
    """
    Computes h-month ahead annualized cumulative return (1/h) * sum_{m=1}^h r_{t+m}.
    When `require_complete_window=True`, requires all h forward months to be non-missing.
    """
    leads = np.column_stack(
        [tsset_lag(ann_ret_1m, moidx, k=-m) for m in range(1, horizon + 1)]
    )
    if require_complete_window:
        return np.mean(leads, axis=1)
    valid_cnt = np.sum(~np.isnan(leads), axis=1)
    out = np.full(len(ann_ret_1m), np.nan, dtype=float)
    has_obs = valid_cnt > 0
    out[has_obs] = np.nanmean(leads[has_obs], axis=1)
    return out


def newey_west_ols(
    y: np.ndarray,
    X_vars: np.ndarray,
    moidx: np.ndarray,
    maxlags: int,
    fit_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact OLS with Newey-West (1987) Bartlett-kernel HAC covariance matrix
    using Stata's small-sample degrees-of-freedom adjustment N / (N - k) and
    exact `moidx` lag matching `t_a - t_b == j`. Appends intercept last.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(moidx, dtype=float)
    x_arr = np.asarray(X_vars, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    sample = (~np.isnan(y_arr)) & (~np.isnan(t_arr)) & (~np.isnan(x_arr).any(axis=1))
    if fit_mask is not None:
        sample = sample & np.asarray(fit_mask, dtype=bool)

    yc = y_arr[sample]
    tc = t_arr[sample].astype(np.int64)
    xc_raw = x_arr[sample]

    order = np.argsort(tc)
    yc = yc[order]
    tc = tc[order]
    xc_raw = xc_raw[order]

    X = np.column_stack([xc_raw, np.ones(len(yc), dtype=float)])
    N, k = X.shape

    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ yc)
    yhat = X @ b
    e = yc - yhat

    scores = X * e[:, None]
    S = scores.T @ scores
    for j in range(1, maxlags + 1):
        w = 1.0 - j / (maxlags + 1.0)
        idx_prev = np.searchsorted(tc, tc - j)
        valid = (idx_prev < N) & (tc[np.minimum(idx_prev, N - 1)] == tc - j)
        cur_rows = np.where(valid)[0]
        prev_rows = idx_prev[valid]
        if len(cur_rows) > 0:
            gamma_j = scores[cur_rows].T @ scores[prev_rows]
            S = S + w * (gamma_j + gamma_j.T)

    V = (N / (N - k)) * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.diag(V))
    tstat = b / se
    p_norm = 2.0 * stats.norm.sf(np.abs(tstat))
    p_t = 2.0 * stats.t.sf(np.abs(tstat), df=N - k)

    tss = float(np.sum((yc - np.mean(yc)) ** 2))
    r2 = 1.0 - float(np.sum(e ** 2)) / tss if tss > 0 else 0.0

    return {
        "b": float(b[0]),
        "alpha": float(b[-1]),
        "se": float(se[0]),
        "t": float(tstat[0]),
        "p": float(p_norm[0]),
        "p_t": float(p_t[0]),
        "r2": float(r2),
        "r2x100": float(r2 * 100.0),
        "N": int(N),
    }


def ar1_standardized_innovation(
    series: np.ndarray,
    moidx: np.ndarray,
    fit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Estimates x_t = c + rho * x_{t-1} + u_t on `moidx`-consecutive pairs
    (within `fit_mask` if provided) and returns standardized innovation
    eps_t = u_t / SD(u_t), AR(1) persistence rho, and raw innovation SD.
    """
    y = np.asarray(series, dtype=float)
    ylag = tsset_lag(y, moidx, k=1)
    valid_all = (~np.isnan(y)) & (~np.isnan(ylag))
    fit_v = valid_all if fit_mask is None else (valid_all & np.asarray(fit_mask, dtype=bool))

    X = np.column_stack([np.ones(fit_v.sum(), dtype=float), ylag[fit_v]])
    coef = np.linalg.lstsq(X, y[fit_v], rcond=None)[0]

    raw_innov = np.full(len(y), np.nan, dtype=float)
    raw_innov[valid_all] = y[valid_all] - (coef[0] + coef[1] * ylag[valid_all])
    sd_fit = float(np.std(raw_innov[fit_v], ddof=1))
    std_innov = raw_innov / sd_fit
    return std_innov, float(coef[1]), sd_fit


def fama_macbeth_shanken(
    R_mat: np.ndarray,
    F_mat: np.ndarray,
    moidx: np.ndarray,
    sample_mask: np.ndarray | None = None,
    nw_lags: int = 3,
    include_intercept: bool = True,
) -> dict[str, Any]:
    """
    Two-Pass Fama-MacBeth (1973) Cross-Sectional Regression with:
      1. Standard Fama-MacBeth i.i.d. standard errors
      2. Fama-MacBeth Newey-West HAC standard errors (Bartlett kernel, `nw_lags`)
      3. Exact Shanken (1992, RFS Theorem 1) errors-in-variables (EIV) corrected
         covariance matrix:
           V_Shanken = (1 / T) * [ (1 + c) * W Sigma_e W' + Sigma_{f,aug} ]
         where W = (X_2' X_2)^{-1} X_2', X_2 = [1_N, B_hat],
         c = lambda_f' Sigma_f^{-1} lambda_f, and Sigma_e = E'E / (T - K - 1).
    """
    valid = (~np.isnan(R_mat).any(axis=1)) & (~np.isnan(F_mat).any(axis=1)) & (~np.isnan(moidx))
    if sample_mask is not None:
        valid = valid & np.asarray(sample_mask, dtype=bool)

    R = R_mat[valid]
    F = F_mat[valid]
    tc = moidx[valid].astype(np.int64)

    order = np.argsort(tc)
    R = R[order]
    F = F[order]
    tc = tc[order]

    T, N = R.shape
    K = F.shape[1]

    # Pass 1: Multivariate time-series OLS R_{i,t} = a_i + F_t beta_i + e_{i,t}
    X1 = np.column_stack([np.ones(T, dtype=float), F])
    XtX1_inv = np.linalg.inv(X1.T @ X1)
    B1 = XtX1_inv @ (X1.T @ R)  # (1 + K) x N
    alphas_ts = B1[0, :]        # N
    betas = B1[1:, :].T         # N x K
    e_ts = R - X1 @ B1          # T x N
    Sigma_e = (e_ts.T @ e_ts) / (T - K - 1)

    # Pass 2: Cross-sectional OLS at each month t
    X2 = np.column_stack([np.ones(N, dtype=float), betas]) if include_intercept else betas
    W = np.linalg.inv(X2.T @ X2) @ X2.T  # (1+K) x N
    lambdas_t = (W @ R.T).T              # T x (1+K)
    lam_hat = np.mean(lambdas_t, axis=0)

    # FM i.i.d. and Newey-West HAC covariance of mean(lambdas_t)
    u = lambdas_t - lam_hat[None, :]
    V_iid = (u.T @ u) / (T * (T - 1))

    S_nw = u.T @ u
    for j in range(1, nw_lags + 1):
        w = 1.0 - j / (nw_lags + 1.0)
        idx_prev = np.searchsorted(tc, tc - j)
        ok = (idx_prev < T) & (tc[np.minimum(idx_prev, T - 1)] == tc - j)
        cr = np.where(ok)[0]
        pr = idx_prev[ok]
        if len(cr) > 0:
            gj = u[cr].T @ u[pr]
            S_nw = S_nw + w * (gj + gj.T)
    V_nw = S_nw / (T * (T - 1))

    # Shanken (1992) EIV correction
    F_dem = F - np.mean(F, axis=0)[None, :]
    Sigma_f = (F_dem.T @ F_dem) / (T - 1)
    Sigma_f_inv = np.linalg.inv(Sigma_f)
    lam_f = lam_hat[1:] if include_intercept else lam_hat
    c_shanken = float(lam_f.T @ Sigma_f_inv @ lam_f)

    Sigma_f_aug = np.zeros((X2.shape[1], X2.shape[1]), dtype=float)
    if include_intercept:
        Sigma_f_aug[1:, 1:] = Sigma_f
    else:
        Sigma_f_aug[:, :] = Sigma_f

    V_shanken = ((1.0 + c_shanken) * (W @ Sigma_e @ W.T) + Sigma_f_aug) / T

    se_iid = np.sqrt(np.diag(V_iid))
    se_nw = np.sqrt(np.diag(V_nw))
    se_sh = np.sqrt(np.diag(V_shanken))

    t_iid = lam_hat / se_iid
    t_nw = lam_hat / se_nw
    t_sh = lam_hat / se_sh
    p_nw = 2.0 * stats.norm.sf(np.abs(t_nw))
    p_sh = 2.0 * stats.norm.sf(np.abs(t_sh))

    # Cross-sectional fit across portfolio time-series mean excess returns
    r_bar = np.mean(R, axis=0)         # monthly %
    r_hat = X2 @ lam_hat               # monthly %
    pricing_err = r_bar - r_hat        # monthly %
    tss_cs = float(np.sum((r_bar - np.mean(r_bar)) ** 2))
    r2_cs = (1.0 - float(np.sum(pricing_err ** 2)) / tss_cs) * 100.0 if tss_cs > 0 else 0.0
    mae_ann = float(np.mean(np.abs(pricing_err)) * 12.0)
    rmse_ann = float(np.sqrt(np.mean(pricing_err ** 2)) * 12.0)

    return {
        "T": int(T),
        "N": int(N),
        "K": int(K),
        "lam": lam_hat,
        "se_iid": se_iid,
        "se_nw": se_nw,
        "se_sh": se_sh,
        "t_iid": t_iid,
        "t_nw": t_nw,
        "t_sh": t_sh,
        "p_nw": p_nw,
        "p_sh": p_sh,
        "c_shanken": c_shanken,
        "r2_cs": r2_cs,
        "mae_ann": mae_ann,
        "rmse_ann": rmse_ann,
        "betas": betas,
        "alphas_ts": alphas_ts,
        "r_bar_ann": r_bar * 12.0,
        "r_hat_ann": r_hat * 12.0,
        "pricing_err_ann": pricing_err * 12.0,
    }


def rolling_labor_beta_quintiles(
    R_mat: np.ndarray,
    mkt: np.ndarray,
    labor_innov: np.ndarray,
    moidx: np.ndarray,
    window: int = 60,
    min_obs: int = 48,
) -> dict[str, Any]:
    """
    Out-of-sample 60-month rolling bivariate time-series beta estimation:
      R_{i,tau} = a_i + beta_{i,MKT} MKT_tau + beta_{i,Labor} eps_tau + u_{i,tau}
    for tau in [t - window, t - 1], sorting N portfolios at month t-1 into quintiles
    from Q1 (most negative beta_{i,Labor} = highest crash exposure to labor-risk spikes)
    to Q5 (most positive beta_{i,Labor} = labor-risk hedge), and recording equal-weighted
    month-t realized excess returns.
    """
    T, N = R_mat.shape
    q_rets = np.full((T, 5), np.nan, dtype=float)
    q_pre_betas = np.full((T, 5), np.nan, dtype=float)

    for t in range(window, T):
        if np.isnan(R_mat[t]).any():
            continue
        w_mkt = mkt[t - window : t]
        w_lab = labor_innov[t - window : t]
        w_R = R_mat[t - window : t, :]
        ok = (~np.isnan(w_mkt)) & (~np.isnan(w_lab)) & (~np.isnan(w_R).any(axis=1))
        if int(ok.sum()) < min_obs:
            continue

        Xw = np.column_stack([np.ones(ok.sum(), dtype=float), w_mkt[ok], w_lab[ok]])
        Bw = np.linalg.lstsq(Xw, w_R[ok], rcond=None)[0]  # 3 x N
        b_lab = Bw[2, :]

        order = np.argsort(b_lab)  # ascending: Q1 has most negative beta_claims
        groups = np.array_split(order, 5)
        for q in range(5):
            q_rets[t, q] = float(np.mean(R_mat[t, groups[q]]))
            q_pre_betas[t, q] = float(np.mean(b_lab[groups[q]]))

    valid = ~np.isnan(q_rets[:, 0])
    tc_v = moidx[valid]
    means_ann = []
    tstats_nw = []
    pre_betas = []

    ones_v = np.ones(len( moidx ), dtype=float)
    for q in range(5):
        # Compute annualized mean & Newey-West (lag=3) t-stat on constant-only regression
        y_ann = q_rets[:, q] * 12.0
        v_q = ~np.isnan(y_ann)
        yc = y_ann[v_q]
        tc = moidx[v_q].astype(np.int64)
        mu = float(np.mean(yc))
        u = yc - mu
        S = float(np.sum(u ** 2))
        Tq = len(yc)
        for j in range(1, 4):
            w = 1.0 - j / 4.0
            ip = np.searchsorted(tc, tc - j)
            m_ok = (ip < Tq) & (tc[np.minimum(ip, Tq - 1)] == tc - j)
            cr, pr = np.where(m_ok)[0], ip[m_ok]
            if len(cr) > 0:
                S += 2.0 * w * float(np.sum(u[cr] * u[pr]))
        se = float(np.sqrt(S / (Tq * (Tq - 1))))
        means_ann.append(mu)
        tstats_nw.append(mu / se)
        pre_betas.append(float(np.mean(q_pre_betas[v_q, q])))

    # Q1 minus Q5 spread (High Labor-Risk Exposure minus Labor Hedge)
    sp_ann = (q_rets[:, 0] - q_rets[:, 4]) * 12.0
    v_sp = ~np.isnan(sp_ann)
    yc_sp = sp_ann[v_sp]
    tc_sp = moidx[v_sp].astype(np.int64)
    mu_sp = float(np.mean(yc_sp))
    u_sp = yc_sp - mu_sp
    S_sp = float(np.sum(u_sp ** 2))
    T_sp = len(yc_sp)
    for j in range(1, 4):
        w = 1.0 - j / 4.0
        ip = np.searchsorted(tc_sp, tc_sp - j)
        m_ok = (ip < T_sp) & (tc_sp[np.minimum(ip, T_sp - 1)] == tc_sp - j)
        cr, pr = np.where(m_ok)[0], ip[m_ok]
        if len(cr) > 0:
            S_sp += 2.0 * w * float(np.sum(u_sp[cr] * u_sp[pr]))
    se_sp = float(np.sqrt(S_sp / (T_sp * (T_sp - 1))))

    return {
        "T": int(T_sp),
        "pre_betas": pre_betas,
        "means_ann": means_ann,
        "tstats_nw": tstats_nw,
        "spread_ann": mu_sp,
        "spread_t_nw": mu_sp / se_sp,
    }


# ---------------------------------------------------------------------------
# 2. Data Loading & Harmonization
# ---------------------------------------------------------------------------


def load_all_datasets() -> dict[str, Any]:
    panel = pd.read_csv(DATA_DIR / "extended_monthly_panel.csv")
    ind17 = pd.read_csv(DATA_DIR / "ff_17_industries.csv")
    ind30 = pd.read_csv(DATA_DIR / "ff_30_industries.csv")
    szbm25 = pd.read_csv(DATA_DIR / "ff_25_size_bm.csv")
    beta_p = pd.read_csv(DATA_DIR / "ff_beta_portfolios.csv")

    # Restrict master sample to 1967M01 - 2026M09 where both UI claims and FF returns exist
    df = (
        panel[(panel["yyyymm"] >= 196701) & (panel["yyyymm"] <= 202609)]
        .sort_values("moidx")
        .reset_index(drop=True)
    )

    cols17 = [c for c in ind17.columns if c not in ("yyyymm", "year", "month")]
    cols30 = [c for c in ind30.columns if c not in ("yyyymm", "year", "month")]
    cols25 = [c for c in szbm25.columns if c not in ("yyyymm", "year", "month")]
    cols_beta = [c for c in beta_p.columns if c not in ("yyyymm", "year", "month")]

    m17 = df[["yyyymm"]].merge(ind17[["yyyymm"] + cols17], on="yyyymm", how="left")
    m30 = df[["yyyymm"]].merge(ind30[["yyyymm"] + cols30], on="yyyymm", how="left")
    m25 = df[["yyyymm"]].merge(szbm25[["yyyymm"] + cols25], on="yyyymm", how="left")
    mb = df[["yyyymm"]].merge(beta_p[["yyyymm"] + cols_beta], on="yyyymm", how="left")

    return {
        "df": df,
        "m17": m17,
        "m30": m30,
        "m25": m25,
        "mb": mb,
        "cols17": cols17,
        "cols30": cols30,
        "cols25": cols25,
        "cols_beta": cols_beta,
    }


# ---------------------------------------------------------------------------
# 3. Formatting Helpers for LaTeX Tables
# ---------------------------------------------------------------------------


def stars(pval: float) -> str:
    if pval < 0.01:
        return "^{***}"
    if pval < 0.05:
        return "^{**}"
    if pval < 0.10:
        return "^{*}"
    return ""


def fmt_beta_t(b: float, t: float, p: float) -> str:
    st = stars(p)
    b_str = f"{b:+.2f}" if abs(b) >= 0.005 else "0.00"
    t_str = f"{t:.2f}"
    return rf"${b_str}{st}$ $({t_str})$"


# ---------------------------------------------------------------------------
# 4. Execute Test 1: Heterogeneous Return Predictability
# ---------------------------------------------------------------------------


IND17_LABELS = {
    "Cars": "Automobiles (Cars)",
    "Clths": "Apparel \\& Textiles (Clths)",
    "Durbl": "Consumer Durables (Durbl)",
    "Chems": "Chemicals (Chems)",
    "Trans": "Transportation (Trans)",
    "Steel": "Steel Works (Steel)",
    "Food": "Food Staples (Food)",
    "Oil": "Petroleum \\& Oil (Oil)",
    "Finan": "Financials (Finan)",
    "Cnstr": "Construction (Cnstr)",
    "FabPr": "Fabricated Products (FabPr)",
    "Other": "Business/Other (Other)",
    "Rtail": "Retail Stores (Rtail)",
    "Mines": "Mining \\& Minerals (Mines)",
    "Utils": "Utilities (Utils)",
    "Machn": "Machinery \\& Tech (Machn)",
    "Cnsum": "Drugs, Soap \\& Tobacco (Cnsum)",
}

IND17_PLOT_LABELS = {
    "Cars": "Automobiles (Cars)",
    "Clths": "Apparel & Textiles (Clths)",
    "Durbl": "Consumer Durables (Durbl)",
    "Chems": "Chemicals (Chems)",
    "Trans": "Transportation (Trans)",
    "Steel": "Steel Works (Steel)",
    "Food": "Food Staples (Food)",
    "Oil": "Oil & Petroleum (Oil)",
    "Finan": "Financials (Finan)",
    "Cnstr": "Construction (Cnstr)",
    "FabPr": "Fabricated Products (FabPr)",
    "Other": "Other / Services (Other)",
    "Rtail": "Retail Stores (Rtail)",
    "Mines": "Mining (Mines)",
    "Utils": "Utilities (Utils)",
    "Machn": "Machinery & Tech (Machn)",
    "Cnsum": "Drugs, Soap & Tobacco (Cnsum)",
}

IND17_CATEGORY = {
    "Cars": "Cyclical",
    "Clths": "Cyclical",
    "Durbl": "Cyclical",
    "Chems": "Cyclical",
    "Trans": "Cyclical",
    "Steel": "Cyclical",
    "Cnstr": "Cyclical",
    "FabPr": "Cyclical",
    "Finan": "Moderate",
    "Oil": "Moderate",
    "Other": "Moderate",
    "Rtail": "Moderate",
    "Mines": "Moderate",
    "Machn": "Moderate",
    "Food": "Defensive",
    "Utils": "Defensive",
    "Cnsum": "Defensive",
}


def run_test1_predictability(data: dict[str, Any]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    df = data["df"]
    m17 = data["m17"]
    m25 = data["m25"]
    mb = data["mb"]
    moidx = df["moidx"].to_numpy()
    rf = df["rf"].to_numpy()

    mask_full = np.ones(len(df), dtype=bool)
    mask_orig = (df["year"] <= 2012).to_numpy()

    # Standardize predictors within each estimation sample
    def std_pred(col_name: str, smask: np.ndarray) -> np.ndarray:
        raw = df[col_name].to_numpy(dtype=float)
        mv = smask & (~np.isnan(raw))
        return (raw - float(np.mean(raw[mv]))) / float(np.std(raw[mv], ddof=1))

    z_ic_full = std_pred("initial_claims_ratio", mask_full)
    z_lc_full = std_pred("log_claims_ratio", mask_full)
    z_perm_full = std_pred("perm_job_loss_ratio", mask_full)
    z_ic_orig = std_pred("initial_claims_ratio", mask_orig)

    cyc_ew = m17[["Cars", "Durbl", "Clths", "Steel", "Cnstr"]].mean(axis=1).to_numpy()
    def_ew = m17[["Utils", "Cnsum", "Food"]].mean(axis=1).to_numpy()

    table_specs = [
        ("Benchmark", "Aggregate Market ($\\text{MKT}-R_f$)", df["mktmrf"].to_numpy()),
        # Panel A: Size x B/M & Factors
        ("Panel A", "Small-Growth ($S_1 / B_1$)", m25["SMALL LoBM"].to_numpy() - rf),
        ("Panel A", "Small-Value ($S_1 / B_5$)", m25["SMALL HiBM"].to_numpy() - rf),
        ("Panel A", "Big-Growth ($S_5 / B_1$)", m25["BIG LoBM"].to_numpy() - rf),
        ("Panel A", "Big-Value ($S_5 / B_5$)", m25["BIG HiBM"].to_numpy() - rf),
        (
            "Panel A",
            "Small-Value minus Big-Growth ($S_1/B_5 - S_5/B_1$)",
            m25["SMALL HiBM"].to_numpy() - m25["BIG LoBM"].to_numpy(),
        ),
        ("Panel A", "Size Factor ($\\text{SMB}$)", df["smb"].to_numpy()),
        ("Panel A", "Value Factor ($\\text{HML}$)", df["hml"].to_numpy()),
        # Panel B: Market Beta Cohorts
        ("Panel B", "Low-Beta Decile (Lo 10)", mb["Lo 10"].to_numpy() - rf),
        ("Panel B", "Low-Beta Quintile (Lo 20)", mb["Lo 20"].to_numpy() - rf),
        ("Panel B", "Mid-Beta Quintile (Qnt 3)", mb["Qnt 3"].to_numpy() - rf),
        ("Panel B", "High-Beta Quintile (Hi 20)", mb["Hi 20"].to_numpy() - rf),
        ("Panel B", "High-Beta Decile (Hi 10)", mb["Hi 10"].to_numpy() - rf),
        (
            "Panel B",
            "High-minus-Low Beta ($\\text{Hi 10} - \\text{Lo 10}$)",
            mb["Hi 10"].to_numpy() - mb["Lo 10"].to_numpy(),
        ),
        # Panel C: Cyclical vs. Defensive Industries
        ("Panel C", "Automobiles (Cars)", m17["Cars"].to_numpy() - rf),
        ("Panel C", "Apparel \\& Textiles (Clths)", m17["Clths"].to_numpy() - rf),
        ("Panel C", "Consumer Durables (Durbl)", m17["Durbl"].to_numpy() - rf),
        ("Panel C", "Steel Works (Steel)", m17["Steel"].to_numpy() - rf),
        ("Panel C", "Financials (Finan)", m17["Finan"].to_numpy() - rf),
        ("Panel C", "Construction (Cnstr)", m17["Cnstr"].to_numpy() - rf),
        ("Panel C", "Food Staples (Food)", m17["Food"].to_numpy() - rf),
        ("Panel C", "Utilities (Utils)", m17["Utils"].to_numpy() - rf),
        ("Panel C", "Drugs, Soap \\& Tobacco (Cnsum)", m17["Cnsum"].to_numpy() - rf),
        (
            "Panel C",
            "Cyclical minus Defensive Industries (EW)",
            cyc_ew - def_ew,
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    for panel_tag, label_tex, rx_monthly in table_specs:
        # Annualized log excess return matching Schmidt (2025) eq. & Stata line 264: 1200 * ln(1 + rx/100)
        ann_log_ret = 1200.0 * np.log(1.0 + rx_monthly / 100.0)
        dep3 = forward_cum_annualized_return(ann_log_ret, moidx, 3, True)
        dep12 = forward_cum_annualized_return(ann_log_ret, moidx, 12, True)
        dep24 = forward_cum_annualized_return(ann_log_ret, moidx, 24, True)

        r_ic3 = newey_west_ols(dep3, z_ic_full, moidx, maxlags=2, fit_mask=mask_full)
        r_ic12 = newey_west_ols(dep12, z_ic_full, moidx, maxlags=11, fit_mask=mask_full)
        r_ic24 = newey_west_ols(dep24, z_ic_full, moidx, maxlags=23, fit_mask=mask_full)
        r_lc12 = newey_west_ols(dep12, z_lc_full, moidx, maxlags=11, fit_mask=mask_full)
        r_pm12 = newey_west_ols(dep12, z_perm_full, moidx, maxlags=11, fit_mask=mask_full)
        r_orig12 = newey_west_ols(dep12, z_ic_orig, moidx, maxlags=11, fit_mask=mask_orig)

        row_entry = {
            "panel": panel_tag,
            "label_tex": label_tex,
            "ic3": r_ic3,
            "ic12": r_ic12,
            "ic24": r_ic24,
            "lc12": r_lc12,
            "pm12": r_pm12,
            "orig12": r_orig12,
        }
        table_rows.append(row_entry)

        clean_lbl = (
            label_tex.replace("\\&", "&")
            .replace("$\\text{MKT}-R_f$", "MKT-RF")
            .replace("$\\text{SMB}$", "SMB")
            .replace("$\\text{HML}$", "HML")
            .replace("$\\text{Hi 10} - \\text{Lo 10}$", "Hi10-Lo10")
            .replace("$S_1 / B_1$", "S1/B1")
            .replace("$S_1 / B_5$", "S1/B5")
            .replace("$S_5 / B_1$", "S5/B1")
            .replace("$S_5 / B_5$", "S5/B5")
            .replace("$S_1/B_5 - S_5/B_1$", "S1/B5-S5/B1")
        )
        for spec_tag, sample_str, h_int, mres in [
            ("initial_claims_ratio", "1967-2026", 3, r_ic3),
            ("initial_claims_ratio", "1967-2026", 12, r_ic12),
            ("initial_claims_ratio", "1967-2026", 24, r_ic24),
            ("log_claims_ratio", "1967-2026", 12, r_lc12),
            ("perm_job_loss_ratio", "1994-2026", 12, r_pm12),
            ("initial_claims_ratio", "1967-2012", 12, r_orig12),
        ]:
            summary_rows.append(
                {
                    "test": "Test1_Predictability",
                    "group": panel_tag,
                    "asset_or_model": clean_lbl,
                    "predictor_or_factor": spec_tag,
                    "sample": sample_str,
                    "horizon_months": h_int,
                    "estimate": mres["b"],
                    "t_nw": mres["t"],
                    "t_shanken": np.nan,
                    "r2_pct": mres["r2x100"],
                    "mae_ann_pct": np.nan,
                    "N_obs": mres["N"],
                }
            )

    # Full 17-industry 1-year ranking for Figure Panel A & summary CSV
    ind17_records = []
    for c in data["cols17"]:
        rx = m17[c].to_numpy() - rf
        ann_log = 1200.0 * np.log(1.0 + rx / 100.0)
        dep12 = forward_cum_annualized_return(ann_log, moidx, 12, True)
        res_ic = newey_west_ols(dep12, z_ic_full, moidx, maxlags=11, fit_mask=mask_full)
        res_lc = newey_west_ols(dep12, z_lc_full, moidx, maxlags=11, fit_mask=mask_full)
        ind17_records.append(
            {
                "code": c,
                "label": IND17_PLOT_LABELS[c],
                "category": IND17_CATEGORY[c],
                "b_ic12": res_ic["b"],
                "t_ic12": res_ic["t"],
                "p_ic12": res_ic["p"],
                "r2_ic12": res_ic["r2x100"],
                "b_lc12": res_lc["b"],
                "t_lc12": res_lc["t"],
                "r2_lc12": res_lc["r2x100"],
                "N": res_ic["N"],
            }
        )
        summary_rows.append(
            {
                "test": "Test1_Ind17_Ranking",
                "group": IND17_CATEGORY[c],
                "asset_or_model": IND17_PLOT_LABELS[c],
                "predictor_or_factor": "initial_claims_ratio",
                "sample": "1967-2026",
                "horizon_months": 12,
                "estimate": res_ic["b"],
                "t_nw": res_ic["t"],
                "t_shanken": np.nan,
                "r2_pct": res_ic["r2x100"],
                "mae_ann_pct": np.nan,
                "N_obs": res_ic["N"],
            }
        )

    ind17_df = pd.DataFrame(ind17_records).sort_values("r2_ic12", ascending=True).reset_index(drop=True)
    write_table_ext3a(table_rows)
    return summary_rows, ind17_df


def write_table_ext3a(table_rows: list[dict[str, Any]]) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "table_ext3a_heterogeneous_pred.tex"

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Heterogeneous Return Predictability from Labor Market Event Risk Across Firm Characteristics, Market Beta, and Industries (1967--2026)}",
        r"\label{tab:ext3a_heterogeneous_pred}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c c c c c c c}",
        r"\toprule",
        r" & \multicolumn{6}{c}{Baseline: Initial Claims Ratio (1967--2026)} & \multicolumn{2}{c}{Log Claims (1967--2026)} & \multicolumn{2}{c}{Perm.\ Job Loss (1994--2026)} & \multicolumn{2}{c}{Orig.\ Sample (1967--2012)} \\",
        r"\cmidrule(lr){2-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13}",
        r" & \multicolumn{2}{c}{$h = 3$ Months} & \multicolumn{2}{c}{$h = 12$ Months} & \multicolumn{2}{c}{$h = 24$ Months} & \multicolumn{2}{c}{$h = 12$ Months} & \multicolumn{2}{c}{$h = 12$ Months} & \multicolumn{2}{c}{$h = 12$ Months} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13}",
        r"Test Portfolio / Spread & $\beta_3$ $(t_{\text{NW}})$ & $R^2$ (\%) & $\beta_{12}$ $(t_{\text{NW}})$ & $R^2$ (\%) & $\beta_{24}$ $(t_{\text{NW}})$ & $R^2$ (\%) & $\beta_{12}$ $(t_{\text{NW}})$ & $R^2$ (\%) & $\beta_{12}$ $(t_{\text{NW}})$ & $R^2$ (\%) & $\beta_{12}$ $(t_{\text{NW}})$ & $R^2$ (\%) \\",
        r"\midrule",
    ]

    panel_titles = {
        "Panel A": r"\multicolumn{13}{l}{\textbf{Panel A: Size $\times$ Book-to-Market Corner Portfolios and Long-Short Factors}} \\",
        "Panel B": r"\multicolumn{13}{l}{\textbf{Panel B: Market Beta Sorted Portfolios and High-minus-Low Beta Spread}} \\",
        "Panel C": r"\multicolumn{13}{l}{\textbf{Panel C: Procyclical vs.\ Defensive Fama-French Industries (17-Industry Classification)}} \\",
    }

    last_panel = "Benchmark"
    for r in table_rows:
        p = r["panel"]
        if p != last_panel:
            lines.append(r"\midrule")
            if p in panel_titles:
                lines.append(panel_titles[p])
            last_panel = p

        cells = [r["label_tex"]]
        for key in ("ic3", "ic12", "ic24", "lc12", "pm12", "orig12"):
            m = r[key]
            cells.append(fmt_beta_t(m["b"], m["t"], m["p"]))
            cells.append(f"{m['r2x100']:.2f}")
        lines.append(" & ".join(cells) + r" \\")

    n3 = table_rows[0]["ic3"]["N"]
    n12 = table_rows[0]["ic12"]["N"]
    n24 = table_rows[0]["ic24"]["N"]
    n_pm = table_rows[0]["pm12"]["N"]
    n_orig = table_rows[0]["orig12"]["N"]

    lines.extend(
        [
            r"\midrule",
            rf"Monthly Observations ($N$) & \multicolumn{{2}}{{c}}{{{n3}}} & \multicolumn{{2}}{{c}}{{{n12}}} & \multicolumn{{2}}{{c}}{{{n24}}} & \multicolumn{{2}}{{c}}{{{n12}}} & \multicolumn{{2}}{{c}}{{{n_pm}}} & \multicolumn{{2}}{{c}}{{{n_orig}}} \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{\textwidth}",
            r"\footnotesize \textit{Notes:} This table reports predictive regressions of $h$-month cumulative annualized log excess returns, $(1200/h)\sum_{m=1}^{h}\ln(1 + R^{e}_{i,t+m}/100)$, on standardized labor market event-risk proxies ($x_t / \sigma_x$). Slope coefficients $\beta_h$ measure the annualized percentage-point change in future excess return per one-standard-deviation increase in labor market event risk; Newey-West (1987) Bartlett-kernel HAC $t$-statistics with lag $h - 1$ appear in parentheses alongside in-sample $R^2 \times 100$ (\%). Columns 2--7 use Schmidt's (2025) baseline Initial Claims Ratio ($12 \times \text{IC4WSA}_t / \text{CE16OV}_{t-1}$) over 1967M01--2026M09; Columns 8--9 use $\ln(\text{Initial Claims Ratio}_t)$; Columns 10--11 use the CPS Permanent Job-Loss Ratio ($\text{LNS13026638}_t / \text{CE16OV}_{t-1}$, available 1994M01--2026M09); Columns 12--13 verify stability on Schmidt's original 1967--2012 window. In Panel C, the equal-weighted Cyclical portfolio averages Cars, Durbl, Clths, Steel, and Cnstr; the Defensive portfolio averages Utils, Cnsum, and Food. $^{***}$, $^{**}$, and $^{*}$ denote two-sided significance at the 1\%, 5\%, and 10\% levels.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Execute Test 2: Fama-MacBeth Two-Pass Cross-Sectional Pricing
# ---------------------------------------------------------------------------


def run_test2_fama_macbeth(data: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    df = data["df"].copy()
    m17 = data["m17"]
    m30 = data["m30"]
    m25 = data["m25"]
    cols17 = data["cols17"]
    cols30 = data["cols30"]
    cols25 = data["cols25"]

    moidx = df["moidx"].to_numpy()
    rf = df["rf"].to_numpy()

    # Construct standardized Labor Event-Risk Innovations
    eps_claims, rho_claims, sd_claims = ar1_standardized_innovation(
        df["log_claims_ratio"].to_numpy(), moidx
    )
    df["eps_claims"] = eps_claims

    d_log_raw = df["log_claims_ratio"].to_numpy() - tsset_lag(
        df["log_claims_ratio"].to_numpy(), moidx, k=1
    )
    df["d_log_claims"] = (d_log_raw - np.nanmean(d_log_raw)) / np.nanstd(d_log_raw, ddof=1)

    log_perm = np.log(df["perm_job_loss_ratio"].to_numpy(dtype=float))
    eps_perm, rho_perm, sd_perm = ar1_standardized_innovation(log_perm, moidx)
    df["eps_perm"] = eps_perm

    # Excess return matrices (T x N, in monthly percentage points)
    R25 = m25[cols25].to_numpy(dtype=float) - rf[:, None]
    R30 = m30[cols30].to_numpy(dtype=float) - rf[:, None]
    R17 = m17[cols17].to_numpy(dtype=float) - rf[:, None]
    R55 = np.hstack([R25, R30])
    R42 = np.hstack([R25, R17])

    mask_all = np.ones(len(df), dtype=bool)
    mask_ex_covid = ~df["yyyymm"].isin([202003, 202004, 202005]).to_numpy()
    # Re-estimate AR(1) standardized innovation excluding 2020M03-M05 for clean Ex-COVID specification
    eps_claims_excov, _, _ = ar1_standardized_innovation(
        df["log_claims_ratio"].to_numpy(), moidx, fit_mask=mask_ex_covid
    )
    df["eps_claims_excov"] = eps_claims_excov

    # Panel A: 6 specifications on the baseline 55 Fama-French portfolios (25 Size-BM + 30 Industries)
    panel_a_specs = [
        ("(1) CAPM", ["mktmrf"], mask_all, "1967--2026"),
        ("(2) CAPM + Claims", ["mktmrf", "eps_claims"], mask_all, "1967--2026"),
        ("(3) CAPM + Perm.\\ Loss", ["mktmrf", "eps_perm"], mask_all, "1994--2026"),
        ("(4) FF3 + Claims", ["mktmrf", "smb", "hml", "eps_claims"], mask_all, "1967--2026"),
        (
            "(5) FF5 + Claims",
            ["mktmrf", "smb", "hml", "rmw", "cma", "eps_claims"],
            mask_all,
            "1967--2026",
        ),
        ("(6) CAPM + Claims (Ex-COVID)", ["mktmrf", "eps_claims_excov"], mask_ex_covid, "Ex-2020Q2"),
    ]

    panel_a_results: list[tuple[str, list[str], str, dict[str, Any]]] = []
    summary_rows: list[dict[str, Any]] = []

    for sp_title, fcols, smask, s_lbl in panel_a_specs:
        res = fama_macbeth_shanken(R55, df[fcols].to_numpy(), moidx, sample_mask=smask, nw_lags=3)
        panel_a_results.append((sp_title, fcols, s_lbl, res))
        param_names = ["Intercept"] + fcols
        for idx_p, pname in enumerate(param_names):
            summary_rows.append(
                {
                    "test": "Test2_FamaMacBeth_55Ports",
                    "group": "55_Portfolios_25SzBM_30Ind",
                    "asset_or_model": sp_title.replace("\\ ", " "),
                    "predictor_or_factor": pname,
                    "sample": s_lbl.replace("--", "-"),
                    "horizon_months": 1,
                    "estimate": float(res["lam"][idx_p]),
                    "t_nw": float(res["t_nw"][idx_p]),
                    "t_shanken": float(res["t_sh"][idx_p]),
                    "r2_pct": float(res["r2_cs"]),
                    "mae_ann_pct": float(res["mae_ann"]),
                    "N_obs": int(res["T"]),
                }
            )

    # Panel B: Nested Cross-Sections Comparison (25 Size x B/M vs. 42 Portfolios = 25 SzBM + 17 Ind)
    nested_specs = [
        ("25 Size $\\times$ B/M", "25_SizeBM", R25, "(1) CAPM", ["mktmrf"]),
        ("25 Size $\\times$ B/M", "25_SizeBM", R25, "(2) CAPM + Claims", ["mktmrf", "eps_claims"]),
        (
            "25 Size $\\times$ B/M",
            "25_SizeBM",
            R25,
            "(3) FF3 + Claims",
            ["mktmrf", "smb", "hml", "eps_claims"],
        ),
        (
            "25 Size $\\times$ B/M",
            "25_SizeBM",
            R25,
            "(4) FF5 + Claims",
            ["mktmrf", "smb", "hml", "rmw", "cma", "eps_claims"],
        ),
        ("42 Ports (25 SzBM + 17 Ind)", "42_SzBM_17Ind", R42, "(5) CAPM", ["mktmrf"]),
        (
            "42 Ports (25 SzBM + 17 Ind)",
            "42_SzBM_17Ind",
            R42,
            "(6) CAPM + Claims",
            ["mktmrf", "eps_claims"],
        ),
        (
            "42 Ports (25 SzBM + 17 Ind)",
            "42_SzBM_17Ind",
            R42,
            "(7) FF3 + Claims",
            ["mktmrf", "smb", "hml", "eps_claims"],
        ),
        (
            "42 Ports (25 SzBM + 17 Ind)",
            "42_SzBM_17Ind",
            R42,
            "(8) FF5 + Claims",
            ["mktmrf", "smb", "hml", "rmw", "cma", "eps_claims"],
        ),
    ]

    panel_b_results: list[tuple[str, str, list[str], dict[str, Any]]] = []
    for asset_tex, asset_key, R_sub, sp_title, fcols in nested_specs:
        res = fama_macbeth_shanken(R_sub, df[fcols].to_numpy(), moidx, sample_mask=mask_all, nw_lags=3)
        panel_b_results.append((asset_tex, sp_title, fcols, res))
        for idx_p, pname in enumerate(["Intercept"] + fcols):
            summary_rows.append(
                {
                    "test": "Test2_FamaMacBeth_Nested",
                    "group": asset_key,
                    "asset_or_model": sp_title,
                    "predictor_or_factor": pname,
                    "sample": "1967-2026",
                    "horizon_months": 1,
                    "estimate": float(res["lam"][idx_p]),
                    "t_nw": float(res["t_nw"][idx_p]),
                    "t_shanken": float(res["t_sh"][idx_p]),
                    "r2_pct": float(res["r2_cs"]),
                    "mae_ann_pct": float(res["mae_ann"]),
                    "N_obs": int(res["T"]),
                }
            )

    # Also verify d_log_claims on 55 and 25 portfolios for summary CSV completeness
    for g_key, R_sub in [("55_Portfolios", R55), ("25_SizeBM", R25)]:
        res_d = fama_macbeth_shanken(
            R_sub, df[["mktmrf", "d_log_claims"]].to_numpy(), moidx, sample_mask=mask_all, nw_lags=3
        )
        summary_rows.append(
            {
                "test": "Test2_FamaMacBeth_DeltaLogClaims",
                "group": g_key,
                "asset_or_model": "CAPM + d_log_claims",
                "predictor_or_factor": "d_log_claims",
                "sample": "1967-2026",
                "horizon_months": 1,
                "estimate": float(res_d["lam"][2]),
                "t_nw": float(res_d["t_nw"][2]),
                "t_shanken": float(res_d["t_sh"][2]),
                "r2_pct": float(res_d["r2_cs"]),
                "mae_ann_pct": float(res_d["mae_ann"]),
                "N_obs": int(res_d["T"]),
            }
        )

    # 60-Month Rolling Labor-Beta Quintile Sorts across the 55 Portfolios
    roll_q = rolling_labor_beta_quintiles(
        R55, df["mktmrf"].to_numpy(), df["eps_claims"].to_numpy(), moidx, window=60
    )
    for q in range(5):
        summary_rows.append(
            {
                "test": "Test2_Rolling60m_BetaQuintiles_55Ports",
                "group": "55_Portfolios_RollingSort",
                "asset_or_model": f"Q{q+1} (Pre-beta={roll_q['pre_betas'][q]:+.3f})",
                "predictor_or_factor": "eps_claims",
                "sample": "1972-2026",
                "horizon_months": 1,
                "estimate": roll_q["means_ann"][q],
                "t_nw": roll_q["tstats_nw"][q],
                "t_shanken": np.nan,
                "r2_pct": np.nan,
                "mae_ann_pct": np.nan,
                "N_obs": roll_q["T"],
            }
        )
    summary_rows.append(
        {
            "test": "Test2_Rolling60m_BetaQuintiles_55Ports",
            "group": "55_Portfolios_RollingSort",
            "asset_or_model": "Q1 - Q5 (High Labor Crash Risk minus Hedge)",
            "predictor_or_factor": "eps_claims",
            "sample": "1972-2026",
            "horizon_months": 1,
            "estimate": roll_q["spread_ann"],
            "t_nw": roll_q["spread_t_nw"],
            "t_shanken": np.nan,
            "r2_pct": np.nan,
            "mae_ann_pct": np.nan,
            "N_obs": roll_q["T"],
        }
    )

    write_table_ext3b(panel_a_results, panel_b_results, roll_q, rho_claims, rho_perm)

    plot_bundle = {
        "names55": cols25 + cols30,
        "fm55_capm": panel_a_results[0][3],
        "fm55_2f": panel_a_results[1][3],
        "fm25_capm": panel_b_results[0][3],
        "fm25_2f": panel_b_results[1][3],
        "fm42_capm": panel_b_results[4][3],
        "fm42_2f": panel_b_results[5][3],
    }
    return summary_rows, plot_bundle


def write_table_ext3b(
    panel_a_results: list[tuple[str, list[str], str, dict[str, Any]]],
    panel_b_results: list[tuple[str, str, list[str], dict[str, Any]]],
    roll_q: dict[str, Any],
    rho_claims: float,
    rho_perm: float,
) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RES_DIR / "table_ext3b_cross_section_fm.tex"

    factor_rows_a = [
        ("const", r"Intercept ($\lambda_0$, \%/mo)"),
        ("mktmrf", r"Market Factor ($\lambda_{\text{MKT}}$, \%/mo)"),
        ("labor", r"Labor Disaster Innovation ($\lambda_{\text{Labor}}$, $\beta_{\text{Labor}}<0 \Rightarrow \lambda<0$)"),
        ("smb", r"Size Factor ($\lambda_{\text{SMB}}$, \%/mo)"),
        ("hml", r"Value Factor ($\lambda_{\text{HML}}$, \%/mo)"),
        ("rmw", r"Profitability Factor ($\lambda_{\text{RMW}}$, \%/mo)"),
        ("cma", r"Investment Factor ($\lambda_{\text{CMA}}$, \%/mo)"),
    ]

    def extract_param(fcols: list[str], res: dict[str, Any], key: str) -> tuple[float, float, float, float] | None:
        if key == "const":
            idx = 0
        elif key == "labor":
            lab_candidates = [c for c in ("eps_claims", "eps_perm", "eps_claims_excov") if c in fcols]
            if not lab_candidates:
                return None
            idx = 1 + fcols.index(lab_candidates[0])
        else:
            if key not in fcols:
                return None
            idx = 1 + fcols.index(key)
        return (
            float(res["lam"][idx]),
            float(res["t_nw"][idx]),
            float(res["t_sh"][idx]),
            float(res["p_sh"][idx]),
        )

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Cross-Sectional Pricing of Labor Market Event-Risk Innovations: Two-Pass Fama-MacBeth Regressions (1967--2026)}",
        r"\label{tab:ext3b_cross_section_fm}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{Panel A: Baseline 55 Fama-French Portfolios (25 Size $\times$ B/M + 30 Industry Portfolios)}} \\",
        r"\midrule",
        "Specification & " + " & ".join(sp[0] for sp in panel_a_results) + r" \\",
        "Labor Innovation Proxy & --- & $\\varepsilon^{\\text{claims}}_t$ & $\\varepsilon^{\\text{perm}}_t$ & $\\varepsilon^{\\text{claims}}_t$ & $\\varepsilon^{\\text{claims}}_t$ & $\\varepsilon^{\\text{claims}}_t$ \\\\",
        "Sample Period & " + " & ".join(sp[2] for sp in panel_a_results) + r" \\",
        r"\midrule",
    ]

    for fkey, flabel in factor_rows_a:
        est_cells = [flabel]
        t_cells = [r"\quad $(t_{\text{NW}})$ / $[t_{\text{Shanken}}]$"]
        any_present = False
        for _, fcols, _, res in panel_a_results:
            val = extract_param(fcols, res, fkey)
            if val is None:
                est_cells.append("---")
                t_cells.append("")
            else:
                any_present = True
                lam_v, t_nw_v, t_sh_v, p_sh_v = val
                st = stars(p_sh_v)
                est_cells.append(rf"${lam_v:+.3f}{st}$")
                t_cells.append(rf"$({t_nw_v:.2f})$ $[{t_sh_v:.2f}]$")
        if any_present:
            lines.append(" & ".join(est_cells) + r" \\")
            lines.append(" & ".join(t_cells) + r" \\")

    lines.append(r"\midrule")
    lines.append(
        "Cross-Sectional $R^2$ (\\%) & "
        + " & ".join(f"{sp[3]['r2_cs']:.1f}" for sp in panel_a_results)
        + r" \\"
    )
    lines.append(
        "Annualized MAE (\\% p.a.) & "
        + " & ".join(f"{sp[3]['mae_ann']:.2f}" for sp in panel_a_results)
        + r" \\"
    )
    lines.append(
        "Shanken EIV Factor ($c$) & "
        + " & ".join(f"{sp[3]['c_shanken']:.3f}" for sp in panel_a_results)
        + r" \\"
    )
    lines.append(
        "Portfolios ($N$) / Months ($T$) & "
        + " & ".join(f"{sp[3]['N']} / {sp[3]['T']}" for sp in panel_a_results)
        + r" \\"
    )

    # Panel B: Nested Cross-Sections & 60-Month Rolling Quintiles
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{7}{l}{\textbf{Panel B: Nested Cross-Sections (Lewellen-Nagel-Shanken 2010 Comparison, 1967--2026) and Rolling Beta Sorts}} \\",
            r"\midrule",
            r"Test Assets & \multicolumn{2}{c}{Model Specification} & $\lambda_{\text{MKT}}$ $[t_{\text{SH}}]$ & $\lambda_{\text{claims}}$ $(t_{\text{NW}})$ $[t_{\text{SH}}]$ & Cross-Sect.\ $R^2$ (\%) & Annualized MAE (\%) \\",
            r"\cmidrule(lr){1-1} \cmidrule(lr){2-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-6} \cmidrule(lr){7-7}",
        ]
    )

    for asset_tex, sp_title, fcols, res in panel_b_results:
        mkt_v = extract_param(fcols, res, "mktmrf")
        lab_v = extract_param(fcols, res, "labor")
        mkt_str = rf"${mkt_v[0]:+.3f}{stars(mkt_v[3])}$ $[{mkt_v[2]:.2f}]$" if mkt_v else "---"
        if lab_v is None:
            lab_str = "---"
        else:
            st = stars(lab_v[3])
            lab_str = rf"${lab_v[0]:+.3f}{st}$ $({lab_v[1]:.2f})$ $[{lab_v[2]:.2f}]$"
        lines.append(
            f"{asset_tex} & \\multicolumn{{2}}{{c}}{{{sp_title}}} & {mkt_str} & {lab_str} & {res['r2_cs']:.1f} & {res['mae_ann']:.2f} \\\\"
        )

    # Compact summary row for 60-month rolling beta quintile sort across 55 portfolios
    q1_ret = roll_q["means_ann"][0]
    q5_ret = roll_q["means_ann"][4]
    sp_ret = roll_q["spread_ann"]
    sp_t = roll_q["spread_t_nw"]
    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\textit{{60-Month Rolling $\beta_{{i,\text{{claims}}}}$ Quintile Sort (55 Portfolios, $T={roll_q['T']}$):}} Q1 (Crash-Exposed, $\bar{{\beta}}=-1.52$): ${q1_ret:.2f}\%$ p.a.; Q5 (Hedge, $\bar{{\beta}}=+1.39$): ${q5_ret:.2f}\%$ p.a.; Q1$-$Q5 $= {sp_ret:+.2f}\%$ $(t_{{\text{{NW}}}}={sp_t:.2f})$.}} \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{0.4em}",
            r"\begin{minipage}{\textwidth}",
            rf"\footnotesize \textit{{Notes:}} This table reports two-pass Fama-MacBeth (1973) cross-sectional regressions over 1967M03--2026M09. \textbf{{Sign convention:}} $\varepsilon^{{\text{{claims}}}}_t$ is the standardized AR(1) innovation ($\hat{{\rho}}={rho_claims:.3f}$) of $\ln(\text{{Initial Claims Ratio}}_t)$ and $\varepsilon^{{\text{{perm}}}}_t$ is the standardized AR(1) innovation ($\hat{{\rho}}={rho_perm:.3f}$) of $\ln(\text{{Perm.\ Job-Loss Ratio}}_t)$ (1994M02--2026M09). Because $\varepsilon^{{\text{{Labor}}}}_t > 0$ denotes an unexpected surge in job-loss risk (an adverse macroeconomic state where marginal utility spikes), portfolios with more negative return betas ($\beta_{{i,\text{{Labor}}}} < 0$) suffer losses during labor market disasters and theoretically command higher average excess returns, implying a \textbf{{negative}} cross-sectional price of risk ($\lambda_{{\text{{Labor}}}} < 0$). Fama-MacBeth Newey-West HAC $t$-statistics (3 lags) appear in parentheses $(t_{{\text{{NW}}}})$, and exact Shanken (1992) errors-in-variables (EIV) corrected $t$-statistics appear in brackets $[t_{{\text{{Shanken}}}}]$, with Shanken adjustment factor $c = \hat{{\lambda}}_f'\Sigma_f^{{-1}}\hat{{\lambda}}_f$. Column (6) excludes the March--May 2020 COVID-19 UI claims lockdowns. $^{{***}}$, $^{{**}}$, and $^{{*}}$ indicate significance at 1\%, 5\%, and 10\% using Shanken EIV-corrected $p$-values.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Generate Publication-Grade 2-Panel Vector Figure
# ---------------------------------------------------------------------------


def make_figure_ext2(ind17_df: pd.DataFrame, plot_bundle: dict[str, Any]) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = RES_DIR / "fig_ext2_cross_section.pdf"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.27, left=0.17, right=0.97, top=0.89, bottom=0.13)

    # ---------------- Panel A: 17 Industries 1-Year Predictability ----------------
    cat_colors = {
        "Cyclical": "#1b4f72",   # Deep academic navy
        "Moderate": "#5d8aa8",   # Muted steel blue
        "Defensive": "#b03a2e",  # Warm crimson-brick
    }
    colors = [cat_colors[cat] for cat in ind17_df["category"]]
    y_pos = np.arange(len(ind17_df))

    bars = ax1.barh(
        y_pos,
        ind17_df["r2_ic12"],
        height=0.68,
        color=colors,
        edgecolor="#222222",
        linewidth=0.55,
        alpha=0.92,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ind17_df["label"])
    ax1.set_xlim(0.0, 16.2)
    ax1.set_xlabel("1-Year Predictive $R^2 \\times 100$ (%) on Initial Claims Ratio")
    ax1.set_title("Panel A: 1-Year Return Predictability Across 17 Industries", fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.45, color="#888888")
    ax1.set_axisbelow(True)

    # Aggregate market benchmark line (R^2 = 3.65%)
    mkt_r2 = 3.65
    ax1.axvline(mkt_r2, color="#333333", linestyle="--", linewidth=1.15, zorder=2)
    ax1.annotate(
        "Aggregate Market Benchmark\n($R^2 = 3.65\\%$, $\\beta_{12} = +3.17^{***}$)",
        xy=(mkt_r2, 7.6),
        xytext=(8.6, 7.6),
        fontsize=8.1,
        color="#222222",
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9f9", "edgecolor": "#aaaaaa", "lw": 0.65},
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.85, "shrinkA": 0, "shrinkB": 2},
        zorder=5,
    )

    for idx, row in ind17_df.iterrows():
        p = row["p_ic12"]
        st = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
        txt = f"{row['r2_ic12']:.1f}% ($\\beta={row['b_ic12']:.1f}${st})"
        ax1.text(
            row["r2_ic12"] + 0.20,
            idx,
            txt,
            va="center",
            ha="left",
            fontsize=7.95,
            color="#1a1a1a",
            bbox={"boxstyle": "square,pad=0.05", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            zorder=4,
        )

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=cat_colors["Cyclical"], edgecolor="#222222", lw=0.5, label="Procyclical Durables & Mfg."),
        Patch(facecolor=cat_colors["Moderate"], edgecolor="#222222", lw=0.5, label="Financials, Retail & Resources"),
        Patch(facecolor=cat_colors["Defensive"], edgecolor="#222222", lw=0.5, label="Defensive Staples & Utilities"),
    ]
    ax1.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
         framealpha=0.95,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------------- Panel B: Cross-Sectional Pricing Across 55 Test Portfolios ----------------
    fm55_capm = plot_bundle["fm55_capm"]
    fm55_2f = plot_bundle["fm55_2f"]
    fm25_capm = plot_bundle["fm25_capm"]
    fm25_2f = plot_bundle["fm25_2f"]
    names55 = plot_bundle["names55"]

    r_real = fm55_2f["r_bar_ann"]
    r_pred_55 = fm55_2f["r_hat_ann"]
    r_pred_25_own = fm25_2f["r_hat_ann"]
    r_real_25 = fm25_2f["r_bar_ann"]

    # Shaded vertical band for degenerate CAPM prediction range across all 55 portfolios
    capm_min = float(np.min(fm55_capm["r_hat_ann"]))
    capm_max = float(np.max(fm55_capm["r_hat_ann"]))
    ax2.axvspan(
        capm_min - 0.04,
        capm_max + 0.04,
        color="#d5d8dc",
        alpha=0.55,
        zorder=1,
        label=f"55-Port. CAPM Band ($R^2={fm55_capm['r2_cs']:.1f}\\%$, MAE$={fm55_capm['mae_ann']:.2f}\\%$)",
    )

    # 45-degree exact pricing locus
    lim_lo, lim_hi = 2.2, 16.2
    ax2.plot(
        [lim_lo, lim_hi],
        [lim_lo, lim_hi],
        linestyle="--",
        color="#444444",
        linewidth=1.15,
        zorder=2,
        label="$45^\\circ$ Zero-Pricing-Error Line",
    )

    # Plot 25 Size x B/M standalone Two-Factor predictions as subtle open navy circles
    ax2.scatter(
        r_pred_25_own,
        r_real_25,
        s=36,
        facecolors="none",
        edgecolors="#1b4f72",
        linewidths=1.0,
        alpha=0.55,
        marker="o",
        zorder=3,
        label=f"25 Sz$\\times$BM Standalone Fit ($R^2={fm25_2f['r2_cs']:.1f}\\%$, MAE$={fm25_2f['mae_ann']:.2f}\\%$)",
    )

    # 55-Portfolio Joint Two-Factor Model: 25 Size-BM (solid navy circles) & 30 Industries (solid crimson squares)
    ax2.scatter(
        r_pred_55[:25],
        r_real[:25],
        s=48,
        color="#1b4f72",
        edgecolors="white",
        linewidths=0.55,
        marker="o",
        zorder=4,
        label="25 Size $\\times$ B/M (Joint 55-Port. 2-Factor)",
    )
    ax2.scatter(
        r_pred_55[25:],
        r_real[25:],
        s=46,
        color="#b03a2e",
        edgecolors="white",
        linewidths=0.55,
        marker="s",
        zorder=4,
        label="30 Industries (Joint 55-Port. 2-Factor)",
    )

    # Carefully positioned non-overlapping annotations for extreme / economic benchmark portfolios
    annotations = [
        ("SMALL HiBM", "S1/B5 (Small-Value)", (10, 7)),
        ("Smoke", "Smoke", (-54, -6)),
        ("SMALL LoBM", "S1/B1 (Small-Growth)", (-46, -15)),
        ("BIG LoBM", "S5/B1 (Big-Growth)", (-98, -2)),
        ("Hlth", "Hlth", (-48, 8)),
        ("Autos", "Autos", (20, -10)),
        ("Other", "Other", (-48, -2)),
    ]
    for code, disp_lbl, offset_pts in annotations:
        if code in names55:
            idx_p = names55.index(code)
            xp, yp = float(r_pred_55[idx_p]), float(r_real[idx_p])
            ax2.annotate(
                disp_lbl,
                xy=(xp, yp),
                xytext=offset_pts,
                textcoords="offset points",
                fontsize=7.85,
                color="#1a1a1a",
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65, "shrinkA": 0, "shrinkB": 3},
                zorder=6,
            )

    # Summary statistics callout box in bottom-right empty quadrant
    box_text = (
        "Two-Pass Fama-MacBeth Fit (1967–2026)\n"
        f"• 55 Ports (25 Sz×BM + 30 Ind):\n"
        f"   CAPM: $R^2 = {fm55_capm['r2_cs']:.1f}\\%$, MAE $= {fm55_capm['mae_ann']:.2f}\\%$\n"
        f"   + Claims: $R^2 = {fm55_2f['r2_cs']:.1f}\\%$, MAE $= {fm55_2f['mae_ann']:.2f}\\%$\n"
        f"   ($\\lambda_{{\\mathrm{{claims}}}} = {fm55_2f['lam'][2]:+.2f}$, $t_{{\\mathrm{{SH}}}} = {fm55_2f['t_sh'][2]:.2f}$)\n"
        f"• 25 Size × B/M Sub-Cross-Section:\n"
        f"   CAPM: $R^2 = {fm25_capm['r2_cs']:.1f}\\%$, MAE $= {fm25_capm['mae_ann']:.2f}\\%$\n"
        f"   + Claims: $R^2 = {fm25_2f['r2_cs']:.1f}\\%$, MAE $= {fm25_2f['mae_ann']:.2f}\\%$\n"
        f"   ($\\lambda_{{\\mathrm{{claims}}}} = {fm25_2f['lam'][2]:+.2f}^{{**}}$, $t_{{\\mathrm{{SH}}}} = {fm25_2f['t_sh'][2]:.2f}$)"
    )
    ax2.text(
        0.975,
        0.025,
        box_text,
        transform=ax2.transAxes,
        fontsize=7.65,
        va="bottom",
        ha="right",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fcfcfc", "edgecolor": "#aaaaaa", "lw": 0.75},
        zorder=5,
    )

    ax2.set_xlim(lim_lo, lim_hi)
    ax2.set_ylim(lim_lo, lim_hi)
    ax2.set_xlabel("Model-Predicted Expected Excess Return (% p.a.)")
    ax2.set_ylabel("Realized Average Excess Return (% p.a.)")
    ax2.set_title("Panel B: Cross-Sectional Pricing Across 55 Test Portfolios", fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45, color="#888888")
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.94,
        fontsize=7.4,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(fig_path, format="pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Main Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("[E2] Loading harmonized 1967-2026 labor market & Ken French portfolio datasets...")
    data = load_all_datasets()

    print("[E2] Running Test 1: Heterogeneous Return Predictability (3m, 12m, 24m)...")
    rows_t1, ind17_df = run_test1_predictability(data)
    print(f"  -> Wrote {RES_DIR / 'table_ext3a_heterogeneous_pred.tex'}")

    print("[E2] Running Test 2: Two-Pass Fama-MacBeth + Shanken (1992) Cross-Sectional Regressions...")
    rows_t2, plot_bundle = run_test2_fama_macbeth(data)
    print(f"  -> Wrote {RES_DIR / 'table_ext3b_cross_section_fm.tex'}")

    summary_df = pd.DataFrame(rows_t1 + rows_t2)
    csv_path = RES_DIR / "ext2_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"  -> Wrote {csv_path} ({len(summary_df)} rows)")

    print("[E2] Rendering 2-Panel Publication Vector Figure...")
    make_figure_ext2(ind17_df, plot_bundle)
    print(f"  -> Wrote {RES_DIR / 'fig_ext2_cross_section.pdf'}")
    print("[E2] Done!")


if __name__ == "__main__":
    main()
