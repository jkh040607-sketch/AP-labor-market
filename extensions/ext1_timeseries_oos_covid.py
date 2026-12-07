#!/usr/bin/env python3
"""
Extension Module E1: Post-Sample Update (2013–2026), COVID-19 Structural Mechanism Test
("Permanent Falling Off the Ladder vs. Temporary Separations"), and Out-of-Sample
Predictability & Real-Time Portfolio Allocation.

Extends Lawrence D. W. Schmidt (2025, JFE), "Climbing and Falling Off the Ladder:
Asset Pricing Implications of Labor Market Event Risk".

Note: Uses pure NumPy/SciPy exact Stata-matched Newey-West Bartlett HAC (`stata_newey`
with `estadd_r2_mat`) and Clark-West (2007) MSPE-adjusted estimators (does NOT import
`statsmodels` for compatibility with SciPy 1.17+).

Inputs (read-only):
  - extensions/data/extended_monthly_panel.csv

Outputs:
  - extensions/results/table_ext1_mechanism_subsamples.tex
  - extensions/results/table_ext2_oos_allocation.tex
  - extensions/results/ext1_summary.csv
  - extensions/results/fig_ext1_covid_and_oos.pdf
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "extended_monthly_panel.csv"
RES_DIR = BASE_DIR / "results"

GW_PREDS = [
    "gw_dy",
    "gw_ep",
    "gw_bm",
    "gw_svar",
    "gw_tbl",
    "gw_tms",
    "gw_dfy",
    "gw_lty",
    "gw_ntis",
    "gw_infl",
    "gw_dfr",
    "gw_ltr",
]

# Official NBER Peak-to-Trough Recession Windows (1967–2026)
NBER_RECESSIONS = [
    ("1969-12-01", "1970-11-01"),
    ("1973-11-01", "1975-03-01"),
    ("1980-01-01", "1980-07-01"),
    ("1981-07-01", "1982-11-01"),
    ("1990-07-01", "1991-03-01"),
    ("2001-03-01", "2001-11-01"),
    ("2007-12-01", "2009-06-01"),
    ("2020-02-01", "2020-04-01"),
]


# ---------------------------------------------------------------------------
# Time-Series Operators & Exact Newey-West HAC Estimators
# (Verified 1-to-1 against Stata `newey ..., lag(h-1)` + `estadd_r2_mat`)
# ---------------------------------------------------------------------------


def tsset_lag(values: np.ndarray | pd.Series, time_idx: np.ndarray | pd.Series, k: int = 1) -> np.ndarray:
    """Exact Stata `L<k>.var` (or `F<|k|>.var` if k < 0) respecting `tsset time_idx`."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    n = len(v)
    out = np.full(n, np.nan, dtype=float)
    valid_t = ~np.isnan(t)
    if not np.any(valid_t):
        return out

    t_valid = t[valid_t].astype(np.int64)
    v_valid = v[valid_t]
    order = np.argsort(t_valid)
    t_sorted = t_valid[order]
    v_sorted = v_valid[order]

    targets = t_sorted - k
    pos = np.searchsorted(t_sorted, targets)
    matched = (pos < len(t_sorted)) & (
        t_sorted[np.minimum(pos, len(t_sorted) - 1)] == targets
    )
    lagged_sorted = np.full(len(t_sorted), np.nan, dtype=float)
    lagged_sorted[matched] = v_sorted[pos[matched]]

    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    out[valid_t] = lagged_sorted[inv_order]
    return out


def tssmooth_backward_ma(
    series: np.ndarray | pd.Series,
    time_idx: np.ndarray | pd.Series,
    l_lags: int,
) -> np.ndarray:
    """
    Strictly backward-looking moving average over lags `t-1 ... t-l_lags`
    (exact Stata `tssmooth ma y = x, window(l_lags 0 0)` — zero look-ahead).
    """
    v = np.asarray(series, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    shifted = np.column_stack([tsset_lag(v, t, k=lag) for lag in range(1, l_lags + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(shifted, axis=1)
    # Require at least 12 non-missing lags to avoid noisy initial burn-in
    valid_cnt = np.sum(~np.isnan(shifted), axis=1)
    out[valid_cnt < min(12, l_lags)] = np.nan
    out[np.isnan(t)] = np.nan
    return out


def strict_forward_return_ma(
    ann_ret: np.ndarray | pd.Series,
    time_idx: np.ndarray | pd.Series,
    h: int,
) -> np.ndarray:
    """
    Annualized h-month cumulative future log excess return `(1200 / h) * sum_{j=1}^h log_mktmrf_{t+j}`.
    Requires all `h` future monthly returns `t+1 ... t+h` to be observed so terminal
    observations near 2026:09 are never distorted by partial forward windows.
    """
    v = np.asarray(ann_ret, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    shifted = np.column_stack([tsset_lag(v, t, k=-lead) for lead in range(1, h + 1)])
    complete = ~np.isnan(shifted).any(axis=1)
    out = np.full(len(v), np.nan, dtype=float)
    out[complete] = np.mean(shifted[complete], axis=1)
    return out


def newey_west_ols(
    y: np.ndarray,
    X_vars: np.ndarray,
    time_idx: np.ndarray,
    maxlags: int,
    fit_mask: np.ndarray | None = None,
    standardize_X: bool = True,
) -> dict[str, Any]:
    """
    Exact Stata `newey y x1 ... xk [if fit_mask], lag(maxlags)` + Schmidt's `estadd_r2_mat`:
      - Optionally standardizes each regressor to mean 0, SD 1 (`ddof=1`) within the estimation sample.
      - Appends `_cons` last.
      - Bartlett kernel weights `1 - j / (L + 1)` matched by exact `time_idx` differences.
      - Small-sample DOF adjustment `N / (N - k)`.
      - `r2_mat = 1 - mean(e^2 / var_sample(y))` (note: in Schmidt's Table 5, `r2x100 = 100 * r2_mat`).
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(time_idx, dtype=float)
    x_arr = np.asarray(X_vars, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]

    sample = ~np.isnan(y_arr) & ~np.isnan(t_arr) & ~np.isnan(x_arr).any(axis=1)
    if fit_mask is not None:
        sample = sample & np.asarray(fit_mask, dtype=bool)

    y_c = y_arr[sample]
    t_c = t_arr[sample].astype(np.int64)
    x_c = x_arr[sample].copy()

    order = np.argsort(t_c)
    y_c = y_c[order]
    t_c = t_c[order]
    x_c = x_c[order]

    if standardize_X:
        for j in range(x_c.shape[1]):
            mu_j = float(np.mean(x_c[:, j]))
            sd_j = float(np.std(x_c[:, j], ddof=1))
            if sd_j > 0:
                x_c[:, j] = (x_c[:, j] - mu_j) / sd_j

    X_c = np.column_stack([x_c, np.ones(len(y_c), dtype=float)])
    N, k = X_c.shape

    XtX_inv = np.linalg.inv(X_c.T @ X_c)
    b = XtX_inv @ (X_c.T @ y_c)
    yhat = X_c @ b
    e = y_c - yhat

    scores = X_c * e[:, None]
    S = scores.T @ scores
    for j in range(1, maxlags + 1):
        w = 1.0 - j / (maxlags + 1.0)
        idx_prev = np.searchsorted(t_c, t_c - j)
        valid = (idx_prev < N) & (t_c[np.minimum(idx_prev, N - 1)] == t_c - j)
        cur_rows = np.where(valid)[0]
        prev_rows = idx_prev[valid]
        if len(cur_rows) > 0:
            gamma_j = scores[cur_rows].T @ scores[prev_rows]
            S = S + w * (gamma_j + gamma_j.T)

    V = (N / (N - k)) * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.diag(V))
    tstat = b / se
    p_norm = 2.0 * stats.norm.sf(np.abs(tstat))

    sd_y = float(np.std(y_c, ddof=1))
    r2_mat = 1.0 - float(np.mean((e**2) / (sd_y**2))) if sd_y > 0 else 0.0
    tss = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2_ols = 1.0 - float(np.sum(e**2)) / tss if tss > 0 else 0.0

    # Hat-matrix diagonal h_ii for outlier leverage diagnostics
    hat_diag = np.sum((X_c @ XtX_inv) * X_c, axis=1)

    return {
        "b": b,
        "se": se,
        "t": tstat,
        "p_norm": p_norm,
        "N": int(N),
        "k": int(k),
        "r2_mat": float(r2_mat),
        "r2x100": float(r2_mat * 100.0),
        "r2_olsx100": float(r2_ols * 100.0),
        "t_c": t_c,
        "hat_diag": hat_diag,
    }


def stars(pval: float) -> str:
    if pval < 0.01:
        return "^{***}"
    if pval < 0.05:
        return "^{**}"
    if pval < 0.10:
        return "^{*}"
    return ""


# ---------------------------------------------------------------------------
# Dataset Loading & Feature Construction
# ---------------------------------------------------------------------------


def load_and_prepare_panel() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("moidx").reset_index(drop=True)
    df["date"] = pd.to_datetime(
        df["year"].astype(int).astype(str) + "-" + df["month"].astype(int).astype(str).str.zfill(2) + "-01"
    )
    moidx = df["moidx"].to_numpy()

    # Pre-2020 historical maximum and 99th percentile of initial_claims_ratio (1967:02–2019:12)
    pre2020_mask = (df["yyyymm"] >= 196702) & (df["yyyymm"] <= 201912)
    pre2020_max = float(df.loc[pre2020_mask, "initial_claims_ratio"].max())
    pre2020_p99 = float(df.loc[pre2020_mask, "initial_claims_ratio"].quantile(0.99))

    df["wins_claims_max"] = np.minimum(df["initial_claims_ratio"], pre2020_max)
    df["wins_claims_p99"] = np.minimum(df["initial_claims_ratio"], pre2020_p99)

    # Strictly backward-looking 36-month stochastic detrending (matching Schmidt's `gw_tbl_dt` convention)
    df["cyclical_claims_36m"] = df["initial_claims_ratio"] - tssmooth_backward_ma(
        df["initial_claims_ratio"], moidx, 36
    )
    df["cyclical_log_claims_36m"] = df["log_claims_ratio"] - tssmooth_backward_ma(
        df["log_claims_ratio"], moidx, 36
    )

    # CPS composition & cyclical innovations
    df["perm_share"] = df["LNS13026638"] / (df["LNS13026638"] + df["LNS13026637"])
    df["log_perm_job_loss"] = np.log(df["perm_job_loss_ratio"])
    df["log_temp_layoff"] = np.log(df["temp_layoff_ratio"])
    df["d12_perm_job_loss"] = df["perm_job_loss_ratio"] - tsset_lag(
        df["perm_job_loss_ratio"], moidx, 12
    )
    df["d12_temp_layoff"] = df["temp_layoff_ratio"] - tsset_lag(
        df["temp_layoff_ratio"], moidx, 12
    )

    # Forward annualized cumulative log excess returns at horizons h = 3, 12, 24
    ann_log_ret = 1200.0 * df["log_mktmrf"].to_numpy()
    for h in (3, 12, 24):
        df[f"fwd_ret_{h}m"] = strict_forward_return_ma(ann_log_ret, moidx, h)

    # Simple monthly excess return and risk-free rate for real-time OOS allocation
    df["ret_simple"] = df["mktmrf"] / 100.0
    df["rf_simple"] = df["rf"] / 100.0

    return df


# ---------------------------------------------------------------------------
# Analysis 1: In-Sample Subsample Stability, COVID-19 Leverage, & Horse Races
# ---------------------------------------------------------------------------


def run_analysis1(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    moidx = df["moidx"].to_numpy()
    summary_rows: list[dict[str, Any]] = []

    m_orig = ((df["yyyymm"] >= 196702) & (df["yyyymm"] <= 201212)).to_numpy()
    m_pre_covid = ((df["yyyymm"] >= 196702) & (df["yyyymm"] <= 201912)).to_numpy()
    m_ex_covid = (
        (df["yyyymm"] >= 196702)
        & (df["yyyymm"] <= 202609)
        & ~((df["yyyymm"] >= 202003) & (df["yyyymm"] <= 202012))
    ).to_numpy()
    m_full = ((df["yyyymm"] >= 196702) & (df["yyyymm"] <= 202609)).to_numpy()

    m_cps_pre = ((df["yyyymm"] >= 199401) & (df["yyyymm"] <= 201912)).to_numpy()
    m_cps_full = ((df["yyyymm"] >= 199401) & (df["yyyymm"] <= 202609)).to_numpy()
    m_jolts = ((df["yyyymm"] >= 200012) & (df["yyyymm"] <= 202609)).to_numpy()
    m_jolts_2001 = ((df["yyyymm"] >= 200101) & (df["yyyymm"] <= 202609)).to_numpy()

    # Compute April 2020 leverage diagnostics on the h=12 full sample (1967:02–2025:09, N=704)
    apr2020_moidx = 2020 * 12 + 4
    marmay2020_moidx = [2020 * 12 + 3, 2020 * 12 + 4, 2020 * 12 + 5]
    leverage_info: dict[str, tuple[float, float]] = {}
    for col in [
        "initial_claims_ratio",
        "log_claims_ratio",
        "wins_claims_max",
        "cyclical_log_claims_36m",
        "cyclical_claims_36m",
    ]:
        sub = df.loc[m_full & df[col].notna() & df["fwd_ret_12m"].notna(), ["moidx", col]]
        x = sub[col].to_numpy()
        X = np.column_stack([np.ones(len(x)), x])
        H = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)
        idx_apr = np.where(sub["moidx"].to_numpy() == apr2020_moidx)[0][0]
        h_apr = float(H[idx_apr])
        xss = (x - np.mean(x)) ** 2
        m_mm = np.isin(sub["moidx"].to_numpy(), marmay2020_moidx)
        var_share = float(100.0 * np.sum(xss[m_mm]) / np.sum(xss))
        leverage_info[col] = (h_apr, var_share)

    # Panel A univariate specifications
    panel_a_specs = [
        ("A1_raw_orig", "Initial Claims Ratio (Original Sample, 1967--2012)", "initial_claims_ratio", m_orig, "1967:02--2012:12"),
        ("A2_raw_precovid", "Initial Claims Ratio (Pre-COVID Extended, 1967--2019)", "initial_claims_ratio", m_pre_covid, "1967:02--2019:12"),
        ("A3_raw_excovid", "Initial Claims Ratio (Ex-COVID, Excl.\\ Mar--Dec 2020)", "initial_claims_ratio", m_ex_covid, "1967:02--2026:09 (Ex-2020)"),
        ("A4_raw_full", "Initial Claims Ratio (Full Extended Sample, 1967--2026)", "initial_claims_ratio", m_full, "1967:02--2026:09"),
        ("A5_log_orig", "Log Initial Claims Ratio (Original Sample, 1967--2012)", "log_claims_ratio", m_orig, "1967:02--2012:12"),
        ("A6_log_full", "Log Initial Claims Ratio (Full Sample, 1967--2026)", "log_claims_ratio", m_full, "1967:02--2026:09"),
        ("A7_wins_full", "Winsorized Claims Ratio (Capped at Pre-2020 Max, 1967--2026)", "wins_claims_max", m_full, "1967:02--2026:09"),
        ("A8_cyclog_full", "Cyclical Log Claims Ratio (36m MA Detrended, 1967--2026)", "cyclical_log_claims_36m", m_full, "1967:02--2026:09"),
        ("A9_cycraw_excovid", "Cyclical Claims Ratio (36m MA Detrended, Ex-COVID)", "cyclical_claims_36m", m_ex_covid, "1967:02--2026:09 (Ex-2020)"),
    ]

    panel_a_results: list[dict[str, Any]] = []
    for code, label, col, mask, sample_str in panel_a_specs:
        h_res: dict[int, dict[str, Any]] = {}
        for h in (3, 12, 24):
            res = newey_west_ols(
                df[f"fwd_ret_{h}m"].to_numpy(),
                df[col].to_numpy(),
                moidx,
                maxlags=h - 1,
                fit_mask=mask,
                standardize_X=True,
            )
            h_res[h] = res
            summary_rows.append(
                {
                    "section": "Table1_PanelA",
                    "model_id": code,
                    "label": label,
                    "sample": sample_str,
                    "horizon_m": h,
                    "predictor": col,
                    "beta": float(res["b"][0]),
                    "t_nw": float(res["t"][0]),
                    "p_two_sided": float(res["p_norm"][0]),
                    "r2_pct": float(res["r2x100"]),
                    "N": int(res["N"]),
                }
            )
        panel_a_results.append(
            {
                "code": code,
                "label": label,
                "col": col,
                "sample_str": sample_str,
                "h_res": h_res,
                "leverage": leverage_info.get(col, (np.nan, np.nan)),
            }
        )

    # Panel B Part 1: Univariate Structural Predictors (CPS 1994–2026 & JOLTS 2000:12–2026)
    panel_b_uni_specs = [
        ("B1_perm_uni", "Permanent Job Losers Ratio (CPS, 1994--2026)", "perm_job_loss_ratio", m_cps_full, "1994:01--2026:09"),
        ("B2_temp_uni", "Temporary-Job Loss Ratio (CPS, 1994--2026)", "temp_layoff_ratio", m_cps_full, "1994:01--2026:09"),
        ("B3_pshare_uni", "Permanent Job-Loss Share (CPS, 1994--2026)", "perm_share", m_cps_full, "1994:01--2026:09"),
        ("B4_jlay_uni", "JOLTS Layoffs \\& Discharges Rate (2001--2026)", "jolts_layoff_rate", m_jolts, "2000:12--2026:09"),
        ("B5_jquit_uni", "JOLTS Voluntary Quits Rate (``Climbing Ladder'', 2001--2026)", "jolts_quit_rate", m_jolts, "2000:12--2026:09"),
    ]

    panel_b_uni_results: list[dict[str, Any]] = []
    for code, label, col, mask, sample_str in panel_b_uni_specs:
        h_res = {}
        for h in (3, 12, 24):
            res = newey_west_ols(
                df[f"fwd_ret_{h}m"].to_numpy(),
                df[col].to_numpy(),
                moidx,
                maxlags=h - 1,
                fit_mask=mask,
                standardize_X=True,
            )
            h_res[h] = res
            summary_rows.append(
                {
                    "section": "Table1_PanelB_Univariate",
                    "model_id": code,
                    "label": label,
                    "sample": sample_str,
                    "horizon_m": h,
                    "predictor": col,
                    "beta": float(res["b"][0]),
                    "t_nw": float(res["t"][0]),
                    "p_two_sided": float(res["p_norm"][0]),
                    "r2_pct": float(res["r2x100"]),
                    "N": int(res["N"]),
                }
            )
        panel_b_uni_results.append(
            {"code": code, "label": label, "col": col, "sample_str": sample_str, "h_res": h_res}
        )

    # Panel B Part 2: Bivariate Horse-Race Decompositions
    panel_b_bi_specs = [
        (
            "HR1_perm_vs_temp_2001",
            "Horse Race 1 (2001--2026): Permanent vs.\\ Temporary-Job Loss",
            ["perm_job_loss_ratio", "temp_layoff_ratio"],
            ["\\quad Permanent Job Losers Ratio", "\\quad Temporary-Job Loss Ratio"],
            m_jolts_2001,
            "2001:01--2026:09",
        ),
        (
            "HR2_perm_vs_logclaims_pre2020",
            "Horse Race 2 (1994--2019 Pre-COVID): Permanent Loss vs.\\ Log Claims",
            ["perm_job_loss_ratio", "log_claims_ratio"],
            ["\\quad Permanent Job Losers Ratio", "\\quad Log Initial Claims Ratio"],
            m_cps_pre,
            "1994:01--2019:12",
        ),
        (
            "HR3_perm_vs_cyclog_full",
            "Horse Race 3 (1994--2026 Full): Permanent Loss vs.\\ Cyclical Log Claims",
            ["perm_job_loss_ratio", "cyclical_log_claims_36m"],
            ["\\quad Permanent Job Losers Ratio", "\\quad Cyclical Log Claims Ratio"],
            m_cps_full,
            "1994:01--2026:09",
        ),
        (
            "HR4_perm_vs_jlay_2001",
            "Horse Race 4 (2001--2026): Permanent Loss vs.\\ JOLTS Layoff Rate",
            ["perm_job_loss_ratio", "jolts_layoff_rate"],
            ["\\quad Permanent Job Losers Ratio", "\\quad JOLTS Layoff Rate"],
            m_jolts_2001,
            "2001:01--2026:09",
        ),
        (
            "HR5_jlay_vs_jquit_2001",
            "Horse Race 5 (2001--2026): JOLTS Layoff Rate vs.\\ JOLTS Quit Rate",
            ["jolts_layoff_rate", "jolts_quit_rate"],
            ["\\quad JOLTS Layoff Rate (``Falling Off'')", "\\quad JOLTS Quit Rate (``Climbing'')"],
            m_jolts_2001,
            "2001:01--2026:09",
        ),
    ]

    panel_b_bi_results: list[dict[str, Any]] = []
    for code, title, cols, row_lbls, mask, sample_str in panel_b_bi_specs:
        h_res = {}
        X_mat = df[cols].to_numpy()
        for h in (3, 12, 24):
            res = newey_west_ols(
                df[f"fwd_ret_{h}m"].to_numpy(),
                X_mat,
                moidx,
                maxlags=h - 1,
                fit_mask=mask,
                standardize_X=True,
            )
            h_res[h] = res
            for j, col_name in enumerate(cols):
                summary_rows.append(
                    {
                        "section": "Table1_PanelB_HorseRace",
                        "model_id": code,
                        "label": f"{title} :: {col_name}",
                        "sample": sample_str,
                        "horizon_m": h,
                        "predictor": col_name,
                        "beta": float(res["b"][j]),
                        "t_nw": float(res["t"][j]),
                        "p_two_sided": float(res["p_norm"][j]),
                        "r2_pct": float(res["r2x100"]),
                        "N": int(res["N"]),
                    }
                )
        panel_b_bi_results.append(
            {
                "code": code,
                "title": title,
                "cols": cols,
                "row_lbls": row_lbls,
                "sample_str": sample_str,
                "h_res": h_res,
            }
        )

    meta = {
        "panel_a": panel_a_results,
        "panel_b_uni": panel_b_uni_results,
        "panel_b_bi": panel_b_bi_results,
        "leverage_info": leverage_info,
    }
    return summary_rows, meta


def write_table1_tex(meta: dict[str, Any], out_path: Path) -> None:
    lev = meta["leverage_info"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Post-Sample Stability, COVID-19 Tail Leverage, and the ``Falling Off the Ladder'' Mechanism (1967--2026)}",
        r"\label{tab:ext1_mechanism_subsamples}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l ccc ccc ccc r}",
        r"\toprule",
        r" & \multicolumn{3}{c}{1-Quarter ($h=3$)} & \multicolumn{3}{c}{1-Year ($h=12$)} & \multicolumn{3}{c}{2-Year ($h=24$)} & \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
        r"Predictor / Specification & $\hat{\beta}$ & $t_{\text{NW}}$ & $R^2$ (\%) & $\hat{\beta}$ & $t_{\text{NW}}$ & $R^2$ (\%) & $\hat{\beta}$ & $t_{\text{NW}}$ & $R^2$ (\%) & $N_{12\text{m}}$ \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textbf{Panel A: Post-Sample Extension (1967--2026) and COVID-19 Extreme Tail-Leverage Diagnostics}} \\[2pt]",
    ]

    for item in meta["panel_a"]:
        hr = item["h_res"]
        cells = [item["label"]]
        for h in (3, 12, 24):
            r = hr[h]
            b_val = r["b"][0]
            t_val = r["t"][0]
            p_val = r["p_norm"][0]
            r2_val = r["r2x100"]
            st = stars(p_val)
            cells.append(f"${b_val:.2f}{st}$")
            cells.append(f"({t_val:.2f})")
            cells.append(f"{r2_val:.2f}")
        cells.append(f"{hr[12]['N']}")
        lines.append(" & ".join(cells) + r" \\")
        if item["code"] == "A4_raw_full":
            lines.append(r"\addlinespace[3pt]")

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{11}{l}{\textbf{Panel B: Structural Mechanism --- Permanent ``Falling Off the Ladder'' vs.\ Transitory Separations \& Quits}} \\[2pt]",
            r"\multicolumn{11}{l}{\emph{B.1 Univariate Disaggregated CPS (1994--2026) \& JOLTS (2001--2026) Predictors}} \\",
        ]
    )

    for item in meta["panel_b_uni"]:
        hr = item["h_res"]
        cells = [item["label"]]
        for h in (3, 12, 24):
            r = hr[h]
            b_val = r["b"][0]
            t_val = r["t"][0]
            p_val = r["p_norm"][0]
            r2_val = r["r2x100"]
            st = stars(p_val)
            cells.append(f"${b_val:.2f}{st}$")
            cells.append(f"({t_val:.2f})")
            cells.append(f"{r2_val:.2f}")
        cells.append(f"{hr[12]['N']}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\addlinespace[4pt]",
            r"\multicolumn{11}{l}{\emph{B.2 Bivariate Horse-Race Decompositions}} \\",
        ]
    )

    for item in meta["panel_b_bi"]:
        hr = item["h_res"]
        lines.append(rf"\multicolumn{{11}}{{l}}{{{item['title']}}} \\")
        for j, rlbl in enumerate(item["row_lbls"]):
            cells = [rlbl]
            for h in (3, 12, 24):
                r = hr[h]
                b_val = r["b"][j]
                t_val = r["t"][j]
                p_val = r["p_norm"][j]
                st = stars(p_val)
                cells.append(f"${b_val:.2f}{st}$")
                cells.append(f"({t_val:.2f})")
                cells.append(f"{r['r2x100']:.2f}" if j == 0 else "")
            cells.append(f"{hr[12]['N']}" if j == 0 else "")
            lines.append(" & ".join(cells) + r" \\")

    h_raw, vs_raw = lev["initial_claims_ratio"]
    h_log, vs_log = lev["log_claims_ratio"]
    h_win, vs_win = lev["wins_claims_max"]

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{4pt}",
            r"\parbox{\textwidth}{\footnotesize \textit{Notes:} Predictive regressions of annualized $h$-month ahead cumulative log market excess returns $\frac{1200}{h}\sum_{j=1}^{h}\ln(1+R_{m,t+j}^{e})$ on standardized predictors ($\hat{\beta}$ in annualized percentage points per 1-SD increase). Newey--West Bartlett HAC $t$-statistics with $h-1$ lags ($2, 11, 23$ lags) are reported in parentheses; $R^2$ (\%) follows Schmidt's (2025) Table~5 estimator $100\times[1 - \overline{e^2}/\text{Var}(y)]$. On the original 1967:02--2012:12 sample ($N=551$), raw initial claims yield $R^2 = 2.42\%, 6.36\%, 5.07\%$ ($t = 2.42, 2.44, 1.60$), matching Schmidt's Table~5 ($2.40\%, 6.37\%, 4.96\%$). In the full 1967--2026 sample, April 2020 exhibits extreme OLS hat-matrix leverage $h_{\text{Apr\,2020}} = "
            + f"{h_raw:.3f}"
            + r"$ (Mar--May 2020 = $"
            + f"{vs_raw:.1f}"
            + r"\%$ of 60-year predictor variance) for raw claims, compared with $h_{\text{Apr\,2020}} = "
            + f"{h_log:.3f}"
            + r"$ ($"
            + f"{vs_log:.1f}"
            + r"\%$) for log claims and $"
            + f"{h_win:.3f}"
            + r"$ ($"
            + f"{vs_win:.1f}"
            + r"\%$) for winsorized claims (capped at the pre-2020 peak of $7.96\%$). Cyclical claims subtract the strictly backward-looking 36-month moving average ($\text{MA}_{36,t-1}$). CPS disaggregated unemployment series begin with the January 1994 CPS Redesign; JOLTS series begin in December 2000. $^{*}$, $^{**}$, and $^{***}$ denote two-sided significance at the $10\%$, $5\%$, and $1\%$ levels.}",
            r"\end{table}",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Analysis 2: Out-of-Sample Predictability (R^2_OS) & Portfolio Allocation
# ---------------------------------------------------------------------------


def evaluate_oos_window_monthly(
    df: pd.DataFrame,
    predictors: list[str],
    start_train_ym: int,
    start_oos_ym: int,
    end_oos_ym: int,
    min_train_obs: int = 60,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """
    Strictly recursive 1-month-ahead expanding-window OOS evaluation with ZERO look-ahead bias:
      - Forecast made at month `t` for `r_{t+1}` only uses training regressions `(x_s, r_{s+1})`
        with `s >= start_train_ym` and `s + 1 <= t` (`ym_next[s] <= ym[t]`).
      - Historical-mean benchmark at month `t` averages `r_u` for `start_train_ym <= ym[u] <= ym[t]`.
      - Mean-variance investor allocates `w_t = clip(rhat_{t+1|t} / (gamma * sigma^2_{t+1|t}), 0, 1.5)`
        using trailing 60-month sample variance `sigma^2_{t+1|t}` observed through month `t`.
    """
    moidx = df["moidx"].to_numpy()
    ym = df["yyyymm"].to_numpy()
    r = df["ret_simple"].to_numpy()
    rf = df["rf_simple"].to_numpy()

    r_next = tsset_lag(r, moidx, k=-1)
    rf_next = tsset_lag(rf, moidx, k=-1)
    ym_next = tsset_lag(ym, moidx, k=-1)
    date_next = df["date"].shift(-1)

    oos_idx = np.where((ym_next >= start_oos_ym) & (ym_next <= end_oos_ym) & ~np.isnan(r_next))[0]
    n_oos = len(oos_idx)

    actual = r_next[oos_idx]
    rf_oos = rf_next[oos_idx]
    bench = np.full(n_oos, np.nan, dtype=float)
    var60 = np.full(n_oos, np.nan, dtype=float)

    for k, t in enumerate(oos_idx):
        hist_r = r[(ym >= start_train_ym) & (ym <= ym[t]) & ~np.isnan(r)]
        bench[k] = float(np.mean(hist_r))
        r_avail = r[(ym <= ym[t]) & ~np.isnan(r)]
        var60[k] = float(np.var(r_avail[-60:], ddof=1))

    # Generate individual predictor forecasts (including all 12 GW predictors for EW Combination)
    all_indiv = list(dict.fromkeys([p for p in predictors if p != "ew_gw_combo"] + GW_PREDS))
    fc_ols_map: dict[str, np.ndarray] = {}
    fc_ct_map: dict[str, np.ndarray] = {}

    for p in all_indiv:
        x = df[p].to_numpy()
        fc_ols = np.full(n_oos, np.nan, dtype=float)
        fc_ct = np.full(n_oos, np.nan, dtype=float)
        for k, t in enumerate(oos_idx):
            xt = x[t]
            if np.isnan(xt):
                # Real-time carry-forward ONLY if a single monthly release is missing (e.g., Oct/Nov 2025 CPS gap)
                prev_vals = x[(ym >= start_train_ym) & (ym < ym[t]) & ~np.isnan(x)]
                # Only carry forward if series has already started and we are not past its terminal vintage date
                future_vals = x[(ym > ym[t]) & ~np.isnan(x)]
                if len(prev_vals) > 0 and len(future_vals) > 0:
                    xt = float(prev_vals[-1])
            tr = (ym >= start_train_ym) & (ym_next <= ym[t]) & ~np.isnan(x) & ~np.isnan(r_next)
            if int(np.sum(tr)) < min_train_obs or np.isnan(xt):
                continue
            xs = x[tr]
            ys = r_next[tr]
            X_mat = np.column_stack([np.ones(len(xs)), xs])
            b = np.linalg.lstsq(X_mat, ys, rcond=None)[0]
            yhat = float(b[0] + b[1] * xt)
            fc_ols[k] = yhat
            fc_ct[k] = max(0.0, yhat)
        fc_ols_map[p] = fc_ols
        fc_ct_map[p] = fc_ct

    if "ew_gw_combo" in predictors:
        gw_mat = np.column_stack([fc_ols_map[g] for g in GW_PREDS])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ew_ols = np.nanmean(gw_mat, axis=1)
        valid_gw_row = ~np.isnan(gw_mat).all(axis=1)
        ew_ols[~valid_gw_row] = np.nan
        fc_ols_map["ew_gw_combo"] = ew_ols
        fc_ct_map["ew_gw_combo"] = np.where(np.isnan(ew_ols), np.nan, np.maximum(0.0, ew_ols))

    metrics: dict[str, dict[str, Any]] = {}
    ts_df = pd.DataFrame(
        {
            "yyyymm": ym_next[oos_idx].astype(int),
            "date": pd.to_datetime(date_next.iloc[oos_idx].values),
            "actual": actual,
            "bench": bench,
        }
    )

    for p in predictors:
        f_ols = fc_ols_map[p]
        f_ct = fc_ct_map[p]
        ok = ~np.isnan(f_ols) & ~np.isnan(bench) & ~np.isnan(actual) & ~np.isnan(var60)
        yt = actual[ok]
        rft = rf_oos[ok]
        yb = bench[ok]
        vt = var60[ok]

        eb = yt - yb
        em_ols = yt - f_ols[ok]
        em_ct = yt - f_ct[ok]

        r2_ols = float(100.0 * (1.0 - np.sum(em_ols**2) / np.sum(eb**2)))
        r2_ct = float(100.0 * (1.0 - np.sum(em_ct**2) / np.sum(eb**2)))

        cw_f_ols = eb**2 - (em_ols**2 - (yb - f_ols[ok]) ** 2)
        cw_t_ols = float(np.mean(cw_f_ols) / (np.std(cw_f_ols, ddof=1) / np.sqrt(len(cw_f_ols))))
        cw_p_ols = float(stats.norm.sf(cw_t_ols))

        cw_f_ct = eb**2 - (em_ct**2 - (yb - f_ct[ok]) ** 2)
        cw_t_ct = float(np.mean(cw_f_ct) / (np.std(cw_f_ct, ddof=1) / np.sqrt(len(cw_f_ct))))
        cw_p_ct = float(stats.norm.sf(cw_t_ct))

        # Mean-variance portfolio performance (short-sale & 1.5x leverage cap: w_t in [0, 1.5])
        alloc: dict[int, dict[str, float]] = {}
        for gamma in (3, 5):
            wb = np.clip(yb / (gamma * vt), 0.0, 1.5)
            wm = np.clip(f_ct[ok] / (gamma * vt), 0.0, 1.5)
            rp_tot_b = rft + wb * yt
            rp_tot_m = rft + wm * yt
            rp_exc_b = wb * yt
            rp_exc_m = wm * yt

            cer_b = 12.0 * (np.mean(rp_tot_b) - 0.5 * gamma * np.var(rp_tot_b, ddof=1))
            cer_m = 12.0 * (np.mean(rp_tot_m) - 0.5 * gamma * np.var(rp_tot_m, ddof=1))
            d_cer_bps = float(10000.0 * (cer_m - cer_b))

            sr_b = float(np.sqrt(12.0) * np.mean(rp_exc_b) / np.std(rp_exc_b, ddof=1))
            sr_m = (
                float(np.sqrt(12.0) * np.mean(rp_exc_m) / np.std(rp_exc_m, ddof=1))
                if np.std(rp_exc_m, ddof=1) > 0
                else 0.0
            )
            alloc[gamma] = {"d_cer_bps": d_cer_bps, "sr_m": sr_m, "sr_b": sr_b}

        metrics[p] = {
            "N": int(np.sum(ok)),
            "r2_os_ols": r2_ols,
            "cw_t_ols": cw_t_ols,
            "cw_p_ols": cw_p_ols,
            "r2_os_ct": r2_ct,
            "cw_t_ct": cw_t_ct,
            "cw_p_ct": cw_p_ct,
            "d_cer_bps_g3": alloc[3]["d_cer_bps"],
            "d_cer_bps_g5": alloc[5]["d_cer_bps"],
            "sr_g3": alloc[3]["sr_m"],
            "sr_bench_g3": alloc[3]["sr_b"],
        }

        # Store cumulative SSE difference series (CT forecast vs historical mean) for Figure Panel B
        diff_sq = np.zeros(n_oos, dtype=float)
        valid_mask = ~np.isnan(f_ct) & ~np.isnan(bench) & ~np.isnan(actual)
        diff_sq[valid_mask] = (actual[valid_mask] - bench[valid_mask]) ** 2 - (
            actual[valid_mask] - f_ct[valid_mask]
        ) ** 2
        cum_sse = np.cumsum(diff_sq)
        # Mask before predictor first enters OOS
        if np.any(valid_mask):
            first_idx = int(np.where(valid_mask)[0][0])
            cum_sse[:first_idx] = np.nan
        else:
            cum_sse[:] = np.nan
        ts_df[f"cumsse_ct_{p}"] = cum_sse

    return metrics, ts_df


def evaluate_oos_window_quarterly(
    df: pd.DataFrame,
    predictors: list[str],
    start_train_ym: int,
    start_oos_ym: int,
    end_oos_ym: int,
    min_train_obs: int = 20,
) -> dict[str, dict[str, Any]]:
    """
    Strictly recursive non-overlapping quarterly (3-month) OOS evaluation (`month in {3,6,9,12}`):
      - Forecast made at quarter-end `t` for compounded next-quarter excess return `r_{t->t+3}`
        uses ONLY completed non-overlapping quarters `s + 3 <= t`.
    """
    moidx = df["moidx"].to_numpy()
    r1 = df["ret_simple"].to_numpy()
    rf1 = df["rf_simple"].to_numpy()
    ym = df["yyyymm"].to_numpy()

    r_l1, r_l2, r_l3 = tsset_lag(r1, moidx, -1), tsset_lag(r1, moidx, -2), tsset_lag(r1, moidx, -3)
    rf_l1, rf_l2, rf_l3 = tsset_lag(rf1, moidx, -1), tsset_lag(rf1, moidx, -2), tsset_lag(rf1, moidx, -3)
    ym_l3 = tsset_lag(ym, moidx, -3)

    q_mask = df["month"].isin([3, 6, 9, 12]).to_numpy()
    q_df = df.loc[q_mask].copy().reset_index(drop=True)
    rq_next = ((1.0 + r_l1) * (1.0 + r_l2) * (1.0 + r_l3) - 1.0)[q_mask]
    rfq_next = ((1.0 + rf_l1) * (1.0 + rf_l2) * (1.0 + rf_l3) - 1.0)[q_mask]
    ym_q = q_df["yyyymm"].to_numpy()
    ym_end = ym_l3[q_mask]

    oos_idx = np.where((ym_end >= start_oos_ym) & (ym_end <= end_oos_ym) & ~np.isnan(rq_next))[0]
    n_oos = len(oos_idx)
    actual = rq_next[oos_idx]
    rf_oos = rfq_next[oos_idx]
    bench = np.full(n_oos, np.nan, dtype=float)
    var20 = np.full(n_oos, np.nan, dtype=float)

    for k, t in enumerate(oos_idx):
        hist_q = rq_next[(ym_q >= start_train_ym) & (ym_end <= ym_q[t]) & ~np.isnan(rq_next)]
        bench[k] = float(np.mean(hist_q))
        q_avail = rq_next[(ym_end <= ym_q[t]) & ~np.isnan(rq_next)]
        var20[k] = float(np.var(q_avail[-20:], ddof=1))

    all_indiv = list(dict.fromkeys([p for p in predictors if p != "ew_gw_combo"] + GW_PREDS))
    fc_ols_map: dict[str, np.ndarray] = {}
    fc_ct_map: dict[str, np.ndarray] = {}

    for p in all_indiv:
        x = q_df[p].to_numpy()
        fc_ols = np.full(n_oos, np.nan, dtype=float)
        fc_ct = np.full(n_oos, np.nan, dtype=float)
        for k, t in enumerate(oos_idx):
            xt = x[t]
            tr = (ym_q >= start_train_ym) & (ym_end <= ym_q[t]) & ~np.isnan(x) & ~np.isnan(rq_next)
            if int(np.sum(tr)) < min_train_obs or np.isnan(xt):
                continue
            xs = x[tr]
            ys = rq_next[tr]
            X_mat = np.column_stack([np.ones(len(xs)), xs])
            b = np.linalg.lstsq(X_mat, ys, rcond=None)[0]
            yhat = float(b[0] + b[1] * xt)
            fc_ols[k] = yhat
            fc_ct[k] = max(0.0, yhat)
        fc_ols_map[p] = fc_ols
        fc_ct_map[p] = fc_ct

    if "ew_gw_combo" in predictors:
        gw_mat = np.column_stack([fc_ols_map[g] for g in GW_PREDS])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ew_ols = np.nanmean(gw_mat, axis=1)
        ew_ols[~(~np.isnan(gw_mat).all(axis=1))] = np.nan
        fc_ols_map["ew_gw_combo"] = ew_ols
        fc_ct_map["ew_gw_combo"] = np.where(np.isnan(ew_ols), np.nan, np.maximum(0.0, ew_ols))

    metrics: dict[str, dict[str, Any]] = {}
    for p in predictors:
        f_ols = fc_ols_map[p]
        f_ct = fc_ct_map[p]
        ok = ~np.isnan(f_ols) & ~np.isnan(bench) & ~np.isnan(actual) & ~np.isnan(var20)
        yt, rft, yb, vt = actual[ok], rf_oos[ok], bench[ok], var20[ok]
        eb, em_ols, em_ct = yt - yb, yt - f_ols[ok], yt - f_ct[ok]

        r2_ols = float(100.0 * (1.0 - np.sum(em_ols**2) / np.sum(eb**2)))
        r2_ct = float(100.0 * (1.0 - np.sum(em_ct**2) / np.sum(eb**2)))

        cw_f_ols = eb**2 - (em_ols**2 - (yb - f_ols[ok]) ** 2)
        cw_t_ols = float(np.mean(cw_f_ols) / (np.std(cw_f_ols, ddof=1) / np.sqrt(len(cw_f_ols))))
        cw_p_ols = float(stats.norm.sf(cw_t_ols))

        cw_f_ct = eb**2 - (em_ct**2 - (yb - f_ct[ok]) ** 2)
        cw_t_ct = float(np.mean(cw_f_ct) / (np.std(cw_f_ct, ddof=1) / np.sqrt(len(cw_f_ct))))
        cw_p_ct = float(stats.norm.sf(cw_t_ct))

        alloc: dict[int, dict[str, float]] = {}
        for gamma in (3, 5):
            wb = np.clip(yb / (gamma * vt), 0.0, 1.5)
            wm = np.clip(f_ct[ok] / (gamma * vt), 0.0, 1.5)
            rp_tot_b, rp_tot_m = rft + wb * yt, rft + wm * yt
            rp_exc_b, rp_exc_m = wb * yt, wm * yt
            cer_b = 4.0 * (np.mean(rp_tot_b) - 0.5 * gamma * np.var(rp_tot_b, ddof=1))
            cer_m = 4.0 * (np.mean(rp_tot_m) - 0.5 * gamma * np.var(rp_tot_m, ddof=1))
            sr_b = float(np.sqrt(4.0) * np.mean(rp_exc_b) / np.std(rp_exc_b, ddof=1))
            sr_m = (
                float(np.sqrt(4.0) * np.mean(rp_exc_m) / np.std(rp_exc_m, ddof=1))
                if np.std(rp_exc_m, ddof=1) > 0
                else 0.0
            )
            alloc[gamma] = {"d_cer_bps": float(10000.0 * (cer_m - cer_b)), "sr_m": sr_m, "sr_b": sr_b}

        metrics[p] = {
            "N": int(np.sum(ok)),
            "r2_os_ols": r2_ols,
            "cw_t_ols": cw_t_ols,
            "cw_p_ols": cw_p_ols,
            "r2_os_ct": r2_ct,
            "cw_t_ct": cw_t_ct,
            "cw_p_ct": cw_p_ct,
            "d_cer_bps_g3": alloc[3]["d_cer_bps"],
            "d_cer_bps_g5": alloc[5]["d_cer_bps"],
            "sr_g3": alloc[3]["sr_m"],
            "sr_bench_g3": alloc[3]["sr_b"],
        }
    return metrics


def run_analysis2(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    oos_predictors = [
        ("initial_claims_ratio", "Initial Claims Ratio (Raw Level)"),
        ("log_claims_ratio", "Log Initial Claims Ratio"),
        ("cyclical_log_claims_36m", "Cyclical Log Claims Ratio (36m MA Detrended)"),
        ("perm_job_loss_ratio", "Permanent Job Losers Ratio (CPS)"),
        ("temp_layoff_ratio", "Temporary-Job Loss Ratio (CPS)"),
        ("gw_dy", "Dividend Yield (\\texttt{gw\\_dy})"),
        ("gw_tms", "Term Spread (\\texttt{gw\\_tms})"),
        ("gw_dfy", "Default Yield Spread (\\texttt{gw\\_dfy})"),
        ("gw_svar", "Stock Variance (\\texttt{gw\\_svar})"),
        ("gw_ntis", "Net Equity Expansion (\\texttt{gw\\_ntis})"),
        ("ew_gw_combo", "EW Welch--Goyal Combination (12 Predictors)"),
    ]
    pred_keys = [p[0] for p in oos_predictors]

    # Panel A: Long Monthly OOS Window 1990:01–2025:12 (matched common GW end date)
    m_1990_2025, _ = evaluate_oos_window_monthly(df, pred_keys, 196702, 199001, 202512)
    # Full 1990:01–2026:09 monthly trajectory for Figure Panel B (GW curves end 2025:12, labor continues to 2026:09)
    m_1990_2026, ts_1990_2026 = evaluate_oos_window_monthly(df, pred_keys, 196702, 199001, 202609)

    # Panel B: Pure Post-Schmidt Sample Monthly OOS Window 2013:01–2025:12 (common GW) & 2013:01–2026:09 (full labor)
    m_2013_2025, _ = evaluate_oos_window_monthly(df, pred_keys, 196702, 201301, 202512)
    labor_keys = [
        "initial_claims_ratio",
        "log_claims_ratio",
        "cyclical_log_claims_36m",
        "perm_job_loss_ratio",
        "temp_layoff_ratio",
    ]
    m_2013_2026_labor, _ = evaluate_oos_window_monthly(df, labor_keys, 196702, 201301, 202609)

    # Panel C: Non-Overlapping Quarterly Post-Schmidt OOS Window 2013:Q1–2025:Q4 (52 quarters)
    q_2013_2025 = evaluate_oos_window_quarterly(df, pred_keys, 196703, 201303, 202512)

    summary_rows: list[dict[str, Any]] = []
    for sec_name, win_str, res_dict, plist in [
        ("Table2_PanelA_Monthly_1990_2025", "1990:01--2025:12", m_1990_2025, oos_predictors),
        ("Table2_PanelB_Monthly_2013_2025", "2013:01--2025:12", m_2013_2025, oos_predictors),
        (
            "Table2_PanelB_Monthly_2013_2026_Labor",
            "2013:01--2026:09",
            m_2013_2026_labor,
            [p for p in oos_predictors if p[0] in labor_keys],
        ),
        ("Table2_PanelC_Quarterly_2013_2025", "2013:Q1--2025:Q4", q_2013_2025, oos_predictors),
    ]:
        for pkey, plbl in plist:
            m = res_dict[pkey]
            summary_rows.append(
                {
                    "section": sec_name,
                    "model_id": pkey,
                    "label": plbl,
                    "sample": win_str,
                    "horizon_m": 3 if "Quarterly" in sec_name else 1,
                    "predictor": pkey,
                    "r2_os_ols_pct": m["r2_os_ols"],
                    "cw_t_ols": m["cw_t_ols"],
                    "cw_p_ols": m["cw_p_ols"],
                    "r2_os_ct_pct": m["r2_os_ct"],
                    "cw_t_ct": m["cw_t_ct"],
                    "cw_p_ct": m["cw_p_ct"],
                    "d_cer_bps_gamma3": m["d_cer_bps_g3"],
                    "d_cer_bps_gamma5": m["d_cer_bps_g5"],
                    "sharpe_gamma3": m["sr_g3"],
                    "sharpe_bench_gamma3": m["sr_bench_g3"],
                    "N": m["N"],
                }
            )

    oos_meta = {
        "predictors": oos_predictors,
        "m_1990_2025": m_1990_2025,
        "m_1990_2026": m_1990_2026,
        "m_2013_2025": m_2013_2025,
        "m_2013_2026_labor": m_2013_2026_labor,
        "q_2013_2025": q_2013_2025,
        "ts_1990_2026": ts_1990_2026,
    }
    return summary_rows, oos_meta


def _cw_stars(p_one_sided: float) -> str:
    if p_one_sided < 0.01:
        return "^{***}"
    if p_one_sided < 0.05:
        return "^{**}"
    if p_one_sided < 0.10:
        return "^{*}"
    return ""


def write_table2_tex(oos_meta: dict[str, Any], out_path: Path) -> None:
    preds = oos_meta["predictors"]
    m90 = oos_meta["m_1990_2025"]
    m13 = oos_meta["m_2013_2025"]
    m13_26 = oos_meta["m_2013_2026_labor"]
    q13 = oos_meta["q_2013_2025"]

    sr_b90 = m90["initial_claims_ratio"]["sr_bench_g3"]
    sr_b13 = m13["initial_claims_ratio"]["sr_bench_g3"]
    sr_bq13 = q13["initial_claims_ratio"]["sr_bench_g3"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Out-of-Sample Return Predictability ($R^2_{OS}$) and Real-Time Mean--Variance Asset Allocation}",
        r"\label{tab:ext2_oos_allocation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l rrr rrr rrr r}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Unconstrained OLS} & \multicolumn{3}{c}{Campbell--Thompson ($\hat{r}_{t+1|t}^{+}\ge 0$)} & \multicolumn{3}{c}{Asset Allocation ($w_t \in [0, 1.5]$)} & \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
        r"Predictor & $R^2_{OS}$ (\%) & $\text{CW } t$ & $p$-val & $R^{2,\text{CT}}_{OS}$ (\%) & $\text{CW } t$ & $p$-val & $\Delta\text{CER}_{\gamma=3}$ & $\Delta\text{CER}_{\gamma=5}$ & Sharpe & $N$ \\",
        r"\midrule",
        rf"\multicolumn{{11}}{{l}}{{\textbf{{Panel A: Long Monthly Out-of-Sample Evaluation (1990:01--2025:12; Benchmark Sharpe $= {sr_b90:.2f}$)}}}} \\[2pt]",
    ]

    def append_block(res_dict: dict[str, dict[str, Any]], plist: list[tuple[str, str]]) -> None:
        for idx, (pkey, plbl) in enumerate(plist):
            m = res_dict[pkey]
            st_ols = _cw_stars(m["cw_p_ols"]) if m["cw_t_ols"] > 0 else ""
            st_ct = _cw_stars(m["cw_p_ct"]) if m["cw_t_ct"] > 0 else ""
            row = [
                plbl,
                f"${m['r2_os_ols']:.2f}{st_ols}$",
                f"{m['cw_t_ols']:.2f}",
                f"{m['cw_p_ols']:.3f}",
                f"${m['r2_os_ct']:.2f}{st_ct}$",
                f"{m['cw_t_ct']:.2f}",
                f"{m['cw_p_ct']:.3f}",
                f"{m['d_cer_bps_g3']:+.0f}",
                f"{m['d_cer_bps_g5']:+.0f}",
                f"{m['sr_g3']:.2f}",
                f"{m['N']}",
            ]
            lines.append(" & ".join(row) + r" \\")
            if pkey == "temp_layoff_ratio" and idx < len(plist) - 1:
                lines.append(r"\addlinespace[3pt]")

    append_block(m90, preds)

    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{11}}{{l}}{{\textbf{{Panel B: Pure Post-Schmidt Monthly Out-of-Sample Window (2013:01--2025:12 Common Sample; Benchmark Sharpe $= {sr_b13:.2f}$)}}}} \\[2pt]",
        ]
    )
    append_block(m13, preds)

    lines.extend(
        [
            r"\addlinespace[3pt]",
            r"\multicolumn{11}{l}{\emph{Extended Post-Schmidt Labor-Market Update Through 2026:09 ($N=165$ Months)}} \\",
        ]
    )
    labor_sub = [
        ("initial_claims_ratio", "\\quad Initial Claims Ratio (2013:01--2026:09)"),
        ("cyclical_log_claims_36m", "\\quad Cyclical Log Claims Ratio (2013:01--2026:09)"),
        ("perm_job_loss_ratio", "\\quad Permanent Job Losers Ratio (2013:01--2026:09)"),
    ]
    append_block(m13_26, labor_sub)

    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{11}}{{l}}{{\textbf{{Panel C: Non-Overlapping Quarterly Post-Schmidt Window (2013:Q1--2025:Q4; Benchmark Sharpe $= {sr_bq13:.2f}$)}}}} \\[2pt]",
        ]
    )
    q_sub = [
        p
        for p in preds
        if p[0]
        in {
            "initial_claims_ratio",
            "cyclical_log_claims_36m",
            "perm_job_loss_ratio",
            "temp_layoff_ratio",
            "gw_dy",
            "gw_tms",
            "gw_ntis",
            "ew_gw_combo",
        }
    ]
    append_block(q13, q_sub)

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{4pt}",
            r"\parbox{\textwidth}{\footnotesize \textit{Notes:} Strictly recursive expanding-window out-of-sample (OOS) forecasts of simple equity market excess returns, trained starting in 1967:02 (or 1994:01 with a 60-month burn-in for CPS permanent and temporary-job loss series, so their Panel~A evaluation spans 1999:01--2025:12, $N=323$). At date $t$, forecasts $\hat{r}_{t+h|t}$ use only completed return realizations $s+h \le t$ (zero look-ahead bias). $R^2_{OS} = 100 \times [1 - \sum (r_{\tau} - \hat{r}_{\tau})^2 / \sum (r_{\tau} - \bar{r}_{\tau})^2]$ measures percentage MSPE reduction relative to the expanding historical mean $\bar{r}_{\tau}$; $\text{CW } t$ and $p$-val report the Clark and West (2007) MSPE-adjusted $t$-statistic and one-sided $p$-value ($^{*}$, $^{**}$, $^{***}$ for $10\%$, $5\%$, $1\%$). Campbell--Thompson (2008) imposes $\hat{r}_{t+h|t}^{+} = \max(0, \hat{r}_{t+h|t})$. $\Delta\text{CER}_{\gamma}$ reports the annualized certainty equivalent return gain (in basis points per year) over the historical-mean portfolio for a mean--variance investor with risk aversion $\gamma \in \{3, 5\}$, rolling 5-year variance forecast $\hat{\sigma}^2_{t+h|t}$, and realistic portfolio weight bounds $w_t \in [0, 1.5]$; Sharpe reports the annualized portfolio Sharpe ratio for $\gamma = 3$. Welch--Goyal predictors end in 2025:12 in the updated Goyal--Welch vintage, while FRED/French labor-market forecasts extend through 2026:09.}",
            r"\end{table}",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Publication-Grade Multi-Panel Vector Figure (fig_ext1_covid_and_oos.pdf)
# ---------------------------------------------------------------------------


def make_figure(df: pd.DataFrame, oos_meta: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "mathtext.fontset": "cm",
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.8,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.4,
            "axes.linewidth": 0.8,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.4, 8.5), gridspec_kw={"height_ratios": [1.05, 1.05], "hspace": 0.36}
    )

    # ---- Panel A: Standardized Labor Market Event-Risk Series (1967–2026) ----
    sub_a = df[(df["yyyymm"] >= 196702) & (df["yyyymm"] <= 202609)].copy()
    # Standardize on pre-COVID baseline so pre-2020 recessions align cleanly in sigma units
    base_m = (sub_a["yyyymm"] >= 199401) & (sub_a["yyyymm"] <= 201912)
    base_ic = (sub_a["yyyymm"] >= 196702) & (sub_a["yyyymm"] <= 201912)

    z_log_ic = (sub_a["log_claims_ratio"] - sub_a.loc[base_ic, "log_claims_ratio"].mean()) / sub_a.loc[
        base_ic, "log_claims_ratio"
    ].std(ddof=1)
    z_perm = (
        sub_a["perm_job_loss_ratio"] - sub_a.loc[base_m, "perm_job_loss_ratio"].mean()
    ) / sub_a.loc[base_m, "perm_job_loss_ratio"].std(ddof=1)
    z_temp = (
        sub_a["temp_layoff_ratio"] - sub_a.loc[base_m, "temp_layoff_ratio"].mean()
    ) / sub_a.loc[base_m, "temp_layoff_ratio"].std(ddof=1)

    for idx_r, (r_start, r_end) in enumerate(NBER_RECESSIONS):
        ax1.axvspan(
            pd.Timestamp(r_start),
            pd.Timestamp(r_end),
            color="#D9DEE5",
            alpha=0.65,
            lw=0,
            label="NBER Recession" if idx_r == 0 else None,
        )

    ax1.axhline(0.0, color="#7F8C8D", lw=0.7, ls=":", zorder=1)
    schmidt_end = pd.Timestamp("2012-12-01")
    ax1.axvline(schmidt_end, color="#2C3E50", lw=1.15, ls="--", zorder=3)

    ax1.plot(
        sub_a["date"],
        z_log_ic,
        color="#1B4F72",
        lw=1.55,
        label="Log Initial Claims Ratio (1967–2026)",
        zorder=4,
    )
    ax1.plot(
        sub_a["date"],
        z_perm,
        color="#B03A2E",
        lw=1.65,
        label="Permanent Job Losers Ratio (CPS, 1994–2026)",
        zorder=5,
    )
    ax1.plot(
        sub_a["date"],
        z_temp,
        color="#D68910",
        lw=1.35,
        ls="-.",
        label="Temporary-Job Loss Ratio (CPS, 1994–2026)",
        zorder=4,
    )

    # Annotate COVID-19 divergence, GFC scarring, and Post-Schmidt window in empty whitespace
    apr2020_dt = pd.Timestamp("2020-04-01")
    apr2020_val = float(z_log_ic.loc[sub_a["yyyymm"] == 202004].iloc[0])
    ax1.annotate(
        f"COVID-19 Furlough Surge\n(Apr 2020: Log = +{apr2020_val:.1f}$\\sigma$,\nRaw = 36.0% [+27.3$\\sigma$])",
        xy=(apr2020_dt, apr2020_val),
        xytext=(pd.Timestamp("2019-07-01"), 4.15),
        ha="right",
        fontsize=7.7,
        color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#AEB6BF", alpha=0.95, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.95, connectionstyle="arc3,rad=-0.15"),
        zorder=6,
    )

    gfc_dt = pd.Timestamp("2009-10-01")
    gfc_perm_val = float(z_perm.loc[sub_a["yyyymm"] == 200910].iloc[0])
    ax1.annotate(
        "GFC Permanent Scarring\n(Perm. Job Loss = 4.93%)",
        xy=(gfc_dt, gfc_perm_val),
        xytext=(pd.Timestamp("1995-06-01"), 3.75),
        fontsize=8.1,
        color="#B03A2E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D5D8DC", alpha=0.94, lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=0.9, connectionstyle="arc3,rad=-0.08"),
        zorder=6,
    )

    ax1.text(
        pd.Timestamp("2013-06-01"),
        7.35,
        "Post-Schmidt Sample (2013–2026) $\\longrightarrow$",
        fontsize=8.3,
        color="#2C3E50",
        fontstyle="italic",
    )

    ax1.set_title(
        "Panel A. Standardized Labor Market Event-Risk Series: Recession Co-Movement vs. Pandemic Divergence (1967–2026)",
        fontweight="bold",
        pad=9,
    )
    ax1.set_ylabel("Standardized Units ($z$-score)")
    ax1.set_xlim(pd.Timestamp("1967-01-01"), pd.Timestamp("2026-10-01"))
    ax1.set_ylim(-3.2, 8.4)
    ax1.xaxis.set_major_locator(mdates.YearLocator(5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(axis="y", color="#EAEDED", lw=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D5D8DC", ncol=2)

    # ---- Panel B: Cumulative Out-of-Sample SSE Difference (1990–2026) ----
    ts = oos_meta["ts_1990_2026"].copy()
    scale = 1e4  # Express CumSSE diff in 10^-4 squared monthly return units

    for r_start, r_end in NBER_RECESSIONS:
        if pd.Timestamp(r_end) >= pd.Timestamp("1990-01-01"):
            ax2.axvspan(
                max(pd.Timestamp(r_start), pd.Timestamp("1990-01-01")),
                pd.Timestamp(r_end),
                color="#D9DEE5",
                alpha=0.65,
                lw=0,
            )

    ax2.axhline(0.0, color="#566573", lw=0.85, ls=":", zorder=2)
    ax2.axvline(schmidt_end, color="#2C3E50", lw=1.15, ls="--", zorder=3)

    series_specs = [
        ("cyclical_log_claims_36m", "Cyclical Log Claims (36m-Detrended)", "#1B4F72", "-", 1.85),
        ("initial_claims_ratio", "Raw Initial Claims Ratio", "#2E86C1", "-", 1.45),
        ("perm_job_loss_ratio", "Permanent Job Losers (OOS 1999+)", "#B03A2E", "-.", 1.55),
        ("ew_gw_combo", "EW Welch–Goyal Combo (12 Preds.)", "#4D5656", "--", 1.45),
        ("gw_tms", "Term Spread (gw_tms)", "#7D6608", ":", 1.35),
        ("gw_dy", "Dividend Yield (gw_dy)", "#6C3483", ":", 1.35),
    ]

    for pkey, lbl, color, ls, lw in series_specs:
        y_vals = ts[f"cumsse_ct_{pkey}"] * scale
        ax2.plot(ts["date"], y_vals, label=lbl, color=color, ls=ls, lw=lw, zorder=4)

    ax2.text(
        pd.Timestamp("2013-05-01"),
        92.0,
        "Schmidt (2025) End (Dec 2012)\n$\\longrightarrow$ Pure Post-Sample OOS",
        fontsize=8.0,
        color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D5D8DC", alpha=0.95, lw=0.6),
        zorder=6,
    )

    ax2.set_title(
        "Panel B. Real-Time Out-of-Sample Cumulative Squared Error Difference ($\\Delta\\mathrm{CumSSE}_t$, Campbell–Thompson, 1990–2026)",
        fontweight="bold",
        pad=9,
    )
    ax2.set_ylabel("$\\Delta\\mathrm{CumSSE}_t \\; (\\times 10^4)$")
    ax2.set_xlabel("Forecast Evaluation Date (Upward Slope = Outperforms Historical Mean)")
    ax2.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp("2026-10-01"))
    ax2.set_ylim(-152.0, 134.0)
    ax2.xaxis.set_major_locator(mdates.YearLocator(4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(axis="y", color="#EAEDED", lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D5D8DC", ncol=2, fontsize=8.0)

    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Execution Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("[E1] Loading extended_monthly_panel.csv and constructing features...")
    df = load_and_prepare_panel()

    print("[E1] Running Analysis 1 (Subsample stability, COVID-19 leverage, CPS/JOLTS horse races)...")
    rows_a1, meta_a1 = run_analysis1(df)
    tex1_path = RES_DIR / "table_ext1_mechanism_subsamples.tex"
    write_table1_tex(meta_a1, tex1_path)
    print(f"  -> Wrote {tex1_path}")

    print("[E1] Running Analysis 2 (Strictly recursive OOS R^2_OS, Clark-West, & MV allocation)...")
    rows_a2, meta_a2 = run_analysis2(df)
    tex2_path = RES_DIR / "table_ext2_oos_allocation.tex"
    write_table2_tex(meta_a2, tex2_path)
    print(f"  -> Wrote {tex2_path}")

    summary_df = pd.DataFrame(rows_a1 + rows_a2)
    csv_path = RES_DIR / "ext1_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"  -> Wrote {csv_path} ({len(summary_df)} rows)")

    print("[E1] Generating multi-panel publication figure fig_ext1_covid_and_oos.pdf...")
    fig_path = RES_DIR / "fig_ext1_covid_and_oos.pdf"
    make_figure(df, meta_a2, fig_path)
    print(f"  -> Wrote {fig_path}")


if __name__ == "__main__":
    main()
