"""
Part 2: Empirical Stata Regressions (Tables 5, A6, A9, A10A/B/C and Intermediate CSVs)
Pure-Python replication of:
  - stata/predictability_tables.do       -> Results/table5.tex, Results/tableA9.tex,
                                            Intermediates/forecast_combo_graph_data.csv,
                                            Intermediates/combo_graph_data.csv
  - stata/predictability_tables_bivariate.do -> Results/tableA10panelA.tex,
                                                Results/tableA10panelB.tex,
                                                Results/tableA10panelC.tex
  - stata/volatility_tests.do            -> Results/tableA6.tex,
                                            Intermediates/emp_vol_graph_data_fullsample.csv,
                                            Intermediates/estimated_linindices_all.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
INT_DIR = BASE_DIR / "Intermediates"
RES_DIR = BASE_DIR / "Results"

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


# ---------------------------------------------------------------------------
# Stata-exact Data I/O, Time-Series Operators, and Econometric Estimators
# ---------------------------------------------------------------------------


def read_xlsx_stata(path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Replicates Stata's `import excel using <path>, sheet(<sheet_name>) firstrow clear`:
    - Strips spaces from variable names (e.g. 'District of Columbia' -> 'DistrictofColumbia').
    - Keeps first occurrence of any duplicate variable name (renaming duplicates distinctly).
    - Converts numeric columns cleanly while preserving NaN for missing cells.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        wb.close()

    raw_headers = rows[0]
    seen: set[str] = set()
    valid_idx: list[int] = []
    headers: list[str] = []
    for i, h in enumerate(raw_headers):
        if h is None or str(h).strip() == "":
            continue
        name = str(h).strip().replace(" ", "")
        if name in seen:
            name = f"{name}__dup{i}"
        seen.add(name)
        valid_idx.append(i)
        headers.append(name)

    data = [
        [row[i] if i < len(row) else None for i in valid_idx]
        for row in rows[1:]
    ]
    df = pd.DataFrame(data, columns=headers).dropna(how="all").reset_index(drop=True)

    for idx in range(df.shape[1]):
        col_name = df.columns[idx]
        s = df.iloc[:, idx]
        converted = pd.to_numeric(s, errors="coerce")
        is_blank_or_missing = s.isna() | s.astype(str).str.strip().isin(
            ["", ".", "NaN", "NA", "nan", "None"]
        )
        if converted.notna().sum() > 0 and (converted.notna() | is_blank_or_missing).all():
            df[col_name] = converted.astype(float)
    return df


def tsset_lag(values: np.ndarray, time_idx: np.ndarray, k: int = 1) -> np.ndarray:
    """
    Exact Stata `L<k>.var` (or `F<|k|>.var` if k < 0) respecting `tsset time_idx`
    even when gaps or missing time indices are present.
    """
    v = np.asarray(values, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    n = len(v)
    out = np.full(n, np.nan, dtype=float)
    valid_t = ~np.isnan(t)
    if not np.any(valid_t):
        return out

    t_valid = t[valid_t].astype(np.int64)
    v_valid = v[valid_t]
    # Note: assume sorted by time_idx on valid rows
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


def tssmooth_ma(
    series: pd.Series | np.ndarray,
    time_idx: pd.Series | np.ndarray,
    l_lags: int,
    include_curr: int,
    f_leads: int,
) -> np.ndarray:
    """
    Exact Stata `tssmooth ma newvar = exp, window(#l #c #f)` after `tsset time_idx`:
    Uniformly weighted moving average over available non-missing observations at
    offsets `[-#l..-1]`, `[0 if #c == 1]`, `[+1..+#f]` in `time_idx` units.
    """
    v = np.asarray(series, dtype=float)
    t = np.asarray(time_idx, dtype=float)
    offsets = (
        list(range(-l_lags, 0))
        + ([0] if include_curr == 1 else [])
        + list(range(1, f_leads + 1))
    )
    if not offsets:
        return np.full(len(v), np.nan, dtype=float)

    # Stack shifted series using exact tsset_lag (note: offset +m is lag k = -m)
    shifted = np.column_stack([tsset_lag(v, t, k=-off) for off in offsets])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(shifted, axis=1)
    # Rows where time_idx itself is missing must remain NaN
    out[np.isnan(t)] = np.nan
    return out


def stata_ols(
    y: np.ndarray,
    X_vars: np.ndarray | None,
    fit_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact Stata `reg y x1 ... xk [if fit_mask]`:
    Adds `_cons` last, computes OLS coefficients, fitted values, residuals, R^2, N, df_r.
    """
    y_arr = np.asarray(y, dtype=float)
    n_total = len(y_arr)
    if X_vars is None or X_vars.size == 0:
        x_arr = np.empty((n_total, 0), dtype=float)
    else:
        x_arr = np.asarray(X_vars, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]

    valid = ~np.isnan(y_arr) & ~np.isnan(x_arr).any(axis=1)
    if fit_mask is not None:
        sample = valid & np.asarray(fit_mask, dtype=bool)
    else:
        sample = valid

    y_c = y_arr[sample]
    X_c = np.column_stack([x_arr[sample], np.ones(sample.sum(), dtype=float)])
    N, k = X_c.shape

    XtX_inv = np.linalg.inv(X_c.T @ X_c)
    b = XtX_inv @ (X_c.T @ y_c)
    yhat_sample = X_c @ b
    e_sample = y_c - yhat_sample

    rss = float(np.sum(e_sample**2))
    tss = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else 0.0

    # Full-vector predictions (`predict predval` in Stata predicts wherever X is non-missing)
    x_valid = ~np.isnan(x_arr).any(axis=1)
    yhat_all = np.full(n_total, np.nan, dtype=float)
    if np.any(x_valid):
        X_all_valid = np.column_stack(
            [x_arr[x_valid], np.ones(x_valid.sum(), dtype=float)]
        )
        yhat_all[x_valid] = X_all_valid @ b

    resid_all = y_arr - yhat_all
    resid_sample = np.full(n_total, np.nan, dtype=float)
    resid_sample[sample] = e_sample

    # HC1 robust covariance (`reg ..., r` in Stata uses N / (N - k) scaling)
    scores = X_c * e_sample[:, None]
    V_hc1 = (N / (N - k)) * (XtX_inv @ (scores.T @ scores) @ XtX_inv)
    se_hc1 = np.sqrt(np.diag(V_hc1))
    t_hc1 = np.where(se_hc1 > 0, b / se_hc1, np.nan)

    return {
        "b": b,
        "V_hc1": V_hc1,
        "se_hc1": se_hc1,
        "t_hc1": t_hc1,
        "N": int(N),
        "k": int(k),
        "df_r": int(N - k),
        "r2": float(r2),
        "sample": sample,
        "yhat_all": yhat_all,
        "resid_all": resid_all,
        "resid_sample": resid_sample,
    }


def stata_newey(
    y: np.ndarray,
    X_vars: np.ndarray | None,
    time_idx: np.ndarray,
    maxlags: int,
    fit_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Exact Stata `newey y x1 ... xk [if fit_mask], lag(maxlags)` + `estadd_r2_mat`:
    - Appends `_cons` as the last regressor.
    - Uses Bartlett kernel weights `1 - j / (L + 1)` for `j = 1..L` matched by exact
      `time_idx` differences `t_a - t_b == j`.
    - Uses Stata's small-sample degrees-of-freedom factor `N / (N - k)`.
    - Computes `estadd_r2_mat`: `1 - mean( ((y - yhat)^2) / sd(y)^2 )` where `sd(y)` uses `ddof=1`.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(time_idx, dtype=float)
    n_total = len(y_arr)
    if X_vars is None or X_vars.size == 0:
        x_arr = np.empty((n_total, 0), dtype=float)
    else:
        x_arr = np.asarray(X_vars, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]

    sample = ~np.isnan(y_arr) & ~np.isnan(t_arr) & ~np.isnan(x_arr).any(axis=1)
    if fit_mask is not None:
        sample = sample & np.asarray(fit_mask, dtype=bool)

    y_c = y_arr[sample]
    t_c = t_arr[sample].astype(np.int64)
    x_c_raw = x_arr[sample]

    order = np.argsort(t_c)
    y_c = y_c[order]
    t_c = t_c[order]
    x_c_raw = x_c_raw[order]

    X_c = np.column_stack([x_c_raw, np.ones(len(y_c), dtype=float)])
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

    sd_y = float(np.std(y_c, ddof=1))
    res2_mean = float(np.mean((e**2) / (sd_y**2))) if sd_y > 0 else 1.0
    r2_mat = 1.0 - res2_mean

    tss = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2_std = 1.0 - float(np.sum(e**2)) / tss if tss > 0 else 0.0

    # Notice: `appendmodels_r2` uses `eret post b V` without `dof()`, so esttab uses N(0,1) p-values;
    # we also store df_r for standalone newey models.
    p_norm = 2.0 * stats.norm.sf(np.abs(tstat))
    p_t = 2.0 * stats.t.sf(np.abs(tstat), df=N - k)

    return {
        "b": b,
        "V": V,
        "se": se,
        "t": tstat,
        "p_norm": p_norm,
        "p_t": p_t,
        "N": int(N),
        "k": int(k),
        "df_r": int(N - k),
        "r2_mat": float(r2_mat),
        "r2x100": float(r2_mat * 100.0),
        "r2": float(r2_std),
    }


def _tex_escape_label(lbl: str) -> str:
    """Escapes underscores in Stata variable labels as `esttab` does (preserving `&`)."""
    return lbl.replace("_", r"\_")


def _stars_str(pval: float, levels: list[tuple[str, float]]) -> str:
    """Formats `\sym{...}` according to `star(* 0.10 ** 0.05 *** 0.01)`."""
    sym = ""
    for s, cutoff in levels:
        if pval < cutoff:
            sym = s
    return rf"\sym{{{sym}}}" if sym else ""


# ---------------------------------------------------------------------------
# Data Preparation Shared Across Part 2A, 2B, 2C
# ---------------------------------------------------------------------------


def prepare_all_factors() -> pd.DataFrame:
    """
    Replicates lines 11-102 of `stata/predictability_tables.do` and caches
    `Intermediates/stata_all_factors_prep.pkl`.
    """
    INT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    gw = read_xlsx_stata(DATA_DIR / "GW_predictors.xlsx", "GW_predictors")
    for v in [
        "dp",
        "dy",
        "ep",
        "svar",
        "bm",
        "tms",
        "dfy",
        "tbl",
        "lty",
        "ltr",
        "ntis",
        "infl",
        "dfr",
    ]:
        gw[f"gw_{v}"] = gw[v].astype(float)

    gw["yy"] = np.floor(gw["yyyymm"] / 100.0).astype(int)
    gw["mm"] = (gw["yyyymm"] - gw["yy"] * 100).astype(int)
    gw["moidx"] = (gw["yy"] * 12 + gw["mm"]).astype(int)
    gw = gw.sort_values("moidx").reset_index(drop=True)

    tbl_ma12 = tssmooth_ma(gw["tbl"], gw["moidx"], 12, 0, 0)
    gw["gw_tbl_dt"] = gw["tbl"] - tbl_ma12

    lty_ma12 = tssmooth_ma(gw["lty"], gw["moidx"], 12, 0, 0)
    gw["gw_lty_dt"] = gw["lty"] - lty_ma12

    infl_ma12 = tssmooth_ma(gw["infl"], gw["moidx"], 12, 0, 0)
    gw["gw_infl_dt"] = gw["infl"] - infl_ma12

    gw["gw_tms_dt"] = gw["gw_lty_dt"] - gw["gw_tbl_dt"]

    gw_keep = [c for c in gw.columns if c.startswith("gw_")] + ["moidx"]
    gw_sub = gw[gw_keep].sort_values("moidx").reset_index(drop=True)

    # DMF data
    dmf = pd.read_csv(DATA_DIR / "BLS_DMF_factor.csv")
    dmf.columns = [c.strip().lower() for c in dmf.columns]
    dmf["year"] = dmf["year"].astype(float)
    dmf["month"] = dmf["month"].astype(float)

    # Factors & claims monthly
    fac = read_xlsx_stata(DATA_DIR / "factors_claims_monthly.xlsx", "factors")
    df = pd.merge(fac, dmf, on=["year", "month"], how="outer")
    df["moidx"] = df["year"] * 12.0 + df["month"]
    df = df.dropna(subset=["moidx"]).copy()
    df["moidx"] = df["moidx"].astype(int)
    df = df.sort_values("moidx").reset_index(drop=True)

    df = pd.merge(df, gw_sub, on="moidx", how="outer").sort_values("moidx").reset_index(drop=True)

    df["in_sample"] = ((df["year"] >= 1967) & (df["year"] <= 2012)).astype(int)
    df["log_mktmrf"] = np.log(1.0 + df["mktmrf"] / 100.0)
    df["log_hml"] = np.log(1.0 + df["hml"] / 100.0)
    df["log_smb"] = np.log(1.0 + df["smb"] / 100.0)
    df["log_dmf"] = np.log(1.0 + df["dmf_pca_ew"])

    lag_pce = tsset_lag(df["pce_deflator"].to_numpy(), df["moidx"].to_numpy(), k=1)
    df["log_real_mktmrf"] = (
        df["log_mktmrf"] - np.log(df["pce_deflator"]) + np.log(lag_pce)
    )

    df.to_pickle(INT_DIR / "stata_all_factors_prep.pkl")
    return df


# ---------------------------------------------------------------------------
# Part 2A: stata/predictability_tables.do -> table5.tex, tableA9.tex, CSVs
# ---------------------------------------------------------------------------


def _write_table5_tex(
    out_path: Path,
    row_labels: list[str],
    blocks: list[tuple[int, dict[int, list[dict[str, Any]]]]],
) -> None:
    """
    Formats `table5.tex` identically to Stata `esttab` with:
      `cells(r2x100_mat(star fmt(2)) t(par fmt(2))) label stats(N, label(N) fmt(0))`
      `drop(_cons) star(* 0.10 ** 0.05 *** 0.01) compress title(Post 1967 Sample Estimates)`
    """
    star_levels = [("*", 0.10), ("**", 0.05), ("***", 0.01)]
    n_cols = 12  # 3 portfolios x (1 sp col + 3 horizons)

    lines = [
        r"\begin{table}[htbp]\centering",
        r"\def\sym#1{\ifmmode^{#1}\else\(^{#1}\)\fi}",
        r"\caption{Post 1967 Sample Estimates}",
        rf"\begin{{tabular}}{{l*{{{n_cols}}}{{c}}}}",
        r"\hline\hline",
    ]

    col_nums = "&".join(rf"\multicolumn{{1}}{{c}}{{({c})}}" for c in range(1, n_cols + 1))
    lines.append(f"{'':<16}&{col_nums}" + r"\\")

    col_titles_list = []
    for _ in blocks:
        col_titles_list.extend([r"\multicolumn{1}{c}{ret}"] + [r"\multicolumn{1}{c}{}"] * 3)
    lines.append(f"{'':<16}&" + "&".join(col_titles_list) + r"\\")

    sub_hdr = "&".join([r"r2x100\_mat/t         "] * n_cols)
    lines.append(f"{'':<16}&{sub_hdr}" + r"\\")
    lines.append(r"\hline")

    for r_idx, raw_lbl in enumerate(row_labels):
        lbl_cell = _tex_escape_label(f"{raw_lbl:<16}")
        top_cells = []
        bot_cells = []
        for _, h_dict in blocks:
            # sp column is blank for predictor rows
            top_cells.append(" " * 18)
            bot_cells.append(" " * 18)
            for h in (3, 12, 24):
                m = h_dict[h][r_idx]
                r2_str = f"{m['r2x100']:.2f}"
                # appendmodels_r2 uses eret post b V (no df_r -> normal p-value)
                star = _stars_str(float(m["p_norm"][0]), star_levels)
                t_str = f"({m['t'][0]:.2f})"
                top_cells.append(f"{r2_str:>9}{star:<9}")
                bot_cells.append(f"{t_str:>9}{'':<9}")
        lines.append(f"{lbl_cell}&" + "&".join(top_cells) + r"\\")
        lines.append(f"{'':<16}&" + "&".join(bot_cells) + r"\\")

    lines.append(r"\hline")
    n_cells = []
    for sp_n, _ in blocks:
        n_cells.append(f"{sp_n:>9}{'':<9}")
        n_cells.extend([" " * 18] * 3)
    lines.append(f"{'N':<16}&" + "&".join(n_cells) + r"\\")
    lines.extend([r"\hline\hline", r"\end{tabular}", r"\end{table}"])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tableA9_tex(
    out_path: Path,
    col_headers: list[str],
    row_labels: list[str],
    corr_cells: list[list[tuple[float, float] | None]],
) -> None:
    """
    Formats `tableA9.tex` identically to Stata `esttab` with:
      `unstack noobs cells(b(star fmt(2))) label star(* 0.05) compress`
    """
    star_levels = [("*", 0.05)]
    lines = [
        "{",
        r"\def\sym#1{\ifmmode^{#1}\else\(^{#1}\)\fi}",
        r"\begin{tabular}{l*{3}{c}}",
        r"\hline\hline",
        f"{'':<16}" + r"&\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}\\",
        f"{'':<16}&"
        + "&".join(rf"\multicolumn{{1}}{{c}}{{{_tex_escape_label(h)}}}" for h in col_headers)
        + r"\\",
        f"{'':<16}&" + "&".join([f"{'b':>9}{'':<7}"] * 3) + r"\\",
        r"\hline",
    ]

    for r_idx, raw_lbl in enumerate(row_labels):
        lbl_cell = _tex_escape_label(f"{raw_lbl:<16}")
        cells = []
        for c_idx in range(3):
            entry = corr_cells[r_idx][c_idx]
            if entry is None:
                cells.append(" " * 16)
            else:
                r_val, p_val = entry
                # Avoid negative zero "-0.00"
                if abs(r_val) < 0.005:
                    r_str = "0.00" if r_val >= -1e-12 else f"{r_val:.2f}"
                    if r_str == "-0.00":
                        r_str = "0.00"
                else:
                    r_str = f"{r_val:.2f}"
                star = _stars_str(p_val, star_levels)
                cells.append(f"{r_str:>9}{star:<7}")
        lines.append(f"{lbl_cell}&" + "&".join(cells) + r"\\")

    lines.extend([r"\hline\hline", r"\end{tabular}", "}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_predictability(df_base: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Executes `stata/predictability_tables.do`:
      - Writes `Intermediates/forecast_combo_graph_data.csv`
      - Writes `Intermediates/stata_pre_predictability_prep.pkl`
      - Writes `Results/table5.tex`
      - Writes `Results/tableA9.tex`
      - Writes `Intermediates/combo_graph_data.csv`
    """
    if df_base is None:
        df_base = prepare_all_factors()
    df = df_base.copy()

    df["fc_dep"] = tssmooth_ma(df["log_mktmrf"], df["moidx"], 0, 0, 12)

    m_post28 = (df["year"] >= 1928).to_numpy()
    m_ins = (df["in_sample"] == 1).to_numpy()

    yhat_ew_v2 = np.zeros(len(df), dtype=float)
    for gwvar in GW_PREDS:
        ols_res = stata_ols(df["fc_dep"].to_numpy(), df[gwvar].to_numpy(), fit_mask=m_post28)
        yhat_ew_v2 = yhat_ew_v2 + (1.0 / 13.0) * ols_res["yhat_all"]
    df["yhat_ew_v2"] = yhat_ew_v2

    yhat_ew_v3 = np.zeros(len(df), dtype=float)
    for gwvar in GW_PREDS:
        ols_res = stata_ols(df["fc_dep"].to_numpy(), df[gwvar].to_numpy(), fit_mask=m_ins)
        yhat_ew_v3 = yhat_ew_v3 + (1.0 / 13.0) * ols_res["yhat_all"]
    df["yhat_ew_v3"] = yhat_ew_v3

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        df["log_initial_claims_ratio"] = np.log(df["initial_claims_ratio"])

    # Export forecast_combo_graph_data.csv (lines 140-148)
    fc_graph = pd.DataFrame(
        {
            "month": df["month"],
            "yhat_ew_v2": df["yhat_ew_v2"],
            "yhat_ew_v3": df["yhat_ew_v3"],
            "gw_dy": df["gw_dy"],
            "initial_claims_ratio": df["initial_claims_ratio"],
            "yr": df["year"],
        }
    )
    fc_graph.to_csv(INT_DIR / "forecast_combo_graph_data.csv", index=False)

    # Save pre_predictability_prep equivalent for volatility_tests.do
    df.to_pickle(INT_DIR / "stata_pre_predictability_prep.pkl")

    # Standardize predictors over in_sample == 1 (lines 233-248)
    df["yhat_combo_post28"] = df["yhat_ew_v2"]
    df["yhat_combo_post67"] = df["yhat_ew_v3"]

    pred_vars = ["initial_claims_ratio", "yhat_combo_post28", "yhat_combo_post67"] + GW_PREDS
    npred = len(pred_vars) - 1  # Stata: global npred = 14 when j reaches 15
    for j, pvar in enumerate(pred_vars, start=1):
        s_in = df.loc[m_ins, pvar]
        mu = float(s_in.mean())
        sd = float(s_in.std(ddof=1))
        df[f"pred{j}"] = (df[pvar] - mu) / sd

    # Run Table 5 Newey-West regressions (lines 259-299)
    moidx_arr = df["moidx"].to_numpy()
    blocks: list[tuple[int, dict[int, list[dict[str, Any]]]]] = []
    for portret in ["log_mktmrf", "log_dmf", "log_smb"]:
        ret = 1200.0 * df[portret].to_numpy()
        sp_res = stata_newey(ret, None, moidx_arr, maxlags=1, fit_mask=m_ins)
        h_dict: dict[int, list[dict[str, Any]]] = {}
        for h in (3, 12, 24):
            depvar = tssmooth_ma(ret, moidx_arr, 0, 0, h)
            mod_list = []
            for k in range(1, len(pred_vars) + 1):
                res_k = stata_newey(
                    depvar,
                    df[f"pred{k}"].to_numpy(),
                    moidx_arr,
                    maxlags=h - 1,
                    fit_mask=m_ins,
                )
                mod_list.append(res_k)
            h_dict[h] = mod_list
        blocks.append((sp_res["N"], h_dict))

    _write_table5_tex(RES_DIR / "table5.tex", pred_vars, blocks)

    # Orthogonalize predictors wrt initial_claims_ratio (lines 308-331)
    opred1 = np.zeros(len(df), dtype=float)
    orth_vars = ["yhat_combo_post28", "yhat_combo_post67"] + GW_PREDS
    ic_arr = df["initial_claims_ratio"].to_numpy()
    fc_dep_arr = df["fc_dep"].to_numpy()

    for idx_o, _ in enumerate(orth_vars, start=2):
        res_orth = stata_ols(df[f"pred{idx_o}"].to_numpy(), ic_arr, fit_mask=m_ins)
        opred_j = res_orth["resid_all"]
        df[f"opred{idx_o}"] = opred_j

        res_fc = stata_ols(fc_dep_arr, opred_j, fit_mask=None)
        opred1 = opred1 + (1.0 / npred) * res_fc["yhat_all"]

    opred1_series = pd.Series(opred1)
    df["opred1"] = (opred1_series - float(opred1_series.mean())) / float(
        opred1_series.std(ddof=1)
    )

    df["fut_emp_cuts"] = -df["fut_emp_gth"]

    # Table A9 correlation matrix (lines 414-423)
    # Row labels in order of estpost correlate unstack:
    a9_rows = [
        ("fut_emp_cuts", "fut_emp_cuts"),
        ("pred2", "yhat_combo_post28"),
        ("pred3", "yhat_combo_post67"),
        ("opred1", "yhat_combo_orth"),
    ] + [(f"pred{k}", GW_PREDS[k - 4]) for k in range(4, 16)]

    col_specs = [
        ("pred1", [r[0] for r in a9_rows]),
        ("pred2", ["fut_emp_cuts", "pred3", "opred1"] + [f"pred{k}" for k in range(4, 16)]),
        ("pred3", ["fut_emp_cuts", "opred1"] + [f"pred{k}" for k in range(4, 16)]),
    ]

    corr_cells: list[list[tuple[float, float] | None]] = [
        [None, None, None] for _ in range(len(a9_rows))
    ]
    row_key_to_idx = {k: i for i, (k, _) in enumerate(a9_rows)}

    for c_idx, (anchor_var, other_vars) in enumerate(col_specs):
        vars_in_cmd = [anchor_var] + other_vars
        sub = df[vars_in_cmd].dropna()
        n_obs = len(sub)
        x_anc = sub[anchor_var].to_numpy()
        for ovar in other_vars:
            y_oth = sub[ovar].to_numpy()
            r_val, p_val = stats.pearsonr(x_anc, y_oth)
            corr_cells[row_key_to_idx[ovar]][c_idx] = (float(r_val), float(p_val))

    _write_tableA9_tex(
        RES_DIR / "tableA9.tex",
        col_headers=["initial_claims_ratio", "yhat_combo_post28", "yhat_combo_post67"],
        row_labels=[r[1] for r in a9_rows],
        corr_cells=corr_cells,
    )

    # Export combo_graph_data.csv (lines 429-436)
    df_combo = df.loc[
        df["moidx"].notna(),
        ["year", "month", "fut_emp_cuts", "initial_claims_ratio", "opred1"],
    ].copy()
    df_combo.to_csv(INT_DIR / "combo_graph_data.csv", index=False)

    return df


# ---------------------------------------------------------------------------
# Part 2B: stata/predictability_tables_bivariate.do -> tableA10panelA/B/C.tex
# ---------------------------------------------------------------------------


def _write_tableA10_panel_tex(
    out_path: Path,
    sp_n: int,
    h_models: dict[int, list[dict[str, Any]]],
) -> None:
    """
    Formats `tableA10panelA/B/C.tex` identically to Stata `esttab` with:
      `cells(t(star fmt(2)) r2x100_mat(par([ ]) fmt(1))) label`
      `stats(N, label(N) fmt(0)) drop(_cons) star(* 0.10 ** 0.05 *** 0.01) compress`
      `title(Post 1967 Sample Estimates)`
    """
    star_levels = [("*", 0.10), ("**", 0.05), ("***", 0.01)]
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\def\sym#1{\ifmmode^{#1}\else\(^{#1}\)\fi}",
        r"\caption{Post 1967 Sample Estimates}",
        r"\begin{tabular}{l*{4}{c}}",
        r"\hline\hline",
        f"{'':<16}"
        + r"&\multicolumn{1}{c}{(1)}&\multicolumn{1}{c}{(2)}&\multicolumn{1}{c}{(3)}&\multicolumn{1}{c}{(4)}\\",
        f"{'':<16}"
        + r"&\multicolumn{1}{c}{ret}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}\\",
        f"{'':<16}&" + "&".join([r"t/r2x100\_mat         "] * 4) + r"\\",
        r"\hline",
    ]

    for idx_g, gwvar in enumerate(GW_PREDS):
        model_num = idx_g + 1
        lbl_claims = f"{model_num} & Claims"
        # Note trailing space in Stata line 164: `label var pred`k' "& `label_tmp' "`
        lbl_gw = f"& {gwvar} "

        for coef_idx, lbl in ((0, lbl_claims), (1, lbl_gw)):
            lbl_cell = _tex_escape_label(f"{lbl:<16}")
            top_cells = [" " * 18]
            bot_cells = [" " * 18]
            for h in (3, 12, 24):
                m = h_models[h][idx_g]
                t_val = float(m["t"][coef_idx])
                p_val = float(m["p_norm"][coef_idx])
                t_str = "0.00" if abs(t_val) < 0.005 and f"{t_val:.2f}" == "-0.00" else f"{t_val:.2f}"
                star = _stars_str(p_val, star_levels)
                r2_str = f"[{m['r2x100']:.1f}]"
                top_cells.append(f"{t_str:>9}{star:<9}")
                bot_cells.append(f"{r2_str:>9}{'':<9}")
            lines.append(f"{lbl_cell}&" + "&".join(top_cells) + r"\\")
            lines.append(f"{'':<16}&" + "&".join(bot_cells) + r"\\")

    lines.extend(
        [
            r"\hline",
            f"{'N':<16}&{sp_n:>9}{'':<9}&{' ' * 18}&{' ' * 18}&{' ' * 18}" + r"\\",
            r"\hline\hline",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_bivariate(df_base: pd.DataFrame | None = None) -> None:
    """
    Executes `stata/predictability_tables_bivariate.do`:
      - Writes `Results/tableA10panelA.tex` (`log_mktmrf`)
      - Writes `Results/tableA10panelB.tex` (`log_dmf`)
      - Writes `Results/tableA10panelC.tex` (`log_smb`)
    """
    if df_base is None:
        pkl_path = INT_DIR / "stata_all_factors_prep.pkl"
        df_base = pd.read_pickle(pkl_path) if pkl_path.exists() else prepare_all_factors()

    panel_map = {
        "log_mktmrf": "A",
        "log_dmf": "B",
        "log_smb": "C",
    }

    for tar_var, panel in panel_map.items():
        df = df_base.copy()
        df["target_var"] = df[tar_var]
        df["fc_dep"] = tssmooth_ma(df["target_var"], df["moidx"], 0, 0, 12)

        m_post28 = (df["year"] >= 1928).to_numpy()
        m_ins = (df["in_sample"] == 1).to_numpy()

        yhat_ew_v2 = np.zeros(len(df), dtype=float)
        for gwvar in GW_PREDS:
            res_ols = stata_ols(df["fc_dep"].to_numpy(), df[gwvar].to_numpy(), fit_mask=m_post28)
            yhat_ew_v2 = yhat_ew_v2 + (1.0 / 13.0) * res_ols["yhat_all"]
        df["yhat_combo_post28"] = yhat_ew_v2

        yhat_ew_v3 = np.zeros(len(df), dtype=float)
        for gwvar in GW_PREDS:
            res_ols = stata_ols(df["fc_dep"].to_numpy(), df[gwvar].to_numpy(), fit_mask=m_ins)
            yhat_ew_v3 = yhat_ew_v3 + (1.0 / 13.0) * res_ols["yhat_all"]
        df["yhat_combo_post67"] = yhat_ew_v3

        pred_vars = ["initial_claims_ratio", "yhat_combo_post28", "yhat_combo_post67"] + GW_PREDS
        for j, pvar in enumerate(pred_vars, start=1):
            s_in = df.loc[m_ins, pvar]
            df[f"pred{j}"] = (df[pvar] - float(s_in.mean())) / float(s_in.std(ddof=1))

        ret = 1200.0 * df["target_var"].to_numpy()
        moidx_arr = df["moidx"].to_numpy()
        sp_res = stata_newey(ret, None, moidx_arr, maxlags=1, fit_mask=m_ins)

        h_models: dict[int, list[dict[str, Any]]] = {}
        pred1_arr = df["pred1"].to_numpy()
        for h in (3, 12, 24):
            depvar = tssmooth_ma(ret, moidx_arr, 0, 0, h)
            mod_list = []
            for k in range(4, len(pred_vars) + 1):
                X_biv = np.column_stack([pred1_arr, df[f"pred{k}"].to_numpy()])
                res_k = stata_newey(
                    depvar,
                    X_biv,
                    moidx_arr,
                    maxlags=h - 1,
                    fit_mask=m_ins,
                )
                mod_list.append(res_k)
            h_models[h] = mod_list

        _write_tableA10_panel_tex(
            RES_DIR / f"tableA10panel{panel}.tex",
            sp_n=sp_res["N"],
            h_models=h_models,
        )


# ---------------------------------------------------------------------------
# Part 2C: stata/volatility_tests.do -> tableA6.tex, CSVs
# ---------------------------------------------------------------------------


def prepare_quarterly_emp_vol() -> pd.DataFrame:
    """
    Replicates lines 37-166 of `stata/volatility_tests.do`:
    Builds cross-sectional state employment growth volatility from Hamilton-Owyang + GeoFRED
    and writes `Intermediates/emp_vol_graph_data_fullsample.csv`.
    """
    INT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Monthly GeoFRED payroll employment (sheet `raw_data`)
    raw = read_xlsx_stata(DATA_DIR / "Hamilton_Owyang_extended.xlsx", "raw_data")
    raw["moidx"] = (raw["yy"] * 12 + raw["mm"]).astype(int)
    raw = raw.sort_values("moidx").reset_index(drop=True)

    state_cols_raw = [c for c in raw.columns if c.startswith("state_emp_")]
    long_raw = raw.melt(
        id_vars=["moidx", "yy", "mm"],
        value_vars=state_cols_raw,
        var_name="state",
        value_name="state_emp",
    )
    long_raw["state"] = long_raw["state"].str.slice(len("state_emp_"))
    long_raw = long_raw.sort_values(["state", "moidx"]).reset_index(drop=True)

    # Compute 400 * ((emp + L1 + L2) / (L3 + L4 + L5) - 1) within each state (`xtset fips moidx`)
    gth_parts = []
    for st, grp in long_raw.groupby("state", sort=True):
        grp = grp.sort_values("moidx").copy()
        emp = grp["state_emp"].to_numpy(dtype=float)
        t_m = grp["moidx"].to_numpy(dtype=int)
        l1 = tsset_lag(emp, t_m, 1)
        l2 = tsset_lag(emp, t_m, 2)
        l3 = tsset_lag(emp, t_m, 3)
        l4 = tsset_lag(emp, t_m, 4)
        l5 = tsset_lag(emp, t_m, 5)
        grp["state_emp_gth_alt"] = 400.0 * ((emp + l1 + l2) / (l3 + l4 + l5) - 1.0)
        gth_parts.append(grp)
    addl = pd.concat(gth_parts, ignore_index=True)

    addl = addl[addl["mm"].isin([3, 6, 9, 12])].copy()
    addl["qq"] = addl["mm"] / 3.0
    addl["timeidx"] = addl["yy"] + addl["qq"] / 4.0 - 0.125
    addl["qtridx"] = (addl["yy"] * 4.0 + addl["qq"]).astype(int)
    addl = addl[["qtridx", "timeidx", "state", "state_emp_gth_alt"]]
    addl = addl[~addl["state"].isin(["Alaska", "DistrictofColumbia"])].copy()
    addl = addl.sort_values(["state", "qtridx", "timeidx"]).reset_index(drop=True)

    # 2. Hamilton & Owyang quarterly dataset (sheet `hamilton_owyang`)
    ho = read_xlsx_stata(DATA_DIR / "Hamilton_Owyang_extended.xlsx", "hamilton_owyang")
    ho["timeidx"] = ho["yy"] + ho["qq"] / 4.0 - 0.125
    ho["qtridx"] = ho["yy"] * 4.0 + ho["qq"]
    ho = ho.dropna(subset=["qtridx"]).copy()
    ho["qtridx"] = ho["qtridx"].astype(int)
    ho = ho.sort_values(["qtridx", "timeidx"]).reset_index(drop=True)

    state_cols_ho = [c for c in ho.columns if c.startswith("state_emp_gth_")]
    long_ho = ho.melt(
        id_vars=["qtridx", "timeidx", "yy", "qq", "initial_claims_ratio"],
        value_vars=state_cols_ho,
        var_name="state",
        value_name="state_emp_gth",
    )
    long_ho["state"] = long_ho["state"].str.slice(len("state_emp_gth_"))
    long_ho = long_ho.sort_values(["state", "qtridx", "timeidx"]).reset_index(drop=True)

    # Outer merge on state, qtridx, timeidx (note: 2012Q4..2014Q1 have yy=NaN, qq=NaN, claims=NaN)
    panel = pd.merge(
        long_ho,
        addl,
        on=["state", "qtridx", "timeidx"],
        how="outer",
    )
    panel["state_emp_gth"] = panel["state_emp_gth"].where(
        panel["state_emp_gth"].notna(), panel["state_emp_gth_alt"]
    )
    panel = panel.sort_values(["state", "qtridx"]).reset_index(drop=True)

    # Cross-sectional mean employment growth by qtridx
    panel["total_emp_gth"] = panel.groupby("qtridx")["state_emp_gth"].transform("mean")

    # Compute within-state lag `l.state_emp_gth` (`xtset fips qtridx`)
    lag_parts = []
    for _, grp in panel.groupby("state", sort=True):
        grp = grp.sort_values("qtridx").copy()
        grp["lag_state_emp_gth"] = tsset_lag(
            grp["state_emp_gth"].to_numpy(dtype=float),
            grp["qtridx"].to_numpy(dtype=int),
            1,
        )
        lag_parts.append(grp)
    panel = pd.concat(lag_parts, ignore_index=True)

    # Stata `by fips: reg state_emp_gth total_emp_gth` followed by `predict resid_emp_gth, r`:
    # In Stata, `by fips: reg ...` runs regressions sequentially across `encode state, gen(fips)`
    # (alphabetical order) and leaves the last group's (`fips == 50`, Wyoming) `e(b)` active
    # when `predict ..., r` executes on the full panel.
    last_state = sorted(panel["state"].unique())[-1]
    last_grp = panel[panel["state"] == last_state].sort_values("qtridx")
    b1_last = stata_ols(
        last_grp["state_emp_gth"].to_numpy(dtype=float),
        last_grp["total_emp_gth"].to_numpy(dtype=float),
    )["b"]
    b2_last = stata_ols(
        last_grp["state_emp_gth"].to_numpy(dtype=float),
        np.column_stack(
            [
                last_grp["total_emp_gth"].to_numpy(dtype=float),
                last_grp["lag_state_emp_gth"].to_numpy(dtype=float),
            ]
        ),
    )["b"]

    panel["resid_emp_gth"] = panel["state_emp_gth"] - (
        b1_last[0] * panel["total_emp_gth"] + b1_last[1]
    )
    panel["resid_vol"] = panel.groupby("state")["resid_emp_gth"].transform(
        lambda s: s.std(ddof=1)
    )
    panel["std_emp_gth"] = panel["resid_emp_gth"] / panel["resid_vol"]

    panel["resid_emp_gth_v2"] = panel["state_emp_gth"] - (
        b2_last[0] * panel["total_emp_gth"]
        + b2_last[1] * panel["lag_state_emp_gth"]
        + b2_last[2]
    )
    panel["resid_vol_v2"] = panel.groupby("state")["resid_emp_gth_v2"].transform(
        lambda s: s.std(ddof=1)
    )
    panel["std_emp_gth_v2"] = panel["resid_emp_gth_v2"] / panel["resid_vol_v2"]

    panel["resid_emp_var_no_wgt"] = (1.0 / 50.0) * (panel["std_emp_gth"] ** 2)
    panel["resid_emp_var_v2_no_wgt"] = (1.0 / 50.0) * (panel["std_emp_gth_v2"] ** 2)
    panel_res = panel

    # Stata `collapse (sum) resid_emp_var_no_wgt resid_emp_var_v2_no_wgt, by(qtridx timeidx yy qq initial_claims_ratio)`
    # Note: Stata `(sum)` treats all-missing as 0 (which lines 131-133 then replace back to `.`),
    # and `by(...)` retains groups where yy/qq/initial_claims_ratio are NaN (`dropna=False`).
    collapsed = (
        panel_res.groupby(
            ["qtridx", "timeidx", "yy", "qq", "initial_claims_ratio"],
            dropna=False,
            as_index=False,
        )[["resid_emp_var_no_wgt", "resid_emp_var_v2_no_wgt"]]
        .sum(min_count=0)
        .sort_values("qtridx")
        .reset_index(drop=True)
    )

    collapsed.loc[collapsed["resid_emp_var_no_wgt"] == 0.0, "resid_emp_var_no_wgt"] = np.nan
    collapsed.loc[
        collapsed["resid_emp_var_v2_no_wgt"] == 0.0, "resid_emp_var_v2_no_wgt"
    ] = np.nan

    collapsed["resid_emp_vol_no_wgt"] = np.sqrt(collapsed["resid_emp_var_no_wgt"])
    collapsed["resid_emp_vol_v2_no_wgt"] = np.sqrt(collapsed["resid_emp_var_v2_no_wgt"])

    collapsed["resid_emp_var_no_wgt_sm"] = tssmooth_ma(
        collapsed["resid_emp_var_no_wgt"], collapsed["qtridx"], 2, 1, 2
    )
    collapsed["resid_emp_var_v2_no_wgt_sm"] = tssmooth_ma(
        collapsed["resid_emp_var_v2_no_wgt"], collapsed["qtridx"], 2, 1, 2
    )
    collapsed["resid_emp_vol_sm"] = np.sqrt(collapsed["resid_emp_var_no_wgt_sm"])
    collapsed["resid_emp_vol_v2_sm"] = np.sqrt(collapsed["resid_emp_var_v2_no_wgt_sm"])

    # Sort by `date = mdy(qq*3, 1, yy)` as in lines 147-150 (missing dates sort last in Stata)
    collapsed["_has_missing_date"] = collapsed["yy"].isna() | collapsed["qq"].isna()
    collapsed = collapsed.sort_values(["_has_missing_date", "qtridx"]).drop(
        columns=["_has_missing_date"]
    ).reset_index(drop=True)

    # Export emp_vol_graph_data_fullsample.csv (lines 155-158)
    emp_graph = pd.DataFrame(
        {
            "yy": collapsed["yy"],
            "qq": collapsed["qq"],
            "initial_claims_ratio": collapsed["initial_claims_ratio"],
            "resid_emp_vol_sm": collapsed["resid_emp_vol_sm"],
            "resid_emp_vol_no_wgt": collapsed["resid_emp_vol_no_wgt"],
            "timeidx": collapsed["yy"] + collapsed["qq"] / 4.0 - 0.125,
        }
    )
    emp_graph.to_csv(INT_DIR / "emp_vol_graph_data_fullsample.csv", index=False)

    # Lines 165-166: `gen qtridx = yy*4 + qq; drop if qtridx == .`
    emp_qtr = emp_graph.copy()
    emp_qtr["qtridx"] = emp_qtr["yy"] * 4.0 + emp_qtr["qq"]
    emp_qtr = emp_qtr.dropna(subset=["qtridx"]).copy()
    emp_qtr["qtridx"] = emp_qtr["qtridx"].astype(int)
    emp_qtr.to_pickle(INT_DIR / "stata_quarterly_emp_vol_measures.pkl")
    return emp_qtr


def _write_tableA6_tex(
    out_path: Path,
    row_labels: list[str],
    stacked: dict[int, list[dict[str, Any]]],
    sp1_res: dict[str, Any],
) -> None:
    """
    Formats `tableA6.tex` identically to Stata `esttab`:
      `esttab stacked_2 stacked_3 stacked_1 sp_1 stacked_5 stacked_6 stacked_3`
      `using "$outpath/tableA6.tex", replace cells(t(fmt(2)) r2x100_mat(par([ ]) fmt(1))) label`
      `stats(N r2, label(N R2) fmt(0 3)) drop(_cons)`
    """
    col_order = [2, 3, 1, 0, 5, 6, 3]  # 0 denotes sp_1
    lines = [
        "{",
        r"\def\sym#1{\ifmmode^{#1}\else\(^{#1}\)\fi}",
        r"\begin{tabular}{l*{7}{c}}",
        r"\hline\hline",
        f"{'':<20}"
        + "&".join([""] + [rf"\multicolumn{{1}}{{c}}{{({c})}}" for c in range(1, 8)])
        + r"\\",
        f"{'':<20}"
        + r"&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{abs\_resid\_1}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}&\multicolumn{1}{c}{}\\",
        f"{'':<20}&" + "&".join([r"t/r2x100\_mat"] * 7) + r"\\",
        r"\hline",
    ]

    for r_idx, lbl in enumerate(row_labels):
        lbl_cell = f"{lbl:<20}" if len(lbl) < 20 else lbl
        top_cells = []
        bot_cells = []
        for c_key in col_order:
            if c_key == 0:
                top_cells.append(" " * 12)
                bot_cells.append(" " * 12)
            else:
                m = stacked[c_key][r_idx]
                t_val = float(m["t"][0])
                t_str = "0.00" if abs(t_val) < 0.005 and f"{t_val:.2f}" == "-0.00" else f"{t_val:.2f}"
                r2_str = f"[{m['r2x100']:.1f}]"
                top_cells.append(f"{t_str:>12}")
                bot_cells.append(f"{r2_str:>12}")
        lines.append(f"{lbl_cell}&" + "&".join(top_cells) + r"\\")
        lines.append(f"{'':<20}&" + "&".join(bot_cells) + r"\\")

    lines.extend(
        [
            r"\hline",
            f"{'N':<20}&{' ' * 12}&{' ' * 12}&{' ' * 12}&{sp1_res['N']:>12}&{' ' * 12}&{' ' * 12}&{' ' * 12}"
            + r"\\",
            f"{'R2':<20}&{' ' * 12}&{' ' * 12}&{' ' * 12}&{sp1_res['r2']:>12.3f}&{' ' * 12}&{' ' * 12}&{' ' * 12}"
            + r"\\",
            r"\hline\hline",
            r"\end{tabular}",
            "}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_volatility_tests() -> bool:
    """
    Executes `stata/volatility_tests.do`:
      - Always generates `Intermediates/emp_vol_graph_data_fullsample.csv`
      - Reads `Intermediates/skew_indices_hd2.csv` (from Part 1); if present, generates
        `Intermediates/estimated_linindices_all.csv` and `Results/tableA6.tex` and returns True.
    """
    emp_qtr = prepare_quarterly_emp_vol()

    prep_pkl = INT_DIR / "stata_pre_predictability_prep.pkl"
    if prep_pkl.exists():
        df_prep = pd.read_pickle(prep_pkl)
    else:
        df_prep = run_predictability()

    qtr_rp = df_prep[df_prep["month"].isin([3, 6, 9, 12])][
        ["yhat_ew_v2", "yhat_ew_v3", "year", "quarter"]
    ].copy()
    qtr_rp["qtridx"] = qtr_rp["year"] * 4.0 + qtr_rp["quarter"]
    qtr_rp = qtr_rp[["yhat_ew_v2", "yhat_ew_v3", "qtridx"]].dropna(
        subset=["yhat_ew_v2", "qtridx"]
    )
    qtr_rp["qtridx"] = qtr_rp["qtridx"].astype(int)
    qtr_rp = qtr_rp.sort_values("qtridx").reset_index(drop=True)

    skew_csv = INT_DIR / "skew_indices_hd2.csv"
    if not skew_csv.exists():
        print(
            f"[part2_empirical_stata] Waiting for {skew_csv} from Part 1; "
            "emp_vol_graph_data_fullsample.csv has been generated."
        )
        return False

    skew = pd.read_csv(skew_csv)
    skew.columns = [c.strip().lower() for c in skew.columns]
    skew = skew.sort_values(["yy", "qq"]).reset_index(drop=True)

    # Line 168: `merge 1:1 yy qq using estimated_linindices3.dta`
    merged = pd.merge(emp_qtr, skew, on=["yy", "qq"], how="outer")
    # Note: in Stata, rows only in estimated_linindices3.dta would have qtridx == NaN
    # Line 171: `merge 1:1 qtridx using qtrly_combo_rp_forecasts.dta`
    has_qtr = merged["qtridx"].notna()
    merged_valid = pd.merge(
        merged[has_qtr].copy(), qtr_rp, on="qtridx", how="outer"
    )
    if (~has_qtr).any():
        merged = pd.concat([merged_valid, merged[~has_qtr]], ignore_index=True)
    else:
        merged = merged_valid

    # Stata `merge 1:1 qtridx` leaves rows sorted by `qtridx` (missing qtridx last)
    merged["_q_na"] = merged["qtridx"].isna()
    merged = (
        merged.sort_values(["_q_na", "qtridx"])
        .drop(columns=["_q_na"])
        .reset_index(drop=True)
    )

    # Lines 174-177: export `estimated_linindices_all.csv`
    combo_cols = [c for c in merged.columns if c.startswith("combo_ind_")]
    lin_cols = ["yy", "qq"] + combo_cols + [
        "initial_claims_ratio",
        "resid_emp_vol_no_wgt",
    ]
    merged[lin_cols].to_csv(INT_DIR / "estimated_linindices_all.csv", index=False)

    # Lines 179-274: `tsset qtridx` and AR/VAR first-stage regressions
    q_arr = merged["qtridx"].to_numpy(dtype=float)
    c2_arr = merged["combo_ind_2"].to_numpy(dtype=float)
    ic_arr = merged["initial_claims_ratio"].to_numpy(dtype=float)
    vol_arr = merged["resid_emp_vol_no_wgt"].to_numpy(dtype=float)

    l1_c2 = tsset_lag(c2_arr, q_arr, 1)
    l2_c2 = tsset_lag(c2_arr, q_arr, 2)
    l3_c2 = tsset_lag(c2_arr, q_arr, 3)
    l4_c2 = tsset_lag(c2_arr, q_arr, 4)

    l1_ic = tsset_lag(ic_arr, q_arr, 1)
    l2_ic = tsset_lag(ic_arr, q_arr, 2)
    l3_ic = tsset_lag(ic_arr, q_arr, 3)
    l4_ic = tsset_lag(ic_arr, q_arr, 4)

    in_sample = (~np.isnan(l4_ic)) & (~np.isnan(c2_arr)) & (~np.isnan(ic_arr))

    specs_skew = {
        1: np.column_stack([l1_c2]),
        2: np.column_stack([l1_c2, l2_c2]),
        3: np.column_stack([l1_c2, l2_c2, l3_c2, l4_c2]),
        4: np.column_stack([l1_c2, l1_ic]),
        5: np.column_stack([l1_c2, l2_c2, l1_ic, l2_ic]),
        6: np.column_stack([l1_c2, l2_c2, l3_c2, l4_c2, l1_ic, l2_ic, l3_ic, l4_ic]),
    }
    specs_claims = {
        1: np.column_stack([l1_ic]),
        2: np.column_stack([l1_ic, l2_ic]),
        3: np.column_stack([l1_ic, l2_ic, l3_ic, l4_ic]),
        4: np.column_stack([l1_c2, l1_ic]),
        5: np.column_stack([l1_c2, l2_c2, l1_ic, l2_ic]),
        6: np.column_stack([l1_c2, l2_c2, l3_c2, l4_c2, l1_ic, l2_ic, l3_ic, l4_ic]),
    }
    xlabels = {
        1: "AR(1)",
        2: "AR(2)",
        3: "AR(4)",
        4: "VAR(1)",
        5: "VAR(2)",
        6: "VAR(4)",
    }

    abs_resid: dict[str, np.ndarray] = {}
    sqr_resid: dict[str, np.ndarray] = {}
    r2_str_skew: dict[int, str] = {}
    r2_str_claims: dict[int, str] = {}

    for i in range(1, 7):
        res_s = stata_ols(c2_arr, specs_skew[i], fit_mask=in_sample)
        r_s = res_s["resid_sample"]
        sd_s = float(pd.Series(r_s).std(ddof=1))
        std_r_s = r_s / sd_s
        abs_resid[f"{i}"] = np.abs(std_r_s)
        sqr_resid[f"{i}"] = std_r_s**2
        r2_str_skew[i] = f"{100.0 * res_s['r2']:.1f}"

        res_c = stata_ols(ic_arr, specs_claims[i], fit_mask=in_sample)
        r_c = res_c["resid_sample"]
        sd_c = float(pd.Series(r_c).std(ddof=1))
        std_r_c = r_c / sd_c
        abs_resid[f"{i}b"] = np.abs(std_r_c)
        sqr_resid[f"{i}b"] = std_r_c**2
        r2_str_claims[i] = f"{100.0 * res_c['r2']:.1f}"

    # Lines 251-274: scale variables by full-sample `sd(...)` (without demeaning)
    std_combo_ind_2 = c2_arr / float(pd.Series(c2_arr).std(ddof=1))
    std_claims = ic_arr / float(pd.Series(ic_arr).std(ddof=1))
    std_vol = vol_arr / float(pd.Series(vol_arr).std(ddof=1))

    xs_vol2 = vol_arr**2
    std_vol2 = xs_vol2 / float(pd.Series(xs_vol2).std(ddof=1))

    l_std_claims = tsset_lag(std_claims, q_arr, 1)
    l_std_combo = tsset_lag(std_combo_ind_2, q_arr, 1)

    sample_reg = ~np.isnan(sqr_resid["6"])
    lag_length = 4

    # Models m1..m6 across i=1..6 and 1b..6b
    regressors_by_m = {
        1: (abs_resid, std_vol),
        2: (abs_resid, l_std_claims),
        3: (abs_resid, l_std_combo),
        4: (sqr_resid, std_vol2),
        5: (sqr_resid, l_std_claims),
        6: (sqr_resid, l_std_combo),
    }

    stacked: dict[int, list[dict[str, Any]]] = {}
    for m_idx, (dep_dict, x_vec) in regressors_by_m.items():
        models_m: list[dict[str, Any]] = []
        for i in range(1, 7):
            models_m.append(
                stata_newey(
                    dep_dict[f"{i}"],
                    x_vec,
                    q_arr,
                    maxlags=lag_length,
                    fit_mask=sample_reg,
                )
            )
        for i in range(1, 7):
            models_m.append(
                stata_newey(
                    dep_dict[f"{i}b"],
                    x_vec,
                    q_arr,
                    maxlags=lag_length,
                    fit_mask=sample_reg,
                )
            )
        stacked[m_idx] = models_m

    sp1_res = stata_ols(abs_resid["1"], None, fit_mask=sample_reg)

    row_labels = [
        f"Skewness & {xlabels[i]} & {r2_str_skew[i]}" for i in range(1, 7)
    ] + [
        f"Claims & {xlabels[i]} & {r2_str_claims[i]}" for i in range(1, 7)
    ]

    _write_tableA6_tex(RES_DIR / "tableA6.tex", row_labels, stacked, sp1_res)
    return True


def main() -> None:
    df_base = prepare_all_factors()
    run_predictability(df_base)
    run_bivariate(df_base)
    done_a6 = run_volatility_tests()
    print(
        f"[part2_empirical_stata] Completed predictability & bivariate tables; "
        f"volatility_tests (tableA6) completed={done_a6}."
    )


if __name__ == "__main__":
    main()
