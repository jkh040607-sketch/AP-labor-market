"""
Part 3A: Empirical Time-Series & Local-Projection IRF Figures
Pure-Python replication of:
  - misc/income_returns_emp_graphs.m -> Results/figure5.pdf, Results/figureA1.pdf, Results/figure2.pdf
  - misc/impulse_resp_to_re_inno.m   -> Results/figure6.pdf
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
INT_DIR = BASE_DIR / "Intermediates"
RES_DIR = BASE_DIR / "Results"

NAVY = (0.0, 0.0, 0.5)
GRAY = (0.6, 0.6, 0.6)
RECESSION_COLOR = (0.75, 0.85, 1.0)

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
    dtype=float,
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
        }
    )


def _read_table_xlsx(path: Path, sheet_name: str, header_row: int = 0) -> pd.DataFrame:
    """Reads an Excel worksheet at `header_row` without relying on pandas's openpyxl check."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        wb.close()

    raw_headers = rows[header_row]
    seen: set[str] = set()
    valid_idx: list[int] = []
    headers: list[str] = []
    for i, h in enumerate(raw_headers):
        if h is None or str(h).strip() == "":
            continue
        name = str(h).strip()
        if name in seen:
            name = f"{name}__dup{i}"
        seen.add(name)
        valid_idx.append(i)
        headers.append(name)

    data = [
        [row[i] if i < len(row) else None for i in valid_idx]
        for row in rows[header_row + 1 :]
    ]
    df = pd.DataFrame(data, columns=headers).dropna(how="all").reset_index(drop=True)
    for idx in range(df.shape[1]):
        col_name = df.columns[idx]
        s = df.iloc[:, idx]
        converted = pd.to_numeric(s, errors="coerce")
        is_blank = s.isna() | s.astype(str).str.strip().isin(
            ["", ".", "NaN", "NA", "nan", "None"]
        )
        if converted.notna().sum() > 0 and (converted.notna() | is_blank).all():
            df[col_name] = converted.astype(float)
    return df


def _nanmean_std_norm(
    arr: np.ndarray, ref_mask: np.ndarray | None = None
) -> np.ndarray:
    """MATLAB `(x - nanmean(x(ref))) ./ nanstd(x(ref))` with `ddof=1`."""
    x = np.asarray(arr, dtype=float)
    ref = x if ref_mask is None else x[np.asarray(ref_mask, dtype=bool)]
    valid = ref[~np.isnan(ref)]
    mu = float(np.mean(valid))
    sd = float(np.std(valid, ddof=1))
    return (x - mu) / sd


def _add_recession_shading(ax: plt.Axes, xmin: float, xmax: float) -> None:
    """Port of `toolbox/shade.m`: shades NBER recessions behind lines and keeps ticks on top."""
    for start, finish in RECESSION_DATES:
        if finish < xmin or start > xmax:
            continue
        ax.axvspan(
            max(start, xmin),
            min(finish, xmax),
            facecolor=RECESSION_COLOR,
            edgecolor="none",
            zorder=0,
        )
    ax.set_axisbelow(False)


def olsnw_matlab(
    y: np.ndarray, X: np.ndarray, include_const: bool, nwlags: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact port of Kevin Sheppard's `MFE_Toolbox/timeseries/olsnw.m` + `covnw.m`
    (no small-sample T/(T-K) correction, `demean=0` on score matrix).
    Returns `(b, tstat, se)`.
    """
    y_vec = np.asarray(y, dtype=float).reshape(-1)
    x_mat = np.asarray(X, dtype=float)
    if x_mat.ndim == 1:
        x_mat = x_mat[:, None]
    T = len(y_vec)
    if include_const:
        x_mat = np.column_stack([np.ones(T, dtype=float), x_mat])

    b = np.linalg.lstsq(x_mat, y_vec, rcond=None)[0]
    yhat = x_mat @ b
    eps = y_vec - yhat

    scores = x_mat * eps[:, None]
    V_scores = (scores.T @ scores) / T
    for i in range(1, nwlags + 1):
        w = (nwlags + 1.0 - i) / (nwlags + 1.0)
        gamma_i = (scores[i:, :].T @ scores[: T - i, :]) / T
        V_scores = V_scores + w * (gamma_i + gamma_i.T)

    XpXi = np.linalg.inv((x_mat.T @ x_mat) / T)
    vcvnw = (XpXi @ V_scores @ XpXi) / T
    se = np.sqrt(np.diag(vcvnw))
    tstat = b / se
    return b, tstat, se


# ---------------------------------------------------------------------------
# Figure 5, Figure A1, Figure 2 (misc/income_returns_emp_graphs.m)
# ---------------------------------------------------------------------------


def make_figure5() -> Path:
    """Generates `Results/figure5.pdf`: Equal-weighted forecast combinations and initial claims."""
    df = pd.read_csv(INT_DIR / "forecast_combo_graph_data.csv")
    time_idx = (df["yr"] + df["month"] / 12.0 - 1.0 / 24.0).to_numpy(dtype=float)
    graph_period = time_idx >= 1967.0

    std_dp = _nanmean_std_norm(df["gw_dy"].to_numpy(), graph_period)
    std_claims = _nanmean_std_norm(df["initial_claims_ratio"].to_numpy(), graph_period)
    std_yhat_ew_v2 = _nanmean_std_norm(df["yhat_ew_v2"].to_numpy(), graph_period)

    fig, ax = plt.subplots(figsize=(9.25, 5.25), facecolor="white")
    _add_recession_shading(ax, 1965.0, 2012.0)
    ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.6, zorder=1)

    (l1,) = ax.plot(
        time_idx,
        std_claims,
        color="red",
        linestyle="-",
        linewidth=0.8,
        marker="s",
        markersize=4.5,
        markerfacecolor="none",
        markeredgecolor="red",
        markeredgewidth=0.8,
        label="Initial claims",
        zorder=3,
    )
    (l2,) = ax.plot(
        time_idx,
        std_dp,
        color=GRAY,
        linestyle="-",
        linewidth=1.5,
        label="Div-Price Ratio",
        zorder=4,
    )
    (l3,) = ax.plot(
        time_idx,
        std_yhat_ew_v2,
        color=NAVY,
        linestyle="-",
        linewidth=1.5,
        label="Equity premium combination forecast: 1928-2012",
        zorder=5,
    )

    ax.set_xlim(1965.0, 2012.0)
    ax.set_ylim(-3.0, 5.0)
    ax.set_xticks(np.arange(1965, 2015, 5))
    ax.set_yticks(np.arange(-3, 6, 1))
    ax.set_xlabel("Year")
    ax.set_ylabel("Standard deviations relative to mean")

    leg = ax.legend(
        handles=[l1, l2, l3],
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        fancybox=False,
    )
    leg.get_frame().set_linewidth(0.6)

    out_path = RES_DIR / "figure5.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_figureA1() -> Path:
    """Generates `Results/figureA1.pdf`: GOS cross-sectional trailing k-year income growth quantiles."""
    # Note: row 2 (0-indexed) in `GOS_data_small` holds the variable headers (`year_gos`, ...)
    gos = _read_table_xlsx(
        DATA_DIR / "Guvenen_Ozkan_Song_data.xlsx",
        "GOS_data_small",
        header_row=2,
    )
    yr = gos["year_gos"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.25, 7.25), facecolor="white")
    fig.subplots_adjust(hspace=0.32)

    panels = [
        (
            ax1,
            ["s_5010_5yr", "s_5010_3yr", "s_5010_1yr"],
            "Panel A: Difference between 50th and 10th percentiles of trailing k year real income growth rate",
            False,
        ),
        (
            ax2,
            ["s_9050_5yr", "s_9050_3yr", "s_9050_1yr"],
            "Panel B: Difference between 90th and 50th percentiles of trailing k year real income growth rate",
            True,
        ),
    ]

    for ax, cols, title_str, show_legend in panels:
        _add_recession_shading(ax, 1979.0, 2011.0)
        ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.6, zorder=1)

        (p5,) = ax.plot(
            yr + 5.0,
            gos[cols[0]].to_numpy(dtype=float),
            color=NAVY,
            linestyle="-",
            linewidth=2.0,
            marker="*",
            markersize=7.0,
            label="5 year",
            zorder=4,
        )
        (p3,) = ax.plot(
            yr + 3.0,
            gos[cols[1]].to_numpy(dtype=float),
            color=GRAY,
            linestyle="-",
            linewidth=2.0,
            marker="s",
            markersize=5.5,
            markerfacecolor="none",
            markeredgecolor=GRAY,
            markeredgewidth=1.8,
            label="3 year",
            zorder=3,
        )
        (p1,) = ax.plot(
            yr + 1.0,
            gos[cols[2]].to_numpy(dtype=float),
            color=NAVY,
            linestyle=":",
            linewidth=2.0,
            marker="^",
            markersize=6.0,
            markerfacecolor="none",
            markeredgecolor=NAVY,
            markeredgewidth=1.8,
            label="1 year",
            zorder=5,
        )

        ax.set_title(title_str, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("Difference between quantiles")
        ax.set_xlim(1979.0, 2011.0)
        ax.set_ylim(0.3, 1.0)
        ax.set_xticks(np.arange(1980, 2015, 5))
        ax.set_yticks(np.round(np.arange(0.3, 1.05, 0.1), 1))

        if show_legend:
            leg = ax.legend(
                handles=[p5, p3, p1],
                loc="upper left",
                frameon=True,
                facecolor="white",
                edgecolor="black",
                framealpha=1.0,
                fancybox=False,
            )
            leg.get_frame().set_linewidth(0.6)

    out_path = RES_DIR / "figureA1.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_figure2() -> Path:
    """Generates `Results/figure2.pdf`: Initial claims, skewness index, and employment growth volatility."""
    df = pd.read_csv(INT_DIR / "estimated_linindices_all.csv")
    df = df.dropna(subset=["yy", "qq"]).copy()
    df["timeidx"] = df["yy"] + df["qq"] / 4.0 - 0.125
    df = df.sort_values("timeidx").reset_index(drop=True)

    timeidx = df["timeidx"].to_numpy(dtype=float)
    ic = df["initial_claims_ratio"].to_numpy(dtype=float)
    vol = df["resid_emp_vol_no_wgt"].to_numpy(dtype=float)
    skew = df["combo_ind_2"].to_numpy(dtype=float)

    mask_ic = ~np.isnan(ic)
    std_claims = _nanmean_std_norm(ic, None)
    std_vol1 = _nanmean_std_norm(vol, mask_ic)
    std_vol2 = _nanmean_std_norm(skew, mask_ic)

    fig, ax = plt.subplots(figsize=(9.25, 5.25), facecolor="white")
    _add_recession_shading(ax, 1965.0, 2012.0)
    ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.6, zorder=1)

    (l1,) = ax.plot(
        timeidx,
        std_claims,
        color=NAVY,
        linestyle="-",
        linewidth=2.0,
        label="Initial claims",
        zorder=5,
    )
    (l2,) = ax.plot(
        timeidx,
        std_vol2,
        color=GRAY,
        linestyle="-",
        linewidth=2.0,
        label="Skewness Index",
        zorder=4,
    )
    (l3,) = ax.plot(
        timeidx,
        std_vol1,
        color=NAVY,
        linestyle=":",
        linewidth=1.0,
        marker="s",
        markersize=5.2,
        markerfacecolor="none",
        markeredgecolor=NAVY,
        markeredgewidth=0.9,
        label="Employment growth volatility",
        zorder=3,
    )

    ax.set_xlim(1965.0, 2012.0)
    ax.set_ylim(-4.0, 4.0)
    ax.set_xticks(np.arange(1965, 2015, 5))
    ax.set_yticks(np.arange(-4, 5, 1))
    ax.set_xlabel("Year")
    ax.set_ylabel("Standard deviations relative to mean")

    leg = ax.legend(
        handles=[l1, l2, l3],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        fancybox=False,
    )
    leg.get_frame().set_linewidth(0.6)

    out_path = RES_DIR / "figure2.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 6: Local Projection IRFs to Market Return Innovations (misc/impulse_resp_to_re_inno.m)
# ---------------------------------------------------------------------------


def make_figure6() -> Path:
    """Generates `Results/figure6.pdf`: Local projection impulse responses to real market return shocks."""
    wx = _read_table_xlsx(
        DATA_DIR / "Wu and Xia factors.xlsx",
        "Quarterly_Estimation_Data_v1.cs",
        header_row=0,
    )
    lin = pd.read_csv(INT_DIR / "estimated_linindices_all.csv")
    emp = pd.read_csv(INT_DIR / "emp_vol_graph_data_fullsample.csv")

    time_idx = (wx["year"] + wx["quarter"] / 4.0 - 0.125).to_numpy(dtype=float)
    time_idx2 = (lin["yy"] + lin["qq"] / 4.0 - 0.125).to_numpy(dtype=float)
    time_idx3 = (emp["yy"] + emp["qq"] / 4.0 - 0.125).to_numpy(dtype=float)

    start_idx = max(
        float(np.nanmin(time_idx3[~np.isnan(emp["initial_claims_ratio"].to_numpy())])),
        float(np.nanmin(time_idx2[~np.isnan(lin["combo_ind_1"].to_numpy())])),
    )
    end_idx = min(
        float(np.nanmax(time_idx3[~np.isnan(emp["resid_emp_vol_no_wgt"].to_numpy())])),
        float(np.nanmax(time_idx[~np.isnan(wx["log_real_mkt"].to_numpy())])),
    )

    in_sample = (time_idx >= start_idx) & (time_idx <= end_idx)
    in_sample2 = (time_idx2 >= start_idx) & (time_idx2 <= end_idx)
    in_sample3 = (time_idx3 >= start_idx) & (time_idx3 <= end_idx)

    # Ensure strictly aligned quarterly order across the 3 slices
    wx_sub = wx.loc[in_sample].assign(_t=time_idx[in_sample]).sort_values("_t")
    lin_sub = lin.loc[in_sample2].assign(_t=time_idx2[in_sample2]).sort_values("_t")
    emp_sub = emp.loc[in_sample3].assign(_t=time_idx3[in_sample3]).sort_values("_t")

    if not (
        len(wx_sub) == len(lin_sub) == len(emp_sub)
        and np.allclose(wx_sub["_t"].to_numpy(), lin_sub["_t"].to_numpy())
        and np.allclose(wx_sub["_t"].to_numpy(), emp_sub["_t"].to_numpy())
    ):
        raise RuntimeError("Quarterly sample slices are misaligned in make_figure6().")

    ic_in = emp_sub["initial_claims_ratio"].to_numpy(dtype=float)
    target_vars = np.column_stack(
        [
            wx_sub["real_cons_gth"].to_numpy(dtype=float),
            lin_sub["combo_ind_2"].to_numpy(dtype=float),
            ic_in / np.std(ic_in, ddof=1),
        ]
    )
    target_labels = ["Real consumption growth", "Skewness index", "Initial claims"]

    predictors2 = np.column_stack(
        [
            wx_sub["dy"].to_numpy(dtype=float),
            ic_in,
            wx_sub["tsp"].to_numpy(dtype=float),
            wx_sub["tbl"].to_numpy(dtype=float),
        ]
    )

    log_exret = (
        wx_sub["log_real_mkt"].to_numpy(dtype=float)
        - wx_sub["log_real_rf"].to_numpy(dtype=float)
    )

    nlag = 4
    horizons = np.arange(1, 14)  # 1..13
    n_targets = target_vars.shape[1]
    all_betas2 = np.zeros((n_targets, len(horizons)), dtype=float)
    all_tstats2 = np.zeros((n_targets, len(horizons)), dtype=float)

    T_in = target_vars.shape[0]
    rtn_innovations = log_exret[nlag:]
    rtn_innovations = rtn_innovations / np.std(rtn_innovations, ddof=1)

    for h_idx in range(n_targets):
        if h_idx > 0:
            # MATLAB: target_vars(nlag+1:end, h) ./ std(target_vars(nlag:end, h))
            yy = target_vars[nlag:, h_idx] / np.std(target_vars[nlag - 1 :, h_idx], ddof=1)
        else:
            yy = target_vars[nlag:, h_idx] * 100.0

        M = len(yy)
        lag_cols = [
            target_vars[nlag - j : T_in - j, h_idx] for j in range(1, nlag + 1)
        ]
        xx2 = np.column_stack(
            [np.ones(M, dtype=float)] + lag_cols + [predictors2[nlag - 1 : T_in - 1, :]]
        )

        for j_idx, H in enumerate(horizons):
            L_j = M - H + 1
            yy_h = yy[H - 1 : H - 1 + L_j]
            xx_subset = np.column_stack([xx2[:L_j, :], rtn_innovations[:L_j]])

            if np.linalg.matrix_rank(xx_subset) < xx_subset.shape[1]:
                # MATLAB: xx_subset = xx_subset(:, [1, 3:end]) -> drop col index 1
                keep_cols = [0] + list(range(2, xx_subset.shape[1]))
                xx_subset = xx_subset[:, keep_cols]

            b2, t2, _ = olsnw_matlab(yy_h, xx_subset, include_const=False, nwlags=int(H - 1))
            all_betas2[h_idx, j_idx] = b2[-1]
            all_tstats2[h_idx, j_idx] = t2[-1]

    # Plot Figure 6 (1x3 subplots, 9.25 x 3.25 inches)
    endind = 12
    x_qtrs = horizons[:endind] - 1  # 0..11
    z_crit = float(abs(stats.norm.ppf(0.025)))

    fig, axes = plt.subplots(1, 3, figsize=(9.25, 3.25), facecolor="white")
    fig.subplots_adjust(wspace=0.33)

    for j_idx, ax in enumerate(axes):
        gdata1 = all_betas2[j_idx, :endind]
        se_vec = gdata1 / all_tstats2[j_idx, :endind]
        ci_half = se_vec * z_crit

        ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.6, zorder=1)
        ax.fill_between(
            x_qtrs,
            gdata1 - ci_half,
            gdata1 + ci_half,
            facecolor=NAVY,
            edgecolor="none",
            alpha=0.2,
            zorder=2,
        )
        ax.plot(
            x_qtrs,
            gdata1,
            color=NAVY,
            linestyle="-",
            linewidth=2.0,
            zorder=4,
        )
        ax.axhline(0.0, color="black", linestyle="-", linewidth=1.5, zorder=3)

        ax.set_title(target_labels[j_idx], fontweight="bold")
        ax.set_xlabel("quarters")
        ax.set_ylabel("percentage points" if j_idx == 0 else "standard deviations")
        ax.set_xlim(0, 11)
        ax.set_xticks([0, 5, 10])
        ax.margins(y=0.0)
        # Match MATLAB `axis tight` vertical limits on the plotted envelope
        y_lo = float(np.min(np.minimum(gdata1 - ci_half, 0.0)))
        y_hi = float(np.max(np.maximum(gdata1 + ci_half, 0.0)))
        # Note: in panel 3 (Initial claims), upper CI at q=0 & q=11 slightly exceeds 0
        y_lo = float(np.min(gdata1 - ci_half))
        y_hi = float(np.max(np.maximum(gdata1 + ci_half, 0.0)))
        ax.set_ylim(y_lo, y_hi)

    out_path = RES_DIR / "figure6.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()

    f5 = make_figure5()
    fa1 = make_figureA1()
    f2 = make_figure2()
    f6 = make_figure6()
    print(
        f"[part3a_emp_graphs_irf] Generated: {f2.name}, {f5.name}, {f6.name}, {fa1.name}"
    )


if __name__ == "__main__":
    main()
