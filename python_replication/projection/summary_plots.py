"""Summary plots for Web Appendix Figures A.2 and A.3.

Faithful port of `summary_plots.m`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model_funcs import FROM_QUARTERLY_TO_ANNUAL_PERCENT
from .setup_grid import matlab_num2str


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Palatino", "Palatino Linotype", "Book Antiqua", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )


def summary_plots(
    log_wc: np.ndarray,
    log_r: np.ndarray,
    log_rf: np.ndarray,
    level_r: np.ndarray,
    level_rf: np.ndarray,
    resid_wc: np.ndarray,
    resid_r: np.ndarray,
    grid_options: dict[str, Any],
    results_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Generate Figures A.2 and A.3 matching `summary_plots.m`."""
    should_save = (
        int(grid_options.get("simulation_case", 1)) == 1
        and int(grid_options.get("representative_agent", 0)) == 0
        and results_dir is not None
    )
    if not should_save:
        return None, None

    _configure_plot_style()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_pts = int(grid_options["num_grid_points"])
    x_min_g = float(grid_options["x_grid_min"])
    x_max_g = float(grid_options["x_grid_max"])
    s_min_g = float(grid_options["sigma_grid_min"])
    s_max_g = float(grid_options["sigma_grid_max"])

    x_1d = np.linspace(x_min_g, x_max_g, n_pts)
    s2_1d = np.linspace(s_min_g, s_max_g, n_pts)

    # MATLAB: DefaultAxesColorOrder = [0.0,0.0,0.5; 0.6,0.6,0.6]
    #         line_styles = {'-', '--', ':'}, LINE_WIDTH = 0.8
    colors = [(0.0, 0.0, 0.5), (0.6, 0.6, 0.6)]
    line_styles = ["-", "--", ":"]
    line_width = 0.8

    # MATLAB 1-based `5:6:31` -> `[5, 11, 17, 23, 29]` -> 0-based `[4, 10, 16, 22, 28]`
    steps_0 = list(range(4, n_pts, 6))
    sigma2_grid = np.asarray(grid_options["sigma2_grid"])
    x_grid = np.asarray(grid_options["x_grid"])

    sig_labels = [
        rf"$\sigma = {matlab_num2str(np.sqrt(sigma2_grid[idx]))}$" for idx in steps_0
    ]
    # MATLAB: `x_grid(31 * x)` for 1-based `x` -> 0-based `31 * (idx + 1) - 1` == `x_1d[idx]`
    x_labels = [
        rf"$x = {matlab_num2str(x_grid[n_pts * (idx + 1) - 1])}$" for idx in steps_0
    ]

    # =========================================================================
    # Figure A.2: 2x2 log WC ratio and Log Price-Dividend Ratio
    # =========================================================================
    wc_ee_error = float(np.max(np.abs(resid_wc)))
    pd_ee_error = float(np.max(np.abs(resid_r)))

    pd_r_reshape = np.exp(log_r).reshape((n_pts, n_pts), order="F")
    wc_reshape = log_wc.reshape((n_pts, n_pts), order="F")

    fig_a2, axes_a2 = plt.subplots(2, 2, figsize=(8.2, 6.4))
    fig_a2.patch.set_facecolor("white")

    top_handles = []
    # Tile 1 (top-left): log WC ratio vs x_t
    ax = axes_a2[0, 0]
    for i, idx in enumerate(steps_0):
        (ln,) = ax.plot(
            x_1d,
            wc_reshape[idx, :],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
        top_handles.append(ln)
    ax.set_xlabel(r"skewness ($x_t$)")
    ax.set_ylabel("log WC ratio")
    ax.set_title("log WC ratio")
    ax.text(
        0.03,
        0.94,
        f"max EE error = {wc_ee_error:.3e}",
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
    )

    # Tile 2 (top-right): Log Price-Dividend Ratio vs x_t
    ax = axes_a2[0, 1]
    for i, idx in enumerate(steps_0):
        ax.plot(
            x_1d,
            np.log(pd_r_reshape[idx, :]),
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_xlabel(r"skewness ($x_t$)")
    ax.set_ylabel("Log Price-Dividend Ratio")
    ax.set_title("Log Price-Dividend Ratio")
    ax.text(
        0.03,
        0.94,
        f"max EE error = {pd_ee_error:.3e}",
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="top",
        ha="left",
    )

    # Tile 3 (bottom-left): log WC ratio vs sigma^2_t
    bot_handles = []
    ax = axes_a2[1, 0]
    for i, idx in enumerate(steps_0):
        (ln,) = ax.plot(
            s2_1d,
            wc_reshape[:, idx],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
        bot_handles.append(ln)
    ax.set_xlabel(r"variance ($\sigma_t$)")
    ax.set_ylabel("log WC ratio")
    ax.set_title("log WC ratio")

    # Tile 4 (bottom-right): Log Price-Dividend Ratio vs sigma^2_t
    ax = axes_a2[1, 1]
    for i, idx in enumerate(steps_0):
        ax.plot(
            s2_1d,
            np.log(pd_r_reshape[:, idx]),
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_xlabel(r"variance ($\sigma^2_t$)")
    ax.set_ylabel("Log Price-Dividend Ratio")
    ax.set_title("Log Price-Dividend Ratio")

    fig_a2.subplots_adjust(
        left=0.09, right=0.97, top=0.88, bottom=0.14, wspace=0.25, hspace=0.38
    )
    fig_a2.legend(
        top_handles,
        sig_labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=5,
        frameon=True,
        edgecolor="0.75",
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig_a2.legend(
        bot_handles,
        x_labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.01),
        ncol=5,
        frameon=True,
        edgecolor="0.75",
        handlelength=2.2,
        columnspacing=1.2,
    )

    fig_a2_path = out_dir / "figureA2.pdf"
    fig_a2.savefig(fig_a2_path, format="pdf", bbox_inches="tight")
    plt.close(fig_a2)

    # =========================================================================
    # Figure A.3: 2x3 Equity Premium, Std. Dev. of R_m - R_f, and Sharpe Ratio
    # =========================================================================
    equity_premium_wc = level_r - level_rf
    ep_wc_reshape = (FROM_QUARTERLY_TO_ANNUAL_PERCENT * equity_premium_wc).reshape(
        (n_pts, n_pts), order="F"
    )

    cheb_curr = np.asarray(grid_options["cheb_terms_curr"])
    quad_cheb = np.asarray(grid_options["quad_cheb_terms"])
    quad_w = np.asarray(grid_options["quad_weights"]).reshape(-1)
    aggdgth = np.asarray(grid_options["aggdgth_grid"])
    c_pd_wc_r = np.asarray(grid_options["coeffs_pd_wc_r"]).reshape(-1)
    c_pd_wc_rf = np.asarray(grid_options["coeffs_pd_wc_rf"]).reshape(-1)

    pd_wc_r_vec = cheb_curr @ c_pd_wc_r  # (N,)
    pd_prime_wc_r_mat = np.einsum("qpn,p->qn", quad_cheb, c_pd_wc_r)  # (Q, N)
    pd_wc_rf_vec = cheb_curr @ c_pd_wc_rf  # (N,)

    r_minus_rf_mat = (
        np.exp(
            np.log(np.exp(pd_prime_wc_r_mat) + 1.0)
            - pd_wc_r_vec[None, :]
            + aggdgth
        )
        - np.exp(-pd_wc_rf_vec)[None, :]
    )
    var_r_minus_rf_wc = (quad_w @ (r_minus_rf_mat**2)) - (equity_premium_wc**2)
    std_r_minus_rf_wc = np.sqrt(np.abs(var_r_minus_rf_wc))
    std_reshape = (200.0 * std_r_minus_rf_wc).reshape((n_pts, n_pts), order="F")
    sharpe_reshape = (2.0 * equity_premium_wc / std_r_minus_rf_wc).reshape(
        (n_pts, n_pts), order="F"
    )

    fig_a3, axes_a3 = plt.subplots(2, 3, figsize=(10.5, 6.4))
    fig_a3.patch.set_facecolor("white")

    top_handles_a3 = []
    # Tile 1 (row 0, col 0): Equity premium vs x_t
    ax = axes_a3[0, 0]
    for i, idx in enumerate(steps_0):
        (ln,) = ax.plot(
            x_1d,
            ep_wc_reshape[idx, :],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
        top_handles_a3.append(ln)
    ax.set_ylim(0.0, 20.0)
    ax.set_xlim(x_min_g, x_max_g)
    ax.set_xlabel(r"skewness ($x_t$)")
    ax.set_ylabel("Equity premium")
    ax.set_title("Equity premium")

    # Tile 2 (row 0, col 1): Std. dev. of R_m - R_f vs x_t
    ax = axes_a3[0, 1]
    for i, idx in enumerate(steps_0):
        ax.plot(
            x_1d,
            std_reshape[idx, :],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_ylim(10.0, 40.0)
    ax.set_xlim(x_min_g, x_max_g)
    ax.set_xlabel(r"skewness ($x_t$)")
    ax.set_ylabel(r"Std. dev. of $R_m - R_f$")
    ax.set_title(r"Std. dev. of $R_m - R_f$")

    # Tile 3 (row 0, col 2): Sharpe ratio of R_m vs x_t
    ax = axes_a3[0, 2]
    for i, idx in enumerate(steps_0):
        ax.plot(
            x_1d,
            sharpe_reshape[idx, :],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_ylim(0.15, 0.5)
    ax.set_xlim(x_min_g, x_max_g)
    ax.set_xlabel(r"skewness ($x_t$)")
    ax.set_ylabel(r"Sharpe ratio of $R_m$")
    ax.set_title(r"Sharpe ratio of $R_m$")

    s2_pos = np.linspace(0.1, s_max_g, n_pts - 1)
    sig_pos = np.sqrt(s2_pos)

    bot_handles_a3 = []
    # Tile 4 (row 1, col 0): Equity premium vs variance (sigma^2_t)
    ax = axes_a3[1, 0]
    for i, idx in enumerate(steps_0):
        (ln,) = ax.plot(
            s2_pos,
            ep_wc_reshape[1:, idx],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
        bot_handles_a3.append(ln)
    ax.set_ylim(0.0, 20.0)
    ax.set_xlim(0.0, s_max_g)
    ax.set_xlabel(r"variance ($\sigma^2_t$)")
    ax.set_ylabel("Equity premium")
    ax.set_title("Equity premium")

    # Tile 5 (row 1, col 1): Std. dev. of R_m - R_f vs volatility (sigma_t)
    ax = axes_a3[1, 1]
    for i, idx in enumerate(steps_0):
        ax.plot(
            sig_pos,
            std_reshape[1:, idx],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_ylim(5.0, 45.0)
    ax.set_xlim(0.0, s_max_g - 1.0)
    ax.set_xlabel(r"volatility ($\sigma_t$)")
    ax.set_ylabel(r"Std. dev. of $R_m - R_f$")
    ax.set_title(r"Std. dev. of $R_m - R_f$")

    # Tile 6 (row 1, col 2): Sharpe ratio of R_m vs volatility (sigma_t)
    ax = axes_a3[1, 2]
    for i, idx in enumerate(steps_0):
        ax.plot(
            sig_pos,
            sharpe_reshape[1:, idx],
            color=colors[i % len(colors)],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=line_width,
        )
    ax.set_ylim(0.05, 0.5)
    ax.set_xlim(0.0, s_max_g - 1.0)
    ax.set_xlabel(r"volatility ($\sigma_t$)")
    ax.set_ylabel(r"Sharpe ratio of $R_m$")
    ax.set_title(r"Sharpe ratio of $R_m$")

    fig_a3.subplots_adjust(
        left=0.07, right=0.98, top=0.88, bottom=0.14, wspace=0.27, hspace=0.38
    )
    fig_a3.legend(
        top_handles_a3,
        sig_labels,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.985),
        ncol=5,
        frameon=True,
        edgecolor="0.75",
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig_a3.legend(
        bot_handles_a3,
        x_labels,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.01),
        ncol=5,
        frameon=True,
        edgecolor="0.75",
        handlelength=2.2,
        columnspacing=1.2,
    )

    fig_a3_path = out_dir / "figureA3.pdf"
    fig_a3.savefig(fig_a3_path, format="pdf", bbox_inches="tight")
    plt.close(fig_a3)

    return fig_a2_path, fig_a3_path
