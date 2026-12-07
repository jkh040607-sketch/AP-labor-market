"""Parameter parsing and projection/quadrature grid construction.

Faithful port of `setup_grid.m`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np

from utils.texify import texify
from .nwspgr import nwspgr
from .basis import vec, cheb_poly_2D, bspline_2D


def matlab_num2str(val: float | int) -> str:
    """Format a scalar number matching MATLAB default `num2str(x)` (~5 significant digits)."""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    fval = float(val)
    if fval == 0.0:
        return "0"
    if fval == int(fval) and abs(fval) < 1e10:
        return str(int(fval))
    return f"{fval:.5g}"


def _default_options() -> dict[str, Any]:
    rho_x = 0.8847
    return {
        "delta": 0.9745,
        "gamma": 11,
        "psi": 2,
        "mu_c": 0.02 / 4.0,
        "mu_d": 0.0075 / 4.0,
        "phi_c": 0.000366,
        "phi_d": 0.025,
        "rho_x": rho_x,
        "rho_sigma": 0.9446,
        "mu_b_bar": -0.18,
        "mu_b_slope_x": 0.0,
        "mu_b_slope_cgth": 0.0,
        "sigma_b_bar": 0.115,
        "sigma_b_slope_x": 0.0,
        "sigma_b_slope_cgth": 0.0,
        "lambda_0": 0.0065,
        "lambda_1": -0.0026,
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
        "diag_mode": False,
        "nonnegative_lambda": False,
        "simulation_case": 1,
        "representative_agent": 0,
        "bspline": False,
    }


def _smooth_nonnegative(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return 0.5 * (arr + np.sqrt(arr**2 + eps**2))


def setup_grid(
    grid_options: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Port of `setup_grid.m`. Builds collocation & Smolyak quadrature grids and Table 2."""
    defaults = _default_options()
    opts: dict[str, Any] = dict(defaults)
    if grid_options is not None:
        opts.update(grid_options)

    # Set up x and sigma^2 grids matching MATLAB:
    # [x_grid, sigma2_grid] = meshgrid(linspace(...)', linspace(...)');
    # x_grid = vec(x_grid); sigma2_grid = vec(sigma2_grid);
    x_1d = np.linspace(
        float(opts["x_grid_min"]),
        float(opts["x_grid_max"]),
        int(opts["num_grid_points"]),
    )
    s2_1d = np.linspace(
        float(opts["sigma_grid_min"]),
        float(opts["sigma_grid_max"]),
        int(opts["num_grid_points"]),
    )
    X_mesh, S2_mesh = np.meshgrid(x_1d, s2_1d, indexing="xy")
    x_grid = vec(X_mesh)  # column-major: s2 varies fastest, x varies slowest
    sigma2_grid = vec(S2_mesh)
    num_collocation_points = x_grid.shape[0]

    # Compute 4D Gauss-Hermite Smolyak sparse-grid nodes and weights (accuracy level 5)
    int_accuracy = 5
    quad_grid_orth, quad_weights = nwspgr("GQN", 4, int_accuracy)
    num_quad_nodes = quad_weights.shape[0]

    sim_case = int(opts["simulation_case"])
    varphi_c = float(opts["varphi_c"])
    varphi_d = float(opts["varphi_d"])
    varphi_x = float(opts["varphi_x"])
    varphi_sigma = float(opts["varphi_sigma"])
    pi_c = float(opts["pi_c"])
    pi_x = float(opts["pi_x"])
    pi_sigma = float(opts["pi_sigma"])
    chi = float(opts["chi"])

    if sim_case in (3, 4):
        VCV = np.array(
            [
                [varphi_c**2, 0.0, 0.0, 0.0],
                [
                    0.0,
                    (pi_x**2 * varphi_x**2) + (pi_sigma**2 * varphi_sigma**2),
                    pi_x * varphi_x**2,
                    pi_sigma * varphi_sigma**2,
                ],
                [
                    0.0,
                    pi_x * varphi_x**2,
                    varphi_x**2,
                    chi * varphi_x * varphi_sigma,
                ],
                [
                    0.0,
                    pi_sigma * varphi_sigma**2,
                    chi * varphi_x * varphi_sigma,
                    varphi_sigma**2,
                ],
            ],
            dtype=np.float64,
        )
    else:
        VCV = np.array(
            [
                [varphi_c**2, pi_c * varphi_c**2, 0.0, 0.0],
                [
                    pi_c * varphi_c**2,
                    (pi_c**2 * varphi_c**2)
                    + varphi_d**2
                    + (pi_x**2 * varphi_x**2)
                    + (pi_sigma**2 * varphi_sigma**2),
                    pi_x * varphi_x**2,
                    pi_sigma * varphi_sigma**2,
                ],
                [
                    0.0,
                    pi_x * varphi_x**2,
                    varphi_x**2,
                    chi * varphi_x * varphi_sigma,
                ],
                [
                    0.0,
                    pi_sigma * varphi_sigma**2,
                    chi * varphi_x * varphi_sigma,
                    varphi_sigma**2,
                ],
            ],
            dtype=np.float64,
        )

    # In MATLAB: `pre_mult = chol(VCV)'`. Since MATLAB `chol(VCV)` is upper-triangular R
    # with R^T R = VCV, `chol(VCV)'` is lower-triangular L = R^T with L L^T = VCV,
    # which is identical to `np.linalg.cholesky(VCV)`.
    pre_mult = np.linalg.cholesky(VCV)
    base_shocks = quad_grid_orth @ pre_mult.T  # (Q, 4), identical across j
    shocks = np.repeat(base_shocks[:, :, None], num_collocation_points, axis=2)

    sqrt_s2 = np.sqrt(sigma2_grid)[None, :]  # (1, N)
    x_row = x_grid[None, :]  # (1, N)
    s2_row = sigma2_grid[None, :]  # (1, N)

    mu_c = float(opts["mu_c"])
    mu_d = float(opts["mu_d"])
    phi_c = float(opts["phi_c"])
    phi_d = float(opts["phi_d"])
    rho_x = float(opts["rho_x"])
    rho_sigma = float(opts["rho_sigma"])

    if sim_case in (1, 2):
        aggcgth_grid = mu_c + phi_c * x_row + sqrt_s2 * base_shocks[:, 0:1]
        aggdgth_grid = mu_d + phi_d * x_row + sqrt_s2 * base_shocks[:, 1:2]
    else:
        vcv_homo = np.array(
            [
                [varphi_c**2, pi_c * varphi_c**2, 0.0, 0.0],
                [
                    pi_c * varphi_c**2,
                    float(defaults["pi_c"]) ** 2 * float(defaults["varphi_c"]) ** 2
                    + float(defaults["varphi_d"]) ** 2,
                    0.0,
                    0.0,
                ],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        pre_mult_homo = np.linalg.cholesky(vcv_homo)
        base_shocks_homo = quad_grid_orth @ pre_mult_homo.T
        aggcgth_grid = (
            mu_c + phi_c * x_row + np.broadcast_to(base_shocks_homo[:, 0:1], (num_quad_nodes, num_collocation_points))
        ).copy()
        aggdgth_grid = (
            mu_d
            + phi_d * x_row
            + sqrt_s2 * base_shocks[:, 1:2]
            + base_shocks_homo[:, 1:2]
        )

    xprime_grid = rho_x * x_row + sqrt_s2 * base_shocks[:, 2:3]
    sigma2prime_grid = (
        (1.0 - rho_sigma) + rho_sigma * s2_row + sqrt_s2 * base_shocks[:, 3:4]
    )

    # Idiosyncratic disaster mean, volatility, and Poisson intensity grids
    mu_b_grid = (
        float(opts["mu_b_bar"])
        + float(opts["mu_b_slope_x"]) * xprime_grid
        + float(opts["mu_b_slope_cgth"]) * (aggcgth_grid - mu_c)
    )
    sigma_b_grid = (
        float(opts["sigma_b_bar"])
        + float(opts["sigma_b_slope_x"]) * xprime_grid
        + float(opts["sigma_b_slope_cgth"]) * (aggcgth_grid - mu_c)
    )
    lambda_t_grid = (
        float(opts["lambda_0"])
        + float(opts["lambda_1"]) * xprime_grid
        + float(opts["lambda_slope_cgth"]) * (aggcgth_grid - mu_c)
    )
    if bool(opts.get("nonnegative_lambda", False)):
        lambda_t_grid = _smooth_nonnegative(lambda_t_grid)

    # Chebyshev domain support bounds
    x_min = float(min(np.min(xprime_grid), np.min(x_grid)) - 0.5 * varphi_x)
    x_max = float(max(np.max(xprime_grid), np.max(x_grid)) + 0.5 * varphi_x)
    sigma2_min = float(
        min(np.min(sigma2prime_grid), np.min(sigma2_grid)) - 0.5 * varphi_sigma
    )
    sigma2_max = float(
        max(np.max(sigma2prime_grid), np.max(sigma2_grid)) + 0.5 * varphi_sigma
    )

    deg = int(opts["approx_pol_degree"])
    use_bspline = bool(opts.get("bspline", False))
    if use_bspline:
        cheb_terms_curr = bspline_2D(
            x_grid, x_min, x_max, sigma2_grid, sigma2_min, sigma2_max, deg, deg
        )
        n_basis = (deg + 3) ** 2
        flat_quad = bspline_2D(
            xprime_grid.ravel(order="F"),
            x_min,
            x_max,
            sigma2prime_grid.ravel(order="F"),
            sigma2_min,
            sigma2_max,
            deg,
            deg,
        )
        # Reshape back to (Q, n_basis, N)
        quad_cheb_terms = flat_quad.reshape(
            num_collocation_points, num_quad_nodes, n_basis
        ).transpose(1, 2, 0)
    else:
        cheb_terms_curr = cheb_poly_2D(
            x_grid, x_min, x_max, sigma2_grid, sigma2_min, sigma2_max, deg, deg
        )
        n_basis = (deg + 1) ** 2
        # Vectorized across all Q * N future states (column-major order: j outer, q inner)
        flat_quad = cheb_poly_2D(
            xprime_grid.ravel(order="F"),
            x_min,
            x_max,
            sigma2prime_grid.ravel(order="F"),
            sigma2_min,
            sigma2_max,
            deg,
            deg,
        )
        quad_cheb_terms = np.ascontiguousarray(
            flat_quad.reshape(
                num_collocation_points, num_quad_nodes, n_basis
            ).transpose(1, 2, 0)
        )

    output = dict(opts)
    output.update(
        {
            "xprime_grid": xprime_grid,
            "sigma2prime_grid": sigma2prime_grid,
            "aggcgth_grid": aggcgth_grid,
            "aggdgth_grid": aggdgth_grid,
            "VCV": VCV,
            "shocks": shocks,
            "mu_b_grid": mu_b_grid,
            "sigma_b_grid": sigma_b_grid,
            "lambda_t_grid": lambda_t_grid,
            "x_grid": x_grid,
            "x_min": x_min,
            "x_max": x_max,
            "sigma2_grid": sigma2_grid,
            "sigma2_min": sigma2_min,
            "sigma2_max": sigma2_max,
            "num_collocation_points": num_collocation_points,
            "cheb_terms_curr": cheb_terms_curr,
            "num_quad_nodes": num_quad_nodes,
            "quad_weights": quad_weights,
            "quad_grid_orth": quad_grid_orth,
            "quad_cheb_terms": quad_cheb_terms,
            "bspline": use_bspline,
        }
    )

    if int(output["representative_agent"]) == 0 and int(output["simulation_case"]) == 1:
        table2 = [
            ["Parameter", "Value", "Description"],
            [
                r"$\lambda_0$",
                matlab_num2str(output["lambda_0"]),
                "Average idiosyncratic jump intensity",
            ],
            [
                r"$\lambda_1$",
                matlab_num2str(output["lambda_1"]),
                "Sensitivity of quarterly jump intensity to a one",
            ],
            ["", "", r"standard deviation change in $x_t$"],
            [
                r"$\mu_b$",
                matlab_num2str(output["mu_b_bar"]),
                "Average consumption decline given a disaster",
            ],
            [
                r"$\sigma_b$",
                matlab_num2str(output["sigma_b_bar"]),
                "Standard deviation of disaster magnitude",
            ],
            ["", "", ""],
            [
                r"$\rho_x$",
                matlab_num2str(output["rho_x"]),
                r"Persistence of $x_t$ process",
            ],
            [
                r"$\rho_{\sigma}$",
                matlab_num2str(output["rho_sigma"]),
                r"Persistence of $\sigma^2_t$ process",
            ],
            [
                r"$\mu_c$",
                f"{matlab_num2str(output['mu_c'] * 4.0)} / 4",
                "Drift of consumption growth",
            ],
            [
                r"$\mu_d$",
                f"{matlab_num2str(output['mu_d'] * 4.0)} / 4",
                "Drift of dividend growth",
            ],
            [
                r"$\phi_c$",
                matlab_num2str(output["phi_c"]),
                r"Loading of expected consumption growth on $x_t$",
            ],
            [
                r"$\phi_x$",
                matlab_num2str(output["phi_d"]),
                r"Loading of expected dividend growth on $x_t$",
            ],
            ["", "", ""],
            [
                r"$\varphi_c$",
                matlab_num2str(output["varphi_c"]),
                r"Standard deviation of shock to $\delta c_t$",
            ],
            [
                r"$\varphi_d$",
                matlab_num2str(output["varphi_d"]),
                r"Standard deviation of independent shock to $\delta d_t$",
            ],
            [
                r"$\varphi_x$",
                r"$\sqrt{1-\rho^2_x}$",
                r"Standard deviation of shock to $x_t$",
            ],
            [
                r"$\varphi_{\sigma}$",
                matlab_num2str(output["varphi_sigma"]),
                r"Standard deviation of shock to $\sigma^2_t$",
            ],
            [
                r"$\pi_c$",
                matlab_num2str(output["pi_c"]),
                r"Loading of dividend innovation on $\delta c_t$ innovation",
            ],
            [
                r"$\pi_x$",
                matlab_num2str(output["pi_x"]),
                r"Loading of dividend innovation on $x_t$ innovation",
            ],
            [
                r"$\pi_{\sigma}$",
                matlab_num2str(output["pi_sigma"]),
                r"Loading of dividend innovation on $\sigma^2_t$ innovation",
            ],
            [
                r"$\chi$",
                matlab_num2str(output["chi"]),
                r"Correlation of shocks to $x_t$ and $\sigma^2_t$",
            ],
            ["", "", ""],
            [
                r"$\gamma$",
                matlab_num2str(output["gamma"]),
                "Relative risk aversion coefficient",
            ],
            [
                r"$\delta$",
                matlab_num2str(output["delta"]),
                "Rate of time preference (quarterly)",
            ],
            [
                r"\psi$",
                matlab_num2str(output["psi"]),
                "Intertemporal elasticity of substitution",
            ],
        ]
        if results_dir is not None:
            texify(Path(results_dir) / "table2.tex", table2)
        output["table2"] = table2

    return output
