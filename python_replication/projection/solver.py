"""Nonlinear least-squares collocation solver for VC/WC and price-dividend ratios.

Faithful port of `solve_for_valuation_ratios.m`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import numpy as np
from scipy.optimize import least_squares

from .basis import cheb_poly_2D, bspline_2D
from .model_funcs import (
    EPSILON,
    CALC_KAPPA_CE,
    CALC_NU_CE,
    CALC_RISK_FREE_RATE,
    CALC_MARKET_RETURN,
    certainty_equivalent,
    value_function_EZ_obj_jmp,
    wealth_consumption_function_jmp,
    returns_with_vc_method,
    returns_with_wc_method,
)
from .summary_plots import summary_plots


def _check_analytic_jacobian(
    fn_with_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    eps: float = 1e-7,
) -> float:
    """Central finite-difference check matching MATLAB `'DerivativeCheck', 'on'`."""
    _, J_analytic = fn_with_jac(x0)
    J_fd = np.empty_like(J_analytic)
    for k in range(x0.shape[0]):
        xp = x0.copy()
        xm = x0.copy()
        xp[k] += eps
        xm[k] -= eps
        fp, _ = fn_with_jac(xp)
        fm, _ = fn_with_jac(xm)
        J_fd[:, k] = (fp - fm) / (2.0 * eps)
    return float(np.max(np.abs(J_analytic - J_fd)))


def _run_lsqnonlin(
    fn_with_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve nonlinear least squares with analytic Jacobian (matching MATLAB `lsqnonlin`)."""
    cache: dict[str, Any] = {"x": None, "F": None, "J": None}

    def _eval(x: np.ndarray) -> None:
        if cache["x"] is None or not np.array_equal(x, cache["x"]):
            F, J = fn_with_jac(x)
            cache["x"] = x.copy()
            cache["F"] = F
            cache["J"] = J

    def fun(x: np.ndarray) -> np.ndarray:
        _eval(x)
        return cache["F"]

    def jac(x: np.ndarray) -> np.ndarray:
        _eval(x)
        return cache["J"]

    res = least_squares(
        fun,
        x0,
        jac=jac,
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=100000,
    )
    residual = res.fun
    resnorm = float(np.sum(residual**2))  # MATLAB `lsqnonlin` resnorm = sum(F.^2)
    return res.x.copy(), resnorm, residual.copy()


def solve_for_valuation_ratios(
    grid_options: dict[str, Any],
    results_dir: str | Path | None = None,
    verify_jacobians: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Path | None,
    Path | None,
    dict[str, Any],
]:
    """Port of `solve_for_valuation_ratios.m`."""
    required_fields = [
        "delta",
        "gamma",
        "xprime_grid",
        "sigma2prime_grid",
        "aggcgth_grid",
        "aggdgth_grid",
        "mu_b_grid",
        "sigma_b_grid",
        "x_grid",
        "x_min",
        "x_max",
        "sigma2_grid",
        "sigma2_min",
        "sigma2_max",
        "approx_pol_degree",
        "num_collocation_points",
        "num_grid_points",
        "cheb_terms_curr",
        "quad_weights",
        "quad_cheb_terms",
        "lambda_0",
        "lambda_1",
        "x_grid_min",
        "x_grid_max",
        "sigma_grid_min",
        "sigma_grid_max",
        "diag_mode",
    ]
    missing = [f for f in required_fields if f not in grid_options]
    if missing:
        raise KeyError(
            f"Input to solve_for_valuation_ratios is missing required fields: {missing}"
        )

    delta = float(grid_options["delta"])
    gamma = float(grid_options["gamma"])
    eis = float(grid_options["psi"])
    rho = 1.0 / eis

    aggcgth_grid = np.asarray(grid_options["aggcgth_grid"], dtype=np.float64)
    aggdgth_grid = np.asarray(grid_options["aggdgth_grid"], dtype=np.float64)
    cheb_terms_curr = np.asarray(grid_options["cheb_terms_curr"], dtype=np.float64)
    quad_cheb_terms = np.asarray(grid_options["quad_cheb_terms"], dtype=np.float64)
    quad_weights = np.asarray(grid_options["quad_weights"], dtype=np.float64).reshape(-1)

    ce_nu_grid = certainty_equivalent(
        gamma,
        grid_options["mu_b_grid"],
        grid_options["sigma_b_grid"],
        grid_options["lambda_t_grid"],
        CALC_NU_CE,
    )
    ce_kappa_grid = certainty_equivalent(
        gamma,
        grid_options["mu_b_grid"],
        grid_options["sigma_b_grid"],
        grid_options["lambda_t_grid"],
        CALC_KAPPA_CE,
    )

    deg = int(grid_options["approx_pol_degree"])
    use_bspline = bool(grid_options.get("bspline", False))
    n_params = (deg + 3) ** 2 if use_bspline else (deg + 1) ** 2

    coeffs_vc_0 = np.zeros(n_params, dtype=np.float64)
    coeffs_pd_vc_r_0 = np.zeros(n_params, dtype=np.float64)
    coeffs_pd_vc_rf_0 = np.zeros(n_params, dtype=np.float64)

    obj_vc = lambda c: value_function_EZ_obj_jmp(  # noqa: E731
        c,
        aggcgth_grid,
        ce_kappa_grid,
        cheb_terms_curr,
        quad_cheb_terms,
        quad_weights,
        delta,
        gamma,
        rho,
        return_jac=True,
    )

    jac_checks: dict[str, float] = {}
    if verify_jacobians:
        jac_checks["vc_obj"] = _check_analytic_jacobian(obj_vc, coeffs_vc_0)

    coeffs_vc, resnorm_vc, residual_vc = _run_lsqnonlin(obj_vc, coeffs_vc_0)

    obj_pd_vc_rf = lambda c_pd: returns_with_vc_method(  # noqa: E731
        coeffs_vc,
        c_pd,
        aggcgth_grid,
        aggdgth_grid,
        ce_kappa_grid,
        ce_nu_grid,
        cheb_terms_curr,
        quad_cheb_terms,
        quad_weights,
        delta,
        gamma,
        rho,
        CALC_RISK_FREE_RATE,
        return_jac=True,
    )
    obj_pd_vc_r = lambda c_pd: returns_with_vc_method(  # noqa: E731
        coeffs_vc,
        c_pd,
        aggcgth_grid,
        aggdgth_grid,
        ce_kappa_grid,
        ce_nu_grid,
        cheb_terms_curr,
        quad_cheb_terms,
        quad_weights,
        delta,
        gamma,
        rho,
        CALC_MARKET_RETURN,
        return_jac=True,
    )
    if verify_jacobians:
        jac_checks["pd_vc_rf"] = _check_analytic_jacobian(
            obj_pd_vc_rf, coeffs_pd_vc_rf_0
        )
        jac_checks["pd_vc_r"] = _check_analytic_jacobian(obj_pd_vc_r, coeffs_pd_vc_r_0)

    coeffs_pd_vc_rf, resnorm_pd_vc_rf, residual_pd_vc_rf = _run_lsqnonlin(
        obj_pd_vc_rf, coeffs_pd_vc_rf_0
    )
    coeffs_pd_vc_r, resnorm_pd_vc_r, residual_pd_vc_r = _run_lsqnonlin(
        obj_pd_vc_r, coeffs_pd_vc_r_0
    )

    basis_fn = bspline_2D if use_bspline else cheb_poly_2D
    basis_0 = basis_fn(
        0.0,
        float(grid_options["x_min"]),
        float(grid_options["x_max"]),
        1.0,
        float(grid_options["sigma2_min"]),
        float(grid_options["sigma2_max"]),
        deg,
        deg,
    )

    log_pd_r_vc = cheb_terms_curr @ coeffs_pd_vc_r
    log_pd_rf_vc = cheb_terms_curr @ coeffs_pd_vc_rf
    log_vc = cheb_terms_curr @ coeffs_vc
    _ = float((basis_0 @ coeffs_pd_vc_r)[0])
    _ = float((basis_0 @ coeffs_pd_vc_rf)[0])
    _ = float((basis_0 @ coeffs_vc)[0])

    # Non-log expected gross market return and risk-free return at all collocation points
    pd_prime_vc_all = np.einsum("qpn,p->qn", quad_cheb_terms, coeffs_pd_vc_r)
    level_pd_r_vc = quad_weights @ np.exp(
        np.log(np.exp(pd_prime_vc_all) + 1.0)
        - log_pd_r_vc[None, :]
        + aggdgth_grid
    )
    level_pd_rf_vc = np.exp(-log_pd_rf_vc)

    figure_a2: Path | None = None
    figure_a3: Path | None = None
    diagnostics: dict[str, Any] = {
        "max_ee_vc": float(np.max(np.abs(residual_vc))),
        "max_ee_pd_vc_r": float(np.max(np.abs(residual_pd_vc_r))),
        "max_ee_pd_vc_rf": float(np.max(np.abs(residual_pd_vc_rf))),
    }

    diag_mode = bool(grid_options.get("diag_mode", False))
    coeffs_wc = None
    coeffs_pd_wc_rf = None
    coeffs_pd_wc_r = None

    if abs(rho - 1.0) > EPSILON and diag_mode:
        coeffs_wc_0 = np.zeros(n_params, dtype=np.float64)
        coeffs_wc_0[0] = np.log(delta) - np.log(1.0 - delta)
        coeffs_pd_wc_r_0 = np.zeros(n_params, dtype=np.float64)
        coeffs_pd_wc_rf_0 = np.zeros(n_params, dtype=np.float64)

        obj_wc = lambda c_wc: wealth_consumption_function_jmp(  # noqa: E731
            c_wc,
            aggcgth_grid,
            ce_kappa_grid,
            cheb_terms_curr,
            quad_cheb_terms,
            quad_weights,
            delta,
            gamma,
            rho,
            return_jac=True,
        )
        if verify_jacobians:
            jac_checks["wc_obj"] = _check_analytic_jacobian(obj_wc, coeffs_wc_0)

        coeffs_wc, resnorm_wc, residual_wc = _run_lsqnonlin(obj_wc, coeffs_wc_0)

        obj_pd_wc_r = lambda c_pd: returns_with_wc_method(  # noqa: E731
            coeffs_wc,
            c_pd,
            aggcgth_grid,
            aggdgth_grid,
            ce_nu_grid,
            cheb_terms_curr,
            quad_cheb_terms,
            quad_weights,
            delta,
            gamma,
            rho,
            CALC_MARKET_RETURN,
            return_jac=True,
        )
        zeros_dgth = np.zeros_like(aggdgth_grid)
        obj_pd_wc_rf = lambda c_pd: returns_with_wc_method(  # noqa: E731
            coeffs_wc,
            c_pd,
            aggcgth_grid,
            zeros_dgth,
            ce_nu_grid,
            cheb_terms_curr,
            quad_cheb_terms,
            quad_weights,
            delta,
            gamma,
            rho,
            CALC_RISK_FREE_RATE,
            return_jac=True,
        )
        if verify_jacobians:
            jac_checks["pd_wc_r"] = _check_analytic_jacobian(
                obj_pd_wc_r, coeffs_pd_wc_r_0
            )
            jac_checks["pd_wc_rf"] = _check_analytic_jacobian(
                obj_pd_wc_rf, coeffs_pd_wc_rf_0
            )

        coeffs_pd_wc_r, resnorm_pd_wc_r, residual_pd_wc_r = _run_lsqnonlin(
            obj_pd_wc_r, coeffs_pd_wc_r_0
        )
        coeffs_pd_wc_rf, resnorm_pd_wc_rf, residual_pd_wc_rf = _run_lsqnonlin(
            obj_pd_wc_rf, coeffs_pd_wc_rf_0
        )

        log_pd_r_wc = cheb_terms_curr @ coeffs_pd_wc_r
        log_pd_rf_wc = cheb_terms_curr @ coeffs_pd_wc_rf
        log_wc = cheb_terms_curr @ coeffs_wc

        pd_prime_wc_all = np.einsum("qpn,p->qn", quad_cheb_terms, coeffs_pd_wc_r)
        level_pd_r_wc = quad_weights @ np.exp(
            np.log(np.exp(pd_prime_wc_all) + 1.0)
            - log_pd_r_wc[None, :]
            + aggdgth_grid
        )
        level_pd_rf_wc = np.exp(-log_pd_rf_wc)

        # VC vs WC theoretical identity & SDF consistency checks (lines 630-682)
        check_vc_wc = np.log(np.exp(log_wc) + 1.0) - (
            (1.0 - rho) * log_vc - np.log(1.0 - delta)
        )
        check_pd_r = log_pd_r_vc - log_pd_r_wc
        check_pd_rf = log_pd_rf_vc - log_pd_rf_wc

        diag_wc = log_wc[None, :]  # (1, N)
        diag_vc = log_vc[None, :]  # (1, N)
        diag_wc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, coeffs_wc)
        diag_vc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, coeffs_vc)

        sdf_vc_num = np.exp(
            (rho - gamma) * diag_vc_prime
            - gamma
            * (
                aggcgth_grid
                - (1.0 - rho) * diag_vc
                - np.log(1.0 - np.exp(-(1.0 - rho) * diag_vc_prime + np.log(1.0 - delta)))
                + ce_nu_grid
            )
        )
        sdf_vc_den = quad_weights @ np.exp(
            (1.0 - gamma)
            * (
                aggcgth_grid
                - (1.0 - rho) * diag_vc
                + diag_vc_prime
                - np.log(1.0 - np.exp(-(1.0 - rho) * diag_vc_prime + np.log(1.0 - delta)))
                + ce_kappa_grid
            )
        )
        sdf_vc = sdf_vc_num / sdf_vc_den[None, :]
        sdf_wc = np.exp(
            ((1.0 - gamma) / (1.0 - rho)) * np.log(delta)
            - gamma * (aggcgth_grid + ce_nu_grid)
            - ((gamma - rho) / (1.0 - rho))
            * (np.log(np.exp(diag_wc_prime) + 1.0) - diag_wc)
        )

        diagnostics.update(
            {
                "max_ee_wc": float(np.max(np.abs(residual_wc))),
                "max_ee_pd_wc_r": float(np.max(np.abs(residual_pd_wc_r))),
                "max_ee_pd_wc_rf": float(np.max(np.abs(residual_pd_wc_rf))),
                "max_diff_vc_wc_identity": float(np.max(np.abs(check_vc_wc))),
                "max_diff_log_pd_r": float(np.max(np.abs(check_pd_r))),
                "max_diff_log_pd_rf": float(np.max(np.abs(check_pd_rf))),
                "max_diff_log_sdf": float(
                    np.max(np.abs(np.log(sdf_vc) - np.log(sdf_wc)))
                ),
                "resnorm_wc": resnorm_wc,
                "resnorm_pd_wc_r": resnorm_pd_wc_r,
                "resnorm_pd_wc_rf": resnorm_pd_wc_rf,
            }
        )

        if bool(grid_options.get("diag_plots", False)):
            temp_opts = dict(grid_options)
            temp_opts["coeffs_wc"] = coeffs_wc
            temp_opts["coeffs_pd_wc_rf"] = coeffs_pd_wc_rf
            temp_opts["coeffs_pd_wc_r"] = coeffs_pd_wc_r
            figure_a2, figure_a3 = summary_plots(
                log_wc,
                log_pd_r_wc,
                log_pd_rf_wc,
                level_pd_r_wc,
                level_pd_rf_wc,
                residual_wc,
                residual_pd_wc_r,
                temp_opts,
                results_dir=results_dir,
            )

    if jac_checks:
        diagnostics["jacobian_fd_max_err"] = jac_checks

    output_grid_options = dict(grid_options)
    output_grid_options.update(
        {
            "coeffs_vc": coeffs_vc,
            "coeffs_pd_vc_rf": coeffs_pd_vc_rf,
            "coeffs_pd_vc_r": coeffs_pd_vc_r,
            "resnorm_vc": resnorm_vc,
            "resnorm_pd_vc_r": resnorm_pd_vc_r,
            "resnorm_pd_vc_rf": resnorm_pd_vc_rf,
            "rho": rho,
            "ce_nu_grid": ce_nu_grid,
            "ce_kappa_grid": ce_kappa_grid,
            "diagnostics": diagnostics,
        }
    )
    if diag_mode and coeffs_wc is not None:
        output_grid_options["coeffs_wc"] = coeffs_wc
        output_grid_options["coeffs_pd_wc_rf"] = coeffs_pd_wc_rf
        output_grid_options["coeffs_pd_wc_r"] = coeffs_pd_wc_r

    return (
        log_vc,
        log_pd_r_vc,
        log_pd_rf_vc,
        level_pd_r_vc,
        level_pd_rf_vc,
        figure_a2,
        figure_a3,
        output_grid_options,
    )
