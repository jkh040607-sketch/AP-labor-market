"""Epstein-Zin incomplete-markets recursion equations and analytic Jacobians.

Faithful ports of:
- `certainty_equivalent.m`
- `value_per_unit_initial_wealth.m`
- `avg_return_wealth.m`
- `value_function_EZ_obj_jmp.m`
- `wealth_consumption_function_jmp.m`
- `returns_with_vc_method.m`
- `returns_with_wc_method.m`
"""

from __future__ import annotations

import numpy as np

EPSILON: float = 0.01
CALC_KAPPA_CE: int = 0
CALC_NU_CE: int = 1
CALC_RISK_FREE_RATE: int = 0
CALC_MARKET_RETURN: int = 1
FROM_QUARTERLY_TO_ANNUAL_PERCENT: float = 400.0


def certainty_equivalent(
    gamma: float,
    mu_b_grid: np.ndarray,
    sigma_b_grid: np.ndarray,
    lambda_t_grid: np.ndarray,
    ce_type: int,
) -> np.ndarray:
    """Port of `certainty_equivalent.m`."""
    gamma_coeff = (1.0 - gamma) if (ce_type == CALC_KAPPA_CE) else (-1.0 * gamma)
    if abs(gamma_coeff) > EPSILON:
        return lambda_t_grid * (
            (1.0 / gamma_coeff)
            * (
                np.exp(
                    gamma_coeff * mu_b_grid
                    + 0.5 * (sigma_b_grid**2) * (gamma_coeff**2)
                )
                - 1.0
            )
            - (np.exp(mu_b_grid + 0.5 * (sigma_b_grid**2)) - 1.0)
        )
    # Limit as gamma_coeff -> 0
    return lambda_t_grid * (
        mu_b_grid - (np.exp(mu_b_grid + 0.5 * (sigma_b_grid**2)) - 1.0)
    )


def value_per_unit_initial_wealth(
    log_value_consumption: np.ndarray,
    rho: float,
    delta: float,
) -> np.ndarray:
    """Port of `value_per_unit_initial_wealth.m`."""
    return np.exp(rho * log_value_consumption + np.log(1.0 - delta))


def avg_return_wealth(
    agg_consumption_ratio: np.ndarray,
    vt: np.ndarray,
    vt_prime: np.ndarray,
    rho: float,
    delta: float,
) -> np.ndarray:
    """Port of `avg_return_wealth.m`.

    `agg_consumption_ratio` and `vt_prime` have shape `(Q, N)`; `vt` has shape `(N,)` or `(1, N)`.
    """
    p = 1.0 - 1.0 / rho
    vt_row = np.asarray(vt, dtype=np.float64).reshape(1, -1)
    vt_pow = vt_row**p
    num = agg_consumption_ratio * vt_pow
    den = (vt_prime**p) * (1.0 - vt_pow * ((1.0 - delta) ** (1.0 / rho)))
    return num / den


def value_function_EZ_obj_jmp(
    coeffs_vc: np.ndarray,
    aggcgth_grid: np.ndarray,
    ceidrisk_grid: np.ndarray,
    cheb_terms_curr: np.ndarray,
    quad_cheb_terms: np.ndarray,
    quad_weights: np.ndarray,
    delta: float,
    gamma: float,
    rho: float,
    return_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Vectorized port of `value_function_EZ_obj_jmp.m`."""
    c = np.asarray(coeffs_vc, dtype=np.float64).reshape(-1)
    w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)

    vc = cheb_terms_curr @ c  # (N,)
    vc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, c)  # (Q, N)

    if abs(gamma - 1.0) > 0.01:
        exp_term = np.exp((1.0 - gamma) * (aggcgth_grid + ceidrisk_grid + vc_prime))
        weighted = w @ exp_term  # (N,)
        log_ce = (1.0 / (1.0 - gamma)) * np.log(weighted)
        if return_jac:
            dlog_ce_dparams = (
                np.einsum("qn,qpn->np", w[:, None] * exp_term, quad_cheb_terms)
                / np.exp((1.0 - gamma) * log_ce)[:, None]
            )
    else:
        log_ce = w @ (aggcgth_grid + ceidrisk_grid + vc_prime)
        if return_jac:
            dlog_ce_dparams = np.einsum("q,qpn->np", w, quad_cheb_terms)

    if abs(rho - 1.0) > 0.01:
        exp_ce = np.exp((1.0 - rho) * log_ce)
        denom = 1.0 - delta + delta * exp_ce
        F = vc - (1.0 / (1.0 - rho)) * np.log(denom)
        if return_jac:
            dlog_rhs = (delta * exp_ce) / denom
    else:
        F = vc - delta * log_ce
        if return_jac:
            dlog_rhs = np.full(vc.shape[0], delta, dtype=np.float64)

    if not return_jac:
        return F
    J = cheb_terms_curr - dlog_rhs[:, None] * dlog_ce_dparams
    return F, J


def wealth_consumption_function_jmp(
    coeffs_wc: np.ndarray,
    aggcgth_grid: np.ndarray,
    ceidrisk_grid: np.ndarray,
    cheb_terms_curr: np.ndarray,
    quad_cheb_terms: np.ndarray,
    quad_weights: np.ndarray,
    delta: float,
    gamma: float,
    rho: float,
    return_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Vectorized port of `wealth_consumption_function_jmp.m`."""
    if abs(rho - 1.0) <= 0.01:
        raise ValueError("Do not compute WC ratio for EIS=1 because limits are tricky")

    c = np.asarray(coeffs_wc, dtype=np.float64).reshape(-1)
    w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)
    theta = (1.0 - gamma) / (1.0 - rho)

    wc = cheb_terms_curr @ c  # (N,)
    wc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, c)  # (Q, N)

    if abs(gamma - 1.0) > 0.01:
        arg = (1.0 - gamma) * (
            (1.0 / (1.0 - rho)) * np.log(delta)
            + aggcgth_grid
            + ceidrisk_grid
            + (1.0 / (1.0 - rho)) * (np.log(np.exp(wc_prime) + 1.0) - wc[None, :])
        )
        exp_term = np.exp(arg)  # (Q, N)
        w_exp = w @ exp_term  # (N,)
        log_ce = np.log(w_exp)
        F = log_ce
        if not return_jac:
            return F

        exp_wcp = np.exp(wc_prime)
        ratio = exp_wcp / (exp_wcp + 1.0)
        denom = np.exp(log_ce)
        term1 = (
            np.einsum(
                "qn,qpn->np",
                theta * (w[:, None] * exp_term) * ratio,
                quad_cheb_terms,
            )
            / denom[:, None]
        )
        term2 = ((theta * w_exp) / denom)[:, None] * cheb_terms_curr
        J = term1 - term2
        return F, J
    else:
        F = np.zeros(wc.shape[0], dtype=np.float64)
        if not return_jac:
            return F
        J = np.zeros((wc.shape[0], c.shape[0]), dtype=np.float64)
        return F, J


def returns_with_vc_method(
    coeffs_vc: np.ndarray,
    coeffs_pd_vc: np.ndarray,
    aggcgth_grid: np.ndarray,
    aggdgth_grid: np.ndarray,
    ce_kappa_grid: np.ndarray,
    ce_nu_grid: np.ndarray,
    cheb_terms_curr: np.ndarray,
    quad_cheb_terms: np.ndarray,
    quad_weights: np.ndarray,
    delta: float,
    gamma: float,
    rho: float,
    market: int,
    return_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Vectorized port of `returns_with_vc_method.m`."""
    c_vc = np.asarray(coeffs_vc, dtype=np.float64).reshape(-1)
    c_pd = np.asarray(coeffs_pd_vc, dtype=np.float64).reshape(-1)
    w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)
    mkt = float(market)

    vc = cheb_terms_curr @ c_vc  # (N,)
    pd_vc = cheb_terms_curr @ c_pd  # (N,)
    vc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, c_vc)  # (Q, N)
    pd_prime_vc = np.einsum("qpn,p->qn", quad_cheb_terms, c_pd)  # (Q, N)

    vt = np.log(value_per_unit_initial_wealth(vc, rho, delta))  # (N,)
    vt_prime = np.log(value_per_unit_initial_wealth(vc_prime, rho, delta))  # (Q, N)

    rw = np.log(
        avg_return_wealth(
            np.exp(aggcgth_grid),
            np.exp(vt),
            np.exp(vt_prime),
            rho,
            delta,
        )
    )
    rk = np.log(mkt * np.exp(pd_prime_vc) + 1.0) - pd_vc[None, :] + mkt * aggdgth_grid

    lhs = np.exp((1.0 - gamma) * vt_prime - gamma * rw - gamma * ce_nu_grid + rk)
    rhs = np.exp((1.0 - gamma) * vt_prime + (1.0 - gamma) * rw + (1.0 - gamma) * ce_kappa_grid)

    w_lhs = w @ lhs  # (N,)
    w_rhs = w @ rhs  # (N,)
    F = np.log(w_lhs) - np.log(w_rhs)
    if not return_jac:
        return F

    exp_pdp = np.exp(pd_prime_vc)
    ratio = exp_pdp / (exp_pdp + 1.0)
    term1 = (
        mkt
        * np.einsum("qn,qpn->np", (w[:, None] * lhs) * ratio, quad_cheb_terms)
        / w_lhs[:, None]
    )
    J = term1 - cheb_terms_curr
    return F, J


def returns_with_wc_method(
    coeffs_wc: np.ndarray,
    coeffs_pd_wc: np.ndarray,
    aggcgth_grid: np.ndarray,
    aggdgth_grid: np.ndarray,
    ceidrisk_grid_nu: np.ndarray,
    cheb_terms_curr: np.ndarray,
    quad_cheb_terms: np.ndarray,
    quad_weights: np.ndarray,
    delta: float,
    gamma: float,
    rho: float,
    market: int,
    return_jac: bool = True,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Vectorized port of `returns_with_wc_method.m`."""
    if abs(rho - 1.0) <= 0.01:
        raise ValueError("Do not compute WC ratio for EIS=1 because limits are tricky")

    c_wc = np.asarray(coeffs_wc, dtype=np.float64).reshape(-1)
    c_pd = np.asarray(coeffs_pd_wc, dtype=np.float64).reshape(-1)
    w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)
    mkt = float(market)
    theta = (1.0 - gamma) / (1.0 - rho)

    wc = cheb_terms_curr @ c_wc  # (N,)
    pd_wc = cheb_terms_curr @ c_pd  # (N,)
    wc_prime = np.einsum("qpn,p->qn", quad_cheb_terms, c_wc)  # (Q, N)
    pd_prime_wc = np.einsum("qpn,p->qn", quad_cheb_terms, c_pd)  # (Q, N)

    if abs(gamma - 1.0) > 0.01:
        arg = (
            theta * np.log(delta)
            - gamma * (aggcgth_grid + ceidrisk_grid_nu)
            - ((gamma - rho) / (1.0 - rho))
            * (np.log(np.exp(wc_prime) + 1.0) - wc[None, :])
            + aggdgth_grid
            - pd_wc[None, :]
            + np.log(mkt * np.exp(pd_prime_wc) + 1.0)
        )
        exp_term = np.exp(arg)
        w_exp = w @ exp_term
        log_ce = np.log(w_exp)
        F = log_ce
        if not return_jac:
            return F

        exp_pdp = np.exp(pd_prime_wc)
        ratio = exp_pdp / (exp_pdp + 1.0)
        denom = np.exp(log_ce)
        term1 = (
            mkt
            * np.einsum("qn,qpn->np", (w[:, None] * exp_term) * ratio, quad_cheb_terms)
            / denom[:, None]
        )
        term2 = (w_exp / denom)[:, None] * cheb_terms_curr
        J = term1 - term2
        return F, J
    else:
        arg = (
            -aggcgth_grid
            - ceidrisk_grid_nu
            - np.log(np.exp(wc_prime) + 1.0)
            + wc[None, :]
            + aggdgth_grid
            - pd_wc[None, :]
            + np.log(mkt * np.exp(pd_prime_wc) + 1.0)
        )
        exp_term = np.exp(arg)
        w_exp = w @ exp_term
        log_ce = np.log(w_exp)
        F = log_ce
        if not return_jac:
            return F
        exp_pdp = np.exp(pd_prime_wc)
        ratio = exp_pdp / (exp_pdp + 1.0)
        denom = np.exp(log_ce)
        term1 = (
            mkt
            * np.einsum("qn,qpn->np", (w[:, None] * exp_term) * ratio, quad_cheb_terms)
            / denom[:, None]
        )
        term2 = (w_exp / denom)[:, None] * cheb_terms_curr
        J = term1 - term2
        return F, J
