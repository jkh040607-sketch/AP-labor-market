"""Port of fourier_inversion/{mczt.m, frfft.m, getQ_poissgamgam2_mix.m} with Numba + multi-worker FFT."""

from __future__ import annotations

from typing import Any
import numba as nb
import numpy as np
from scipy import fft as sp_fft


_BLUESTEIN_CACHE: dict[tuple[int, int, complex, complex], tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_bluestein_plan(
    N: int,
    M: int,
    W: complex,
    A: complex,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = (N, M, complex(W), complex(A))
    cached = _BLUESTEIN_CACHE.get(key)
    if cached is not None:
        return cached

    n = np.arange(N, dtype=np.float64)
    Lexp = int(np.ceil(np.log2(N + M)))
    L = 1 << Lexp

    WvectorSQ = W ** ((n ** 2) / 2.0)
    Avector = A ** (-n)
    pre_mult = Avector * WvectorSQ

    LNto1 = np.arange(L - N, 0, -1, dtype=np.float64)
    WvectorSQbackwards = W ** (-(LNto1 ** 2) / 2.0)
    z2 = np.concatenate([WvectorSQ ** (-1.0), WvectorSQbackwards])
    fz2 = sp_fft.fft(z2)

    if M == N:
        WvectorSQk = WvectorSQ
    else:
        k = np.arange(M, dtype=np.float64)
        WvectorSQk = W ** ((k ** 2) / 2.0)

    plan = (L, pre_mult, fz2, WvectorSQk, WvectorSQ)
    _BLUESTEIN_CACHE[key] = plan
    return plan


def mczt(
    X: np.ndarray,
    M: int | None = None,
    W: complex | None = None,
    A: complex = 1.0 + 0.0j,
    method: str = "Bluestein",
) -> np.ndarray:
    """Port of fourier_inversion/mczt.m (supports 1D (N,) or 2D (N, T) batched inputs)."""
    X_arr = np.asarray(X, dtype=np.complex128)
    is_1d = X_arr.ndim == 1
    X_mat = X_arr[:, None] if is_1d else X_arr

    N, T_cols = X_mat.shape
    if M is None:
        M = N
    M = int(round(M))
    if W is None:
        W = np.exp(-1j * 2.0 * np.pi / M)

    method_low = method.lower()
    if method_low == "direct":
        n = np.arange(N, dtype=np.float64)
        Wvector = W ** n
        Avector = A ** n
        y = np.zeros((M, T_cols), dtype=np.complex128)
        for k in range(M):
            weights = Avector * (Wvector ** (-k))
            y[k, :] = np.sum(X_mat * weights[:, None], axis=0)
    elif method_low == "convolution":
        n = np.arange(N, dtype=np.float64)
        WvectorSQ = W ** ((n ** 2) / 2.0)
        Avector = A ** (-n)
        y = np.zeros((M, T_cols), dtype=np.complex128)
        for k in range(M):
            weights = Avector * WvectorSQ * (W ** (-((k - n) ** 2) / 2.0))
            y[k, :] = (W ** ((k ** 2) / 2.0)) * np.sum(X_mat * weights[:, None], axis=0)
    else:
        L, pre_mult, fz2, WvectorSQk, _ = _get_bluestein_plan(N, M, W, A)
        z1 = np.zeros((L, T_cols), dtype=np.complex128)
        z1[:N, :] = X_mat * pre_mult[:, None]
        workers = -1 if T_cols >= 8 else 1
        fz1 = sp_fft.fft(z1, axis=0, overwrite_x=True, workers=workers)
        fz1 *= fz2[:, None]
        ifz = sp_fft.ifft(fz1, axis=0, overwrite_x=True, workers=workers)
        y = WvectorSQk[:, None] * ifz[:M, :]

    return y[:, 0] if is_1d else y


def frfft(X: np.ndarray, alpha: float | None = None) -> np.ndarray:
    """Port of fourier_inversion/frfft.m (supports 1D (N,) or 2D (N, T) batched inputs)."""
    X_arr = np.asarray(X, dtype=np.complex128)
    N = X_arr.shape[0]
    if alpha is None:
        alpha = 1.0 / N
    W = np.exp(-1j * 2.0 * np.pi * alpha)
    return mczt(X_arr, N, W, 1.0 + 0.0j, "Bluestein")


@nb.njit(parallel=True)
def _build_fft_inputs_numba(
    omega: np.ndarray,
    delta_omega: float,
    x0_grid: float,
    loc_shift: np.ndarray,
    sigma_t: np.ndarray,
    ma_coeffs: np.ndarray,
    intensities_g: np.ndarray,
    intensities_b: np.ndarray,
    gam_perm: bool,
    nu_n: float,
    gsca_n: float,
    sigma_n: float,
    gam_trans: bool,
    nu_e: float,
    gsca_e: float,
    sigma_e: float,
    gam_g: bool,
    nu_g: float,
    gloc_g: float,
    gsca_g: float,
    mu_g: float,
    sigma_g: float,
    gam_b: bool,
    nu_b: float,
    gloc_b: float,
    gsca_b: float,
    mu_b: float,
    sigma_b: float,
) -> np.ndarray:
    """Fused parallel evaluation of characteristic function integrand FFT_inputs (N x T)."""
    N = omega.shape[0]
    T = sigma_t.shape[0]
    L_ma = ma_coeffs.shape[0]
    out = np.empty((N, T), dtype=np.complex128)

    sum_ma2 = 0.0
    for j in range(L_ma):
        sum_ma2 += ma_coeffs[j] * ma_coeffs[j]
    perm_var = 0.5 * sum_ma2 * (sigma_n * sigma_n)
    se2 = sigma_e * sigma_e

    is_exp_g = gam_g and (abs(nu_g - 1.0) < 1e-15)
    is_exp_b = gam_b and (abs(nu_b - 1.0) < 1e-15)

    for t in nb.prange(T):
        inv_sig = 1.0 / sigma_t[t]
        ls_t = loc_shift[t]
        for i in range(N):
            w = omega[i]
            wt = w * inv_sig
            wt2 = wt * wt

            # State-independent part
            lcf = 1j * w * ls_t
            if gam_perm:
                if gam_trans:
                    # log(1 - i*a) + log(1 + i*a) = log(1 + a^2) (real!)
                    a_e = gsca_e * wt
                    lcf -= nu_e * np.log(1.0 + a_e * a_e)
                else:
                    lcf -= se2 * wt2
            else:
                if gam_trans:
                    a_e = gsca_e * wt
                    lcf -= perm_var * wt2 + nu_e * np.log(1.0 + a_e * a_e)
                else:
                    lcf -= (se2 + perm_var) * wt2

            # Jump components across lags
            for j in range(L_ma):
                phi_j = ma_coeffs[j]
                if phi_j == 0.0 and not gam_perm:
                    continue
                p_wt = phi_j * wt
                ig = intensities_g[j, t]
                ib = intensities_b[j, t]

                if ig != 0.0:
                    if is_exp_g:
                        tg = np.exp(1j * gloc_g * p_wt) / (1.0 - 1j * gsca_g * p_wt) - 1.0
                    elif gam_g:
                        tg = np.exp(1j * gloc_g * p_wt - nu_g * np.log(1.0 - 1j * gsca_g * p_wt)) - 1.0
                    else:
                        tg = np.exp(1j * mu_g * p_wt - 0.5 * (p_wt * p_wt) * (sigma_g * sigma_g)) - 1.0
                    lcf += ig * tg

                if ib != 0.0:
                    if is_exp_b:
                        tb = np.exp(1j * gloc_b * p_wt) / (1.0 - 1j * gsca_b * p_wt) - 1.0
                    elif gam_b:
                        tb = np.exp(1j * gloc_b * p_wt - nu_b * np.log(1.0 - 1j * gsca_b * p_wt)) - 1.0
                    else:
                        tb = np.exp(1j * mu_b * p_wt - 0.5 * (p_wt * p_wt) * (sigma_b * sigma_b)) - 1.0
                    lcf += ib * tb

                if gam_perm and phi_j != 0.0:
                    a_n = gsca_n * p_wt
                    lcf -= nu_n * np.log(1.0 + a_n * a_n)

            val = np.exp(-1j * x0_grid * w + lcf) * delta_omega
            if i == 0 or i == N - 1:
                val *= 0.5
            out[i, t] = val

    return out


def _get_param(p: Any, name: str) -> tuple[bool, float]:
    if isinstance(p, dict):
        if name in p and p[name] is not None:
            return True, float(p[name])
        return False, 0.0
    if hasattr(p, name):
        val = getattr(p, name)
        if val is not None:
            return True, float(val)
    return False, 0.0


def getQ_poissgamgam2_mix(
    intensities_1yr: np.ndarray | None,
    intensities_3yr: np.ndarray | None,
    intensities_5yr: np.ndarray | None,
    p: Any,
    qind: np.ndarray | None = None,
    omega_end: float = 100.0,
    max_x: float = 9.0,
    N: int = 1024,
    ma_length: int = 0,
    ma_p_coeffs_1yr: np.ndarray | None = None,
    ma_p_coeffs_3yr: np.ndarray | None = None,
    ma_p_coeffs_5yr: np.ndarray | None = None,
    compute_densities: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]:
    """Exact vectorized & Numba-accelerated port of fourier_inversion/getQ_poissgamgam2_mix.m."""
    _, mu_g = _get_param(p, "mu_g")
    _, mu_b = _get_param(p, "mu_b")
    _, sigma_g = _get_param(p, "sigma_g")
    _, sigma_b = _get_param(p, "sigma_b")
    _, sigma_n = _get_param(p, "sigma_n")
    _, sigma_e = _get_param(p, "sigma_e")

    has_nu_n, nu_n_raw = _get_param(p, "nu_n")
    if has_nu_n and not (np.isinf(nu_n_raw) or abs(nu_n_raw) > 1000.0):
        gam_perm = True
        nu_n = nu_n_raw
        gsca_n = sigma_n / np.sqrt(2.0 * nu_n)
        k4_n = (3.0 / nu_n) * (sigma_n ** 4)
    else:
        gam_perm = False
        nu_n = 0.0
        gsca_n = 0.0
        k4_n = 0.0

    has_nu_e, nu_e_raw = _get_param(p, "nu_e")
    if has_nu_e and not (np.isinf(nu_e_raw) or abs(nu_e_raw) > 1000.0):
        gam_trans = True
        nu_e = nu_e_raw * 2.0
        gsca_e = sigma_e / np.sqrt(2.0 * nu_e_raw)
        k4_e = (3.0 / nu_e) * ((np.sqrt(2.0) * sigma_e) ** 4)
    else:
        gam_trans = False
        nu_e = 0.0
        gsca_e = 0.0
        k4_e = 0.0

    has_nu_g, nu_g_raw = _get_param(p, "nu_g")
    if has_nu_g and not (np.isinf(nu_g_raw) or abs(nu_g_raw) > 1000.0):
        gam_g = True
        nu_g = nu_g_raw
        gloc_g = mu_g - np.sqrt(nu_g) * sigma_g
        gsca_g = sigma_g / np.sqrt(nu_g)
        mom3_g = (2.0 / np.sqrt(nu_g)) * (sigma_g ** 3) + 3.0 * mu_g * (sigma_g ** 2) + (mu_g ** 3)
        cmom4_g = (sigma_g ** 4) * (6.0 / nu_g + 3.0)
    else:
        gam_g = False
        nu_g = 0.0
        gloc_g = mu_g
        gsca_g = sigma_g
        mom3_g = 3.0 * mu_g * (sigma_g ** 2) + (mu_g ** 3)
        cmom4_g = 3.0 * (sigma_g ** 4)

    has_nu_b, nu_b_raw = _get_param(p, "nu_b")
    if has_nu_b and not (np.isinf(nu_b_raw) or abs(nu_b_raw) > 1000.0):
        gam_b = True
        nu_b = nu_b_raw
        gloc_b = mu_b - np.sqrt(nu_b) * sigma_b
        gsca_b = sigma_b / np.sqrt(nu_b)
        mom3_b = (2.0 / np.sqrt(nu_b)) * (sigma_b ** 3) + 3.0 * mu_b * (sigma_b ** 2) + (mu_b ** 3)
        cmom4_b = (sigma_b ** 4) * (6.0 / nu_b + 3.0)
    else:
        gam_b = False
        nu_b = 0.0
        gloc_b = mu_b
        gsca_b = sigma_b
        mom3_b = 3.0 * mu_b * (sigma_b ** 2) + (mu_b ** 3)
        cmom4_b = 3.0 * (sigma_b ** 4)

    mean_g = mu_g
    mom2_g = mu_g ** 2 + sigma_g ** 2
    mom4_g = cmom4_g + 4.0 * mean_g * mom3_g - 6.0 * mom2_g * (mean_g ** 2) + 3.0 * (mean_g ** 4)

    mean_b = mu_b
    mom2_b = mu_b ** 2 + sigma_b ** 2
    mom4_b = cmom4_b + 4.0 * mean_b * mom3_b - 6.0 * mom2_b * (mean_b ** 2) + 3.0 * (mean_b ** 4)

    if qind is None:
        qind_arr = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], dtype=np.float64)
    else:
        qind_arr = np.asarray(qind, dtype=np.float64).ravel()

    if ma_p_coeffs_1yr is None:
        ma_p_coeffs_1yr = np.concatenate([
            np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25]),
            np.zeros(ma_length),
        ])
    else:
        ma_p_coeffs_1yr = np.asarray(ma_p_coeffs_1yr, dtype=np.float64).ravel()

    if ma_p_coeffs_3yr is None:
        ma_p_coeffs_3yr = np.concatenate([
            np.array([0.25, 0.5, 0.75]),
            np.ones(9),
            np.array([0.75, 0.5, 0.25]),
            np.zeros(ma_length),
        ])
    else:
        ma_p_coeffs_3yr = np.asarray(ma_p_coeffs_3yr, dtype=np.float64).ravel()

    if ma_p_coeffs_5yr is None:
        ma_p_coeffs_5yr = np.concatenate([
            np.array([0.25, 0.5, 0.75]),
            np.ones(17),
            np.array([0.75, 0.5, 0.25]),
            np.zeros(ma_length),
        ])
    else:
        ma_p_coeffs_5yr = np.asarray(ma_p_coeffs_5yr, dtype=np.float64).ravel()

    int1 = np.empty((0, 0, 0)) if intensities_1yr is None or np.size(intensities_1yr) == 0 else np.asarray(intensities_1yr, dtype=np.float64)
    int3 = np.empty((0, 0, 0)) if intensities_3yr is None or np.size(intensities_3yr) == 0 else np.asarray(intensities_3yr, dtype=np.float64)
    int5 = np.empty((0, 0, 0)) if intensities_5yr is None or np.size(intensities_5yr) == 0 else np.asarray(intensities_5yr, dtype=np.float64)

    T_1 = int1.shape[1] if int1.ndim == 3 else 0
    T_3 = int3.shape[1] if int3.ndim == 3 else 0
    T_5 = int5.shape[1] if int5.ndim == 3 else 0

    def _calc_analytic_moments(int_arr: np.ndarray, ma_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        means = ma_c @ (int_arr[:, :, 0] * mean_g + int_arr[:, :, 1] * mean_b)
        stdevs = np.sqrt(
            (ma_c ** 2) @ (int_arr[:, :, 0] * mom2_g + int_arr[:, :, 1] * mom2_b + sigma_n ** 2)
            + 2.0 * (sigma_e ** 2)
        )
        cmom3 = (ma_c ** 3) @ (int_arr[:, :, 0] * mom3_g + int_arr[:, :, 1] * mom3_b)
        cum4 = (
            (ma_c ** 4) @ (int_arr[:, :, 0] * mom4_g + int_arr[:, :, 1] * mom4_b)
            + np.sum(ma_c ** 4) * k4_n
            + k4_e
        )
        loc_shift = -means / stdevs
        return means, stdevs, cmom3, cum4, loc_shift

    if T_1 > 0:
        _, fitted_stdevs_1yr, fitted_3cmoms_1yr, fitted_4cums_1yr, loc_shift_1yr = _calc_analytic_moments(int1, ma_p_coeffs_1yr)
    else:
        fitted_stdevs_1yr = np.array([], dtype=np.float64)
        fitted_3cmoms_1yr = np.array([], dtype=np.float64)
        fitted_4cums_1yr = np.array([], dtype=np.float64)
        loc_shift_1yr = np.array([], dtype=np.float64)

    if T_3 > 0:
        _, fitted_stdevs_3yr, fitted_3cmoms_3yr, fitted_4cums_3yr, loc_shift_3yr = _calc_analytic_moments(int3, ma_p_coeffs_3yr)
    else:
        fitted_stdevs_3yr = np.array([], dtype=np.float64)
        fitted_3cmoms_3yr = np.array([], dtype=np.float64)
        fitted_4cums_3yr = np.array([], dtype=np.float64)
        loc_shift_3yr = np.array([], dtype=np.float64)

    if T_5 > 0:
        _, fitted_stdevs_5yr, fitted_3cmoms_5yr, fitted_4cums_5yr, loc_shift_5yr = _calc_analytic_moments(int5, ma_p_coeffs_5yr)
    else:
        fitted_stdevs_5yr = np.array([], dtype=np.float64)
        fitted_3cmoms_5yr = np.array([], dtype=np.float64)
        fitted_4cums_5yr = np.array([], dtype=np.float64)
        loc_shift_5yr = np.array([], dtype=np.float64)

    fitted_stdevs = [fitted_stdevs_1yr, fitted_stdevs_3yr, fitted_stdevs_5yr]
    fitted_3cmoms = [fitted_3cmoms_1yr, fitted_3cmoms_3yr, fitted_3cmoms_5yr]
    fitted_4cums = [fitted_4cums_1yr, fitted_4cums_3yr, fitted_4cums_5yr]

    if qind_arr.size == 0 and not compute_densities:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, fitted_stdevs, fitted_3cmoms, fitted_4cums, [], []

    omega = np.linspace(0.0, omega_end, N, dtype=np.float64)
    delta_omega = float(omega[1] - omega[0])
    alpha = omega_end / (np.pi * ((N - 1) ** 2)) * max_x
    dx = 2.0 * np.pi * alpha / delta_omega
    xpoint = dx * (N - 1) / 2.0
    x = np.linspace(-xpoint, xpoint, N, dtype=np.float64)

    horizons = [
        (T_1, int1, loc_shift_1yr, fitted_stdevs_1yr, ma_p_coeffs_1yr),
        (T_3, int3, loc_shift_3yr, fitted_stdevs_3yr, ma_p_coeffs_3yr),
        (T_5, int5, loc_shift_5yr, fitted_stdevs_5yr, ma_p_coeffs_5yr),
    ]

    quantiles_out: list[np.ndarray] = []
    all_CDFs: list[np.ndarray] = []
    all_PDFs: list[np.ndarray] = []

    for T, int_h, loc_shift, sigma_t, ma_coeffs in horizons:
        if T <= 0:
            quantiles_out.append(np.array([], dtype=np.float64))
            all_CDFs.append(np.array([], dtype=np.float64))
            all_PDFs.append(np.array([], dtype=np.float64))
            continue

        intensities_g = np.ascontiguousarray(int_h[:, :, 0])
        intensities_b = np.ascontiguousarray(int_h[:, :, 1])

        # Group duplicate ma_coeffs when gam_perm is False (pure sum of compound Poisson terms!)
        if not gam_perm:
            uniq_phis, inv_idx = np.unique(ma_coeffs, return_inverse=True)
            nonzero_mask = uniq_phis != 0.0
            ma_eff = np.ascontiguousarray(uniq_phis[nonzero_mask], dtype=np.float64)
            ig_eff = np.zeros((ma_eff.size, T), dtype=np.float64)
            ib_eff = np.zeros((ma_eff.size, T), dtype=np.float64)
            out_pos = 0
            for u_idx, is_nz in enumerate(nonzero_mask):
                if is_nz:
                    lag_sel = inv_idx == u_idx
                    ig_eff[out_pos, :] = np.sum(intensities_g[lag_sel, :], axis=0)
                    ib_eff[out_pos, :] = np.sum(intensities_b[lag_sel, :], axis=0)
                    out_pos += 1
            # Pass original sum(ma_coeffs^2) via an effective sigma_n scaling so perm_var is identical!
            orig_sum_ma2 = float(np.sum(ma_coeffs ** 2))
            eff_sum_ma2 = float(np.sum(ma_eff ** 2))
            sigma_n_eff = sigma_n * np.sqrt(orig_sum_ma2 / eff_sum_ma2) if eff_sum_ma2 > 0 else 0.0
        else:
            ma_eff = ma_coeffs
            ig_eff = intensities_g
            ib_eff = intensities_b
            sigma_n_eff = sigma_n

        FFT_inputs = _build_fft_inputs_numba(
            omega=omega,
            delta_omega=delta_omega,
            x0_grid=float(x[0]),
            loc_shift=loc_shift,
            sigma_t=sigma_t,
            ma_coeffs=ma_eff,
            intensities_g=ig_eff,
            intensities_b=ib_eff,
            gam_perm=gam_perm,
            nu_n=nu_n,
            gsca_n=gsca_n,
            sigma_n=sigma_n_eff,
            gam_trans=gam_trans,
            nu_e=nu_e,
            gsca_e=gsca_e,
            sigma_e=sigma_e,
            gam_g=gam_g,
            nu_g=nu_g,
            gloc_g=gloc_g,
            gsca_g=gsca_g,
            mu_g=mu_g,
            sigma_g=sigma_g,
            gam_b=gam_b,
            nu_b=nu_b,
            gloc_b=gloc_b,
            gsca_b=gsca_b,
            mu_b=mu_b,
            sigma_b=sigma_b,
        )

        PDFs = np.maximum((1.0 / np.pi) * np.real(frfft(FFT_inputs, alpha)), 0.0)

        half_N = N // 2
        CDFa = np.zeros((half_N, T), dtype=np.float64)
        CDFa[0, :] = (dx / 3.0) * (4.0 * PDFs[0, :] + PDFs[1, :])
        CDFa[1:, :] = (dx / 3.0) * (
            PDFs[1 : N - 2 : 2, :] + 4.0 * PDFs[2 : N - 1 : 2, :] + PDFs[3:N:2, :]
        )
        CDFa = np.cumsum(CDFa, axis=0)

        CDFb = np.zeros((half_N, T), dtype=np.float64)
        CDFb[-1, :] = (dx / 3.0) * (4.0 * PDFs[-1, :] + PDFs[-2, :])
        CDFb[:-1, :] = (dx / 3.0) * (
            PDFs[0 : N - 3 : 2, :] + 4.0 * PDFs[1 : N - 2 : 2, :] + PDFs[2 : N - 1 : 2, :]
        )
        CDFb = np.cumsum(CDFb, axis=0)

        CDFs = np.zeros((N, T), dtype=np.float64)
        CDFs[1::2, :] = CDFa
        CDFs[2 : N - 1 : 2, :] = CDFb[:-1, :]
        CDFs = CDFs + (1.0 - np.minimum(CDFs[-1, :], 1.0))[None, :] / 2.0

        n_q = qind_arr.size
        est_quantiles = np.zeros((T, n_q), dtype=np.float64)
        if n_q > 0:
            for t in range(T):
                cdf_t = CDFs[:, t]
                pdf_t = PDFs[:, t]
                for j_q, q_val in enumerate(qind_arr):
                    cnt = int(np.sum(cdf_t < q_val))
                    if cnt == 0:
                        cnt = 1
                    elif cnt == N:
                        cnt = N - 1
                    idx0 = cnt - 1
                    a = x[idx0]
                    b = 1.0 / pdf_t[idx0]
                    c = x[idx0 + 1]
                    udiff = cdf_t[idx0 + 1] - cdf_t[idx0]
                    c0 = a
                    c1 = b
                    c2 = (c - c0 - c1 * udiff) / (udiff ** 2)
                    ustar = q_val - cdf_t[idx0]
                    est_quantiles[t, j_q] = sigma_t[t] * (c0 + c1 * ustar + c2 * (ustar ** 2))

        quantiles_out.append(est_quantiles)
        all_CDFs.append(CDFs)
        all_PDFs.append(PDFs)

    return (
        quantiles_out[0],
        quantiles_out[1],
        quantiles_out[2],
        fitted_stdevs,
        fitted_3cmoms,
        fitted_4cums,
        all_CDFs,
        all_PDFs,
    )
