"""Port of idrisk_calib/{parse_params_v3.m, get_ma_coeffs_trans.m, get_target_moments_v1.m,
getmoments_3state_poissgammix2.m, matchmoments_3state_poissgammix2.m}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

from idrisk.fourier import getQ_poissgamgam2_mix


@dataclass
class ModelParams:
    mu_g: float
    mu_b: float
    sigma_g: float
    sigma_b: float
    sigma_n: float
    sigma_e: float
    nu_g: float
    nu_b: float
    nu_n: float
    nu_e: float
    lambda_0g: float
    lambda_0b: float
    lambda_1g: float
    lambda_1b: float
    phi_ma: float


def parse_params_v3(log_params: np.ndarray) -> ModelParams:
    """Exact port of idrisk_calib/parse_params_v3.m."""
    params = np.exp(np.asarray(log_params, dtype=np.float64).ravel())
    sigma_p = float(params[0])
    sigma_e = float(params[1])
    sigma_j = sigma_p * float(params[2])
    sigma_n = float(np.sqrt(sigma_p ** 2 - sigma_j ** 2))

    lambda_0b = float(params[3])
    lambda_0g = float(params[3] * params[4])
    mu_s_ratio = float(params[5])
    sigma_s = float(sigma_j / np.sqrt((lambda_0g + lambda_0b) * (1.0 + mu_s_ratio ** 2)))

    mu_b = -mu_s_ratio * sigma_s
    mu_g = mu_s_ratio * sigma_s
    sigma_b = sigma_s
    sigma_g = sigma_s

    return ModelParams(
        mu_g=mu_g,
        mu_b=mu_b,
        sigma_g=sigma_g,
        sigma_b=-sigma_b,
        sigma_n=sigma_n,
        sigma_e=sigma_e,
        nu_g=float(params[6]),
        nu_b=float(params[6]),
        nu_n=float(params[7]),
        nu_e=float(params[8]),
        lambda_0g=lambda_0g,
        lambda_0b=lambda_0b,
        lambda_1g=float(lambda_0g * params[9]),
        lambda_1b=float(lambda_0g * params[9]),
        phi_ma=float(params[10]),
    )


def get_ma_coeffs_trans(phi_ma: float, ma_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of idrisk_calib/get_ma_coeffs_trans.m."""
    ma_p_coeffs_1yr = np.concatenate([
        np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25], dtype=np.float64),
        np.zeros(ma_length, dtype=np.float64),
    ])
    ma_p_coeffs_3yr = np.concatenate([
        np.array([0.25, 0.5, 0.75], dtype=np.float64),
        np.ones(9, dtype=np.float64),
        np.array([0.75, 0.5, 0.25], dtype=np.float64),
        np.zeros(ma_length, dtype=np.float64),
    ])
    ma_p_coeffs_5yr = np.concatenate([
        np.array([0.25, 0.5, 0.75], dtype=np.float64),
        np.ones(17, dtype=np.float64),
        np.array([0.75, 0.5, 0.25], dtype=np.float64),
        np.zeros(ma_length, dtype=np.float64),
    ])

    mult_1yr = np.zeros_like(ma_p_coeffs_1yr)
    mult_3yr = np.zeros_like(ma_p_coeffs_3yr)
    mult_5yr = np.zeros_like(ma_p_coeffs_5yr)
    for j in range(ma_length):
        mult_1yr[j : j + 4] += 0.25
        mult_3yr[j : j + 4] += 0.25
        mult_5yr[j : j + 4] += 0.25
        mult_1yr[j + 4 : j + 8] -= 0.25
        mult_3yr[j + 12 : j + 16] -= 0.25
        mult_5yr[j + 20 : j + 24] -= 0.25

    return (
        ma_p_coeffs_1yr + phi_ma * mult_1yr,
        ma_p_coeffs_3yr + phi_ma * mult_3yr,
        ma_p_coeffs_5yr + phi_ma * mult_5yr,
    )


def get_target_moments_v1(
    fitted_quantiles_1yr: np.ndarray,
    fitted_quantiles_3yr: np.ndarray,
    fitted_quantiles_5yr: np.ndarray,
    fitted_stdevs: list[np.ndarray],
    fitted_3cmoms: list[np.ndarray],
    fitted_4cums: list[np.ndarray],
    bus_cycle_ind_1yr: np.ndarray,
    bus_cycle_ind_5yr: np.ndarray,
) -> np.ndarray:
    """Exact port of idrisk_calib/get_target_moments_v1.m."""
    del fitted_quantiles_3yr
    fitted_stdev_5yr = fitted_stdevs[2]
    fitted_stdev_1yr = fitted_stdevs[0]
    fitted_skew_5yr = fitted_3cmoms[2] / (fitted_stdevs[2] ** 3)
    fitted_kurt_5yr = fitted_4cums[2] / (fitted_stdevs[2] ** 4)
    fitted_kurt_1yr = fitted_4cums[0] / (fitted_stdevs[0] ** 4)

    rec_5 = bus_cycle_ind_5yr[:, 0].astype(bool)
    exp_5 = bus_cycle_ind_5yr[:, 1].astype(bool)
    rec_1 = bus_cycle_ind_1yr[:, 0].astype(bool)
    exp_1 = bus_cycle_ind_1yr[:, 1].astype(bool)

    fitted_recession_quantiles = np.mean(fitted_quantiles_5yr[rec_5, :], axis=0)
    fitted_expansion_quantiles = np.mean(fitted_quantiles_5yr[exp_5, :], axis=0)

    tm = np.zeros(19, dtype=np.float64)
    tm[0] = np.mean(fitted_stdev_5yr[exp_5]) * 100.0
    tm[1] = np.mean(fitted_stdev_5yr[rec_5]) * 100.0
    tm[2] = np.mean(fitted_stdev_1yr[exp_1]) * 100.0
    tm[3] = np.mean(fitted_stdev_1yr[rec_1]) * 100.0

    tm[4] = np.mean(fitted_skew_5yr[exp_5]) * 100.0
    tm[5] = np.mean(fitted_skew_5yr[rec_5]) * 100.0 - tm[4]

    tm[6] = np.mean(fitted_kurt_5yr)
    tm[7] = np.mean(fitted_kurt_1yr)

    tm[8] = (fitted_expansion_quantiles[2] - fitted_expansion_quantiles[0]) * 100.0
    tm[9] = (fitted_recession_quantiles[2] - fitted_recession_quantiles[0]) * 100.0
    tm[10] = (fitted_expansion_quantiles[4] - fitted_expansion_quantiles[2]) * 100.0
    tm[11] = (fitted_recession_quantiles[4] - fitted_recession_quantiles[2]) * 100.0

    tm[12] = (
        (fitted_recession_quantiles[2] - fitted_recession_quantiles[1])
        - (fitted_expansion_quantiles[2] - fitted_expansion_quantiles[1])
    ) * 100.0
    tm[13] = (
        (fitted_recession_quantiles[3] - fitted_recession_quantiles[2])
        - (fitted_expansion_quantiles[3] - fitted_expansion_quantiles[2])
    ) * 100.0
    tm[14] = (
        (fitted_recession_quantiles[5] - fitted_recession_quantiles[2])
        - (fitted_expansion_quantiles[5] - fitted_expansion_quantiles[2])
    ) * 100.0
    tm[15] = (
        (fitted_recession_quantiles[6] - fitted_recession_quantiles[2])
        - (fitted_expansion_quantiles[6] - fitted_expansion_quantiles[2])
    ) * 100.0
    tm[16] = (
        (fitted_recession_quantiles[2] - fitted_recession_quantiles[0])
        - (fitted_expansion_quantiles[2] - fitted_expansion_quantiles[0])
    ) * 100.0
    tm[17] = (
        (fitted_recession_quantiles[4] - fitted_recession_quantiles[2])
        - (fitted_expansion_quantiles[4] - fitted_expansion_quantiles[2])
    ) * 100.0

    fitted_expansion_quantiles_1yr = np.mean(fitted_quantiles_1yr[exp_1, :], axis=0)
    tm[18] = (fitted_expansion_quantiles_1yr[4] - fitted_expansion_quantiles_1yr[0]) * 100.0
    return tm


def getmoments_3state_poissgammix2(
    params: np.ndarray,
    linidx_qtrly: np.ndarray,
    bus_cycle_ind_1yr: np.ndarray,
    bus_cycle_ind_5yr: np.ndarray,
    ma_length: int = 0,
    parse_params_fcn: Callable[[np.ndarray], ModelParams] = parse_params_v3,
    target_mom_fcn: Callable[..., np.ndarray] = get_target_moments_v1,
    trim_both: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ModelParams]:
    """Exact port of idrisk_calib/getmoments_3state_poissgammix2.m."""
    linidx = np.asarray(linidx_qtrly, dtype=np.float64).ravel().copy()
    if ma_length == 0:
        nyr = len(linidx) // 4
    else:
        nyr = (len(linidx) - (ma_length - 1)) // 4

    qind = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], dtype=np.float64)
    omega_end = 20.0
    max_x = 9.0
    N = 1024

    p = parse_params_fcn(params)
    ma_p_coeffs_1yr, ma_p_coeffs_3yr, ma_p_coeffs_5yr = get_ma_coeffs_trans(p.phi_ma, ma_length)

    if trim_both == 1:
        linidx[p.lambda_0g + linidx * p.lambda_1g < 0.0] = -p.lambda_0g / p.lambda_1g
        linidx[p.lambda_0b - linidx * p.lambda_1b < 0.0] = p.lambda_0b / p.lambda_1b

    intensities_g = np.maximum(p.lambda_0g + linidx * p.lambda_1g, 0.0)
    intensities_b = np.maximum(p.lambda_0b - linidx * p.lambda_1b, 0.0)
    fitted_intensities = np.column_stack([intensities_b, intensities_g])

    intensities_5yr = np.zeros((23 + ma_length, nyr - 5, 2), dtype=np.float64)
    intensities_3yr = np.zeros((15 + ma_length, nyr - 3, 2), dtype=np.float64)
    intensities_1yr = np.zeros((7 + ma_length, nyr - 1, 2), dtype=np.float64)

    offset = max(ma_length - 1, 0)
    for yr in range(2, nyr + 1):
        qtridx_1based = 4 * (yr - 1) + 4 + offset
        s0 = qtridx_1based - 1
        idx1 = np.arange(s0, s0 - (7 + ma_length), -1, dtype=np.int64)
        intensities_1yr[:, yr - 2, 0] = intensities_g[idx1]
        intensities_1yr[:, yr - 2, 1] = intensities_b[idx1]

        if yr > 3:
            idx3 = np.arange(s0, s0 - (15 + ma_length), -1, dtype=np.int64)
            intensities_3yr[:, yr - 4, 0] = intensities_g[idx3]
            intensities_3yr[:, yr - 4, 1] = intensities_b[idx3]

        if yr > 5:
            idx5 = np.arange(s0, s0 - (23 + ma_length), -1, dtype=np.int64)
            intensities_5yr[:, yr - 6, 0] = intensities_g[idx5]
            intensities_5yr[:, yr - 6, 1] = intensities_b[idx5]

    (
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        fitted_quantiles_5yr,
        fitted_stdevs,
        fitted_3cmoms,
        fitted_4cums,
        _,
        _,
    ) = getQ_poissgamgam2_mix(
        intensities_1yr,
        intensities_3yr,
        intensities_5yr,
        p,
        qind,
        omega_end,
        max_x,
        N,
        ma_length,
        ma_p_coeffs_1yr,
        ma_p_coeffs_3yr,
        ma_p_coeffs_5yr,
    )

    target_moments = target_mom_fcn(
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        fitted_quantiles_5yr,
        fitted_stdevs,
        fitted_3cmoms,
        fitted_4cums,
        bus_cycle_ind_1yr,
        bus_cycle_ind_5yr,
    )
    return (
        target_moments,
        fitted_quantiles_5yr,
        fitted_intensities,
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        p,
    )


def matchmoments_3state_poissgammix2(
    params: np.ndarray,
    linidx_qtrly: np.ndarray,
    calibration_targets: np.ndarray,
    weight_matrix: np.ndarray,
    bus_cycle_ind_1yr: np.ndarray,
    bus_cycle_ind_5yr: np.ndarray,
    ma_length: int = 0,
    parse_params_fcn: Callable[[np.ndarray], ModelParams] = parse_params_v3,
    target_mom_fcn: Callable[..., np.ndarray] = get_target_moments_v1,
    trim_both: int = 1,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ModelParams]:
    """Exact port of idrisk_calib/matchmoments_3state_poissgammix2.m."""
    (
        target_moments,
        fitted_quantiles_5yr,
        fitted_intensities,
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        p,
    ) = getmoments_3state_poissgammix2(
        params=params,
        linidx_qtrly=linidx_qtrly,
        bus_cycle_ind_1yr=bus_cycle_ind_1yr,
        bus_cycle_ind_5yr=bus_cycle_ind_5yr,
        ma_length=ma_length,
        parse_params_fcn=parse_params_fcn,
        target_mom_fcn=target_mom_fcn,
        trim_both=trim_both,
    )
    resids = target_moments - np.asarray(calibration_targets, dtype=np.float64).ravel()
    obj = float(resids @ np.asarray(weight_matrix, dtype=np.float64) @ resids)
    obj = min(obj, 1e6)
    return (
        obj,
        target_moments,
        fitted_quantiles_5yr,
        fitted_intensities,
        fitted_quantiles_1yr,
        fitted_quantiles_3yr,
        resids,
        p,
    )
