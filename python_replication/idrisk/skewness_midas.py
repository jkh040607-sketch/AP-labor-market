"""MIDAS skewness regression objective and Three-Pass Regression Filter (3PRF)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def get_midas_ma_coeffs(phi: float, ma_length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1yr and 5yr total MA coefficients and d/dPhi multiples for skewreg_midas_obj.m."""
    ma_p_coeffs_1yr = np.concatenate([
        np.array([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25], dtype=np.float64),
        np.zeros(ma_length, dtype=np.float64),
    ])
    ma_p_coeffs_5yr = np.concatenate([
        np.array([0.25, 0.5, 0.75], dtype=np.float64),
        np.ones(17, dtype=np.float64),
        np.array([0.75, 0.5, 0.25], dtype=np.float64),
        np.zeros(ma_length, dtype=np.float64),
    ])

    ma_phi_multiples_1yr = np.zeros_like(ma_p_coeffs_1yr)
    ma_phi_multiples_5yr = np.zeros_like(ma_p_coeffs_5yr)
    for j in range(ma_length):
        ma_phi_multiples_1yr[j : j + 4] += 0.25
        ma_phi_multiples_5yr[j : j + 4] += 0.25
        ma_phi_multiples_1yr[j + 4 : j + 8] -= 0.25
        ma_phi_multiples_5yr[j + 20 : j + 24] -= 0.25

    ma_total_coeffs_1yr = ma_p_coeffs_1yr + phi * ma_phi_multiples_1yr
    ma_total_coeffs_5yr = ma_p_coeffs_5yr + phi * ma_phi_multiples_5yr
    return (
        ma_total_coeffs_1yr,
        ma_total_coeffs_5yr,
        ma_phi_multiples_1yr,
        ma_phi_multiples_5yr,
    )


def skewreg_midas_obj(
    params: np.ndarray,
    ma_length: int,
    Y: np.ndarray,
    XX_1: np.ndarray,
    XX_5: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of idrisk_calib/skewreg_midas_obj.m.

    Parameters
    ----------
    params : 1D array of length (2 + K + 1), where Beta = params[:-1], Phi = params[-1].
    ma_length : int
    Y : 2D array of shape (T1, 2) or 1D/2D array matching MATLAB's Y (note: when MATLAB passes
        Y_ols' of shape (1, 62), resid_vec is unused by caller; we handle both shapes cleanly).
    XX_1 : 3D array of shape (T1, 7 + ma_length, K)
    XX_5 : 3D array of shape (T1, 23 + ma_length, K)
    """
    params = np.asarray(params, dtype=np.float64).ravel()
    beta = params[:-1]
    phi = float(params[-1])

    (
        ma_total_coeffs_1yr,
        ma_total_coeffs_5yr,
        ma_phi_multiples_1yr,
        ma_phi_multiples_5yr,
    ) = get_midas_ma_coeffs(phi, ma_length)

    w1 = ma_total_coeffs_1yr ** 3
    w5 = ma_total_coeffs_5yr ** 3
    dw1 = 3.0 * (ma_total_coeffs_1yr ** 2) * ma_phi_multiples_1yr
    dw5 = 3.0 * (ma_total_coeffs_5yr ** 2) * ma_phi_multiples_5yr

    # XX_1 has shape (T1, L1, K) -> tensordot over axis 1 gives (T1, K)
    Z_1 = np.tensordot(XX_1, w1, axes=([1], [0]))
    Z_5 = np.tensordot(XX_5, w5, axes=([1], [0]))
    DZ_1_DPhi = np.tensordot(XX_1, dw1, axes=([1], [0]))
    DZ_5_DPhi = np.tensordot(XX_5, dw5, axes=([1], [0]))

    t1 = XX_1.shape[0]
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 2 and Y_arr.shape[0] == t1 and Y_arr.shape[1] >= 2:
        y1 = Y_arr[:, 0]
        y2 = Y_arr[:, 1]
    else:
        # In skewness_fit_and_moments.m, Y_ols' (1 x 62) is passed and resid_vec is ignored (~).
        # In MATLAB, Y(:, 1) is Y_ols(1) and Y(:, 2) is Y_ols(2) (scalar broadcast).
        flat = Y_arr.ravel()
        y1 = np.full(t1, flat[0] if flat.size > 0 else 0.0)
        y2 = np.full(t1, flat[1] if flat.size > 1 else 0.0)

    beta_slopes = beta[2:]
    resid_1 = -y1 + beta[0] + Z_1 @ beta_slopes
    resid_5 = -y2 + beta[1] + Z_5 @ beta_slopes
    resid_vec = np.concatenate([resid_1, resid_5])
    resid_vec[-4:] = 0.0

    jacobF_vec = np.zeros((2 * t1, params.size), dtype=np.float64)
    jacobF_vec[:t1, 0] = 1.0
    jacobF_vec[:t1, 2:-1] = Z_1
    jacobF_vec[:t1, -1] = DZ_1_DPhi @ beta_slopes
    jacobF_vec[t1 : 2 * t1 - 4, 1] = 1.0
    jacobF_vec[t1:, 2:-1] = Z_5
    jacobF_vec[t1:, -1] = DZ_5_DPhi @ beta_slopes

    return resid_vec, jacobF_vec, Z_1, Z_5, ma_total_coeffs_1yr, ma_total_coeffs_5yr


@dataclass
class PointEsts3PRF:
    forecasts: np.ndarray
    ferrors: np.ndarray
    rsquare: float
    encnew: float
    rollfore: np.ndarray
    alpha: np.ndarray


@dataclass
class AvarEsts3PRF:
    alpha: np.ndarray
    forecasts: np.ndarray


def _centering_matrix(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float64) - np.full((n, n), 1.0 / n, dtype=np.float64)


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return b


def _t3prf_is_full(y: np.ndarray, X: np.ndarray, Z: np.ndarray, pls: bool = False) -> np.ndarray:
    """Port of t3prf helper in toolbox/estimate3PRF.m for IS Full without missing values."""
    T, N = X.shape
    L = Z.shape[1]
    Phi = np.full((N, L), np.nan, dtype=np.float64)
    Sigma = np.full((T, L), np.nan, dtype=np.float64)

    if pls:
        Xm = np.nanmean(X, axis=0, keepdims=True)
        Xd = X - Xm
        for i in range(N):
            Phi[i, :] = _ols(Xd[:, i], Z)
        for t in range(T):
            Sigma[t, :] = _ols(Xd[t, :], Phi)
    else:
        design_z = np.column_stack([np.ones(T, dtype=np.float64), Z])
        # Vectorized OLS across all N columns at once (identical to per-column regress when no NaNs)
        if not np.isnan(X).any() and not np.isnan(design_z).any():
            phi_all = _ols(X, design_z)  # shape (1 + L, N)
            Phi[:, :] = phi_all[1:, :].T
        else:
            for i in range(N):
                valid = ~np.isnan(X[:, i]) & ~np.isnan(design_z).any(axis=1)
                if np.sum(valid) >= 10:
                    phi = _ols(X[valid, i], design_z[valid, :])
                    Phi[i, :] = phi[1:]

        design_phi = np.column_stack([np.ones(N, dtype=np.float64), Phi])
        if not np.isnan(X).any() and not np.isnan(design_phi).any():
            sigma_all = _ols(X.T, design_phi)  # shape (1 + L, T)
            Sigma[:, :] = sigma_all[1:, :].T
        else:
            for t in range(T):
                valid = ~np.isnan(X[t, :]) & ~np.isnan(design_phi).any(axis=1)
                sigma = _ols(X[t, valid], design_phi[valid, :])
                Sigma[t, :] = sigma[1:]

    design_sigma = np.column_stack([np.ones(T, dtype=np.float64), Sigma])
    beta = _ols(y, design_sigma)
    yhat = design_sigma @ beta
    return yhat


def estimate_3prf(
    y: np.ndarray,
    X: np.ndarray,
    Z: int | np.ndarray = 1,
    pls: bool = False,
) -> tuple[np.ndarray, PointEsts3PRF, AvarEsts3PRF]:
    """Exact port of toolbox/estimate3PRF.m ('IS Full' procedure)."""
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
    X_mat = np.asarray(X, dtype=np.float64).copy()
    T, N = X_mat.shape
    if y_vec.shape[0] != T:
        raise ValueError(f"X row dim {T} does not match y length {y_vec.shape[0]}")

    autoproxy = np.ndim(Z) == 0 or (isinstance(Z, np.ndarray) and Z.size == 1)
    if autoproxy:
        L = int(np.asarray(Z).item())
        Z_mat = None
    else:
        Z_mat = np.asarray(Z, dtype=np.float64)
        if Z_mat.ndim == 1:
            Z_mat = Z_mat[:, None]
        L = Z_mat.shape[1]
        pls = False

    # Line 150 of estimate3PRF.m: X = X ./ repmat(nanstd(X), size(X, 1), 1)
    # Note: MATLAB nanstd uses ddof=1!
    x_std = np.nanstd(X_mat, axis=0, ddof=1, keepdims=True)
    X_mat = X_mat / x_std

    if autoproxy:
        r0 = y_vec[:, None]
        forecasts = np.zeros(T, dtype=np.float64)
        for j in range(1, L + 1):
            forecasts = _t3prf_is_full(y_vec, X_mat, r0, pls=pls)
            r0 = np.column_stack([r0, y_vec - forecasts])
            if j == L:
                Z_mat = r0[:, :-1]
    else:
        assert Z_mat is not None
        forecasts = _t3prf_is_full(y_vec, X_mat, Z_mat, pls=pls)

    assert Z_mat is not None
    ferrors = y_vec - forecasts
    valid = ~np.isnan(ferrors)
    rsquare = float(1.0 - np.nanvar(ferrors[valid], ddof=1) / np.nanvar(y_vec[valid], ddof=1))

    JN = _centering_matrix(N)
    JT = _centering_matrix(T)

    # Line 188-189 of estimate3PRF.m:
    # alpha = J(N)*X'*J(T)*Z / (Z'*J(T)*X*J(N)*X'*J(T)*X*J(N)*X'*J(T)*Z) * Z'*J(T)*X*J(N)*X'*J(T)*y
    JTX = JT @ X_mat  # (T, N)
    JNXtJT = JN @ JTX.T  # J(N) * X' * J(T), shape (N, T)
    A = JNXtJT @ Z_mat  # J(N) * X' * J(T) * Z, shape (N, L)
    # Z'*J(T)*X*J(N)*X'*J(T)*X*J(N)*X'*J(T)*Z = A' * (X'*J(T)*X) * A because J(N)^2 = J(N), J(T)^2 = J(T)
    XtJTX = X_mat.T @ JTX  # (N, N)
    denom = A.T @ XtJTX @ A  # (L, L)
    rhs = A.T @ (JNXtJT.T @ y_vec if False else (X_mat.T @ (JT @ y_vec)))  # wait: let's write exact product!
    # Exact product: Z'*J(T)*X*J(N)*X'*J(T)*y = (J(N)*X'*J(T)*Z)' * (X'*J(T)*y) since J(N)'*J(N) = J(N)
    # Let's compute explicitly without shortcuts to match floating-point order:
    ZtJTXJN = Z_mat.T @ JTX @ JN  # (L, N)
    denom_exact = ZtJTXJN @ (X_mat.T @ JTX) @ (JN @ (X_mat.T @ (JT @ Z_mat)))  # (L, L)
    num_right = ZtJTXJN @ (X_mat.T @ (JT @ y_vec))  # (L,)
    alpha = A @ np.linalg.solve(denom_exact, num_right)  # (N,)

    # Asymptotic variance estimates (lines 191-200)
    Xm = np.mean(X_mat, axis=0)
    Xc = X_mat - Xm[None, :]
    tmp = (Xc.T * (ferrors ** 2)[None, :]) @ Xc / float(T)

    term_left = JN @ ((1.0 / T) * (X_mat.T @ (JT @ Z_mat)))  # (N, L)
    term_mid = (T ** -3) * (N ** -2) * denom_exact  # (L, L)
    term_right = (1.0 / T) * (1.0 / N) * ZtJTXJN  # (L, N)
    Omega_a = term_left @ np.linalg.solve(term_mid, term_right)
    avar_alpha = Omega_a @ tmp @ Omega_a.T
    avar_forecasts = (N ** -2) * (JTX @ avar_alpha @ JTX.T)

    pointests = PointEsts3PRF(
        forecasts=forecasts,
        ferrors=ferrors,
        rsquare=rsquare,
        encnew=float("nan"),
        rollfore=np.full(T, np.nan, dtype=np.float64),
        alpha=alpha,
    )
    avarests = AvarEsts3PRF(alpha=avar_alpha, forecasts=avar_forecasts)
    return forecasts, pointests, avarests
