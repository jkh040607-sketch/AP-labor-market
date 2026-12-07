"""Basis functions and vectorization helpers.

Faithful ports of:
- `vec.m`
- `cheb_poly_2D.m`
- `BsplineBasis3.m`
- `bspline_2D.m`
"""

from __future__ import annotations

import warnings
import numpy as np


def vec(x: np.ndarray) -> np.ndarray:
    """Column-major vectorization matching MATLAB `vec(X)` (`X(:)`)."""
    return np.asarray(x).ravel(order="F")


def _cheb_1d(z: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate 1D Chebyshev polynomials T_0..T_degree at vector `z` (matching `cheb_poly_2D.m`)."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    n = z.shape[0]
    k = np.arange(degree + 1, dtype=np.float64)  # (degree+1,)
    out = np.empty((n, degree + 1), dtype=np.float64)

    mask_in = np.abs(z) < 1.0
    mask_hi = z >= 1.0
    mask_lo = ~(mask_in | mask_hi)  # z <= -1.0

    if np.any(mask_in):
        out[mask_in, :] = np.cos(np.arccos(z[mask_in])[:, None] * k[None, :])
    if np.any(mask_hi):
        out[mask_hi, :] = np.cosh(np.arccosh(z[mask_hi])[:, None] * k[None, :])
    if np.any(mask_lo):
        signs = (-1.0) ** k
        out[mask_lo, :] = signs[None, :] * np.cosh(
            np.arccosh(-z[mask_lo])[:, None] * k[None, :]
        )
    return out


def cheb_poly_2D(
    X: np.ndarray | float,
    min_x: float,
    max_x: float,
    Y: np.ndarray | float,
    min_y: float,
    max_y: float,
    degree_x: int,
    degree_y: int,
) -> np.ndarray:
    """2D Chebyshev polynomial tensor-product basis matching `cheb_poly_2D.m`.

    In MATLAB: `cheb_terms(j,:) = vec(tmp1 * tmp2')'`, where `tmp1` has length `degree_x + 1`
    (for X) and `tmp2` has length `degree_y + 1` (for Y). Because `vec` is column-major,
    the X index (`0..degree_x`) varies fastest and the Y index (`0..degree_y`) varies slowest.
    """
    x_arr = np.atleast_1d(np.asarray(X, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(Y, dtype=np.float64))
    if x_arr.ndim > 1:
        if x_arr.shape[1] > 1:
            raise ValueError("X and Y must be column vectors of the same length")
        x_arr = x_arr.reshape(-1)
    if y_arr.ndim > 1:
        if y_arr.shape[1] > 1:
            raise ValueError("X and Y must be column vectors of the same length")
        y_arr = y_arr.reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and Y must be column vectors of the same length")

    x_std = 2.0 * (x_arr - min_x) / (max_x - min_x) - 1.0
    y_std = 2.0 * (y_arr - min_y) / (max_y - min_y) - 1.0

    tx = _cheb_1d(x_std, degree_x)  # (N, dx+1)
    ty = _cheb_1d(y_std, degree_y)  # (N, dy+1)

    # Column-major vec(tmp1 * tmp2'): iy outer (slowest), ix inner (fastest)
    # (N, dy+1, dx+1) reshaped C-order -> index = iy * (dx+1) + ix
    n = x_arr.shape[0]
    cheb_terms = (ty[:, :, None] * tx[:, None, :]).reshape(
        n, (degree_x + 1) * (degree_y + 1)
    )
    return cheb_terms


def BsplineBasis3(
    knotvec: np.ndarray,
    dom: np.ndarray,
    warn: str | int = "on",
    nargout: int = 1,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Cubic B-spline basis functions matching `BsplineBasis3.m`."""
    kv = np.asarray(knotvec, dtype=np.float64).reshape(-1)
    dm = np.asarray(dom, dtype=np.float64).reshape(-1)
    orig_len = dm.shape[0]

    suppress_warn = (isinstance(warn, str) and warn.lower() == "off") or warn == 0
    if not np.all(kv == np.sort(kv)):
        if not suppress_warn:
            warnings.warn(
                "the user-supplied knot vector was not non-decreasing; using sorted knotvec."
            )
        kv = np.sort(kv)

    if nargout == 5:
        dm = np.concatenate([dm, kv])

    a = float(np.min(kv))
    b = float(np.max(kv))
    K = kv.shape[0] - 1
    D = 3
    k_ext = K + 2 * D
    x = np.concatenate([np.full(D, a), kv, np.full(D, b)])

    # Degree 0 (order 1)
    d0 = 0
    B0 = np.zeros((dm.shape[0], k_ext), dtype=np.float64)
    for i in range(1, K + d0 + 1):
        indx = D + i - d0 - 1  # 0-based
        if i == K + d0:
            B0[:, indx] = ((x[indx] <= dm) & (dm <= x[indx + 1])).astype(np.float64)
        else:
            B0[:, indx] = ((x[indx] <= dm) & (dm < x[indx + 1])).astype(np.float64)

    # Degree 1 (order 2)
    d1 = 1
    B1 = np.zeros((dm.shape[0], k_ext), dtype=np.float64)
    for i in range(1, K + d1 + 1):
        indx = D + i - d1 - 1
        den1 = x[indx + d1] - x[indx]
        den2 = x[indx + d1 + 1] - x[indx + 1]
        if den1 == 0.0:
            if den2 != 0.0:
                B1[:, indx] = ((x[indx + d1 + 1] - dm) / den2) * B0[:, indx + 1]
        elif den2 == 0.0:
            B1[:, indx] = ((dm - x[indx]) / den1) * B0[:, indx]
        else:
            B1[:, indx] = ((dm - x[indx]) / den1) * B0[:, indx] + (
                (x[indx + d1 + 1] - dm) / den2
            ) * B0[:, indx + 1]

    # Degree 2 (order 3)
    d2 = 2
    B2 = np.zeros((dm.shape[0], k_ext), dtype=np.float64)
    for i in range(1, K + d2 + 1):
        indx = D + i - d2 - 1
        den1 = x[indx + d2] - x[indx]
        den2 = x[indx + d2 + 1] - x[indx + 1]
        if den1 == 0.0:
            if den2 != 0.0:
                B2[:, indx] = ((x[indx + d2 + 1] - dm) / den2) * B1[:, indx + 1]
        elif den2 == 0.0:
            B2[:, indx] = ((dm - x[indx]) / den1) * B1[:, indx]
        else:
            B2[:, indx] = ((dm - x[indx]) / den1) * B1[:, indx] + (
                (x[indx + d2 + 1] - dm) / den2
            ) * B1[:, indx + 1]

    # Degree 3 (order 4)
    d3 = 3
    B3 = np.zeros((dm.shape[0], k_ext), dtype=np.float64)
    Yprime = np.zeros_like(B3) if nargout >= 3 else None
    Ydblprime = np.zeros_like(B3) if nargout >= 4 else None

    for i in range(1, K + d3 + 1):
        indx = D + i - d3 - 1
        den1 = x[indx + d3] - x[indx]
        den2 = x[indx + d3 + 1] - x[indx + 1]
        if den1 == 0.0:
            B3[:, indx] = ((x[indx + d3 + 1] - dm) / den2) * B2[:, indx + 1]
            if Yprime is not None:
                Yprime[:, indx] = (-d3 / den2) * B2[:, indx + 1]
            if Ydblprime is not None:
                if x[indx + 1 + d2] - x[indx + 1] == 0.0:
                    dB2ii = (-d2 / (x[indx + 1 + d2 + 1] - x[indx + 2])) * B1[:, indx + 2]
                else:
                    dB2ii = d2 * (
                        B1[:, indx + 1] / (x[indx + 1 + d2] - x[indx + 1])
                        - B1[:, indx + 2] / (x[indx + 1 + d2 + 1] - x[indx + 2])
                    )
                Ydblprime[:, indx] = (-d3 / den2) * dB2ii
        elif den2 == 0.0:
            B3[:, indx] = ((dm - x[indx]) / den1) * B2[:, indx]
            if Yprime is not None:
                Yprime[:, indx] = (d3 / den1) * B2[:, indx]
            if Ydblprime is not None:
                if x[indx + d2 + 1] - x[indx + 1] == 0.0:
                    dB2i = (d2 / (x[indx + d2] - x[indx])) * B1[:, indx]
                else:
                    dB2i = d2 * (
                        B1[:, indx] / (x[indx + d2] - x[indx])
                        - B1[:, indx + 1] / (x[indx + d2 + 1] - x[indx + 1])
                    )
                Ydblprime[:, indx] = (d3 / den1) * dB2i
        else:
            B3[:, indx] = ((dm - x[indx]) / den1) * B2[:, indx] + (
                (x[indx + d3 + 1] - dm) / den2
            ) * B2[:, indx + 1]
            if Yprime is not None:
                Yprime[:, indx] = d3 * (B2[:, indx] / den1 - B2[:, indx + 1] / den2)
            if Ydblprime is not None:
                if x[indx + d2] - x[indx] == 0.0:
                    dB2i = -d2 * B1[:, indx + 1] / (x[indx + d2 + 1] - x[indx + 1])
                else:
                    dB2i = d2 * (
                        B1[:, indx] / (x[indx + d2] - x[indx])
                        - B1[:, indx + 1] / (x[indx + d2 + 1] - x[indx + 1])
                    )
                if x[indx + 1 + d2 + 1] - x[indx + 2] == 0.0:
                    dB2ii = d2 * B1[:, indx + 1] / (x[indx + 1 + d2] - x[indx + 1])
                else:
                    dB2ii = d2 * (
                        B1[:, indx + 1] / (x[indx + 1 + d2] - x[indx + 1])
                        - B1[:, indx + 2] / (x[indx + 1 + d2 + 1] - x[indx + 2])
                    )
                Ydblprime[:, indx] = d3 * (dB2i / den1 - dB2ii / den2)

    Y = B3[:, : K + D]
    if nargout == 1:
        return Y

    Z_full = (
        np.eye(K + D)
        + np.diag(np.ones(K + D - 1), 1)
        + np.diag(np.ones(K + D - 1), -1)
        + np.diag(np.ones(K + D - 2), -2)
    )
    Z = Z_full[:, 1 : K + 1].T
    if nargout == 2:
        return Y, Z

    assert Yprime is not None
    Yp = Yprime[:, : K + D]
    if nargout == 3:
        return Y, Z, Yp

    assert Ydblprime is not None
    Y2p = Ydblprime[:, : K + D]
    if nargout == 4:
        return Y, Z, Yp, Y2p

    dm_orig = dm[:orig_len]
    Y_orig = Y[:orig_len, :]
    Yp_orig = Yp[:orig_len, :]
    Y2p_knots = Y2p[orig_len:, :]
    Y2p_orig = Y2p[:orig_len, :]
    Y3p = np.zeros_like(Y2p_orig)
    for col in range(K + D):
        for sub in range(K):
            slope = (Y2p_knots[sub + 1, col] - Y2p_knots[sub, col]) / (
                kv[sub + 1] - kv[sub]
            )
            if sub == 0:
                ind = ((kv[sub] <= dm_orig) & (dm_orig <= kv[sub + 1])).astype(np.float64)
            else:
                ind = ((kv[sub] < dm_orig) & (dm_orig <= kv[sub + 1])).astype(np.float64)
            Y3p[:, col] += slope * ind
    return Y_orig, Z, Yp_orig, Y2p_orig, Y3p


def bspline_2D(
    X: np.ndarray | float,
    min_x: float,
    max_x: float,
    Y: np.ndarray | float,
    min_y: float,
    max_y: float,
    degree_x: int,
    degree_y: int,
) -> np.ndarray:
    """2D cubic B-spline tensor-product basis matching `bspline_2D.m`."""
    x_arr = np.atleast_1d(np.asarray(X, dtype=np.float64)).reshape(-1)
    y_arr = np.atleast_1d(np.asarray(Y, dtype=np.float64)).reshape(-1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and Y must be column vectors of the same length")

    knotvec_x = np.linspace(min_x, max_x, degree_x + 1)
    knotvec_y = np.linspace(min_y, max_y, degree_y + 1)
    basis_x = BsplineBasis3(knotvec_x, x_arr, warn="off", nargout=1)
    basis_y = BsplineBasis3(knotvec_y, y_arr, warn="off", nargout=1)
    assert isinstance(basis_x, np.ndarray) and isinstance(basis_y, np.ndarray)

    # Column-major vec(basis_x(j,:)' * basis_y(j,:)) -> x varies fastest, y varies slowest
    n = x_arr.shape[0]
    return (basis_y[:, :, None] * basis_x[:, None, :]).reshape(
        n, (degree_x + 3) * (degree_y + 3)
    )
