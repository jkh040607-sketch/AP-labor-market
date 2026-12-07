"""Smolyak sparse-grid numerical integration nodes and weights.

Faithful port of `nwspgr.m` ((c) 2007 Florian Heiss, Viktor Winschel).
"""

from __future__ import annotations

import math
from typing import Callable
import numpy as np


def _gqn(level: int) -> tuple[np.ndarray, np.ndarray]:
    """1D Gauss-Hermite (standard normal weight) positive-orthant nodes & weights."""
    table: dict[int, tuple[list[float], list[float]]] = {
        1: ([0.0], [1.0]),
        2: ([1.0000000000000002e+00], [5.0000000000000000e-01]),
        3: (
            [0.0, 1.7320508075688772e+00],
            [6.6666666666666663e-01, 1.6666666666666674e-01],
        ),
        4: (
            [7.4196378430272591e-01, 2.3344142183389773e+00],
            [4.5412414523193145e-01, 4.5875854768068498e-02],
        ),
        5: (
            [0.0, 1.3556261799742659e+00, 2.8569700138728056e+00],
            [5.3333333333333344e-01, 2.2207592200561263e-01, 1.1257411327720691e-02],
        ),
        6: (
            [6.1670659019259422e-01, 1.8891758777537109e+00, 3.3242574335521193e+00],
            [4.0882846955602919e-01, 8.8615746041914523e-02, 2.5557844020562431e-03],
        ),
        7: (
            [0.0, 1.1544053947399682e+00, 2.3667594107345415e+00, 3.7504397177257425e+00],
            [
                4.5714285714285757e-01,
                2.4012317860501250e-01,
                3.0757123967586491e-02,
                5.4826885597221875e-04,
            ],
        ),
        8: (
            [
                5.3907981135137517e-01,
                1.6365190424351082e+00,
                2.8024858612875416e+00,
                4.1445471861258945e+00,
            ],
            [
                3.7301225767907736e-01,
                1.1723990766175897e-01,
                9.6352201207882630e-03,
                1.1261453837536784e-04,
            ],
        ),
        9: (
            [
                0.0,
                1.0232556637891326e+00,
                2.0768479786778302e+00,
                3.2054290028564703e+00,
                4.5127458633997826e+00,
            ],
            [
                4.0634920634920685e-01,
                2.4409750289493909e-01,
                4.9916406765217969e-02,
                2.7891413212317675e-03,
                2.2345844007746563e-05,
            ],
        ),
        10: (
            [
                4.8493570751549764e-01,
                1.4659890943911582e+00,
                2.4843258416389546e+00,
                3.5818234835519269e+00,
                4.8594628283323127e+00,
            ],
            [
                3.4464233493201940e-01,
                1.3548370298026730e-01,
                1.9111580500770317e-02,
                7.5807093431221972e-04,
                4.3106526307183106e-06,
            ],
        ),
    }
    if level in table:
        n_list, w_list = table[level]
        return np.array(n_list, dtype=np.float64), np.array(w_list, dtype=np.float64)
    # Fallback for higher levels > 10 via probabilists' Gauss-Hermite (2*level - 1 points)
    m = 2 * level - 1
    pts, wts = np.polynomial.hermite_e.hermegauss(m)
    wts = wts / math.sqrt(2.0 * math.pi)
    mid = m // 2
    pts_pos = np.where(np.abs(pts[mid:]) < 1e-15, 0.0, pts[mid:])
    return pts_pos.astype(np.float64), wts[mid:].astype(np.float64)


def _gqu(level: int) -> tuple[np.ndarray, np.ndarray]:
    """1D Gauss-Legendre on [0, 1] positive-half ([0.5, 1]) nodes & weights."""
    table: dict[int, tuple[list[float], list[float]]] = {
        1: ([5.0000000000000000e-01], [1.0000000000000000e+00]),
        2: ([7.8867513459481287e-01], [5.0000000000000000e-01]),
        3: (
            [5.0000000000000000e-01, 8.8729833462074170e-01],
            [4.4444444444444570e-01, 2.7777777777777712e-01],
        ),
        4: (
            [6.6999052179242813e-01, 9.3056815579702623e-01],
            [3.2607257743127516e-01, 1.7392742256872484e-01],
        ),
        5: (
            [5.0000000000000000e-01, 7.6923465505284150e-01, 9.5308992296933193e-01],
            [2.8444444444444655e-01, 2.3931433524968501e-01, 1.1846344252809174e-01],
        ),
    }
    if level in table:
        n_list, w_list = table[level]
        return np.array(n_list, dtype=np.float64), np.array(w_list, dtype=np.float64)
    m = 2 * level - 1
    pts, wts = np.polynomial.legendre.leggauss(m)
    pts01 = 0.5 * (pts + 1.0)
    wts01 = 0.5 * wts
    mid = m // 2
    pts_pos = np.where(np.abs(pts01[mid:] - 0.5) < 1e-15, 0.5, pts01[mid:])
    return pts_pos.astype(np.float64), wts01[mid:].astype(np.float64)


def _kpn(level: int) -> tuple[np.ndarray, np.ndarray]:
    """1D Kronrod-Patterson nested Gaussian rule (levels 1..8)."""
    table: dict[int, tuple[list[float], list[float]]] = {
        1: ([0.0], [1.0]),
        2: ([0.0, 1.7320508075688772e+00], [6.6666666666666663e-01, 1.6666666666666666e-01]),
        3: ([0.0, 1.7320508075688772e+00], [6.6666666666666674e-01, 1.6666666666666666e-01]),
        4: (
            [0.0, 7.4109534999454085e-01, 1.7320508075688772e+00, 4.1849560176727323e+00],
            [
                4.5874486825749189e-01,
                1.3137860698313561e-01,
                1.3855327472974924e-01,
                6.9568415836913987e-04,
            ],
        ),
        5: (
            [
                0.0,
                7.4109534999454085e-01,
                1.7320508075688772e+00,
                2.8612795760570582e+00,
                4.1849560176727323e+00,
            ],
            [
                2.5396825396825407e-01,
                2.7007432957793776e-01,
                9.4850948509485125e-02,
                7.9963254708935293e-03,
                9.4269457556517470e-05,
            ],
        ),
    }
    if level not in table:
        raise ValueError(f"KPN level {level} not tabulated")
    n_list, w_list = table[level]
    return np.array(n_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def _kpu(level: int) -> tuple[np.ndarray, np.ndarray]:
    """1D Kronrod-Patterson nested uniform [0, 1] rule (levels 1..6)."""
    table: dict[int, tuple[list[float], list[float]]] = {
        1: ([5.0e-01], [1.0]),
        2: ([5.0e-01, 8.8729829999999998e-01], [4.4444440000000002e-01, 2.7777780000000002e-01]),
        3: ([5.0e-01, 8.8729829999999998e-01], [4.4444440000000002e-01, 2.7777780000000002e-01]),
        4: (
            [5.0e-01, 7.1712189999999998e-01, 8.8729829999999998e-01, 9.8024560000000005e-01],
            [
                2.2545832254583223e-01,
                2.0069872006987199e-01,
                1.3424401342440134e-01,
                5.2328105232810521e-02,
            ],
        ),
        5: (
            [5.0e-01, 7.1712189999999998e-01, 8.8729829999999998e-01, 9.8024560000000005e-01],
            [
                2.2545832254583223e-01,
                2.0069872006987199e-01,
                1.3424401342440134e-01,
                5.2328105232810521e-02,
            ],
        ),
    }
    if level not in table:
        raise ValueError(f"KPU level {level} not tabulated")
    n_list, w_list = table[level]
    return np.array(n_list, dtype=np.float64), np.array(w_list, dtype=np.float64)


def _spgr_get_seq(d: int, norm: int) -> np.ndarray:
    """Port of `SpGrGetSeq(d, norm)`: all integer row vectors of length `d` >= 1 summing to `norm`."""
    seq = np.zeros(d, dtype=np.int64)
    a = norm - d
    seq[0] = a
    rows = [seq.copy()]
    c = 0  # 0-based index corresponding to MATLAB c=1
    while seq[d - 1] < a:
        if c == d - 1:
            for i in range(c - 1, -1, -1):
                c = i
                if seq[i] != 0:
                    break
        seq[c] -= 1
        c += 1
        seq[c] = a - int(np.sum(seq[:c]))
        if c < d - 1:
            seq[c + 1 :] = 0
        rows.append(seq.copy())
    return np.vstack(rows) + 1  # 1-based levels 1..k


def _spgr_kron_prod(
    n1d_list: list[np.ndarray], w1d_list: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Port of `SpGrKronProd(n1D, w1D)`."""
    nodes = n1d_list[0].reshape(-1, 1)
    weights = w1d_list[0].reshape(-1)
    for j in range(1, len(n1d_list)):
        newnodes = n1d_list[j].reshape(-1, 1)
        left = np.kron(nodes, np.ones((newnodes.shape[0], 1), dtype=np.float64))
        right = np.kron(np.ones((nodes.shape[0], 1), dtype=np.float64), newnodes)
        nodes = np.hstack([left, right])
        weights = np.kron(weights, w1d_list[j].reshape(-1))
    return nodes, weights


def _sortrows_and_merge(
    nodes: np.ndarray, weights: np.ndarray, merge_equal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Lexicographical row sort (`sortrows` in MATLAB) with optional equal-row merging."""
    if nodes.shape[0] == 0:
        return nodes, weights
    # np.lexsort uses last key as primary, so reverse columns
    order = np.lexsort(nodes.T[::-1])
    nodes = nodes[order]
    weights = weights[order].copy()
    if not merge_equal:
        return nodes, weights

    keep = [0]
    lastkeep = 0
    for j in range(1, nodes.shape[0]):
        if np.array_equal(nodes[j], nodes[j - 1]):
            weights[lastkeep] += weights[j]
        else:
            lastkeep = j
            keep.append(j)
    keep_idx = np.array(keep, dtype=np.int64)
    return nodes[keep_idx], weights[keep_idx]


def nwspgr(
    rule_type: str | Callable[[int], tuple[np.ndarray, np.ndarray]],
    dim: int,
    k: int,
    sym: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Smolyak sparse-grid quadrature nodes `(N, dim)` and weights `(N,)`."""
    builtin_map: dict[str, Callable[[int], tuple[np.ndarray, np.ndarray]]] = {
        "GQN": _gqn,
        "GQU": _gqu,
        "KPN": _kpn,
        "KPU": _kpu,
    }
    builtinfct = isinstance(rule_type, str) and rule_type in builtin_map
    if sym is None:
        sym_flag = True if builtinfct else False
    else:
        sym_flag = bool(sym)

    rule_fn = builtin_map[rule_type] if builtinfct else rule_type  # type: ignore[index]
    if not callable(rule_fn):
        raise ValueError(f"Unknown quadrature rule: {rule_type}")

    n1d: list[np.ndarray] = []
    w1d: list[np.ndarray] = []
    r1d = np.zeros(k, dtype=np.int64)
    for level in range(1, k + 1):
        n, w = rule_fn(level)
        n = np.asarray(n, dtype=np.float64).reshape(-1)
        w = np.asarray(w, dtype=np.float64).reshape(-1)
        if not builtinfct and sym_flag:
            numnew = n.shape[0]
            order = np.argsort(n, kind="mergesort")
            n = n[order]
            w = w[order]
            n = n[numnew // 2 :]
            w = w[numnew // 2 :]
        r1d[level - 1] = w.shape[0]
        n1d.append(n)
        w1d.append(w)

    minq = max(0, k - dim)
    maxq = k - 1
    nodes = np.empty((0, dim), dtype=np.float64)
    weights = np.empty((0,), dtype=np.float64)

    for q in range(minq, maxq + 1):
        bq = ((-1) ** (maxq - q)) * math.comb(dim - 1, dim + q - k)
        seqs = _spgr_get_seq(dim, dim + q)  # 1-based levels
        rq = np.prod(r1d[seqs - 1], axis=1)
        srq = int(np.sum(rq))

        new_nodes_block = np.zeros((srq, dim), dtype=np.float64)
        new_weights_block = np.zeros((srq,), dtype=np.float64)
        offset = 0
        for j in range(seqs.shape[0]):
            midx = seqs[j] - 1  # 0-based
            newn, neww = _spgr_kron_prod(
                [n1d[idx] for idx in midx], [w1d[idx] for idx in midx]
            )
            cnt = int(rq[j])
            new_nodes_block[offset : offset + cnt, :] = newn
            new_weights_block[offset : offset + cnt] = bq * neww
            offset += cnt

        nodes = np.vstack([nodes, new_nodes_block])
        weights = np.concatenate([weights, new_weights_block])
        nodes, weights = _sortrows_and_merge(nodes, weights, merge_equal=True)

    if sym_flag:
        m = float(n1d[0][0])
        for j in range(dim):
            mask = nodes[:, j] != m
            if np.any(mask):
                mirrored = nodes[mask].copy()
                mirrored[:, j] = 2.0 * m - mirrored[:, j]
                nodes = np.vstack([nodes, mirrored])
                weights = np.concatenate([weights, weights[mask]])
        nodes, weights = _sortrows_and_merge(nodes, weights, merge_equal=False)

    weights = weights / np.sum(weights)
    return nodes, weights
