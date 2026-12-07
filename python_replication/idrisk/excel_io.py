"""Excel I/O and MATLAB-compatible numeric formatting utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.utils.cell import range_boundaries


def matlab_round(x: Any, ndigits: int = 0) -> Any:
    """MATLAB-style round half away from zero."""
    factor = 10.0 ** ndigits
    arr = np.asarray(x, dtype=float)
    rounded = np.sign(arr) * np.floor(np.abs(arr) * factor + 0.5) / factor
    if np.ndim(x) == 0:
        val = float(rounded)
        return int(val) if ndigits == 0 else val
    return rounded.astype(int) if ndigits == 0 else rounded


def matlab_num2str(val: float, fmt: str | None = None) -> str:
    """Mimics MATLAB num2str(scalar) or num2str(scalar, fmt) (strips leading spaces)."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if fmt is not None:
        # Use half-away-from-zero nudging for exact border cases if needed,
        # though standard C printf formatting + strip matches MATLAB num2str(x, fmt).
        s = (fmt % float(val)).strip()
        if s == "-0.0":
            s = "0.0"
        elif s == "-0.00":
            s = "0.00"
        elif s == "-0.000":
            s = "0.000"
        elif s == "-0":
            s = "0"
        return s
    fval = float(val)
    if fval == 0.0:
        return "0"
    if fval.is_integer():
        return str(int(fval))
    if abs(fval) < 1.0:
        return f"{fval:.5g}"
    return f"{fval:.4f}".rstrip("0").rstrip(".")


def read_excel_table(path: str | Path, sheet_name: str) -> dict[str, np.ndarray]:
    """Mimics MATLAB readtable(path, 'Sheet', sheet_name) using openpyxl directly.

    Skips any completely empty leading rows before the header row, trims trailing empty rows,
    and returns a dict mapping column variable names to 1D float64 numpy arrays (or object arrays if non-numeric).
    """
    wb = openpyxl.load_workbook(Path(path), data_only=True, read_only=True)
    try:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    # Drop leading completely empty rows
    while rows and all(v is None or (isinstance(v, str) and v.strip() == "") for v in rows[0]):
        rows.pop(0)
    # Drop sparse banner/group-title rows above the actual variable-name header row
    while (
        len(rows) >= 2
        and any(isinstance(v, str) and v.strip() != "" for v in rows[1])
        and all(v is None or isinstance(v, str) for v in rows[1])
    ):
        rows.pop(0)
    # Drop trailing completely empty rows
    while rows and all(v is None or (isinstance(v, str) and v.strip() == "") for v in rows[-1]):
        rows.pop()

    if not rows:
        return {}

    raw_headers = rows[0]
    # Keep columns that have a non-empty header
    valid_cols = [
        idx
        for idx, h in enumerate(raw_headers)
        if h is not None and str(h).strip() != ""
    ]
    headers = [str(raw_headers[idx]).strip() for idx in valid_cols]
    data_rows = rows[1:]

    out: dict[str, np.ndarray] = {}
    for col_pos, name in zip(valid_cols, headers):
        col_vals = [r[col_pos] if col_pos < len(r) else None for r in data_rows]
        num_vals = []
        is_numeric = True
        for v in col_vals:
            if v is None or (isinstance(v, str) and v.strip() in ("", "NaN", "nan", ".")):
                num_vals.append(np.nan)
            elif isinstance(v, (int, float)):
                num_vals.append(float(v))
            else:
                try:
                    num_vals.append(float(v))
                except (TypeError, ValueError):
                    is_numeric = False
                    break
        if is_numeric:
            out[name] = np.array(num_vals, dtype=np.float64)
        else:
            out[name] = np.array(col_vals, dtype=object)
    return out


def read_excel_range_cells(
    path: str | Path,
    sheet_name: str,
    cell_range: str,
) -> list[list[Any]]:
    """Mimics MATLAB readcell(path, 'Sheet', sheet_name, 'Range', cell_range)."""
    min_col, min_row, max_col, max_row = range_boundaries(cell_range)
    wb = openpyxl.load_workbook(Path(path), data_only=True, read_only=True)
    try:
        ws = wb[sheet_name]
        grid: list[list[Any]] = []
        for row in ws.iter_rows(
            min_row=min_row,
            max_row=max_row,
            min_col=min_col,
            max_col=max_col,
            values_only=True,
        ):
            grid.append(list(row))
    finally:
        wb.close()
    return grid


def read_excel_range_numeric(
    path: str | Path,
    sheet_name: str,
    cell_range: str,
) -> np.ndarray:
    """Mimics MATLAB xlsread(path, sheet_name, cell_range) returning a float64 2D or 1D array."""
    grid = read_excel_range_cells(path, sheet_name, cell_range)
    arr = np.full((len(grid), len(grid[0]) if grid else 0), np.nan, dtype=np.float64)
    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            if val is not None and not (isinstance(val, str) and val.strip() == ""):
                arr[i, j] = float(val)
    return arr
