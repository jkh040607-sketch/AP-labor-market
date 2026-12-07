from pathlib import Path
from typing import Iterable, Sequence, Any
import math


def _cell_to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val)


def texify(filename: str | Path, results_table: Sequence[Sequence[Any]]) -> Path:
    """Port of toolbox/texify.m: writes a 2D cell array / list of rows as LaTeX tabular rows."""
    path = Path(filename)
    if path.suffix != ".tex":
        path = path.with_suffix(".tex")
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for row in results_table:
        joined = " & ".join(_cell_to_str(cell) for cell in row) + r" \\"
        lines.append(joined)

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
    return path


def csvwrite_with_headers(
    filename: str | Path,
    data: Sequence[Sequence[Any]],
    headers: Iterable[str],
    fmt: str | None = "%.6f",
) -> Path:
    """Port of toolbox/csvwrite_with_headers.m."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    header_line = ",".join(str(h) for h in headers)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header_line + "\n")
        for row in data:
            vals = []
            for v in row:
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    vals.append("NaN")
                elif fmt is not None and isinstance(v, (int, float)):
                    vals.append(fmt % v)
                else:
                    vals.append(f"{v:.10g}" if isinstance(v, float) else str(v))
            f.write(",".join(vals) + "\n")
    return path
