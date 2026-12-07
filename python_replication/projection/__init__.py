"""Heterogeneous-agent incomplete-markets projection solution & simulation package.

Pure-Python replication of `projection_solution/` from:
Lawrence D. W. Schmidt (2025, JFE), "Climbing and Falling Off the Ladder:
Asset Pricing Implications of Labor Market Event Risk".
"""

from .nwspgr import nwspgr
from .basis import vec, cheb_poly_2D, BsplineBasis3, bspline_2D
from .setup_grid import setup_grid
from .solver import solve_for_valuation_ratios
from .summary_plots import summary_plots
from .simulation import run_simulation

__all__ = [
    "nwspgr",
    "vec",
    "cheb_poly_2D",
    "BsplineBasis3",
    "bspline_2D",
    "setup_grid",
    "solve_for_valuation_ratios",
    "summary_plots",
    "run_simulation",
]
