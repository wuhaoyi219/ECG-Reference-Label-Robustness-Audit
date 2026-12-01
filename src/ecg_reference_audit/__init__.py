"""Finite-cohort sensitivity of paired average precision to reference additions."""

from .api import audit
from .exact import exact_ap, exact_gap_bounds, exhaustive_check

__all__ = ["audit", "exact_ap", "exact_gap_bounds", "exhaustive_check"]
__version__ = "1.0.0rc1"
