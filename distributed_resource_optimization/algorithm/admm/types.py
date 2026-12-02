"""Shared data contracts for the priority-cascade ADMM variants.

These dataclasses are consumed by both the waterfall variant
(:mod:`..waterfall.core`) and the lexicographic variants
(:mod:`..lexicographic`).  They live here, one level above either
variant, so neither has to import the other.
"""

# 2026-12-02 D-348: generic wording (sectors, quantities), no energy terms; kept as library code (D-347)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CPSpec:
    """Per-CP specification consumed by :func:`..waterfall.core.solve_cp_priority_admm`.

    :param cp_id: Stable identifier for the coupling point.
    :param capacity_by_sector: Per-sector signed effective capacity (load
        convention).  A converter with 10 units of input from sector ``"a"``
        and efficiency 0.95 into sector ``"b"`` is described as
        ``{"a": 10.0, "b": -9.5}``.  One with 10 units of input from ``"a"``
        and outputs of 3.5 into ``"b"`` and 4.5 into ``"c"`` is
        ``{"a": 10.0, "b": -3.5, "c": -4.5}``.
    """

    cp_id: str
    capacity_by_sector: dict[str, float]


@dataclass(frozen=True)
class SectorDemand:
    """Per-sector demand profile over the horizon.

    :param sector: Sector identifier (e.g. ``"a"``).
    :param demand_by_tier: ``tier -> length-H array`` of the quantity per priority
        tier (lower tier index = higher priority).
    :param base_supply: Length-H array of the quantity available to this sector
        before any CP contribution (load convention: positive = supply
        from base sources).
    """

    sector: str
    demand_by_tier: dict[int, np.ndarray]
    base_supply: np.ndarray


@dataclass(frozen=True)
class CPAdmmResult:
    """Output of :func:`..waterfall.core.solve_cp_priority_admm`.

    :param factor_by_cp: ``cp_id -> length-H regulation factor in [0, 1]``.
    :param served_by_sector_tier: ``sector -> tier -> length-H served quantity``.
    :param iterations: Number of ADMM iterations executed, summed over the tier rounds.
    :param primal_residual: Final primal residual of the last tier round.
    :param dual_residual: Final dual residual of the last tier round.
    :param converged: ``True`` if every tier round got its residuals and factor move
        below ``abs_tol`` within ``max_iters`` iterations.
    :param history: Optional per-iteration diagnostics when the kernel
        was invoked with ``record_history=True``.
    """

    factor_by_cp: dict[str, np.ndarray]
    served_by_sector_tier: dict[str, dict[int, np.ndarray]]
    iterations: int
    primal_residual: float
    dual_residual: float
    converged: bool
    history: dict[str, Any] = field(default_factory=dict)
