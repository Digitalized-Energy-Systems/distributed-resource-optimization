"""Priority-cascaded sharing ADMM with an internal waterfall projection.

Each participant (a *coupling point*) holds one regulation knob
``r_i in [0, 1]`` over an ``H``-step horizon; its commitment in sector
``s`` is the fixed product ``x_i[s, k] = r_i[k] * cap_i[s]``, where
``cap_i[s]`` is the signed effective capacity in load convention
(positive consumes, negative produces). Sector ``s`` keeps the supply
``p_s = B_s - sum_i x_i[s]`` (``B`` the base supply), which serves its
demand tiers in priority order (:func:`waterfall_serve`).

Problem, per step (steps are independent):

.. math::

    \\operatorname{lexmax}_{r \\in [0,1]^N}
        \\Big(\\sum_s \\text{served}_{s,1}(p), \\dots,
              \\sum_s \\text{served}_{s,P}(p)\\Big)
    \\quad \\text{s.t.} \\quad p_s \\ge \\min(B_s, 0),

i.e. the priority-weighted served demand with strictly separated tier
weights: a CP cannot draw more from a sector than it holds, and a tier
is served as far as possible without lowering any higher tier (a
negative ``B_s`` is a deficit covered ahead of tier 1). Of the optimal
``r`` the one closest to full regulation ``r = 1`` (Euclidean) is
returned, so a CP is turned down only as far as priority requires.

Method: one sharing-ADMM round (Boyd et al. §7.3) for the deficit, one
per tier, then one tie-break round. Round ``tau`` solves the LP
``max sum_s sigma_s, sigma_s in [0, D_s,tau], sigma_s <= p_s - theta_s``
with ``theta`` the supply the higher tiers hold: per-CP projection onto
the segment ``{r cap_i : r in [0, 1]}``, closed-form prox of the
piecewise-linear per-sector aggregate cost, one scaled dual per sector.
Each round is convex, so it converges for any ``rho > 0``; rho is
rebalanced (Boyd §3.4.1) only in a round's first iterations, which keeps
that guarantee. One round per tier, not one weighted objective, because
tier weights ``1e4`` apart would need dual prices ``1e4`` apart in one
ADMM, which no single ``rho`` tracks.

The kernel :func:`solve_cp_priority_admm` is synchronous and
deterministic; :class:`WaterfallADMMCoordinator` gathers each
participant's :class:`CPSpec`, runs the kernel locally, and dispatches
the converged factor back — centralised update, distributed data
ownership, as in ``ADMMGenericCoordinator``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ...core import Coordinator, DistributedAlgorithm, OptimizationMessage
from ..types import CPAdmmResult, CPSpec, SectorDemand

if TYPE_CHECKING:
    from ....carrier.core import Carrier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tier_priority_weight(tier: int, *, priority_tiers: int = 4, base: float = 1.0e4) -> float:
    """Strictly-monotone weight: tier 1 -> ``base ** P``, tier P -> ``base``.

    With ``base = 1e4`` and ``P = 4`` this yields ``[1e16, 1e12, 1e8, 1e4]``
    — the four-orders-of-magnitude separation that makes tier-1 demand
    effectively strict against any tier-2 deficit.  Tests can pass a
    tame base (e.g. ``10``) for human-readable assertions.
    """
    if tier < 1:
        return 0.0
    return base ** max(0, priority_tiers - tier + 1)


def waterfall_serve(supply: np.ndarray, demand: np.ndarray) -> np.ndarray:
    """Per-``(sector, tier, step)`` priority-waterfall served amount.

    :param supply: Array of shape ``(n_sec, H)``.
    :param demand: Array of shape ``(n_sec, n_tier, H)`` with tiers
        sorted ascending (tier index 0 = highest priority).
    :returns: Served array with the same shape as *demand*.  For each
        ``(sector, step)`` the algorithm walks tiers in ascending order
        and assigns ``min(demand_cell, remaining_pool)`` until the pool
        is exhausted.
    """
    n_sec, n_tier, H = demand.shape
    served = np.zeros_like(demand)
    for s in range(n_sec):
        for k in range(H):
            remaining = max(float(supply[s, k]), 0.0)
            if remaining <= 0.0:
                continue
            for t in range(n_tier):
                dem = float(demand[s, t, k])
                if dem <= 0.0:
                    continue
                take = min(dem, remaining)
                served[s, t, k] = take
                remaining -= take
                if remaining <= 1e-12:
                    break
    return served


def marginal_priority(
    served: np.ndarray,
    demand: np.ndarray,
    priorities: np.ndarray,
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """Per-sector marginal priority value ``lambda[s, k]``.

    Equal to the priority weight of the highest-priority tier in sector
    ``s`` at step ``k`` that is not fully served.  Zero when every tier
    with positive demand is fully served, meaning the CPs face no
    priority pressure on that sector.

    *priorities* has length ``n_tier`` and is sorted in the same
    ascending order as the *demand* array's tier axis.
    """
    n_sec, n_tier, H = demand.shape
    lam = np.zeros((n_sec, H))
    for s in range(n_sec):
        for k in range(H):
            for t in range(n_tier):
                dem = float(demand[s, t, k])
                if dem > tol and served[s, t, k] < dem - tol:
                    lam[s, k] = float(priorities[t])
                    break
    return lam


# ---------------------------------------------------------------------------
# Pure-compute kernel
# ---------------------------------------------------------------------------


def solve_cp_priority_admm(
    cps: list[CPSpec],
    demands: list[SectorDemand],
    *,
    horizon: int = 1,
    rho: float = 1.0,
    max_iters: int = 2000,
    abs_tol: float = 1e-3,
    priority_tiers: int = 4,
    priority_weight_base: float = 1.0e4,
    r_damping: float = 0.3,
    record_history: bool = False,
) -> CPAdmmResult:
    """Solve the priority-cascaded sharing ADMM for a CP group.

    The kernel is fully synchronous and deterministic — given identical
    inputs every caller produces the same output.

    :param cps: Every coupling point in the cross-sector component that
        the coordination spans.
    :param demands: Per-sector demand profiles aggregated from the
        downstream load reporters.  Sectors absent from *demands* are
        treated as having zero demand and zero base supply.
    :param horizon: Number of horizon steps ``H``.  Must be ``>= 1``.
    :param rho: Initial ADMM penalty, on the data divided by its largest
        sector demand or base supply.
    :param max_iters: Iteration cap per round (see the module docstring).
    :param abs_tol: Convergence threshold on a round's primal and dual
        residuals (same normalisation as *rho*) and on the factor move
        ``max |r_new - r|``.
    :param priority_tiers: ``P`` in the strict-monotone weight schedule
        (see :func:`tier_priority_weight`); with *priority_weight_base*
        it only weights ``history["marginal_priority"]``, the solve
        serves tiers in strict order.
    :param priority_weight_base: Base of the strict-monotone weight.
    :param r_damping: Ignored; the damped step of the former kernel,
        kept for API compatibility.
    :param record_history: When ``True`` the returned result carries
        per-iteration dual residuals and factor moves and the final
        marginal-priority vector in :attr:`CPAdmmResult.history`.
    """
    H = int(horizon)
    if H < 1:
        raise ValueError("horizon must be >= 1")
    N = len(cps)
    if N == 0:
        return CPAdmmResult(
            factor_by_cp={},
            served_by_sector_tier={
                d.sector: {
                    t: np.asarray(a, dtype=float).copy() for t, a in d.demand_by_tier.items()
                }
                for d in demands
            },
            iterations=0,
            primal_residual=0.0,
            dual_residual=0.0,
            converged=True,
        )

    all_sectors = sorted(
        {s for c in cps for s in c.capacity_by_sector} | {d.sector for d in demands}
    )
    if not all_sectors:
        raise ValueError("no sectors found in CPs or demands")
    n_sec = len(all_sectors)
    sec_idx = {s: i for i, s in enumerate(all_sectors)}

    all_tiers = sorted({t for d in demands for t in d.demand_by_tier})
    if not all_tiers:
        return CPAdmmResult(
            factor_by_cp={c.cp_id: np.zeros(H) for c in cps},
            served_by_sector_tier={d.sector: {} for d in demands},
            iterations=0,
            primal_residual=0.0,
            dual_residual=0.0,
            converged=True,
        )
    n_tier = len(all_tiers)
    tier_idx = {t: i for i, t in enumerate(all_tiers)}

    cap = np.zeros((N, n_sec), dtype=float)
    for i, c in enumerate(cps):
        for s, c_val in c.capacity_by_sector.items():
            cap[i, sec_idx[s]] = float(c_val)

    D = np.zeros((n_sec, n_tier, H), dtype=float)
    base_supply = np.zeros((n_sec, H), dtype=float)
    for d in demands:
        s = sec_idx[d.sector]
        bs = np.asarray(d.base_supply, dtype=float)
        if bs.shape != (H,):
            raise ValueError(
                f"base_supply for sector {d.sector!r} must have shape ({H},), got {bs.shape}"
            )
        base_supply[s, :] = bs
        for tier, arr in d.demand_by_tier.items():
            if tier not in tier_idx:
                continue
            a = np.asarray(arr, dtype=float)
            if a.shape != (H,):
                raise ValueError(
                    f"demand_by_tier[{tier}] for sector {d.sector!r} must have "
                    f"shape ({H},), got {a.shape}"
                )
            D[s, tier_idx[tier], :] = a

    priorities = np.array(
        [
            tier_priority_weight(t, priority_tiers=priority_tiers, base=priority_weight_base)
            for t in all_tiers
        ],
        dtype=float,
    )

    scale = float(max(np.abs(base_supply).max(), D.sum(axis=1).max())) or 1.0
    c = cap / scale
    c_norm_sq = (c**2).sum(axis=1)
    active = c_norm_sq > 1e-12
    b = base_supply / scale
    # a negative base supply is a deficit, served ahead of tier 1; the tie-break round comes last
    rounds = [np.maximum(-b, 0.0), *(D[:, t, :] / scale for t in range(n_tier)), np.zeros_like(b)]
    b = np.maximum(b, 0.0)

    def supply(r: np.ndarray) -> np.ndarray:
        return b - np.einsum("is,ik->sk", c, r)

    r = np.zeros((N, H))
    z = np.zeros((n_sec, H))
    u = np.zeros((n_sec, H))
    rho_k = float(rho)
    theta = np.zeros_like(b)
    primal_res = dual_res = 0.0
    iterations = 0
    converged = True
    history_dual: list[float] = []
    history_r_change: list[float] = []

    for t, demand in enumerate(rounds):
        # tie-break: the local cost (pull / 2) (r - 1)^2 selects the optimal r closest to 1
        pull = 1.0 if t == len(rounds) - 1 else 0.0
        wall = b - theta
        for it in range(max_iters):
            iterations += 1
            x = r[:, None, :] * c[:, :, None]
            v = x - x.mean(axis=0) + z - u
            num = rho_k * np.einsum("is,isk->ik", c, v) + pull
            den = (rho_k * c_norm_sq + pull)[:, None]
            r_new = np.clip(np.divide(num, den, out=np.zeros_like(r), where=active[:, None]), 0, 1)
            r_change = float(np.abs(r_new - r).max())
            r = r_new

            x_bar = np.einsum("is,ik->sk", c, r) / N
            a = N * (x_bar + u)
            z_prev = z
            # prox of the round's aggregate cost -min(demand, wall - Z) on Z <= wall
            z = np.minimum(wall, np.minimum(a, np.maximum(wall - demand, a - N / rho_k))) / N
            u = u + x_bar - z

            primal_res = N * float(np.abs(x_bar - z).max())
            dual_res = rho_k * N * float(np.abs(z - z_prev).max())
            if record_history:
                history_dual.append(dual_res * scale)
                history_r_change.append(r_change)
            if max(primal_res, dual_res, r_change) < abs_tol:
                break
            # residual balancing (Boyd §3.4.1); finitely many changes keep the convergence proof
            if it < 100:
                if primal_res > 10.0 * dual_res and rho_k < 1e4 * rho:
                    rho_k *= 2.0
                    u /= 2.0
                elif dual_res > 10.0 * primal_res and rho_k > 1e-4 * rho:
                    rho_k /= 2.0
                    u *= 2.0
        else:
            converged = False
        # read off r, not the prox: r stays a feasible point of the next round's tighter wall
        theta = np.minimum(theta + demand, supply(r))

    served = waterfall_serve(base_supply - cap.T @ r, D)
    factor_by_cp = {spec.cp_id: r[i].copy() for i, spec in enumerate(cps)}
    served_by_sector_tier = {
        d.sector: {
            t: served[sec_idx[d.sector], tier_idx[t], :].copy() for t in all_tiers if t in tier_idx
        }
        for d in demands
    }

    history: dict[str, Any] = {}
    if record_history:
        history = {
            "dual_residuals": history_dual,
            "r_changes": history_r_change,
            "marginal_priority": marginal_priority(served, D, priorities),
        }

    return CPAdmmResult(
        factor_by_cp=factor_by_cp,
        served_by_sector_tier=served_by_sector_tier,
        iterations=iterations,
        primal_residual=primal_res * scale,
        dual_residual=dual_res * scale,
        converged=converged,
        history=history,
    )


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------


@dataclass
class WaterfallADMMStart(OptimizationMessage):
    """Start payload for :meth:`WaterfallADMMCoordinator.start_optimization`.

    :param demands: Per-sector demand profiles aggregated externally
        (the kernel does not query participants for demand).
    :param horizon: Horizon length ``H``.
    :param rho: ADMM penalty.
    :param max_iters: Iteration cap per round.
    :param abs_tol: Convergence tolerance.
    :param priority_tiers: ``P`` in the strict-monotone schedule.
    :param priority_weight_base: Base of the strict-monotone schedule.
    :param r_damping: Ignored, kept for API compatibility.
    :param record_history: Persist per-iteration diagnostics on the result.
    """

    demands: list[SectorDemand]
    horizon: int = 1
    rho: float = 1.0
    max_iters: int = 2000
    abs_tol: float = 1e-3
    priority_tiers: int = 4
    priority_weight_base: float = 1.0e4
    r_damping: float = 0.3
    record_history: bool = False


@dataclass
class WaterfallADMMSpecRequest(OptimizationMessage):
    """Coordinator -> participant: request its :class:`CPSpec`."""


@dataclass
class WaterfallADMMSpecReply(OptimizationMessage):
    """Participant -> coordinator: the participant's :class:`CPSpec`."""

    spec: CPSpec


@dataclass
class WaterfallADMMResult(OptimizationMessage):
    """Coordinator -> participant: the converged regulation factor,
    echoed back by the participant as acknowledgement.

    :param r: Length-``H`` regulation factor in ``[0, 1]`` for this CP.
    """

    r: np.ndarray


# ---------------------------------------------------------------------------
# Participant
# ---------------------------------------------------------------------------


class WaterfallADMMParticipant(DistributedAlgorithm):
    """Coupling-point participant in a waterfall-ADMM round.

    Passive by design (the kernel is centralised on the coordinator):
    replies with its :class:`CPSpec` on request and stores (and
    acknowledges) the converged factor in :attr:`r`. Encodes distributed
    data ownership — each CP knows its own capacities; the coordinator
    sees only what's published.

    :param spec: The participant's :class:`CPSpec`.
    """

    def __init__(self, spec: CPSpec) -> None:
        self.spec = spec
        self.r: np.ndarray = np.array([])

    async def on_exchange_message(
        self,
        carrier: "Carrier",
        message_data: Any,
        meta: Any,
    ) -> None:
        if isinstance(message_data, WaterfallADMMSpecRequest):
            carrier.reply_to_other(WaterfallADMMSpecReply(spec=self.spec), meta)
        elif isinstance(message_data, WaterfallADMMResult):
            self.r = np.asarray(message_data.r, dtype=float).copy()
            carrier.reply_to_other(message_data, meta)


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------


class WaterfallADMMCoordinator(Coordinator):
    """Coordinator that drives a waterfall-ADMM round.

    Each round:

    1. Request a :class:`CPSpec` from every registered participant in
       parallel and await all :class:`WaterfallADMMSpecReply` replies.
    2. Run :func:`solve_cp_priority_admm` locally on the gathered specs
       plus the demands carried in the start message.
    3. Dispatch the converged per-CP factor back to each participant
       via :class:`WaterfallADMMResult` and await every acknowledgement.

    :returns: The full :class:`CPAdmmResult`.
    """

    async def start_optimization(
        self,
        carrier: "Carrier",
        message_data: WaterfallADMMStart,
        meta: Any,
    ) -> CPAdmmResult:
        participant_addrs = carrier.others("coordinator")

        spec_futures = [
            carrier.send_awaitable(WaterfallADMMSpecRequest(), addr) for addr in participant_addrs
        ]
        spec_replies = await carrier.gather(*spec_futures)
        specs = [reply.spec for reply in spec_replies]

        result = solve_cp_priority_admm(
            cps=specs,
            demands=message_data.demands,
            horizon=message_data.horizon,
            rho=message_data.rho,
            max_iters=message_data.max_iters,
            abs_tol=message_data.abs_tol,
            priority_tiers=message_data.priority_tiers,
            priority_weight_base=message_data.priority_weight_base,
            r_damping=message_data.r_damping,
            record_history=message_data.record_history,
        )

        # a sent result can still be in flight; the run must not end before every CP holds its r
        await carrier.gather(
            *(
                carrier.send_awaitable(WaterfallADMMResult(r=result.factor_by_cp[spec.cp_id]), addr)
                for addr, spec in zip(participant_addrs, specs)
            )
        )

        return result


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def create_waterfall_admm_participant(
    cp_id: str,
    capacity_by_sector: dict[str, float],
) -> WaterfallADMMParticipant:
    """Create a :class:`WaterfallADMMParticipant` from raw CP parameters.

    :param cp_id: Stable identifier (must match the participant addressed
        in :attr:`CPAdmmResult.factor_by_cp`).
    :param capacity_by_sector: Per-sector signed effective capacity in
        load convention.
    """
    spec = CPSpec(
        cp_id=cp_id,
        capacity_by_sector=dict(capacity_by_sector),
    )
    return WaterfallADMMParticipant(spec=spec)


def create_waterfall_admm_coordinator() -> WaterfallADMMCoordinator:
    """Create a :class:`WaterfallADMMCoordinator`."""
    return WaterfallADMMCoordinator()


def create_waterfall_admm_start(
    demands: list[SectorDemand],
    *,
    horizon: int = 1,
    rho: float = 1.0,
    max_iters: int = 2000,
    abs_tol: float = 1e-3,
    priority_tiers: int = 4,
    priority_weight_base: float = 1.0e4,
    r_damping: float = 0.3,
    record_history: bool = False,
) -> WaterfallADMMStart:
    """Create a :class:`WaterfallADMMStart` message.

    All keyword arguments map directly onto :func:`solve_cp_priority_admm`.
    """
    return WaterfallADMMStart(
        demands=list(demands),
        horizon=horizon,
        rho=rho,
        max_iters=max_iters,
        abs_tol=abs_tol,
        priority_tiers=priority_tiers,
        priority_weight_base=priority_weight_base,
        r_damping=r_damping,
        record_history=record_history,
    )
