"""Waterfall ADMM smoke tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from distributed_resource_optimization import (
    SectorDemand,
    create_waterfall_admm_coordinator,
    create_waterfall_admm_participant,
    create_waterfall_admm_start,
    marginal_priority,
    solve_cp_priority_admm,
    start_coordinated_optimization,
    tier_priority_weight,
    waterfall_serve,
)
from distributed_resource_optimization.algorithm.admm.types import CPSpec


def test_tier_priority_weight_monotone():
    """Lower tier index -> strictly higher weight (priority)."""
    weights = [tier_priority_weight(t, priority_tiers=4, base=10.0) for t in (1, 2, 3, 4)]
    assert weights == [10**4, 10**3, 10**2, 10**1]
    assert all(weights[i] > weights[i + 1] for i in range(len(weights) - 1))


def test_waterfall_serve_priority_order():
    """Pool covers tier-1 fully, partially tier-2, drops tier-3."""
    supply = np.array([[10.0]])
    demand = np.array([[[4.0], [8.0], [5.0]]])
    served = waterfall_serve(supply, demand)
    assert served[0, 0, 0] == pytest.approx(4.0)
    assert served[0, 1, 0] == pytest.approx(6.0)
    assert served[0, 2, 0] == pytest.approx(0.0)


def test_marginal_priority_zero_when_satisfied():
    """No marginal pressure when all demand is met."""
    demand = np.array([[[1.0], [1.0]]])
    served = np.array([[[1.0], [1.0]]])
    priorities = np.array([10.0, 1.0])
    lam = marginal_priority(served, demand, priorities)
    assert lam[0, 0] == 0.0


def test_marginal_priority_picks_highest_unserved_tier():
    demand = np.array([[[1.0], [1.0]]])
    served = np.array([[[0.5], [0.0]]])
    priorities = np.array([10.0, 1.0])
    lam = marginal_priority(served, demand, priorities)
    assert lam[0, 0] == pytest.approx(10.0)


def test_solve_cp_priority_admm_no_demand_returns_zero_factor():
    cps = [CPSpec(cp_id="cp-1", capacity_by_sector={"electricity": 5.0})]
    demands = [
        SectorDemand(
            sector="electricity",
            demand_by_tier={},
            base_supply=np.array([0.0]),
        )
    ]
    result = solve_cp_priority_admm(cps, demands)
    assert result.converged is True
    assert result.factor_by_cp["cp-1"] == pytest.approx(np.zeros(1))


def test_solve_cp_priority_admm_p2h_serves_heat_deficit():
    """A P2H bridges an electricity surplus to a heat deficit.

    With 5 MW base electricity supply, 0 MW heat supply, and 4 MW
    tier-1 heat demand, the P2H (electricity input 5 MW, heat output
    via eta = 0.9 -> -4.5 MW heat) should activate fully to cover the
    heat deficit.
    """
    cps = [
        CPSpec(
            cp_id="p2h-1",
            capacity_by_sector={"electricity": 5.0, "heat": -4.5},
        )
    ]
    demands = [
        SectorDemand(
            sector="electricity",
            demand_by_tier={1: np.array([0.0])},
            base_supply=np.array([5.0]),
        ),
        SectorDemand(
            sector="heat",
            demand_by_tier={1: np.array([4.0])},
            base_supply=np.array([0.0]),
        ),
    ]
    result = solve_cp_priority_admm(
        cps,
        demands,
        rho=1.0,
        max_iters=500,
        abs_tol=1e-5,
        priority_weight_base=10.0,
        r_damping=0.5,
    )
    assert result.converged is True
    assert result.factor_by_cp["p2h-1"][0] > 0.85


def test_solve_cp_priority_admm_converges_with_heterogeneous_capacities():
    """No common commitment ``r_i * cap_i`` exists for producers of different size."""
    cps = [
        CPSpec(cp_id="small", capacity_by_sector={"power": -1.0}),
        CPSpec(cp_id="large", capacity_by_sector={"power": -10.0}),
    ]
    demands = [
        SectorDemand(
            sector="power",
            demand_by_tier={1: np.array([5.0])},
            base_supply=np.array([0.0]),
        )
    ]
    result = solve_cp_priority_admm(cps, demands)
    assert result.converged is True
    assert result.served_by_sector_tier["power"][1] == pytest.approx(np.array([5.0]))


def test_solve_cp_priority_admm_heterogeneous_cps_prefers_efficient():
    """Two CPs with shared elec input, different heat efficiencies.

    5 MW elec base supply, 4 MW tier-1 heat demand, 0 MW heat base.
    Both CPs draw 5 MW elec each, so ``r_eff + r_ineff <= 1``; covering
    the heat needs ``4.5 r_eff + 2.5 r_ineff >= 4``. Of these optima the
    one closest to ``r = 1`` is ``(0.75, 0.25)``.
    """
    cps = [
        CPSpec(cp_id="eff", capacity_by_sector={"electricity": 5.0, "heat": -4.5}),
        CPSpec(cp_id="ineff", capacity_by_sector={"electricity": 5.0, "heat": -2.5}),
    ]
    demands = [
        SectorDemand(
            sector="electricity",
            demand_by_tier={1: np.array([0.0])},
            base_supply=np.array([5.0]),
        ),
        SectorDemand(
            sector="heat",
            demand_by_tier={1: np.array([4.0])},
            base_supply=np.array([0.0]),
        ),
    ]
    result = solve_cp_priority_admm(
        cps,
        demands,
        max_iters=5000,
        abs_tol=1e-5,
        priority_weight_base=10.0,
        r_damping=0.1,
    )
    r_eff = result.factor_by_cp["eff"][0]
    r_ineff = result.factor_by_cp["ineff"][0]
    heat_from_cps = 4.5 * r_eff + 2.5 * r_ineff

    assert result.converged
    assert heat_from_cps >= 4.0 - 1e-3
    assert r_eff > r_ineff
    assert (r_eff, r_ineff) == pytest.approx((0.75, 0.25), abs=1e-3)


def test_solve_cp_priority_admm_converges_for_converter_between_competing_tiers():
    """A heat pump serves tier-1 heat from power that tier-2 power demand also wants.

    Optimum: just cover the heat, r = 2 / 4.5. The former damped supergradient step
    cycled around that kink without converging.
    """
    cps = [CPSpec(cp_id="hp", capacity_by_sector={"power": 5.0, "heat": -4.5})]
    demands = [
        SectorDemand("power", {2: np.array([3.0])}, np.array([5.0])),
        SectorDemand("heat", {1: np.array([2.0])}, np.array([0.0])),
    ]
    result = solve_cp_priority_admm(cps, demands)
    assert result.converged
    assert result.factor_by_cp["hp"][0] == pytest.approx(2.0 / 4.5, abs=1e-3)


def _served_per_tier_reference(cap: np.ndarray, base: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Exact per-tier served totals: one LP per tier, higher tiers held (no over-draw)."""
    N, S = cap.shape
    theta = np.zeros(S)
    totals = []
    for t in range(D.shape[1]):
        res = linprog(
            np.r_[np.zeros(N), -np.ones(S)],
            A_ub=np.hstack([cap.T, np.eye(S)]),
            b_ub=base - theta,
            bounds=[(0, 1)] * N + [(0, d) for d in D[:, t]],
        )
        totals.append(-res.fun)
        theta = theta + res.x[N:]
    return np.array(totals)


def test_solve_cp_priority_admm_matches_lp_reference_on_random_converter_mixes():
    rng = np.random.default_rng(7)
    sectors, tiers = ["power", "heat", "gas"], [1, 2, 3, 4]
    for _ in range(40):
        demands = [
            SectorDemand(
                s,
                {t: rng.uniform(0.5, 6.0, 1) for t in tiers if rng.random() < 0.5},
                rng.uniform(0.0, 8.0, 1) if rng.random() < 0.6 else np.zeros(1),
            )
            for s in sectors
        ]
        cps = []
        for i in range(int(rng.integers(1, 6))):
            s_in, s_out = rng.choice(sectors, 2, replace=False)
            size = float(rng.uniform(1.0, 6.0))
            if rng.random() < 0.3:
                cps.append(CPSpec(f"cp{i}", {s_out: -size}))
            else:
                cps.append(CPSpec(f"cp{i}", {s_in: size, s_out: -size * rng.uniform(0.3, 3.5)}))

        result = solve_cp_priority_admm(cps, demands)

        cap = np.array([[c.capacity_by_sector.get(s, 0.0) for s in sectors] for c in cps])
        base = np.array([d.base_supply[0] for d in demands])
        D = np.array([[d.demand_by_tier.get(t, [0.0])[0] for t in tiers] for d in demands])
        r = np.array([result.factor_by_cp[c.cp_id][0] for c in cps])
        served = np.array(
            [[result.served_by_sector_tier[s].get(t, [0.0])[0] for t in tiers] for s in sectors]
        )
        scale = max(base.max(), D.sum(axis=1).max())
        assert result.converged
        assert (base - cap.T @ r).min() >= -1e-2 * scale
        assert served.sum(axis=0) == pytest.approx(
            _served_per_tier_reference(cap, base, D), abs=1e-2 * scale
        )


@pytest.mark.asyncio
async def test_waterfall_admm_coordinator_dispatches_factor_to_participant():
    """End-to-end: coordinator collects spec, runs kernel, returns factor."""
    participant = create_waterfall_admm_participant(
        cp_id="cp-1",
        capacity_by_sector={"electricity": 5.0, "heat": -4.5},
    )
    coordinator = create_waterfall_admm_coordinator()
    start = create_waterfall_admm_start(
        demands=[
            SectorDemand(
                sector="electricity",
                demand_by_tier={1: np.array([0.0])},
                base_supply=np.array([5.0]),
            ),
            SectorDemand(
                sector="heat",
                demand_by_tier={1: np.array([4.0])},
                base_supply=np.array([0.0]),
            ),
        ],
        rho=1.0,
        max_iters=500,
        abs_tol=1e-5,
        priority_weight_base=10.0,
        r_damping=0.5,
    )

    await start_coordinated_optimization([participant], coordinator, start)

    assert participant.r.shape == (1,)
    assert participant.r[0] > 0.85


@pytest.mark.asyncio
async def test_waterfall_admm_participant_holds_factor_when_run_ends_under_delay():
    """Under message delay the factor is still in flight when the coordinator has sent it."""
    pytest.importorskip("mango")
    from mango import (
        DISCRETE_EVENT,
        SimpleCommunicationSimulation,
        agent_composed_of,
        create_topology,
        run_with_simulation,
        step_simulation,
    )

    from distributed_resource_optimization.carrier.mango_carrier import (
        CoordinatorRole,
        DistributedOptimizationRole,
        StartCoordinatedDistributedOptimization,
    )

    participant = create_waterfall_admm_participant("cp-1", {"heat": -4.5})
    coordinator_role = CoordinatorRole(create_waterfall_admm_coordinator())
    coord_agent = agent_composed_of(coordinator_role)
    part_agent = agent_composed_of(DistributedOptimizationRole(participant))
    start = create_waterfall_admm_start(
        [SectorDemand("heat", {1: np.array([4.0])}, np.array([0.0]))]
    )
    comm = SimpleCommunicationSimulation(default_delay_s=1.0)

    async with run_with_simulation(coord_agent, part_agent, communication_sim=comm) as world:
        with create_topology() as topo:
            topo.add_edge(topo.add_node(coord_agent), topo.add_node(part_agent))
        await world.send_message(
            StartCoordinatedDistributedOptimization(start),
            receiver_addr=coord_agent.addr,
            sender_id=None,
        )
        for _ in range(100):
            if coordinator_role.done:
                break
            await step_simulation(world, step_size_s=DISCRETE_EVENT)
        else:
            raise AssertionError("coordinator did not finish within the step budget")

        assert participant.r.shape == (1,)
