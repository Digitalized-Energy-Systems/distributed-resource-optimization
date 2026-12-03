"""FDGDM (Bai et al. 2022) in a mango world: the paper's case 1 (eq. 25), the kept sum (eq. 10)
and what eq. (16) does to it, peers reached through a relay, loss."""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("mango")

from mango import (  # noqa: E402
    DISCRETE_EVENT,
    SimpleCommunicationSimulation,
    agent_composed_of,
    create_world,
    graph_topology,
)
from mango.express.topology import AGENT_NODE_KEY  # noqa: E402
from mango.simulation.communication import PackageResult  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from distributed_resource_optimization import (  # noqa: E402
    FDGDMActor,
    FDGDMAlgorithm,
    FDGDMCoordinator,
    FDGDMMessage,
)
from distributed_resource_optimization.carrier.mango_carrier import (  # noqa: E402
    CoordinatorRole,
    DistributedOptimizationRole,
    StartCoordinatedDistributedOptimization,
    next_hops,
)

X_MAX = 45.0  # eq. (25): 0 ≤ x_i ≤ 45


class Unit(FDGDMActor):
    """Eq. (25): a x² + b x + c on [0, 45]; the start comes from the coordinator."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def start(self, data):
        return data

    def gradient(self, x):
        return 2 * self.a * x + self.b

    def project(self, x):
        return np.clip(x, 0.0, X_MAX)  # eq. (16)


class _Lose(SimpleCommunicationSimulation):
    """Loses a share of the FDGDM packets only."""

    def __init__(self, loss):
        super().__init__(default_delay_s=0.01, loss_percent=loss, rng=random.Random(0))

    def calculate_communication(self, current_time, messages):
        result = super().calculate_communication(current_time, messages)
        result.package_results[:] = [
            r if isinstance(m.content[0], FDGDMMessage) else PackageResult(True, r.delay_s)
            for m, r in zip(messages, result.package_results)
        ]
        return result


def case1(n, seed):
    """Eq. (25)'s random coefficients a ~ U[0.045, 0.057], b ~ U[4.95, 6.75]; demand 100n/3."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.045, 0.057, n), rng.uniform(4.95, 6.75, n), 100 * n / 3


def optimum(a, b, total):
    lam = brentq(lambda lam: np.clip((lam - b) / (2 * a), 0, X_MAX).sum() - total, 0, 100)
    return np.clip((lam - b) / (2 * a), 0, X_MAX)


async def run(edges, actors, split, eps=0.01, max_iter=5000, peers=None, loss=0.0, timeout=None):
    """Participants p<j> on *edges* (+ the coordinator as a leaf on p0); *peers*: aid → aids."""
    graph = nx.Graph(edges)
    graph.add_edge("p0", "c")
    routes = next_hops(graph)
    world = create_world(start_time=0.0, communication_sim=_Lose(loss))
    finished, algos, agents = {}, {}, {}
    for aid in actors:  # register first: the peers' addresses are needed below
        agents[aid] = world.register(agent_composed_of(), suggested_aid=aid)
    for aid, actor in actors.items():
        algos[aid] = FDGDMAlgorithm(
            lambda alg, carrier, aid=aid: finished.setdefault(aid, alg.k),
            actor,
            curvature=2 * actor.a if hasattr(actor, "a") else 1.0,
            eps=eps,
            max_iter=max_iter,
            peers=None if peers is None else [agents[p].addr for p in peers[aid]],
            round_timeout=timeout,
        )
        agents[aid].add_role(DistributedOptimizationRole(algos[aid], routes=routes[aid]))
    coordinator = FDGDMCoordinator(
        [a.addr for a in agents.values()], split, settle_s=0.1, start_latency=0.03
    )
    agents["c"] = world.register(
        agent_composed_of(CoordinatorRole(coordinator, routes=routes["c"])), suggested_aid="c"
    )
    topo = graph_topology(graph)
    for aid, agent in agents.items():
        topo.graph.nodes[aid][AGENT_NODE_KEY].add(agent)
    topo.inject()
    async with world:
        agents["c"].handle_message(StartCoordinatedDistributedOptimization(None), {})
        while await world.step(DISCRETE_EVENT) is not None:
            pass
    return coordinator, algos, finished


def ring(n):
    return [(f"p{j}", f"p{(j + 1) % n}") for j in range(n)]


def equal_split(shares):
    return {p: np.array([100 / 3]) for p in shares}  # §4.2: x[0] = (100/3)·1


@pytest.mark.parametrize("n, seed, table2", [(5, 0, 31), (10, 1, 80), (20, 0, 118)])
async def test_bai_case1(n, seed, table2):
    # §4.2 case 1: ring, equal start, ε = 0.01 — instances where no limit binds on the way
    a, b, total = case1(n, seed)
    actors = {f"p{j}": Unit(a[j], b[j]) for j in range(n)}
    coordinator, algos, _ = await run(ring(n), actors, equal_split)
    assert coordinator.result.stop_reason == "converged"
    assert coordinator.result.iterations <= table2  # Table 2's order (23 / 56 / 80 measured)
    x = np.array([algos[f"p{j}"].x[0] for j in range(n)])
    np.testing.assert_allclose(x, optimum(a, b, total), atol=0.05)


async def test_sum_kept_exactly():
    # eq. (10): with zero row/column sums and no binding limit, Σx stays at the start; the
    # fixed point is eq. (8)'s equal ∇F
    a, b, total = case1(5, 0)
    actors = {f"p{j}": Unit(a[j], b[j]) for j in range(5)}
    coordinator, algos, finished = await run(ring(5), actors, equal_split, eps=0.0, max_iter=400)
    assert coordinator.result.stop_reason == "max_iter" and set(finished.values()) == {400}
    x = np.array([algos[f"p{j}"].x[0] for j in range(5)])
    assert abs(x.sum() - total) < 1e-9
    np.testing.assert_allclose(x, optimum(a, b, total), atol=1e-8)


async def test_clipping_loses_power():
    # eq. (16) without analysis (D-270): a unit overshoots 45 on the way (the optimum's largest
    # is 40.4), the clip cuts it and nothing restores the sum — the paper's scope, a result
    a, b, total = case1(5, 7)
    actors = {f"p{j}": Unit(a[j], b[j]) for j in range(5)}
    _, algos, _ = await run(ring(5), actors, equal_split, eps=0.0, max_iter=400)
    x = np.array([algos[f"p{j}"].x[0] for j in range(5)])
    assert optimum(a, b, total).max() < X_MAX and x.sum() < total - 0.1


async def test_peers_through_a_relay_and_a_participant_alone():
    # p0 and p2 are FDGDM peers without a topology edge: their packets go through p1, which takes
    # part without peers (W's row 0) and is done at once; the coordinator's split meets the sum
    a, b = np.array([0.05, 0.0, 0.02]), np.array([5.0, 0.0, 6.0])
    actors = {"p0": Unit(a[0], b[0]), "p1": Unit(1.0, 0.0), "p2": Unit(a[2], b[2])}

    def split(shares):
        return {p: np.array([0.0 if p.aid == "p1" else 30.0]) for p in shares}

    peers = {"p0": ["p2"], "p1": [], "p2": ["p0"]}
    edges = [("p0", "p1"), ("p1", "p2")]
    coordinator, algos, finished = await run(
        edges, actors, split, eps=0.0, max_iter=300, peers=peers
    )
    assert finished["p1"] == 0 and finished["p0"] == finished["p2"] == 300
    x0, x2 = algos["p0"].x[0], algos["p2"].x[0]
    assert abs(x0 + x2 - 60.0) < 1e-9
    assert abs(Unit(a[0], b[0]).gradient(x0) - Unit(a[2], b[2]).gradient(x2)) < 1e-6  # eq. (8)


async def test_a_participant_alone_projects_its_start():
    # 2026-12-02 D-351: W's row 0, so eq. (16) is x ← P(x) once: a start above the limit ends on it
    actors = {"p0": Unit(0.05, 5.0)}
    _, algos, finished = await run(
        [], actors, lambda shares: {p: np.array([60.0]) for p in shares}, peers={"p0": []}
    )
    assert finished["p0"] == 0 and algos["p0"].x[0] == X_MAX


async def test_lossy_rounds_end_by_deadline():
    # a missing ∇F_j counts as the own gradient that round (D-240 rule): the run ends at max_iter;
    # one-directional losses break eq. (10)'s symmetry, so Σx drifts (a result, D-079)
    a, b, total = case1(5, 0)
    actors = {f"p{j}": Unit(a[j], b[j]) for j in range(5)}
    coordinator, algos, finished = await run(
        ring(5), actors, equal_split, eps=0.0, max_iter=300, loss=0.2, timeout=0.02
    )
    assert coordinator.result.stop_reason == "max_iter" and set(finished.values()) == {300}
    assert sum(a.rounds_by_deadline for a in algos.values()) > 0
    assert sum(a.missing_edges for a in algos.values()) > 0
    x = np.array([algos[f"p{j}"].x[0] for j in range(5)])
    assert abs(x.sum() - total) < 0.05 * total


async def test_equal_units_with_exact_curvature_oscillate():
    # eq. (15) as printed puts Σ|w_ij| on Xiao & Boyd's bound 1/u, which must hold strictly: two
    # equal units with u = F'' swap (4, 0) <-> (0, 4) forever — the paper's weights, a result
    actors = {"p0": Unit(1.0, 0.0), "p1": Unit(1.0, 0.0)}

    def split(shares):
        return {p: np.array([4.0 if p.aid == "p0" else 0.0]) for p in shares}

    coordinator, algos, _ = await run([("p0", "p1")], actors, split, eps=1e-6, max_iter=101)
    assert coordinator.result.stop_reason == "max_iter"
    assert [algos[p].x[0] for p in ("p0", "p1")] == pytest.approx([0.0, 4.0])


def test_curvature_must_be_positive():
    with pytest.raises(ValueError, match="u > 0"):
        FDGDMAlgorithm(lambda *_: None, Unit(0.0, 1.0), curvature=0.0)
