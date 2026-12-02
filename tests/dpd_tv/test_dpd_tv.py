"""DPD-TV (Camisa et al. 2021) in a mango world: a resource allocation with a closed-form local
problem (eq. 2) reaches its optimum, Σ y stays 0 (eq. 3 on an undirected graph), a participant
alone stops at once, lossy rounds end by deadline."""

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
    DPDTVActor,
    DPDTVAlgorithm,
    DPDTVMessage,
    PeerCoordinator,
)
from distributed_resource_optimization.carrier.mango_carrier import (  # noqa: E402
    CoordinatorRole,
    DistributedOptimizationRole,
    StartCoordinatedDistributedOptimization,
    next_hops,
)

X_MAX = 40.0
M = 1000.0  # > ‖μ*‖₁ (the optimal price is ≈ 15)


class Unit(DPDTVActor):
    """f = a x² + b x on [0, X_MAX], coupling g = d − x ≤ y + ρ (one row): eq. (2) in closed form."""

    def __init__(self, a, b, d):
        self.a, self.b, self.d = a, b, d
        self.x = self.rho = 0.0

    def start(self):
        return np.zeros(1)

    def local(self, y):
        r = self.d - y[0]  # the output this participant must cover
        free = max(0.0, -self.b / (2 * self.a))  # 0 for b ≥ 0
        if r <= free:
            self.x, self.rho = min(free, X_MAX), 0.0
            return np.zeros(1)
        cap = min(X_MAX, (M - self.b) / (2 * self.a))  # beyond it ρ (cost M) is cheaper
        self.x = min(r, cap)
        self.rho = r - self.x
        return np.array([M if self.rho > 0 else 2 * self.a * self.x + self.b])


class _Lose(SimpleCommunicationSimulation):
    """Loses a share of the DPD-TV messages only."""

    def __init__(self, loss):
        super().__init__(default_delay_s=0.01, loss_percent=loss, rng=random.Random(0))

    def calculate_communication(self, current_time, messages):
        result = super().calculate_communication(current_time, messages)
        result.package_results[:] = [
            r if isinstance(m.content[0], DPDTVMessage) else PackageResult(True, r.delay_s)
            for m, r in zip(messages, result.package_results)
        ]
        return result


def optimum(a, b, total):
    lam = brentq(lambda lam: np.clip((lam - b) / (2 * a), 0, X_MAX).sum() - total, 0, 500)
    return np.clip((lam - b) / (2 * a), 0, X_MAX)


async def run(edges, actors, step, max_iter, loss=0.0, timeout=None):
    """Participants p<j> on *edges* (+ the coordinator as a leaf on p0)."""
    graph = nx.Graph(edges)
    graph.add_nodes_from(actors)
    graph.add_edge("p0", "c")
    routes = next_hops(graph)
    world = create_world(start_time=0.0, communication_sim=_Lose(loss))
    finished, algos, agents = {}, {}, {}
    for aid, actor in actors.items():
        algos[aid] = DPDTVAlgorithm(
            lambda alg, carrier, aid=aid: finished.setdefault(aid, alg.k),
            actor, step=step, max_iter=max_iter, round_timeout=timeout,
        )  # fmt: skip
        agents[aid] = world.register(
            agent_composed_of(DistributedOptimizationRole(algos[aid], routes=routes[aid])),
            suggested_aid=aid,
        )
    coordinator = PeerCoordinator([a.addr for a in agents.values()], (), start_latency=0.03)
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


def case(n, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0.04, 0.06, n), rng.uniform(4.0, 7.0, n)
    d = rng.uniform(5.0, 30.0, n)  # each participant's share of the demand (g_i = d_i − x_i)
    return a, b, d


async def test_ring_reaches_the_optimum_and_keeps_the_sum():
    a, b, d = case(6)
    actors = {f"p{j}": Unit(a[j], b[j], d[j]) for j in range(6)}
    coordinator, algos, finished = await run(ring(6), actors, step=2.0, max_iter=3000)
    assert coordinator.result.stop_reason == "max_iter" and set(finished.values()) == {3000}
    x = np.array([actors[f"p{j}"].x for j in range(6)])
    np.testing.assert_allclose(x, optimum(a, b, d.sum()), atol=0.05)  # eq. (1)'s optimum
    assert max(u.rho for u in actors.values()) < 1e-6  # ρ → 0 (Theorem 2.5)
    assert abs(sum(alg.y[0] for alg in algos.values())) < 1e-9  # Σ y = Σ y⁰ = 0


async def test_a_participant_alone_stops_at_once():
    actors = {"p0": Unit(0.05, 5.0, 10.0)}
    _, algos, finished = await run([], actors, step=1.0, max_iter=100)
    assert finished == {"p0": 0} and algos["p0"].y[0] == 0.0
    assert actors["p0"].x == pytest.approx(10.0) and algos["p0"].mu[0] == pytest.approx(6.0)


async def test_lossy_rounds_end_by_deadline():
    a, b, d = case(4, seed=1)
    actors = {f"p{j}": Unit(a[j], b[j], d[j]) for j in range(4)}
    _, algos, finished = await run(ring(4), actors, step=2.0, max_iter=200, loss=30.0, timeout=0.02)
    assert set(finished.values()) == {200}
    assert sum(alg.rounds_by_deadline for alg in algos.values()) > 0
    assert sum(alg.missing_edges for alg in algos.values()) > 0


def test_step_must_be_positive():
    with pytest.raises(ValueError, match="step"):
        DPDTVAlgorithm(lambda *_: None, Unit(0.05, 5.0, 1.0), step=0.0)
