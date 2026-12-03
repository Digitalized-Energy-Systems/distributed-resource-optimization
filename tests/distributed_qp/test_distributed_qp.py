"""Distributed primal-dual QP smoke tests."""

from __future__ import annotations

import pytest

from distributed_resource_optimization import (
    ActorContainer,
    SimpleCarrier,
    cid,
    create_distributed_qp_participant,
    create_distributed_qp_start,
)
from distributed_resource_optimization.algorithm.firstorder.gossip_qp.core import (
    GossipQPAlgorithm,
    GossipQPFinished,
    LedgerEntry,
    _is_saturated,
)


def test_is_saturated_box_bounds():
    assert _is_saturated(-1.0, -1.0, 1.0)
    assert _is_saturated(1.0, -1.0, 1.0)
    assert not _is_saturated(0.0, -1.0, 1.0)


def test_primal_clamps_to_box():
    """The closed-form primal sits inside [dmin, dmax] regardless of lambda."""
    algo = GossipQPAlgorithm(a=2.0, dmin=-1.0, dmax=1.0)
    algo.dual_lambda = 100.0
    assert algo._primal() == 1.0
    algo.dual_lambda = -100.0
    assert algo._primal() == -1.0
    algo.dual_lambda = 0.25
    assert algo._primal() == pytest.approx(0.5)


def test_step_size_decays():
    """Robbins-Monro step is monotone non-increasing in the counter."""
    algo = GossipQPAlgorithm(a=1.0, dmin=-1.0, dmax=1.0, convergence_rate=0.5, step_decay_k0=10)
    assert algo._step_size(0) == pytest.approx(0.5)
    assert algo._step_size(10) == pytest.approx(0.25)
    assert algo._step_size(100) < algo._step_size(0)


def test_ledger_merge_keeps_newest_counter():
    algo = GossipQPAlgorithm(a=1.0, dmin=-10.0, dmax=10.0)
    algo.target = 1.0
    algo.memory = {"a": LedgerEntry(delta=0.5, counter=3, weight=1.0, saturated=False)}
    algo._merge({"a": LedgerEntry(delta=0.7, counter=2, weight=1.0, saturated=False)})
    assert algo.memory["a"].delta == 0.5
    algo._merge({"a": LedgerEntry(delta=0.9, counter=5, weight=1.0, saturated=False)})
    assert algo.memory["a"].delta == 0.9
    assert algo.memory["a"].counter == 5


def test_ledger_merge_clips_byzantine_delta():
    algo = GossipQPAlgorithm(a=1.0, dmin=-100.0, dmax=100.0, byzantine_cap_multiple=2.0)
    algo.target = 1.0
    algo._merge({"a": LedgerEntry(delta=999.0, counter=1, weight=1.0, saturated=False)})
    assert algo.memory["a"].delta == pytest.approx(200.0)


@pytest.mark.asyncio
async def test_gossip_qp_exchange_with_zero_target_is_not_clipped():
    """T = 0: entries far above |T| are legitimate; optimum delta = -b."""
    participants = [
        create_distributed_qp_participant(
            a=1.0,
            dmin=-20.0,
            dmax=20.0,
            b=b,
            convergence_rate=1.0,
            step_decay_k0=10,
            termination_tolerance=1e-3,
            max_hops=2000,
        )
        for b in (-10.0, 4.0, 6.0)
    ]
    container = ActorContainer()
    carriers = [SimpleCarrier(container, p) for p in participants]
    start = create_distributed_qp_start(
        participants[0], 0.0, negotiation_id="n", n_neighbours=len(participants) - 1
    )
    carriers[0].send_to_other(start, cid(carriers[1]))
    await container.done_event.wait()

    assert participants[0].terminal == "converged"
    assert [p.delta for p in participants] == pytest.approx([10.0, -4.0, -6.0], abs=1e-2)


@pytest.mark.asyncio
async def test_gossip_qp_unconstrained_converges_to_kkt_optimum():
    """Three uniform participants split a target of 3 into three 1.0's.

    At the unconstrained optimum lambda* = T / sum(a_j) = 3 / 3 = 1
    and each delta_i = a_i * lambda* = 1.0.  No box clamps active.
    """
    callback_terminal: list[str] = []

    def on_finish(_algo, _carrier, terminal):
        callback_terminal.append(terminal)

    participants = [
        create_distributed_qp_participant(
            a=1.0,
            dmin=-2.0,
            dmax=2.0,
            convergence_rate=1.0,
            step_decay_k0=10,
            termination_tolerance=1e-3,
            max_hops=500,
            finish_callback=on_finish,
        )
        for _ in range(3)
    ]

    container = ActorContainer()
    carriers = [SimpleCarrier(container, p) for p in participants]

    target = 3.0
    start = create_distributed_qp_start(
        originator=participants[0],
        target=target,
        negotiation_id="test-nid",
        n_neighbours=len(carriers) - 1,
    )

    carriers[0].send_to_other(start, cid(carriers[1]))
    await container.done_event.wait()

    total = sum(p.delta for p in participants)
    assert abs(total - target) < 1e-2
    assert callback_terminal and callback_terminal[0] in {"converged", "max_hops"}


@pytest.mark.asyncio
async def test_gossip_qp_with_saturation_distributes_remainder():
    """One small box plus two large boxes — small one saturates, rest absorbs."""
    participants = [
        create_distributed_qp_participant(
            a=1.0,
            dmin=-0.5,
            dmax=0.5,
            convergence_rate=1.0,
            step_decay_k0=10,
            termination_tolerance=1e-3,
            max_hops=500,
        ),
        create_distributed_qp_participant(
            a=1.0,
            dmin=-5.0,
            dmax=5.0,
            convergence_rate=1.0,
            step_decay_k0=10,
            termination_tolerance=1e-3,
            max_hops=500,
        ),
        create_distributed_qp_participant(
            a=1.0,
            dmin=-5.0,
            dmax=5.0,
            convergence_rate=1.0,
            step_decay_k0=10,
            termination_tolerance=1e-3,
            max_hops=500,
        ),
    ]
    container = ActorContainer()
    carriers = [SimpleCarrier(container, p) for p in participants]

    target = 3.0
    start = create_distributed_qp_start(
        originator=participants[0],
        target=target,
        negotiation_id="sat-nid",
        n_neighbours=len(carriers) - 1,
    )
    carriers[0].send_to_other(start, cid(carriers[1]))
    await container.done_event.wait()

    total = sum(p.delta for p in participants)
    assert abs(total - target) < 5e-2
    assert participants[0].delta == pytest.approx(0.5, abs=1e-2)


async def _run_round(participants, carriers, target, negotiation_id):
    start = create_distributed_qp_start(
        participants[0], target, negotiation_id=negotiation_id, n_neighbours=len(carriers) - 1
    )
    carriers[0].send_to_other(start, cid(carriers[1]))
    await carriers[0].container.done_event.wait()


def _uniform_participants(n, **kwargs):
    participants = [
        create_distributed_qp_participant(
            a=1.0, dmin=0.0, dmax=10.0, convergence_rate=1.0, max_hops=500, **kwargs
        )
        for _ in range(n)
    ]
    container = ActorContainer()
    return participants, [SimpleCarrier(container, p) for p in participants]


@pytest.mark.asyncio
async def test_gossip_qp_participants_join_next_round_after_finishing():
    participants, carriers = _uniform_participants(3, termination_tolerance=1e-6)
    await _run_round(participants, carriers, 3.0, "round-1")
    await _run_round(participants, carriers, 6.0, "round-2")

    assert [p.negotiation_id for p in participants] == ["round-2"] * 3
    assert sum(p.delta for p in participants) == pytest.approx(6.0, abs=1e-3)


@pytest.mark.asyncio
async def test_gossip_qp_converges_only_once_token_visited_everyone():
    """A target of 0 is met by the first holder alone; the round must still reach the
    others, or they keep the previous round's delta."""
    participants, carriers = _uniform_participants(3, termination_tolerance=1e-6)
    await _run_round(participants, carriers, 6.0, "round-1")
    await _run_round(participants, carriers, 0.0, "round-2")

    assert [p.negotiation_id for p in participants] == ["round-2"] * 3
    assert [p.delta for p in participants] == pytest.approx([0.0] * 3, abs=1e-3)


@pytest.mark.asyncio
async def test_gossip_qp_linear_cost_shifts_kkt_optimum():
    """Cost delta^2 / 2 + b delta with b = 0, 1, 2 and T = 3: lambda* = (3 + 3) / 3 = 2,
    so delta* = lambda* - b = 2, 1, 0."""
    participants = [
        create_distributed_qp_participant(
            1.0,
            -5.0,
            5.0,
            b,
            convergence_rate=1.0,
            max_hops=500,
            termination_tolerance=1e-6,
        )
        for b in (0.0, 1.0, 2.0)
    ]
    container = ActorContainer()
    carriers = [SimpleCarrier(container, p) for p in participants]
    await _run_round(participants, carriers, 3.0, "linear")

    assert [p.delta for p in participants] == pytest.approx([2.0, 1.0, 0.0], abs=1e-3)


class _GraphCarrier(SimpleCarrier):
    """SimpleCarrier whose neighbours are the endpoints of its *edges* (1-indexed aids)."""

    def __init__(self, container, actor, edges):
        super().__init__(container, actor)
        self.neighbours = sorted(
            {b for a, b in edges if a == self.aid} | {a for a, b in edges if b == self.aid}
        )

    def others(self, participant_id):
        return self.neighbours


SPARSE = {
    "line": [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
    "ring": [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)],
    "star": [(1, k) for k in range(2, 7)],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("edges", SPARSE.values(), ids=SPARSE)
async def test_gossip_qp_every_participant_gets_the_round_outcome(edges):
    """The finish message is flooded: after a converged round and then a max_hops one, every
    participant, also those the token or the finisher never reached, holds the round's terminal
    and its share of the final ledger (0 if never visited), never the previous round's share."""
    participants = [
        create_distributed_qp_participant(
            1.0, 0.0, 10.0, convergence_rate=1.0, max_hops=500, termination_tolerance=1e-6
        )
        for _ in range(6)
    ]
    container = ActorContainer()
    carriers = [_GraphCarrier(container, p, edges) for p in participants]

    await _run_round(participants, carriers, 6.0, "round-1")
    assert all(p.finished and p.negotiation_id == "round-1" for p in participants)
    assert [p.terminal for p in participants] == ["converged"] * 6
    assert sum(p.delta for p in participants) == pytest.approx(6.0, abs=1e-4)

    for p in participants:
        p.max_hops = 3
    await _run_round(participants, carriers, 3.0, "round-2")
    assert all(p.finished and p.negotiation_id == "round-2" for p in participants)
    assert [p.terminal for p in participants] == ["max_hops"] * 6
    total = sum(p.delta for p in participants)
    assert [p.total_delta for p in participants] == pytest.approx([total] * 6)
    assert sum(p.delta != 0.0 for p in participants) <= 3  # 3 hops visit at most 3


@pytest.mark.asyncio
async def test_gossip_qp_drops_a_finish_of_an_older_round():
    """Under uneven delays a round's finish can arrive after a later round has started."""
    participants, carriers = _uniform_participants(3, termination_tolerance=1e-6)
    await _run_round(participants, carriers, 3.0, "round-1")
    late = GossipQPFinished(
        negotiation_id="round-1",
        terminal="converged",
        memory={},
        dual_lambda=0.0,
        target=3.0,
        round_number=participants[0].round_number,
    )
    await _run_round(participants, carriers, 6.0, "round-2")
    await participants[2].on_exchange_message(carriers[2], late, {})

    assert [p.negotiation_id for p in participants] == ["round-2"] * 3
    assert sum(p.delta for p in participants) == pytest.approx(6.0, abs=1e-3)
