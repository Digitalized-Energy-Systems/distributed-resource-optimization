"""FDGDM — fast distributed gradient descent (Bai, Li, Zhou, Li, Zhang 2022, Energy Reports 8).

Resource allocation min Σ_i F_i(x_i) s.t. Σ_i x_i = const, x_i in a local set X_i, over an
undirected connected graph. Per round k every participant i does (eqs. 9, 16)

    x_i[k+1] = Π_i( x_i[k] − w_ii∇F_i(x_i[k]) − Σ_{j∈N_i} w_ij∇F_j(x_j[k]) )

with the weights of eq. (15) from the neighbours' degree d = |N| and upper bound u ≥ F'':
w_ij = −min{1/(d_i u_i), 1/(d_j u_j)}, w_ii = −Σ_j w_ij — no step size. W has zero row and column
sums, so Σ x keeps its start value (eq. 10): :class:`FDGDMCoordinator` first gathers every
participant's :meth:`FDGDMActor.share` and hands each a start from ``split`` that already meets
the sum (eq. 7). Π_i is the actor's projection onto X_i (eq. 16, the paper's clip); where it
binds the clipped part is lost and Σ x drifts — the paper gives no analysis there. Stop: eq. (24)
per participant, max |x[k+1] − x[k]| < ``eps``, its flag flips reported to the coordinator as in
consensus; ``max_iter`` caps the run.
"""

# 2026-11-27 D-270: eq. (16) as printed (projection after the step); D-273: d = |N_i| as printed;
# D-274: eq. (24) per participant through the consensus report protocol

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ...core import ControlMessage, DistributedAlgorithm, OptimizationMessage
from ...peer import PeerCoordinator, PeerReport, PeerStart

if TYPE_CHECKING:
    from ....carrier.core import Carrier


class FDGDMActor(ABC):
    """Local problem F_i of one participant."""

    def share(self) -> np.ndarray:
        """What the coordinator's start split needs from this participant (default: nothing)."""
        return np.zeros(0)

    @abstractmethod
    def start(self, data: np.ndarray) -> np.ndarray:
        """x_i[0] from the coordinator's answer *data* (``split``'s value for this participant)."""

    @abstractmethod
    def gradient(self, x: np.ndarray) -> np.ndarray:
        """∇F_i at *x*."""

    def project(self, x: np.ndarray) -> np.ndarray:
        """Π_i onto the local set (eq. 16); default: no local set."""
        return x


@dataclass
class FDGDMShareRequest(OptimizationMessage, ControlMessage):
    """Coordinator → participant: send :meth:`FDGDMActor.share` for the start split."""


@dataclass
class FDGDMShare(OptimizationMessage, ControlMessage):
    """Participant → coordinator: its share (the reply to :class:`FDGDMShareRequest`)."""

    data: np.ndarray


@dataclass
class FDGDMMessage(OptimizationMessage):
    """∇F of the sender at round *k* and its d·u (eq. 15)."""

    grad: np.ndarray
    k: int
    du: float


class FDGDMAlgorithm(DistributedAlgorithm):
    """One FDGDM participant.

    :param finish_callback: ``(algorithm, carrier)``, called once when the participant stops.
    :param actor: The local problem (:class:`FDGDMActor`).
    :param curvature: u_i, an upper bound of F_i'' (eq. 15; > 0).
    :param eps: Eq. (24) tolerance on max |Δx|; 0 = never converged (run to ``max_iter``).
    :param max_iter: Iteration cap.
    :param peers: Addresses of the FDGDM neighbours N_i; ``None`` = the topology neighbours that
        take part. Peers that are no topology neighbours are reached along the carrier's routes.
    :param round_timeout: Round deadline (carrier clock) for lossy links, as consensus: a missing
        ∇F_j counts as the own gradient that round (its weight to self). ``None`` = wait for all.
    """

    def __init__(
        self,
        finish_callback: Callable,
        actor: FDGDMActor,
        curvature: float,
        eps: float = 0.0,
        max_iter: int = 10_000,
        peers: list | None = None,
        round_timeout: float | None = None,
    ) -> None:
        if not curvature > 0:
            raise ValueError(f"FDGDM needs an upper bound u > 0 of F'' (eq. 15), got {curvature}")
        self.finish_callback, self.actor = finish_callback, actor
        self.curvature, self.eps, self.max_iter = curvature, eps, max_iter
        self.round_timeout = round_timeout
        self._given_peers = peers
        self.x: np.ndarray | None = None
        self._grad: np.ndarray | None = None
        self.k = 0
        self.stopped = False
        self._start: PeerStart | None = None
        self._peers: list = []
        self._du = 0.0
        self._converged = False
        self._inbox: dict[int, list[FDGDMMessage]] = defaultdict(list)
        self.rounds_by_deadline = 0
        self.missing_edges = 0

    async def on_exchange_message(self, carrier: "Carrier", message_data: Any, meta: Any) -> None:
        if self.stopped:
            return
        if isinstance(message_data, FDGDMShareRequest):
            carrier.reply_to_other(FDGDMShare(np.asarray(self.actor.share(), dtype=float)), meta)
            return
        if isinstance(message_data, PeerStart):
            if self._start is not None:
                return
            self._start = message_data
            self._peers = (
                list(self._given_peers)
                if self._given_peers is not None
                else [a for a in carrier.others("") if a in message_data.participants]
            )
            self._du = len(self._peers) * self.curvature
            self.x = np.asarray(self.actor.start(message_data.data), dtype=float)
            if not self._peers:  # 2026-12-02 D-351: eq. (16) with W's row 0 is x ← P(x), once
                self.x = np.asarray(self.actor.project(self.x), dtype=float)
            self._grad = np.asarray(self.actor.gradient(self.x), dtype=float)
            if not self._peers:
                # alone: its row of W is 0 (eq. 15), x never moves again — converged and done at once
                self._report(carrier, True, done=True)
                self._stop(carrier)
                return
            self._send(carrier)
            if self.round_timeout is not None:
                carrier.spawn(self._deadlines(carrier))
        elif isinstance(message_data, FDGDMMessage):
            if message_data.k >= self.k:  # a packet of a finished (deadline) round is dropped
                self._inbox[message_data.k].append(message_data)
        elif isinstance(message_data, (PeerReport, FDGDMShare)):
            return  # for a coordinator hosted on this participant's agent
        else:  # the coordinator's end of the run (OptimizationFinishedMessage)
            self._stop(carrier)
            return
        self._advance(carrier)

    def _send(self, carrier: "Carrier") -> None:
        message = FDGDMMessage(self._grad.copy(), self.k, self._du)
        for peer in self._peers:
            carrier.send_to_other(message, peer)

    def _advance(self, carrier: "Carrier") -> None:
        """Iterate while the current round is complete (every peer's ∇F is in)."""
        while (
            self._start is not None
            and not self.stopped
            and len(self._inbox[self.k]) == len(self._peers)
        ):
            self._iterate(carrier)

    def _iterate(self, carrier: "Carrier") -> None:
        received = self._inbox.pop(self.k, [])  # [] = every packet lost (deadline round)
        # eqs. (9)/(15): −w_ii∇F_i − Σ_j w_ij∇F_j = −Σ_j min{1/(du)_i, 1/(du)_j}(∇F_i − ∇F_j);
        # a missing ∇F_j counts as ∇F_i (term 0)
        step = sum(
            ((self._grad - m.grad) / max(self._du, m.du) for m in received),
            np.zeros_like(self.x),
        )
        new = np.asarray(self.actor.project(self.x - step), dtype=float)  # eq. (16)
        converged = bool(np.max(np.abs(new - self.x), initial=0.0) < self.eps)  # eq. (24)
        self.x, self.k = new, self.k + 1
        self._grad = np.asarray(self.actor.gradient(self.x), dtype=float)
        if self.k >= self.max_iter:
            self._report(carrier, converged, done=True)
            self._stop(carrier)
            return
        if converged != self._converged:
            self._converged = converged
            self._report(carrier, converged)
        self._send(carrier)

    async def _deadlines(self, carrier: "Carrier") -> None:
        """Round k ends at t0 + (k+1)·round_timeout for everyone (as consensus)."""
        while not self.stopped:
            k = self.k
            end = self._start.t0 + (k + 1) * self.round_timeout
            await carrier.sleep(max(0.0, end - carrier.now()))
            if self.stopped or self.k != k:
                continue
            self.rounds_by_deadline += 1
            self.missing_edges += len(self._peers) - len(self._inbox[k])
            self._iterate(carrier)
            self._advance(carrier)

    def _report(self, carrier: "Carrier", converged: bool, done: bool = False) -> None:
        report = PeerReport(carrier.get_address(), converged, self.k, done)
        carrier.send_to_other(report, self._start.coordinator)

    def _stop(self, carrier: "Carrier") -> None:
        self.stopped = True
        self.finish_callback(self, carrier)


class FDGDMCoordinator(PeerCoordinator):
    """Consensus's coordinator (reports, stop, ``settle_s``) with FDGDM's kick-off: it gathers
    every participant's share and sends each its own start ``split(shares)[address]``, which must
    meet the sum of eq. (7) — FDGDM keeps that sum from the first step on (eq. 10).

    :param split: ``{address: share} -> {address: start data}``.
    """

    def __init__(
        self,
        participants: list,
        split: Callable[[dict], dict],
        settle_s: float = 0.0,
        start_latency: float = 0.0,
    ) -> None:
        super().__init__(participants, (), settle_s, start_latency)
        self.split = split

    async def start_optimization(self, carrier: "Carrier", message_data: Any, meta: Any):
        self._finished = asyncio.get_event_loop().create_future()
        replies = await carrier.gather(
            *(carrier.send_awaitable(FDGDMShareRequest(), p) for p in self.participants)
        )
        starts = self.split({p: r.data for p, r in zip(self.participants, replies)})
        t0 = carrier.now() + self.start_latency  # round 0 starts once every start has arrived
        for p in self.participants:
            start = PeerStart(starts[p], self.participants, carrier.get_address(), t0)
            carrier.send_to_other(start, p)
        await carrier.wait_for(self._finished)
        return self.result
