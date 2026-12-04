"""DPD-TV — distributed primal decomposition (Camisa, Farina, Notarnicola, Notarstefano 2021,
Automatica 131, 109739).

Constraint-coupled problem min Σ_i f_i(x_i) s.t. Σ_i g_i(x_i) ≤ 0 (S rows), x_i ∈ X_i. Every
participant i holds a local allocation y_i ∈ ℝ^S with Σ_i y_i = 0 (start y_i = 0) and per round t

    ((x_i, ρ_i), μ_i) = argmin f_i(x_i) + M ρ_i  s.t. μ_i : g_i(x_i) ≤ y_i + ρ_i 1, x_i ∈ X_i, ρ_i ≥ 0
    y_i ← y_i + α^t Σ_{j ∈ N_i} (μ_i − μ_j)                                    (eqs. 2, 3)

The local problem (with its penalty M) is the actor's (:meth:`DPDTVActor.local`); the algorithm
only moves y. On an undirected graph Σ y stays 0. Step α^t = α₀/(t + 1)^0.6 (§6, Assumption 2.4).
No stop rule (the paper runs a fixed number of iterations): every participant runs to
``max_iter``. Lossy links: round deadline as consensus; a missing μ_j is left out of the sum on the
receiver only (the paper drops an edge for both ends), so Σ y drifts under loss.
"""

# 2026-12-02 D-365–D-372: design docs/design.md §2.7 (S8d); D-369 step α₀/(t+1)^0.6; D-370 no stop
# rule; D-371 receiver-only loss handling; the round loop is a copy (D-166, D-337)

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ...core import DistributedAlgorithm, OptimizationMessage
from ...peer import PeerReport, PeerStart

if TYPE_CHECKING:
    from ....carrier.core import Carrier


class DPDTVActor(ABC):
    """Local problem of one participant (eq. 2)."""

    @abstractmethod
    def start(self) -> np.ndarray:
        """y_i⁰ (S values); the participants' starts must sum to 0 (e.g. all zeros)."""

    @abstractmethod
    def local(self, y: np.ndarray) -> np.ndarray:
        """Solve eq. (2) at the allocation *y* and return μ_i ≥ 0, the multipliers of
        g_i(x_i) ≤ y + ρ_i 1 (S values); the actor keeps its own (x_i, ρ_i)."""


@dataclass
class DPDTVMessage(OptimizationMessage):
    """μ of the sender at round *k*."""

    mu: np.ndarray
    k: int


class DPDTVAlgorithm(DistributedAlgorithm):
    """One DPD-TV participant.

    :param finish_callback: ``(algorithm, carrier)``, called once when the participant stops.
    :param actor: The local problem (:class:`DPDTVActor`).
    :param step: α₀ of α^t = α₀/(t + 1)^0.6 (> 0).
    :param max_iter: Number of allocation updates.
    :param round_timeout: Round deadline (carrier clock) for lossy links: a μ_j missing then is left
        out of that round's sum. ``None`` = wait for every neighbour.
    """

    def __init__(
        self,
        finish_callback: Callable,
        actor: DPDTVActor,
        step: float,
        max_iter: int = 10_000,
        round_timeout: float | None = None,
    ) -> None:
        if not step > 0:
            raise ValueError(f"DPD-TV needs a step α₀ > 0, got {step}")
        self.finish_callback, self.actor = finish_callback, actor
        self.step, self.max_iter, self.round_timeout = step, max_iter, round_timeout
        self.y: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.k = 0
        self.stopped = False
        self._start: PeerStart | None = None
        self._peers: list = []
        self._inbox: dict[int, list[DPDTVMessage]] = defaultdict(list)
        self.rounds_by_deadline = 0
        self.missing_edges = 0

    async def on_exchange_message(self, carrier: "Carrier", message_data: Any, meta: Any) -> None:
        if self.stopped:
            return
        if isinstance(message_data, PeerStart):
            if self._start is not None:
                return
            self._start = message_data
            self._peers = [a for a in carrier.others("") if a in message_data.participants]
            self.y = np.asarray(self.actor.start(), dtype=float)
            self.mu = np.asarray(self.actor.local(self.y), dtype=float)
            if not self._peers:
                # alone: no neighbour, y never moves — done at once
                self._report(carrier, done=True)
                self._stop(carrier)
                return
            self._send(carrier)
            if self.round_timeout is not None:
                carrier.spawn(self._deadlines(carrier))
        elif isinstance(message_data, DPDTVMessage):
            if message_data.k >= self.k:  # a μ of a finished (deadline) round is dropped
                self._inbox[message_data.k].append(message_data)
        elif isinstance(message_data, PeerReport):
            return  # a peer's report to a coordinator hosted on this participant's agent
        else:  # the coordinator's end of the run (OptimizationFinishedMessage)
            self._stop(carrier)
            return
        self._advance(carrier)

    def _send(self, carrier: "Carrier") -> None:
        message = DPDTVMessage(self.mu.copy(), self.k)
        for peer in self._peers:
            carrier.send_to_other(message, peer)

    def _advance(self, carrier: "Carrier") -> None:
        """Iterate while the current round is complete (every neighbour's μ is in)."""
        while (
            self._start is not None
            and not self.stopped
            and len(self._inbox[self.k]) == len(self._peers)
        ):
            self._iterate(carrier)

    def _iterate(self, carrier: "Carrier") -> None:
        received = self._inbox.pop(self.k, [])  # [] = every μ lost (deadline round)
        alpha = self.step / (self.k + 1) ** 0.6  # §6: α^t = α₀/(t + 1)^0.6
        self.y = self.y + alpha * sum(
            (self.mu - m.mu for m in received), np.zeros_like(self.y)
        )  # eq. (3)
        self.k += 1
        self.mu = np.asarray(self.actor.local(self.y), dtype=float)  # eq. (2)
        if self.k >= self.max_iter:
            self._report(carrier, done=True)
            self._stop(carrier)
            return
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

    def _report(self, carrier: "Carrier", done: bool = False) -> None:
        report = PeerReport(carrier.get_address(), False, self.k, done)
        carrier.send_to_other(report, self._start.coordinator)

    def _stop(self, carrier: "Carrier") -> None:
        self.stopped = True
        self.finish_callback(self, carrier)
