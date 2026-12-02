"""Run protocol of the peer algorithms (consensus + innovations, DEED-ADMM, diffusion, exact
diffusion, FDGDM): no participant sees the whole problem, so each reports its own converged flag.

The coordinator sends every participant a :class:`PeerStart` (start data, who takes part, where to
report, the round-0 time); participants report flips of their converged flag and reaching
``max_iter`` with :class:`PeerReport`; the coordinator ends the run when all are converged (after
``settle_s``) or all are done, with a :class:`PeerResult` inside the carrier's finish message.
"""

# 2026-11-30 D-281: moved out of consensus (was PeerStart / PeerReport / PeerResult /
# PeerCoordinator) — every peer algorithm uses it; exchange ADMM's coordinator stops itself
# 2026-12-02 D-337: the participants' round loop (_advance, _deadlines, _report, _stop) stays a
# copy in each algorithm (D-166 kept; audit fix 9 offered a shared mixin)

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .core import ControlMessage, Coordinator, OptimizationMessage

if TYPE_CHECKING:
    from ..carrier.core import Carrier


@dataclass
class PeerStart(OptimizationMessage, ControlMessage):
    """Kick-off from the coordinator: the start data (e.g. an initial λ), who takes part, where to
    report."""

    data: np.ndarray
    participants: list
    coordinator: Any
    t0: float = 0.0  # carrier time at which round 0 starts for everyone (round deadlines)


@dataclass
class PeerReport(OptimizationMessage, ControlMessage):
    """Participant → coordinator: its converged flag flipped, or it hit ``max_iter`` (*done*)."""

    sender: Any
    converged: bool
    k: int
    done: bool = False


@dataclass
class PeerResult(OptimizationMessage):
    """What the coordinator saw: ``stop_reason`` "converged" or "max_iter", and the carrier time
    of the stop (``time``; under a simulation the simulated time to solution). Travels inside
    the carrier's finish message, hence a protocol message (JSON codec)."""

    stop_reason: str
    iterations: int
    time: float = 0.0


class PeerCoordinator(Coordinator):
    """Starts the participants and ends the run once all report converged (or all hit max_iter).

    :param participants: Addresses of all participants.
    :param data: Start data for every participant (e.g. a flat-start λ); ``()`` for an algorithm
        without one (diffusion, 2026-11-24 D-238). Required, so a forgotten start fails here.
    :param settle_s: When all flags say converged, wait this long (carrier clock) and stop only if
        they still do. Reports reach the coordinator after different delays (multi-hop routes), so a
        late "not converged" flip can still be on its way; set it to the longest report delay.
        0 (default) = stop at once (equal delays, e.g. every participant a neighbour).
    :param start_latency: Longest delay of the start message to a participant; round 0 of the
        participants' round deadlines (``round_timeout``) starts that long after sending.
    """

    def __init__(
        self,
        participants: list,
        data: np.ndarray,
        settle_s: float = 0.0,
        start_latency: float = 0.0,
    ) -> None:
        self.participants = list(participants)
        self.data = np.asarray(data, dtype=float)
        self.settle_s = settle_s
        self.start_latency = start_latency
        self._settling = False
        self.result: PeerResult | None = None
        self._flags: dict = {}
        self._done: set = set()
        self._k = 0
        self._finished: asyncio.Future | None = None

    async def start_optimization(self, carrier: "Carrier", message_data: Any, meta: Any):
        self._finished = asyncio.get_event_loop().create_future()
        t0 = carrier.now() + self.start_latency  # round 0 starts once every start has arrived
        start = PeerStart(self.data, self.participants, carrier.get_address(), t0)
        for p in self.participants:
            carrier.send_to_other(start, p)
        await carrier.wait_for(self._finished)
        return self.result

    async def on_exchange_message(self, carrier: "Carrier", message_data: Any, meta: Any) -> None:
        """Collects each :class:`PeerReport` (carriers forward participant messages here)."""
        if not isinstance(message_data, PeerReport) or self._finished.done():
            return
        self._flags[message_data.sender] = message_data.converged
        if message_data.done:
            self._done.add(message_data.sender)
        self._k = max(self._k, message_data.k)
        if len(self._done) == len(self.participants):
            self._finish(PeerResult("max_iter", self._k, carrier.now()))
        elif self._all_converged():
            if self.settle_s <= 0:
                self._finish(PeerResult("converged", self._k, carrier.now()))
            elif not self._settling:
                self._settling = True
                carrier.spawn(self._settle(carrier))

    def _all_converged(self) -> bool:
        return all(self._flags.get(p, False) for p in self.participants)

    async def _settle(self, carrier: "Carrier") -> None:
        await carrier.sleep(self.settle_s)
        self._settling = False
        if not self._finished.done() and self._all_converged():
            self._finish(PeerResult("converged", self._k, carrier.now()))

    def _finish(self, result: PeerResult) -> None:
        self.result = result
        self._finished.set_result(result)
