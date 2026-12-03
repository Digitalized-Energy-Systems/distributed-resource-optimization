"""Distributed Resource Optimization.

A Python package implementing distributed optimization algorithms for
resource coordination in energy systems and similar domains.

Algorithms
----------
* **COHDA** — Combinatorial Optimization Heuristic for Distributed Agents.
* **ADMM** — Alternating Direction Method of Multipliers: sharing, exchange and
  target reach (unreduced sharing; its API is named *consensus*).
* **Coupling-point cascades** — waterfall (solved centrally on the coordinator) and
  lexicographic sharing-ADMM rounds (coordinator or all-to-all gossip).
* **Consensus + innovations** — participants agree on a shared vector λ while
  local innovation terms drive it to where their mismatches sum to zero
  (Kar & Hug 2012; Hug, Kar & Wu 2015).
* **DEED-ADMM** — peer ADMM with a distributed gradient tracker; neighbours
  exchange (λ, ξ) each iteration (Zhu et al. 2025).
* **Diffusion** — combine-then-adapt diffusion with information sharing and a
  sum-keeping "nudge" in one packet per round (de Azevedo et al. 2017).
* **Exact diffusion** — adapt-correct-combine diffusion that reaches the exact minimiser of
  Σ J_k (Yuan et al. 2019, Algorithm 1).
* **FDGDM** — fast distributed gradient descent: neighbours swap gradients with weights from
  their degree and curvature bound, so the coupled sum stays at its start (Bai et al. 2022).
* **Gossip QP** — token-passing dual method for Σ delta_i = T with quadratic costs.
* **DPD-TV** — distributed primal decomposition: each participant solves its relaxed local
  problem at an allocation y_i and neighbours move y by their multipliers (Camisa et al. 2021).

Carriers
--------
* :class:`~.carrier.simple.SimpleCarrier` — asyncio-backed in-process carrier
  (no network stack required).
* :class:`~.carrier.mango_carrier.MangoCarrier` — integrates with *mango-agents* for
  networked multi-agent deployments.

Quick start — COHDA
-------------------
::

    import asyncio
    from distributed_resource_optimization import (
        create_cohda_participant,
        create_cohda_start_message,
        start_distributed_optimization,
    )

    async def main():
        actor1 = create_cohda_participant(1, [[0.0, 1, 2], [1, 2, 3]])
        actor2 = create_cohda_participant(2, [[0.0, 1, 2], [1, 2, 3]])
        start = create_cohda_start_message([1.2, 2, 3])
        await start_distributed_optimization([actor1, actor2], start)
        print(actor1.memory.solution_candidate.schedules.sum(axis=0))

    asyncio.run(main())

Quick start — ADMM (sharing)
-----------------------------
::

    import asyncio
    from distributed_resource_optimization import (
        create_admm_flex_actor_one_to_many,
        create_sharing_target_distance_admm_coordinator,
        create_admm_sharing_data,
        create_admm_start,
        start_coordinated_optimization,
    )

    async def main():
        actors = [
            create_admm_flex_actor_one_to_many(10, [0.1, 0.5, -1.0]),
            create_admm_flex_actor_one_to_many(15, [0.1, 0.5, -1.0]),
        ]
        coordinator = create_sharing_target_distance_admm_coordinator()
        start = create_admm_start(create_admm_sharing_data([-4, 0, 6]))
        await start_coordinated_optimization(actors, coordinator, start)

    asyncio.run(main())
"""

# Carrier layer
from .algorithm.admm.consensus_admm import (
    ADMMConsensusGlobalActor,
    create_admm_start_consensus,
    create_consensus_target_reach_admm_coordinator,
)

# ADMM
from .algorithm.admm.core import (
    ADMMAnswer,
    ADMMGenericCoordinator,
    ADMMGlobalActor,
    ADMMGlobalObjective,
    ADMMMessage,
    ADMMStart,
    create_admm_start,
)

# DEED-ADMM (Zhu et al. 2025)
from .algorithm.admm.deed_admm import DEEDADMMAlgorithm, DEEDMessage, DEEDParticipant
from .algorithm.admm.exchange_admm import (
    ADMMExchangeGlobalActor,
    create_exchange_admm_coordinator,
)
from .algorithm.admm.flex_actor import (
    ADMMFlexActor,
    create_admm_flex_actor_one_to_many,
)
from .algorithm.admm.flex_actor import (
    result as admm_flex_result,
)

# Distributed lexicographic cascade (true-distributed sum-sharing ADMM)
from .algorithm.admm.lexicographic.coordinator import (
    DistributedLexicographicCascadeCoordinator,
    DistributedLexicographicCascadeDone,
    DistributedLexicographicCascadeDoneReply,
    DistributedLexicographicCascadeInit,
    DistributedLexicographicCascadeInitAck,
    DistributedLexicographicCascadeParticipant,
    DistributedLexicographicCascadeStart,
    LexicographicCascadeGlobalActor,
    create_distributed_lexicographic_cascade_coordinator,
    create_distributed_lexicographic_cascade_participant,
    create_distributed_lexicographic_cascade_start,
    solve_cp_distributed_lexicographic_cascade,
)

# Gossip lexicographic cascade (coordinator-free peer-to-peer variant)
from .algorithm.admm.lexicographic.gossip import (
    GossipCascadeInit,
    GossipCascadeStart,
    GossipIter,
    GossipParticipant,
    create_gossip_cascade_participant,
    create_gossip_cascade_start,
)
from .algorithm.admm.sharing_admm import (
    ADMMSharingData,
    ADMMSharingGlobalActor,
    ADMMTargetDistanceObjective,
    create_admm_sharing_data,
    create_sharing_admm_coordinator,
    create_sharing_target_distance_admm_coordinator,
)
from .algorithm.admm.sharing_admm import (
    create_admm_start as create_sharing_admm_start,
)

# Priority-cascade ADMM shared data contracts
from .algorithm.admm.types import (
    CPAdmmResult,
    CPSpec,
    SectorDemand,
)

# Waterfall ADMM (priority-cascaded sharing ADMM)
from .algorithm.admm.waterfall.core import (
    WaterfallADMMCoordinator,
    WaterfallADMMParticipant,
    WaterfallADMMResult,
    WaterfallADMMSpecReply,
    WaterfallADMMSpecRequest,
    WaterfallADMMStart,
    create_waterfall_admm_coordinator,
    create_waterfall_admm_participant,
    create_waterfall_admm_start,
    marginal_priority,
    solve_cp_priority_admm,
    tier_priority_weight,
    waterfall_serve,
)

# Algorithm base
from .algorithm.core import (
    ControlMessage,
    Coordinator,
    DistributedAlgorithm,
    OptimizationMessage,
)

# Consensus
from .algorithm.firstorder.consensus.innovations import (
    ConsensusActor,
    ConsensusInnovationsAlgorithm,
    ConsensusMessage,
    power_step,
)

# Diffusion
from .algorithm.firstorder.diffusion.diffusion import (
    DiffusionActor,
    DiffusionAlgorithm,
    DiffusionMessage,
)

# DPD-TV
from .algorithm.firstorder.dpd_tv.dpd_tv import DPDTVActor, DPDTVAlgorithm, DPDTVMessage

# Exact diffusion
from .algorithm.firstorder.exact_diffusion.exact_diffusion import (
    ExactDiffusionActor,
    ExactDiffusionAlgorithm,
    ExactDiffusionMessage,
)

# FDGDM
from .algorithm.firstorder.fdgdm.fdgdm import (
    FDGDMActor,
    FDGDMAlgorithm,
    FDGDMCoordinator,
    FDGDMMessage,
    FDGDMShare,
    FDGDMShareRequest,
)

# Distributed QP (gossip primal-dual)
from .algorithm.firstorder.gossip_qp.core import (
    GossipQPAlgorithm,
    GossipQPFinished,
    GossipQPMessage,
    LedgerEntry,
    create_distributed_qp_participant,
    create_distributed_qp_start,
)

# COHDA
from .algorithm.heuristic.cohda.core import (
    COHDAAlgorithmData,
    DefaultLocalDecider,
    LocalDecider,
    ScheduleSelection,
    SolutionCandidate,
    SystemConfig,
    TargetParams,
    WorkingMemory,
    act,
    cohda_default_performance,
    create_cohda_participant,
    create_cohda_participant_with_decider,
    create_cohda_start_message,
    create_from_updated_sysconf,
    decide,
    merge_candidates,
    merge_sysconfigs,
    perceive,
)
from .algorithm.heuristic.cohda.core import (
    result as cohda_result,
)
from .algorithm.heuristic.cohda.decider import LocalSearchDecider

# Run protocol of the peer algorithms (2026-11-30 D-281)
from .algorithm.peer import PeerCoordinator, PeerReport, PeerResult, PeerStart
from .carrier.core import Carrier
from .carrier.simple import (
    ActorContainer,
    SimpleCarrier,
    cid,
    start_coordinated_optimization,
    start_distributed_optimization,
)

# Mango carrier (optional — only imported if mango-agents is available)
_MANGO_AVAILABLE = False
try:
    from .carrier.mango_carrier import (
        CoordinatorRole,
        DistributedOptimizationRole,
        MangoCarrier,
        OptimizationFinishedMessage,
        StartCoordinatedDistributedOptimization,
        json_codec,
        next_hops,
        unwrap,
    )

    _MANGO_AVAILABLE = True
except ImportError:  # pragma: no cover
    pass

__all__ = [
    # Carrier
    "Carrier",
    "ActorContainer",
    "SimpleCarrier",
    "cid",
    "start_distributed_optimization",
    "start_coordinated_optimization",
    # Algorithm core
    "DistributedAlgorithm",
    "Coordinator",
    "OptimizationMessage",
    "ControlMessage",
    # COHDA
    "ScheduleSelection",
    "SystemConfig",
    "SolutionCandidate",
    "TargetParams",
    "WorkingMemory",
    "COHDAAlgorithmData",
    "LocalDecider",
    "DefaultLocalDecider",
    "LocalSearchDecider",
    "cohda_default_performance",
    "merge_sysconfigs",
    "merge_candidates",
    "perceive",
    "decide",
    "act",
    "create_from_updated_sysconf",
    "create_cohda_start_message",
    "create_cohda_participant",
    "create_cohda_participant_with_decider",
    "cohda_result",
    # ADMM
    "ADMMStart",
    "ADMMMessage",
    "ADMMAnswer",
    "ADMMGlobalActor",
    "ADMMGlobalObjective",
    "ADMMGenericCoordinator",
    "create_admm_start",
    "ADMMFlexActor",
    "create_admm_flex_actor_one_to_many",
    "admm_flex_result",
    "ADMMConsensusGlobalActor",
    "create_consensus_target_reach_admm_coordinator",
    "create_admm_start_consensus",
    "ADMMSharingData",
    "ADMMSharingGlobalActor",
    "ADMMExchangeGlobalActor",
    "create_exchange_admm_coordinator",
    "ADMMTargetDistanceObjective",
    "create_admm_sharing_data",
    "create_sharing_admm_start",
    "create_sharing_target_distance_admm_coordinator",
    "create_sharing_admm_coordinator",
    # Consensus
    "ConsensusActor",
    "PeerCoordinator",
    "ConsensusInnovationsAlgorithm",
    "ConsensusMessage",
    "PeerReport",
    "PeerResult",
    "PeerStart",
    # DEED-ADMM
    "DEEDADMMAlgorithm",
    "DEEDMessage",
    "DEEDParticipant",
    "power_step",
    # Diffusion
    "DiffusionActor",
    "DiffusionAlgorithm",
    "DiffusionMessage",
    # Exact diffusion
    "ExactDiffusionActor",
    "ExactDiffusionAlgorithm",
    "ExactDiffusionMessage",
    # DPD-TV
    "DPDTVActor",
    "DPDTVAlgorithm",
    "DPDTVMessage",
    # FDGDM
    "FDGDMActor",
    "FDGDMAlgorithm",
    "FDGDMCoordinator",
    "FDGDMMessage",
    "FDGDMShare",
    "FDGDMShareRequest",
    # Distributed QP (gossip primal-dual)
    "LedgerEntry",
    "GossipQPMessage",
    "GossipQPFinished",
    "GossipQPAlgorithm",
    "create_distributed_qp_participant",
    "create_distributed_qp_start",
    # Waterfall ADMM
    "CPSpec",
    "SectorDemand",
    "CPAdmmResult",
    "WaterfallADMMStart",
    "WaterfallADMMSpecRequest",
    "WaterfallADMMSpecReply",
    "WaterfallADMMResult",
    "WaterfallADMMParticipant",
    "WaterfallADMMCoordinator",
    "create_waterfall_admm_participant",
    "create_waterfall_admm_coordinator",
    "create_waterfall_admm_start",
    "solve_cp_priority_admm",
    "waterfall_serve",
    "marginal_priority",
    "tier_priority_weight",
    # Distributed lexicographic cascade
    "DistributedLexicographicCascadeStart",
    "DistributedLexicographicCascadeInit",
    "DistributedLexicographicCascadeInitAck",
    "DistributedLexicographicCascadeDone",
    "DistributedLexicographicCascadeDoneReply",
    "DistributedLexicographicCascadeParticipant",
    "DistributedLexicographicCascadeCoordinator",
    "LexicographicCascadeGlobalActor",
    "create_distributed_lexicographic_cascade_participant",
    "create_distributed_lexicographic_cascade_coordinator",
    "create_distributed_lexicographic_cascade_start",
    "solve_cp_distributed_lexicographic_cascade",
    # Gossip lexicographic cascade
    "GossipCascadeStart",
    "GossipCascadeInit",
    "GossipIter",
    "GossipParticipant",
    "create_gossip_cascade_participant",
    "create_gossip_cascade_start",
]

if _MANGO_AVAILABLE:
    __all__ += [
        "MangoCarrier",
        "DistributedOptimizationRole",
        "CoordinatorRole",
        "StartCoordinatedDistributedOptimization",
        "OptimizationFinishedMessage",
        "next_hops",
        "unwrap",
        "json_codec",
    ]
