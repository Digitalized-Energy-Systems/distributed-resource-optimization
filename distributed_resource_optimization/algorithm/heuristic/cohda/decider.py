"""LocalSearchDecider — continuous-valued COHDA local search.

This module provides a gradient-free local search strategy for participants
whose feasible set is a continuous corridor rather than a finite enumeration.
The decider samples random values in each corridor dimension, evaluates a
combined local+global performance, and narrows the corridor by pruning
undesirable regions.


"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Callable

import numpy as np

from .core import (
    COHDAAlgorithmData,
    LocalDecider,
    SolutionCandidate,
    SystemConfig,
    WorkingMemory,
    _keep_best,
    create_from_updated_sysconf,
)

if TYPE_CHECKING:
    pass


class LocalSearchDecider(LocalDecider):
    """Random local search within per-dimension corridors.

    For each schedule dimension *i*, ``find_new_value`` samples candidate
    values from ``corridors[i]``, evaluates a combined local+global
    performance, and iteratively prunes the search space toward the best
    region found.

    :param initial_schedule: Starting schedule vector.
    :param corridors: List of ``(low, high)`` bounds for each dimension.
    :param local_performance: ``(schedule) -> float`` local objective.
    :param convergence_force_factor: Weight of the global deviation term
                                     (pushes the agent toward the target).
    :param max_iterations: Pruning iterations per dimension.
    :param sample_size_per_value: Number of random samples drawn initially.
    :param distribution: Factory ``(low, high) -> Callable[[], float]``
                         that produces random values (default: uniform).
    """

    def __init__(
        self,
        initial_schedule: np.ndarray,
        corridors: list[tuple[float, float]],
        local_performance: Callable[[np.ndarray], float],
        convergence_force_factor: float = 0.1,
        max_iterations: int = 10,
        sample_size_per_value: int = 10,
        distribution: Callable[[float, float], Callable[[], float]] | None = None,
    ) -> None:
        self._initial_schedule = np.asarray(initial_schedule, dtype=float)
        self.corridors = corridors
        self.local_performance = local_performance
        self.convergence_force_factor = convergence_force_factor
        self.max_iterations = max_iterations
        self.sample_size_per_value = sample_size_per_value
        self.distribution = (
            distribution
            if distribution is not None
            else (lambda lo, hi: lambda: random.uniform(lo, hi))
        )

    def initial_schedule(self, memory: WorkingMemory) -> np.ndarray:
        return self._initial_schedule


# ---------------------------------------------------------------------------
# Algorithmic functions
# ---------------------------------------------------------------------------


def _local_performance_with_global_share(
    decider: LocalSearchDecider,
    schedule: np.ndarray,
    new_value: float,
    current_value: float,
    delta_to_target: float,
    weight: float = 1.0,
) -> float:
    """Local performance minus the weighted gap to the target left after the change."""
    return decider.local_performance(schedule) - decider.convergence_force_factor * weight * abs(
        delta_to_target - (new_value - current_value)
    )


def _find_new_value(
    decider: LocalSearchDecider,
    current_index: int,
    current_best_schedule: np.ndarray,
    delta_to_target: float,
    weight: float = 1.0,
) -> float:
    """Best value for dimension *current_index* found by random search, else the current one."""
    lo, hi = decider.corridors[current_index]
    sampler = decider.distribution(lo, hi)
    possible = [sampler() for _ in range(decider.sample_size_per_value)]
    current_value = float(current_best_schedule[current_index])
    best_value = current_value
    best_perf = _local_performance_with_global_share(
        decider, current_best_schedule, current_value, current_value, delta_to_target, weight
    )
    perf_tuples: list[tuple[float, float]] = []  # (value, performance)
    iteration = 1

    while possible and iteration <= decider.max_iterations:
        idx = random.randrange(len(possible))
        new_value = possible[idx]
        copy_bs = current_best_schedule.copy()
        copy_bs[current_index] = new_value
        perf = _local_performance_with_global_share(
            decider, copy_bs, new_value, current_value, delta_to_target, weight
        )
        perf_tuples.append((new_value, perf))
        if perf > best_perf:
            best_value, best_perf = new_value, perf

        if len(perf_tuples) == 3:
            # Sort by value ascending; prune based on monotonicity
            perf_tuples.sort(key=lambda t: t[0])
            v1, p1 = perf_tuples[0]
            v2, p2 = perf_tuples[1]
            v3, p3 = perf_tuples[2]

            if p1 > p2 > p3:
                possible = [v for v in possible if v < v2]
            elif p3 > p2 > p1:
                possible = [v for v in possible if v > v2]
            elif (p2 > p1 > p3) or (p3 > p1 > p2):
                lo2, hi2 = min(v2, v3), max(v2, v3)
                possible = [v for v in possible if lo2 < v < hi2]

        iteration += 1

    return best_value


def _find_in_local_search_room(
    decider: LocalSearchDecider,
    current_best_schedule: np.ndarray,
    open_schedule: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Improve one dimension at a time, each search seeing the dimensions already improved."""
    new_solution = current_best_schedule.copy()
    w = np.ones(len(new_solution)) if weights is None else weights
    for i in range(len(new_solution)):
        new_solution[i] = _find_new_value(
            decider, i, new_solution, float(open_schedule[i]), float(w[i])
        )
    return new_solution


def decide(
    cohda_data: COHDAAlgorithmData,
    decider: LocalSearchDecider,
    sysconfig: SystemConfig,
    candidate: SolutionCandidate,
) -> tuple[SystemConfig, SolutionCandidate]:
    """LocalSearchDecider decide step.

    Searches the corridors for a schedule that closes the open gap between
    the system configuration and the target, then accepts it exactly like
    the default decider: only if it beats the current candidate.

    :returns: Updated ``(system_config, candidate)`` pair.
    """
    own = candidate.schedules[cohda_data.participant_id - 1].copy()
    target = cohda_data.memory.target_params
    current = create_from_updated_sysconf(cohda_data.participant_id, sysconfig, own)
    open_schedule = target.schedule - current.schedules.sum(axis=0)
    new_schedule = _find_in_local_search_room(decider, own, open_schedule, target.weights)
    return _keep_best(cohda_data, sysconfig, candidate, [new_schedule])
