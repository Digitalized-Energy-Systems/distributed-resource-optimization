FDGDM
=====

Fast distributed gradient descent (Bai, Li, Zhou, Li, Zhang 2022, Energy Reports 8): resource
allocation :math:`\min \sum_i F_i(x_i)` subject to :math:`\sum_i x_i = \text{const}` and a local
set :math:`x_i \in X_i`. Neighbours swap gradients with weights built from their degree and an
upper bound of their curvature; there is no step size, and the sum stays at its start value.

Algorithm
---------

Weights (eq. 15), from the neighbours' :math:`d_j u_j` carried in the packets
(:math:`d = |N|`, :math:`u \ge F''`):

.. math::

   w_{ij} = -\min\{1/(d_i u_i),\ 1/(d_j u_j)\}, \qquad w_{ii} = -\sum_{j \in N_i} w_{ij}

:math:`W` has zero row and column sums (eq. 12), so :math:`\mathbf 1^T x` is kept (eq. 10). Per
round :math:`k` (eqs. 9, 16):

.. math::

   x_i[k+1] = \Pi_i\Big(x_i[k] - w_{ii}\nabla F_i(x_i[k]) - \sum_{j \in N_i} w_{ij}\nabla F_j(x_j[k])\Big)

- :math:`\nabla F_i` = :meth:`~distributed_resource_optimization.FDGDMActor.gradient`,
  :math:`\Pi_i` = :meth:`~distributed_resource_optimization.FDGDMActor.project` (the paper's clip
  to the box). Where :math:`\Pi_i` binds, the clipped part is lost and the sum drifts — the paper
  gives no analysis there.
- ``peers``: the FDGDM neighbours; peers that are no topology neighbours are reached along the
  carrier's routes. A participant without peers keeps its start (its row of :math:`W` is 0).
- one packet per edge per round (:class:`~distributed_resource_optimization.FDGDMMessage`):
  :math:`\nabla F`, :math:`d u`
- optional ``round_timeout`` (lossy links): a missing :math:`\nabla F_j` counts as the own
  gradient that round

Start, stop and protocol
------------------------

:class:`~distributed_resource_optimization.FDGDMCoordinator` gathers every participant's
:meth:`~distributed_resource_optimization.FDGDMActor.share` and sends each its start
``split(shares)[address]``, which must already meet the sum (eq. 7). Stop (eq. 24): a participant
is converged when :math:`\max |x_i[k+1] - x_i[k]| <` ``eps``; it reports flips of that flag and the
coordinator stops the run once all are converged (as consensus, ``settle_s`` on multi-hop
topologies), or when every participant reached ``max_iter``.

.. code-block:: python

   algo = FDGDMAlgorithm(finish_callback, actor, curvature=2 * a, eps=0.01, max_iter=10_000)
   coordinator = FDGDMCoordinator(participants, split)
