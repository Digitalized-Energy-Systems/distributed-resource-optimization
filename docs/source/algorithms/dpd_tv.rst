DPD-TV
======

Distributed primal decomposition (Camisa, Farina, Notarnicola, Notarstefano 2021, Automatica
131, 109739) for constraint-coupled problems :math:`\min \sum_i f_i(x_i)` subject to
:math:`\sum_i g_i(x_i) \le 0` (:math:`S` rows) and a local set :math:`x_i \in X_i`. Every
participant holds a local allocation :math:`y_i` of the coupling resource; neighbours move it by
the difference of their multipliers. Nothing private (cost, set, :math:`x_i`) is sent.

Algorithm
---------

Per round :math:`t` (eqs. 2, 3), with a penalty :math:`M > \|\mu^\star\|_1` on the scalar
relaxation :math:`\rho_i \ge 0`:

.. math::

   ((x_i, \rho_i), \mu_i) = \operatorname*{arg\,min}_{x_i \in X_i,\ \rho_i \ge 0}
   f_i(x_i) + M\rho_i \quad \text{s.t.} \quad \mu_i : g_i(x_i) \le y_i + \rho_i \mathbf 1

.. math::

   y_i \leftarrow y_i + \alpha^t \sum_{j \in N_i} (\mu_i - \mu_j), \qquad
   \alpha^t = \alpha_0 / (t + 1)^{0.6}

- the local problem (with its :math:`M`) is
  :meth:`~distributed_resource_optimization.DPDTVActor.local`, which returns :math:`\mu_i`; the
  start :math:`y_i^0` is :meth:`~distributed_resource_optimization.DPDTVActor.start` (the starts
  must sum to 0, e.g. all zeros) — on an undirected graph :math:`\sum_i y_i` stays 0
- one packet per edge per round (:class:`~distributed_resource_optimization.DPDTVMessage`):
  :math:`\mu`
- optional ``round_timeout`` (lossy links): a :math:`\mu_j` missing at the round's deadline is left
  out of that round's sum on the receiver (the paper drops an edge for both ends, so
  :math:`\sum y` drifts under one-sided loss)
- a participant without neighbours keeps :math:`y_i^0` and stops at once

Start, stop and protocol
------------------------

A plain :class:`~distributed_resource_optimization.PeerCoordinator` (start data ``()``) starts the
participants; there is no stop rule (the paper runs a fixed number of iterations): every
participant reports ``done`` at ``max_iter`` and the coordinator ends the run.

.. code-block:: python

   algo = DPDTVAlgorithm(finish_callback, actor, step=2.0, max_iter=10_000)
   coordinator = PeerCoordinator(participants, ())
