"""First-order distributed methods.

Gradient-, averaging-, and dual-subgradient-based distributed
algorithms, as distinct from the operator-splitting ADMM family and the
combinatorial heuristics:

* :mod:`.consensus` — consensus + innovations (agreement on λ plus local mismatch terms).
* :mod:`.diffusion` — adapt-then-combine diffusion.
* :mod:`.exact_diffusion` — adapt-correct-combine diffusion (exact minimiser).
* :mod:`.fdgdm` — fast distributed gradient descent on a fixed sum (Bai et al. 2022).
* :mod:`.dpd_tv` — distributed primal decomposition on coupling constraints (Camisa et al. 2021).
* :mod:`.gossip_qp` — primal-dual (dual-subgradient) token-passing QP
  with a single coupling multiplier.
"""
