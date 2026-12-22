"""
Hedge ratios from market-quote PV01s.

A book with PV01 vector r (GBP per bp, one entry per curve quote) is hedged
with k candidate instruments whose PV01 vectors are the columns of H. Holding
w_j units of candidate j leaves the residual risk r + H w, so the hedge is

    w = argmin ||r + H w||^2 + lambda ||w||^2.

The ridge term keeps the solve stable when candidates are nearly collinear
(a 9y and a 10y swap have almost the same PV01 vector, so their notionals can
blow up in opposite directions). `ridge` is relative: lambda is `ridge` times
the mean squared column norm of H, so the same value means the same thing
whatever the units. Both cases are one least-squares solve, on the augmented
system [H; sqrt(lambda) I] w = [-r; 0].

`hedge_from_quotes` runs the whole chain, quotes -> calibrated curves -> PV01s
-> hedge ratios, as one JAX function, so it can be jit-compiled as a unit and
differentiated: the sensitivity of the hedge ratios to the market quotes is
one `jax.jacfwd` away.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from pv01_jax.arrays import CalibrationProblem, SwapArrays
from pv01_jax.risk import pv_from_quotes


def hedge_ratios(book_pv01: jax.Array, hedge_pv01: jax.Array, ridge: float = 0.0) -> jax.Array:
    """
    Units of each candidate that minimise the residual PV01 ||r + H w||^2 plus
    the relative ridge penalty. `book_pv01` has shape (n_quotes,), `hedge_pv01`
    (n_quotes, n_hedges), one column per candidate, in the same units. `ridge`
    is a Python float (static under jit).
    """
    r = jnp.asarray(book_pv01, dtype=float)
    H = jnp.asarray(hedge_pv01, dtype=float)
    if ridge == 0:
        return jnp.linalg.lstsq(H, -r)[0]
    k = H.shape[1]
    # sqrt(lambda) = sqrt(ridge) * RMS column norm, written so the derivative
    # with respect to H stays finite.
    scale = jnp.sqrt(ridge) * jnp.sqrt(jnp.sum(H * H) / k)
    A = jnp.concatenate([H, scale * jnp.eye(k)], axis=0)
    b = jnp.concatenate([-r, jnp.zeros(k)])
    return jnp.linalg.lstsq(A, b)[0]


def hedge_from_quotes(
    problem: CalibrationProblem,
    book: list[SwapArrays],
    hedges: list[SwapArrays],
    q: jax.Array,
    ridge: float = 0.0,
) -> dict[str, jax.Array]:
    """
    The book's PV01 (GBP per bp), each candidate's PV01, the hedge ratios and
    the residual PV01, all from the quotes q in one differentiable function.
    The PV01s come from one reverse-mode Jacobian of the stacked PVs (book
    total, then each candidate) through the calibration.
    """
    if not book or not hedges:
        raise ValueError("the book and the hedges each need at least one swap")

    def values(quotes: jax.Array) -> jax.Array:
        """The book's total PV followed by each hedge's PV, at the given quotes."""
        book_pv = jnp.sum(jnp.stack([pv_from_quotes(problem, s, quotes) for s in book]))
        return jnp.stack([book_pv] + [pv_from_quotes(problem, s, quotes) for s in hedges])

    pv01 = jax.jacrev(values)(q) * 1e-4
    r, H = pv01[0], pv01[1:].T
    w = hedge_ratios(r, H, ridge)
    return {"book_pv01": r, "hedge_pv01": H, "ratios": w, "residual_pv01": r + H @ w}


__all__ = ["hedge_ratios", "hedge_from_quotes"]
