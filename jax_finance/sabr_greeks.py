"""
SABR Greeks through the formula: Black-76 priced at the SABR implied vol,

    V(F, alpha, rho, nu) = black_price(F, K, T, r, sabr_implied_vol(F, K, T, alpha, beta, rho, nu))

with (alpha, rho, nu) held at their calibrated values. One reverse-mode pass
gives every first derivative; `jax.hessian` gives the second-order block.

Three deltas, which differ in what they assume moves with the forward:

    naive     dV_Black/dF at a fixed Black vol: the smile ignored
    sabr      dV/dF with alpha fixed: the vol at the strike moves along the
              SABR backbone (Hagan et al. 2002)
    bartlett  sabr + rho nu / F^beta * dV/dalpha: also the move in alpha that
              the correlation implies (Bartlett 2006)

dV/drho and dV/dnu are the SABR analogues of vanna and volga: skew and
curvature risk. Every value is per unit notional, raw (not scaled to market
units), so it matches the derivatives the blog posts print.

Greeks through the *calibration*, to the five market quotes, are in
`jax_finance.sabr_risk`.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit

from .black import black_price
from .sabr import sabr_implied_vol

# Order of the rows and columns of `sabr_greeks(...)["hessian"]`
HESSIAN_LABELS = ("F", "alpha", "rho", "nu")


def sabr_price(F, K, T, r_d, alpha, beta, rho, nu, is_call=True):
    """Black-76 price at the SABR implied vol for strike K."""
    return black_price(F, K, T, r_d, sabr_implied_vol(F, K, T, alpha, beta, rho, nu), is_call)


@partial(jit, static_argnames="is_call")
def sabr_greeks(F, K, T, r_d, alpha, beta, rho, nu, is_call=True):
    """
    Price, the SABR implied vol at K, the naive, SABR and Bartlett deltas, the
    parameter sensitivities dV/dalpha, dV/drho, dV/dnu, and the Hessian of
    the price in (F, alpha, rho, nu), in the order of `HESSIAN_LABELS`.
    """
    vol = sabr_implied_vol(F, K, T, alpha, beta, rho, nu)
    price, (d_f, d_alpha, d_rho, d_nu) = jax.value_and_grad(sabr_price, argnums=(0, 4, 6, 7))(
        F, K, T, r_d, alpha, beta, rho, nu, is_call
    )
    naive = jax.grad(black_price)(F, K, T, r_d, vol, is_call)

    def _by_inputs(x):
        return sabr_price(x[0], K, T, r_d, x[1], beta, x[2], x[3], is_call)

    hessian = jax.hessian(_by_inputs)(jnp.stack([jnp.asarray(v, dtype=float) for v in (F, alpha, rho, nu)]))
    return {
        "price": price,
        "vol": vol,
        "naive_delta": naive,
        "sabr_delta": d_f,
        "bartlett_delta": d_f + rho * nu / F**beta * d_alpha,
        "dV_dalpha": d_alpha,
        "dV_drho": d_rho,
        "dV_dnu": d_nu,
        "hessian": hessian,
    }


def sabr_density(F, K, T, alpha, beta, rho, nu):
    """
    Risk-neutral density of the forward at expiry, at each strike in K, by
    Breeden-Litzenberger: d2C/dK2 of the undiscounted call priced at the SABR
    vol, taken by AD (no finite differences). A negative value is butterfly
    arbitrage in the smile; Hagan's formula produces it in the low-strike wing
    for long expiries and high vol of vol.
    """
    def _call(k):
        return black_price(F, k, T, 0.0, sabr_implied_vol(F, k, T, alpha, beta, rho, nu), True)

    return jax.vmap(jax.grad(jax.grad(_call)))(jnp.atleast_1d(jnp.asarray(K, dtype=float)))


__all__ = ["HESSIAN_LABELS", "sabr_price", "sabr_greeks", "sabr_density"]
