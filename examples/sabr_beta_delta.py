"""
What beta does to the delta: Part 7's table of discounted call deltas.

Fits the 1y EUR/USD smile twice, with beta = 0.5 and beta = 1, and compares
three deltas at the 25-delta put strike, the ATM strike and the 25-delta call
strike:

- Naive:    the Black delta at a fixed vol, the market vol at that strike
- Hagan:    dV/dF of Black-76 at the SABR vol, holding alpha fixed
- Bartlett: Hagan's delta plus rho * nu / F**beta * dV/dalpha

Setup: `pip install -e ".[fx]"` at the repo root.
Run:   python examples/sabr_beta_delta.py
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jax_finance.black import black_price
from jax_finance.fx import get_fx_market_data_for_calibration
from jax_finance.fx.data import FWD_Points, atm, bfs, rates, rrs, spot
from jax_finance.sabr import calibrate_sabr_surface_from_df, sabr_implied_vol

TENOR = "1y"
R_D = 0.05  # flat discount rate, as in the post's risk example
BETAS = (0.5, 1.0)
STRIKES = (
    ("25Δ put strike", "surface_25_delta_put_strike"),
    ("ATM", "surface_atm_strike"),
    ("25Δ call strike", "surface_25_delta_call_strike"),
)


def sabr_price(F, K, T, r, alpha, beta, rho, nu):
    return black_price(F, K, T, r, sabr_implied_vol(F, K, T, alpha, beta, rho, nu))


def deltas(F, K, T, r, alpha, beta, rho, nu):
    """Hagan's and Bartlett's deltas from one backward pass."""
    dV_dF, dV_dalpha = jax.grad(sabr_price, argnums=(0, 4))(F, K, T, r, alpha, beta, rho, nu)
    return dV_dF, dV_dF + rho * nu / F**beta * dV_dalpha


def main():
    df = get_fx_market_data_for_calibration(atm, rrs, bfs, FWD_Points, spot, rates)
    rows = list(df.iter_rows(named=True))
    i = [r["tenor"] for r in rows].index(TENOR)
    row = rows[i]
    F, T = row["forward"], row["tenor_years"]

    fits = {}
    for beta in BETAS:
        fit = calibrate_sabr_surface_from_df(df, beta=beta)[i]
        assert fit["converged"], f"beta={beta} fit did not converge"
        fits[beta] = fit
        print(f"beta={beta}: alpha={fit['alpha']:.6f} rho={fit['rho']:.4f} nu={fit['nu']:.4f}")
    print(f"F={F:.6f} T={T:.6f}\n")

    naive_delta = jax.grad(black_price, argnums=0)
    print(f"| {TENOR} strike | Naive | Hagan, β = 0.5 / 1 | Bartlett, β = 0.5 / 1 |")
    print("|---|---:|---:|---:|")
    for label, col in STRIKES:
        K = row[col]
        vol = row[col.replace("strike", "vol")] / 100
        naive = naive_delta(F, K, T, R_D, vol)
        hagan, bartlett = {}, {}
        for beta, p in fits.items():
            hagan[beta], bartlett[beta] = deltas(F, K, T, R_D, p["alpha"], beta, p["rho"], p["nu"])
        print(
            f"| {label} | {naive:.3f} "
            f"| {hagan[0.5]:.3f} / {hagan[1.0]:.3f} "
            f"| {bartlett[0.5]:.3f} / {bartlett[1.0]:.3f} |"
            f"   (Hagan moves {abs(hagan[1.0] - hagan[0.5]):.4f}, "
            f"Bartlett {abs(bartlett[1.0] - bartlett[0.5]):.4f})"
        )


if __name__ == "__main__":
    main()
