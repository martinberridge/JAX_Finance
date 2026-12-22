"""
Tests for the SABR Greeks in jax_finance.sabr_greeks, the quote Jacobian and
cross-gamma in jax_finance.sabr_risk, and Black-76 from spot. Derivatives
are checked against bumps; the delta and Jacobian tables are the numbers
printed in the Part 7 outline (docs/sabr-implementation-outline.md).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_finance.black import black_price, black_price_from_spot
from jax_finance.sabr import sabr_implied_vol
from jax_finance.sabr_greeks import sabr_density, sabr_greeks, sabr_price
from jax_finance.sabr_risk import (
    calibrate_sabr_from_quotes,
    market_quote_gamma,
    market_quote_parameter_jacobian,
    market_quote_vega,
    smile_from_quotes,
)

# The 1y EUR/USD smile the Part 7 outline uses (jax_finance.fx.data), r = 5%.
QUOTES_1Y = jnp.array([6.59, -0.2075, 0.34, -0.3825, 1.25]) / 100
F_1Y, T_1Y, R_D = 1.101577, 1.0, 0.05


def _central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.fixture(scope="module", params=[0.5, 1.0], ids=["beta0.5", "beta1"])
def fit(request):
    """SABR fit (beta, alpha, rho, nu) to the 1y quotes, for each beta."""
    beta = request.param
    alpha, rho, nu = calibrate_sabr_from_quotes(QUOTES_1Y, F_1Y, T_1Y, beta)
    return beta, float(alpha), float(rho), float(nu)


@pytest.mark.parametrize("K", [1.05, 1.10, 1.15])
def test_deltas_and_parameter_risk_match_bumps(fit, K):
    """The three deltas and dV/dα, dV/dρ, dV/dν match central differences."""
    beta, alpha, rho, nu = fit
    g = sabr_greeks(F_1Y, K, T_1Y, R_D, alpha, beta, rho, nu)

    def price(F=F_1Y, a=alpha, r=rho, n=nu):
        """SABR price with any of F, α, ρ, ν overridden."""
        return sabr_price(F, K, T_1Y, R_D, a, beta, r, n)

    vol = sabr_implied_vol(F_1Y, K, T_1Y, alpha, beta, rho, nu)
    h = 1e-5
    np.testing.assert_allclose(g["price"], price(), rtol=1e-14)
    np.testing.assert_allclose(g["naive_delta"],
                               _central(lambda F: black_price(F, K, T_1Y, R_D, vol), F_1Y, h), rtol=1e-7)
    np.testing.assert_allclose(g["sabr_delta"], _central(lambda F: price(F=F), F_1Y, h), rtol=1e-7)
    for key, f, x in (("dV_dalpha", lambda a: price(a=a), alpha),
                      ("dV_drho", lambda r: price(r=r), rho),
                      ("dV_dnu", lambda n: price(n=n), nu)):
        np.testing.assert_allclose(g[key], _central(f, x, h), rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(
        g["bartlett_delta"], g["sabr_delta"] + rho * nu / F_1Y**beta * g["dV_dalpha"], rtol=1e-14)


def test_hessian_matches_bumped_gradient(fit):
    """The Hessian in (F, α, ρ, ν) matches a central difference of the AD gradient."""
    beta, alpha, rho, nu = fit
    K = 1.15
    H = np.asarray(sabr_greeks(F_1Y, K, T_1Y, R_D, alpha, beta, rho, nu)["hessian"])

    def grad_at(x):
        """Gradient of the SABR price in (F, α, ρ, ν) at x."""
        return jax.grad(lambda y: sabr_price(y[0], K, T_1Y, R_D, y[1], beta, y[2], y[3]))(x)

    x = jnp.array([F_1Y, alpha, rho, nu])
    bumped = np.stack([(grad_at(x + 1e-5 * e) - grad_at(x - 1e-5 * e)) / 2e-5 for e in jnp.eye(4)])
    np.testing.assert_allclose(H, bumped, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(H, H.T, rtol=1e-10, atol=1e-14)


# Call deltas, discounted, at the 25-delta put, ATM and 25-delta call strikes:
# (naive, SABR, Bartlett), as printed in the Part 7 outline.
OUTLINE_DELTAS = {
    0.5: {2: (0.714, 0.749, 0.744), 0: (0.476, 0.470, 0.463), 1: (0.238, 0.194, 0.189)},
    1.0: {2: (0.714, 0.759, 0.741), 0: (0.476, 0.484, 0.462), 1: (0.238, 0.203, 0.186)},
}


def test_outline_delta_table(fit):
    """Naive, SABR and Bartlett deltas match the Part 7 outline's table."""
    beta, alpha, rho, nu = fit
    strikes, _ = smile_from_quotes(QUOTES_1Y, F_1Y, T_1Y)
    for point, expected in OUTLINE_DELTAS[beta].items():
        g = sabr_greeks(F_1Y, strikes[point], T_1Y, R_D, alpha, beta, rho, nu)
        got = [float(g[k]) for k in ("naive_delta", "sabr_delta", "bartlett_delta")]
        np.testing.assert_allclose(got, expected, atol=5e-4)


def test_parameter_jacobian_matches_outline_and_bump():
    """The quote-to-parameter Jacobian matches the outline and a bumped recalibration."""
    J = np.asarray(market_quote_parameter_jacobian(QUOTES_1Y, F_1Y, T_1Y, 1.0))
    outline = np.array([
        [0.0099, -0.0002, 0.0054, -0.0002, -0.0035],
        [0.003, 0.107, 0.000, 0.081, 0.013],
        [-0.051, -0.005, -0.068, -0.002, 0.286],
    ])
    decimals = np.array([[4] * 5, [3] * 5, [3] * 5])
    np.testing.assert_array_less(np.abs(J - outline), 0.5 * 10.0**-decimals + 1e-12)

    fit = lambda q: calibrate_sabr_from_quotes(q, F_1Y, T_1Y, 1.0)
    bumped = np.stack([_central_vec(fit, QUOTES_1Y, 1e-6 * e) / 1e-6 for e in jnp.eye(5)]).T
    np.testing.assert_allclose(J, 0.01 * bumped, rtol=1e-4, atol=1e-8)


def _central_vec(f, x, step):
    return (f(x + step) - f(x - step)) / 2


def test_quote_gamma_matches_bumped_vega():
    """The smile-quote cross-gamma matches a central difference of quote vega, and is symmetric."""
    args = (F_1Y, 1.15, T_1Y, R_D)
    G = np.asarray(market_quote_gamma(QUOTES_1Y, *args))
    h = 1e-5  # in quote units (decimals); vega is per vol point, so scale by 0.01 / h
    bumped = np.stack([
        _central_vec(lambda q: market_quote_vega(q, *args), QUOTES_1Y, h * e) * 0.01 / h
        for e in jnp.eye(5)
    ])
    np.testing.assert_allclose(G, bumped, rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(G, G.T, rtol=1e-8, atol=1e-14)


def test_spot_rho_matches_part_4():
    """Spot delta and domestic and foreign rho match Part 4."""
    # Part 4: spot delta 0.5456, domestic rho +0.1413, foreign rho -0.1473
    got = jax.grad(black_price_from_spot, argnums=(0, 3, 4))(1.08, 1.08, 0.25, 0.05, 0.03, 0.10)
    np.testing.assert_allclose([float(x) for x in got], [0.5456, 0.1413, -0.1473], atol=5e-5)


def test_sabr_density_is_a_density(fit):
    """On the fitted 1y smile the density is positive, integrates to 1 and has mean F."""
    beta, alpha, rho, nu = fit
    K = jnp.linspace(0.6, 2.2, 2001)
    g = np.asarray(sabr_density(F_1Y, K, T_1Y, alpha, beta, rho, nu))
    assert g.min() > 0
    assert np.trapezoid(g, np.asarray(K)) == pytest.approx(1.0, abs=2e-3)
    assert np.trapezoid(g * np.asarray(K), np.asarray(K)) == pytest.approx(F_1Y, rel=2e-3)


def test_sabr_density_matches_second_strike_difference(fit):
    """The AD density equals a central second difference of the undiscounted call."""
    beta, alpha, rho, nu = fit

    def call(k):
        """Undiscounted Black call at the SABR vol for strike k."""
        return float(black_price(F_1Y, k, T_1Y, 0.0, sabr_implied_vol(F_1Y, k, T_1Y, alpha, beta, rho, nu)))

    for K in (1.05, 1.10, 1.15):
        h = 1e-4
        bumped = (call(K + h) - 2 * call(K) + call(K - h)) / h**2
        assert float(sabr_density(F_1Y, K, T_1Y, alpha, beta, rho, nu)[0]) == pytest.approx(bumped, rel=1e-4)


def test_sabr_density_flags_arbitrage_in_a_bad_smile():
    """Hagan's formula gives a negative low-strike density at long expiry and high nu."""
    K = jnp.linspace(0.0005, 0.15, 600)
    g = np.asarray(sabr_density(0.03, K, 10.0, 0.03, 0.5, -0.4, 0.8))
    assert g.min() < 0
    assert float(K[np.argmin(g)]) < 0.03
