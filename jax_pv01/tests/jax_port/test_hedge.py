"""Tests for pv01_jax.hedge: least-squares hedge ratios from market-quote PV01s."""

from __future__ import annotations

import unittest
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from pv01_examples.multicurve2.calibration_interpolation_example import (
    SWAP_NOTIONAL,
    VALUATION_DATE,
)
from pv01_examples.paths import CONFIG_STR, PATH_CONFIG, PATH_QUOTES
from pv01_jax.hedge import hedge_from_quotes, hedge_ratios
from pv01_jax.resolve import resolve_calibration_problem, resolve_swap
from pv01_jax.risk import market_quote_pv01, portfolio_market_quote_pv01
from pv01_loader.quotes_csv_loader import load_market_data
from pv01_loader.rates_calibration_csv_loader import load as load_calibration
from pv01_product.conventions import BuySell
from pv01_product.resolved_trades import create_test_swap


@lru_cache(maxsize=None)
def _problem():
    config_dir = PATH_CONFIG / CONFIG_STR
    config = load_calibration(
        config_dir / f"{CONFIG_STR}-group.csv",
        config_dir / f"{CONFIG_STR}-linear-settings.csv",
        config_dir / f"{CONFIG_STR}-nodes.csv",
    )[CONFIG_STR]
    market_data = load_market_data(VALUATION_DATE, PATH_QUOTES / "MARKET-QUOTES-GBP-20160801.csv")
    return resolve_calibration_problem(config, market_data, VALUATION_DATE)


def _swap(years: int, start_months: int = 0, coupon: float = 0.01, pay_fixed: bool = True):
    trade = create_test_swap(VALUATION_DATE, start_months, years,
                             BuySell.BUY if pay_fixed else BuySell.SELL, SWAP_NOTIONAL, coupon)
    return resolve_swap(trade, VALUATION_DATE)


class TestHedgeRatios(unittest.TestCase):
    """The solver on small matrices with known answers."""

    def test_exact_hedge_when_the_book_is_in_the_span(self):
        """A book that is a combination of the candidates is hedged exactly."""
        H = jnp.array([[1.0, 0.0], [0.5, 2.0], [0.0, 1.0]])
        w_true = jnp.array([3.0, -1.5])
        w = hedge_ratios(-H @ w_true, H)
        np.testing.assert_allclose(np.asarray(w), np.asarray(w_true), atol=1e-12)

    def test_residual_is_orthogonal_to_the_candidates(self):
        """Least squares: the residual risk has no component any candidate could remove."""
        rng = np.random.default_rng(0)
        H, r = rng.normal(size=(19, 4)), rng.normal(size=19)
        w = hedge_ratios(r, H)
        np.testing.assert_allclose(H.T @ (r + H @ np.asarray(w)), 0.0, atol=1e-10)

    def test_ridge_shrinks_collinear_hedges(self):
        """Nearly identical candidates blow up without a ridge and stay moderate with one."""
        a = np.array([1.0, 2.0, 3.0, 4.0])
        H = np.stack([a, a + 1e-6 * np.array([1.0, -1.0, 1.0, -1.0])], axis=1)
        r = -2.0 * a + np.array([0.0, 0.01, 0.0, 0.0])
        plain = np.asarray(hedge_ratios(r, H))
        ridged = np.asarray(hedge_ratios(r, H, ridge=1e-4))
        self.assertGreater(np.abs(plain).max(), 100.0)
        self.assertLess(np.abs(ridged).max(), 2.0)
        np.testing.assert_allclose(ridged.sum(), 2.0, rtol=1e-3)

    def test_ridge_matches_its_normal_equations(self):
        """The augmented solve equals (H'H + lambda I)^-1 H'(-r)."""
        rng = np.random.default_rng(1)
        H, r = rng.normal(size=(19, 3)), rng.normal(size=19)
        ridge = 0.3
        lam = ridge * np.sum(H * H) / 3
        expected = np.linalg.solve(H.T @ H + lam * np.eye(3), -H.T @ r)
        np.testing.assert_allclose(np.asarray(hedge_ratios(r, H, ridge)), expected, rtol=1e-10)


class TestHedgeFromQuotes(unittest.TestCase):
    """The whole chain from quotes to hedge ratios on the GBP curves."""

    def test_pv01s_match_the_risk_functions(self):
        """The stacked Jacobian gives the same PV01s as market_quote_pv01."""
        problem, q = _problem(), jnp.asarray(_problem().q0)
        book = [_swap(8, 6, 0.025), _swap(5, 0, 0.01, pay_fixed=False)]
        hedges = [_swap(5), _swap(10)]
        result = hedge_from_quotes(problem, book, hedges, q)
        np.testing.assert_allclose(np.asarray(result["book_pv01"]),
                                   np.asarray(portfolio_market_quote_pv01(problem, book, q)),
                                   rtol=1e-10, atol=1e-8)
        for j, hedge in enumerate(hedges):
            np.testing.assert_allclose(np.asarray(result["hedge_pv01"][:, j]),
                                       np.asarray(market_quote_pv01(problem, hedge, q)),
                                       rtol=1e-10, atol=1e-8)

    def test_hedge_with_its_own_instruments_leaves_no_risk(self):
        """A book of the 5y and 10y swaps, hedged with the same swaps, nets to zero."""
        problem, q = _problem(), jnp.asarray(_problem().q0)
        book = [_swap(5, coupon=0.012), _swap(10, coupon=0.012, pay_fixed=False)]
        result = hedge_from_quotes(problem, book, [_swap(5, coupon=0.012), _swap(10, coupon=0.012)], q)
        np.testing.assert_allclose(np.asarray(result["ratios"]), [-1.0, 1.0], atol=1e-10)
        np.testing.assert_allclose(np.asarray(result["residual_pv01"]), 0.0, atol=1e-6)

    def test_hedge_ratios_are_differentiable_in_the_quotes(self):
        """jacfwd of the ratios with respect to the quotes matches a central difference."""
        problem, q = _problem(), jnp.asarray(_problem().q0)
        book, hedges = [_swap(8, 6, 0.025)], [_swap(5), _swap(10)]

        def ratios(quotes):
            """Hedge ratios of the 8y book in 5y and 10y swaps, at the given quotes."""
            return hedge_from_quotes(problem, book, hedges, quotes)["ratios"]

        J = np.asarray(jax.jit(jax.jacfwd(ratios))(q))
        self.assertTrue(np.all(np.isfinite(J)))
        i, h = list(problem.quote_labels).index("GBP-IRS6M-10Y"), 1e-6
        e = jnp.zeros_like(q).at[i].set(h)
        bumped = (np.asarray(ratios(q + e)) - np.asarray(ratios(q - e))) / (2 * h)
        np.testing.assert_allclose(J[:, i], bumped, rtol=1e-5, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
