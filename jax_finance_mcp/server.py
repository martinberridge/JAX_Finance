"""
The MCP front end: one thin, read-only tool per service function.

Each tool's docstring is what the agent reads, so it states the units.
Input errors from the service layer become `ToolError`s, whose messages the
agent sees and can act on. Any other exception reaches the agent only as
"Error executing tool <name>".
"""

import functools
import logging
import time
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp_types import ToolAnnotations

from . import prompts, service
from .models import (
    BlackGreeksOption,
    BlackOption,
    FxOption,
    HedgeSwap,
    Instrument,
    Smile,
    StrikeSpec,
    Swap,
)
from .units import InputError

INSTRUCTIONS = """\
Pricing and risk from JAX kernels with exact automatic-differentiation sensitivities.
Read-only: nothing here books or changes trades. Never compute prices or risk yourself;
call a tool and explain what it returns.

Start with list_market_data to see the quote labels, tenors and units. The same market
data is also served as resources: market://gbp-20160801/curves (curve definitions and
quotes), market://eurusd/smiles (smile quotes, strikes and vols) and curves://{curve_id}
(calibrated nodes).
Rates: GBP OIS discount and LIBOR 6M forward curves on 2016-08-01. A curve_id names a
curve set (interpolator plus any quote shifts in bp) and can be passed to any rates tool.
FX: EUR/USD smiles, one SABR fit per tenor.

Hedging: hedge returns the least-squares hedge of a swap book's PV01 with candidate swaps
(default: par swaps at every LIBOR 6M tenor); confirm it with portfolio_pv01 on the book
plus the returned hedge_trades, and explain the residual risk.

Workflows are also served as prompts: pnl_explain, hedge_book, calibration_qa,
explain_greeks.

P&L explain for a scenario: the first-order estimate is sum(pv01 * shift_bp) (swaps) or
sum(vega * shift_vol_points) (FX options); add 0.5 * d' G d with G from cross_gamma
(swaps, restricted to the shifted labels) or gamma_usd_per_vol_point2 from
fx_option_quote_vega (FX). Compare with what_if, the full revaluation, and report the gap.

Greeks: black_greeks (Black-76 to third order, from a forward or from FX spot),
sabr_greeks (naive, SABR and Bartlett deltas and parameter risk, through the formula) and
sabr_quote_risk (parameter and price sensitivities to the smile quotes, through the
calibration). These take explicit inputs, so they can reproduce the blog posts exactly:
blog_examples lists each post's worked examples as ready-made calls with the values the
post prints. Make the calls unchanged and check every published value.
"""

server = MCPServer(name="jax-finance", instructions=INSTRUCTIONS)

log = logging.getLogger(__name__)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def _arguments(kwargs, limit: int = 500) -> str:
    text = repr(kwargs)
    return text if len(text) <= limit else text[:limit] + "..."


def _tool(fn):
    """
    Register `fn` as a read-only tool. Input errors go back to the agent;
    every call is logged with its duration, and failures with their arguments
    (and a stack trace if unexpected).
    """

    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except InputError as exc:
            log.warning("tool %s rejected input: %s; arguments %s",
                        fn.__name__, exc, _arguments(kwargs))
            raise ToolError(str(exc)) from exc
        except Exception:
            log.exception("tool %s failed; arguments %s", fn.__name__, _arguments(kwargs))
            raise
        log.info("tool %s ok in %.1f ms", fn.__name__, 1000 * (time.perf_counter() - start))
        return result

    server.tool(annotations=_READ_ONLY)(_wrapper)
    return fn


def _resource(uri: str):
    """
    Register a function as the JSON resource at `uri` (a URI template if it
    has parameters). Input errors become `ResourceError`s, whose messages the
    client sees; reads are logged like tool calls.
    """

    def _register(fn):
        @functools.wraps(fn)
        def _wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except InputError as exc:
                log.warning("resource %s rejected input: %s; arguments %s",
                            uri, exc, _arguments(kwargs))
                raise ResourceError(str(exc)) from exc
            except Exception:
                log.exception("resource %s failed; arguments %s", uri, _arguments(kwargs))
                raise
            log.info("resource %s ok in %.1f ms", uri, 1000 * (time.perf_counter() - start))
            return result

        server.resource(uri, name=fn.__name__, description=service.RESOURCES[uri],
                        mime_type="application/json")(_wrapper)
        return fn

    return _register


@_resource(service.RATES_MARKET_URI)
def gbp_curves() -> dict[str, Any]:
    """The GBP curve definitions and base quotes on 2016-08-01."""
    return service.rates_market()


@_resource(service.FX_MARKET_URI)
def eurusd_smiles() -> dict[str, Any]:
    """The EUR/USD smile quotes, forwards, strikes and vols by tenor."""
    return service.fx_market()


@_resource(service.CURVES_URI_TEMPLATE)
def curve_nodes(curve_id: str) -> dict[str, Any]:
    """The calibrated curve nodes for a curve_id."""
    return service.curve_nodes(curve_id)


@_tool
def list_market_data() -> dict[str, Any]:
    """The market data and conventions: GBP curve quotes and labels, interpolators, the
    default curve_id, EUR/USD tenors with forwards and smile quotes, and units."""
    return service.list_market_data()


@_tool
def calibrate_curves(interpolator: str = "linear",
                     shifts_bp: dict[str, float] | None = None) -> dict[str, Any]:
    """Calibrate the GBP curves, optionally with quote shifts in bp keyed by quote label.
    Returns the curve_id to pass to other rates tools, convergence, and each node's quote
    and zero rate in percent. interpolator: 'linear', 'dq' (double quadratic) or 'ncs'
    (natural cubic spline)."""
    return service.calibrate_curves(interpolator, shifts_bp)


@_tool
def swap_pv01(swap: Swap | None = None, curve_id: str | None = None) -> dict[str, Any]:
    """PV in GBP and market-quote PV01 in GBP per bp, one value per curve quote, from one
    reverse-mode pass through the calibration. swap defaults to the example 8y pay-fixed
    2.5% GBP 10m swap; curve_id defaults to the base linear curves."""
    return service.swap_pv01(swap or Swap(), curve_id)


@_tool
def parallel_pv01(swap: Swap | None = None, curve_id: str | None = None) -> dict[str, Any]:
    """PV change in GBP for a 1bp move in every curve quote at once (forward mode)."""
    return service.parallel_pv01(swap or Swap(), curve_id)


@_tool
def cross_gamma(swap: Swap | None = None, curve_id: str | None = None,
                labels: list[str] | None = None) -> dict[str, Any]:
    """Market-quote cross-gamma matrix in GBP per bp^2. Pass labels to restrict rows and
    columns to the quotes you shift; the second-order P&L is 0.5 * d' G d with d in bp."""
    return service.cross_gamma(swap or Swap(), curve_id, labels)


@_tool
def portfolio_pv01(swaps: list[Swap], curve_id: str | None = None) -> dict[str, Any]:
    """Total PV in GBP and aggregate market-quote PV01 in GBP per bp for a list of swaps,
    from one gradient of the total PV."""
    return service.portfolio_pv01(swaps, curve_id)


@_tool
def hedge(book: list[Swap], hedges: list[HedgeSwap] | None = None, curve_id: str | None = None,
          ridge: float = 0.0) -> dict[str, Any]:
    """Least-squares hedge of a swap book's market-quote PV01: the notional and direction
    of each candidate swap that minimises the residual PV01 (GBP per bp, summed in squares
    over all quotes). hedges defaults to spot-starting par swaps at every LIBOR 6M swap
    tenor; a candidate without fixed_rate_pct is struck at par. ridge (relative, e.g. 1e-4)
    stabilises near-duplicate candidates. Returns the book and residual PV01 by quote, the
    hedge trades, and hedge_trades ready to pass to portfolio_pv01 with the book as a
    check."""
    return service.hedge(book, hedges, curve_id, ridge)


@_tool
def price_option(options: list[BlackOption]) -> dict[str, Any]:
    """Black-76 price and Greeks per unit notional for one or more options: delta, gamma,
    vega per vol point, theta per day, rho per 1%. Rates and vols are in percent."""
    return service.price_option(options)


@_tool
def calibrate_smile(tenor: str, beta: float = 1.0,
                    exclude: list[str] | None = None) -> dict[str, Any]:
    """Fit SABR (alpha, rho, nu; fixed beta) to the EUR/USD smile for a tenor, or 'all'.
    Returns each smile point's strike, market and model vol in percent and residual in vol
    points, rmse_bp, and a butterfly-arbitrage check (negative density, by AD); 'all' adds
    a calendar check on ATM total variance. exclude drops points from the fit (atm,
    25d_call, 25d_put, 10d_call, 10d_put); their residuals are still reported, which shows
    how well the fit predicts them."""
    return service.calibrate_smile(tenor, beta, exclude)


@_tool
def fx_option_quote_vega(option: FxOption) -> dict[str, Any]:
    """PV in USD and sensitivity in USD per vol point to each EUR/USD smile quote (atm,
    rr25, bf25, rr10, bf10), taken through the SABR calibration."""
    return service.fx_option_quote_vega(option)


@_tool
def what_if(instrument: Instrument, shifts: dict[str, float],
            curve_id: str | None = None) -> dict[str, Any]:
    """Full revaluation of one instrument under shifted quotes: base PV, scenario PV and
    change. For a swap, shifts are bp keyed by curve quote label and add to any shifts
    already in curve_id. For an fx_option, shifts are vol points keyed by atm, rr25, bf25,
    rr10, bf10, and curve_id must be omitted. status is 'failed', with a reason, if the
    shifted market does not calibrate."""
    return service.what_if(instrument, shifts, curve_id)


@_tool
def black_greeks(option: BlackGreeksOption, order: int = 2) -> dict[str, Any]:
    """Black-76 Greeks per unit notional, order 1, 2 or 3. Give a forward, or for FX a
    spot plus foreign_rate_pct (then rates move the forward too: spot delta, domestic and
    foreign rho). First order: delta, dual delta, dV/dT, rho, vega as raw derivatives, plus
    market_units (vega per vol point, rho per 1%, theta per day). Order 2: Hessian with
    gamma, vanna, volga. Order 3: speed, zomma, color, ultima."""
    return service.black_greeks(option, order)


@_tool
def sabr_greeks(smile: Smile, strike: StrikeSpec,
                option_type: Literal["call", "put"] = "call") -> dict[str, Any]:
    """SABR Greeks through the formula, per unit notional, with alpha, rho, nu calibrated
    to the smile (a EUR/USD tenor, explicit inputs, or a tenor with overrides such as
    rate_pct), or fixed by smile.parameters (then forward, expiry_years and rate_pct are
    enough). Returns the SABR vol, three deltas (naive: Black at the SABR vol, held fixed;
    sabr: vol moves on the backbone; bartlett: plus the alpha move rho implies), dV/dalpha,
    dV/drho, dV/dnu and the Hessian in (F, alpha, rho, nu). strike can be a smile point,
    e.g. 'atm'."""
    return service.sabr_greeks(smile, strike, option_type)


@_tool
def sabr_quote_risk(smile: Smile, strike: StrikeSpec | None = None,
                    option_type: Literal["call", "put"] = "call") -> dict[str, Any]:
    """Risk through the SABR calibration (implicit function theorem): change in alpha, rho
    and nu per vol point in each smile quote; with a strike, also the price, vega per vol
    point and cross-gamma per vol point^2 to each quote, per unit notional."""
    return service.sabr_quote_risk(smile, strike, option_type)


@_tool
def blog_examples(example_id: str | None = None) -> dict[str, Any]:
    """The worked examples from the blog posts (Parts 3, 4, 6 and 7) as tool calls with
    the values each post prints. Use it to reproduce a post's numbers."""
    return service.blog_examples(example_id)


# --------------------------------------------------------------------------
# Workflow prompts (Claude Code lists them as /mcp__jax-finance__<name>)
# --------------------------------------------------------------------------

@server.prompt(title="P&L explain")
def pnl_explain(scenario: str) -> str:
    """Explain a scenario's P&L: PV01 or vega, gamma, full revaluation and the gap."""
    return prompts.pnl_explain(scenario)


@server.prompt(title="Hedge a swap book")
def hedge_book(book: str, hedge_instruments: str = "") -> str:
    """Hedge a swap book's PV01 with the hedge tool, check it and explain what's left."""
    return prompts.hedge_book(book, hedge_instruments)


@server.prompt(title="Calibration QA")
def calibration_qa(tenor: str = "all", beta: str = "1") -> str:
    """QA the EUR/USD SABR fits: residuals, arbitrage, a leave-one-out refit, a write-up."""
    return prompts.calibration_qa(tenor, beta)


@server.prompt(title="Explain a Greek with the blog's code")
def explain_greeks(question: str) -> str:
    """Answer a blog reader's question by running the posts' examples and quoting them."""
    return prompts.explain_greeks(question)


__all__ = ["server", "INSTRUCTIONS"]
