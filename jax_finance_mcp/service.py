"""
The service layer: market units in, labelled plain dicts out.

No MCP imports, so a REST or GraphQL front end can call the same functions.
Every number comes from the JAX kernels in `jax_finance` and `pv01_jax`;
nothing here adds maths. The kernels are wrapped in `jax.jit` at module
level, so their compiled programs live as long as the process.

Errors in the caller's inputs raise `InputError`, whose message is meant for
the agent to read and correct.
"""

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

import jax_finance  # noqa: F401  (turns on jax_enable_x64)
import pv01_jax  # noqa: F401  (turns on jax_enable_x64)
from jax_finance import sabr_risk
from jax_finance.black import (
    batch_price_and_greeks,
    black_price,
    black_price_from_spot,
    compute_greeks_single,
)
from jax_finance.sabr import calibrate_sabr, sabr_implied_vol
from jax_finance.sabr_greeks import HESSIAN_LABELS, sabr_density, sabr_greeks as _sabr_greeks
from jax_finance.sabr_risk import QUOTE_LABELS, smile_from_quotes
from pv01_jax import risk as rates_risk
from pv01_jax.calibrate import calibrate_with_info
from pv01_jax.hedge import hedge_ratios
from pv01_jax.resolve import resolve_swap
from pv01_product.conventions import BuySell
from pv01_product.resolved_trades import create_test_swap

from . import ids, market
from . import blog_examples as _blog
from .models import BlackGreeksOption, BlackOption, FxOption, HedgeSwap, Smile, Swap
from .units import BP, PERCENT, VOL_POINT, InputError, notional_amount, tenor_months, tenor_years

DEFAULT_CURVE_ID = f"{ids.BASE_MARKET}:linear"

# Largest par-rate residual (decimal) accepted as a converged curve fit.
CURVE_TOLERANCE = 1e-10

# Smile points, in the order `smile_from_quotes` returns them.
SMILE_POINTS = ("atm", "25d_call", "25d_put", "10d_call", "10d_put")

# SABR fit settings: the same as `sabr_risk.calibrate_sabr_from_quotes`.
_SABR_LR, _SABR_STEPS, _SABR_NEWTON_STEPS = 1e-2, 1200, 20

_calibrate_curves = jax.jit(calibrate_with_info)
_swap_pv = jax.jit(rates_risk.pv_from_quotes)
_swap_pv01 = jax.jit(rates_risk.market_quote_pv01)
_parallel_pv01 = jax.jit(rates_risk.parallel_pv01)
_cross_gamma = jax.jit(rates_risk.cross_gamma)
_portfolio_pv01 = jax.jit(rates_risk.portfolio_market_quote_pv01)
_hedge_ratios = jax.jit(hedge_ratios, static_argnames="ridge")
_sabr_density = jax.jit(sabr_density)
_black_one = jax.jit(compute_greeks_single, static_argnames="is_call")
_fx_pv = jax.jit(sabr_risk.pv_from_quotes, static_argnames="is_call")
_fx_vega = jax.jit(sabr_risk.market_quote_vega, static_argnames="is_call")
_fx_gamma = jax.jit(sabr_risk.market_quote_gamma, static_argnames="is_call")
_fx_jacobian = jax.jit(sabr_risk.market_quote_parameter_jacobian)
_fx_fit = jax.jit(sabr_risk.calibrate_sabr_from_quotes)


# Black-76 as a function of one input vector, so one jax.grad / jax.hessian /
# third-order jacfwd covers every input. Forward form: (F, K, T, r, sigma);
# spot form: (S, K, T, r_d, r_f, sigma).
def _black_forward(x, is_call):
    return black_price(x[0], x[1], x[2], x[3], x[4], is_call)


def _black_spot(x, is_call):
    return black_price_from_spot(x[0], x[1], x[2], x[3], x[4], x[5], is_call)


def _derivatives(fn):
    return {
        0: jax.jit(fn, static_argnames="is_call"),
        1: jax.jit(jax.grad(fn), static_argnames="is_call"),
        2: jax.jit(jax.hessian(fn), static_argnames="is_call"),
        3: jax.jit(jax.jacfwd(jax.hessian(fn)), static_argnames="is_call"),
    }


_BLACK = {"forward": _derivatives(_black_forward), "spot": _derivatives(_black_spot)}


# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------

def list_market_data() -> dict:
    """
    The market data and conventions: GBP curve quotes (percent) by label,
    interpolators, the default curve_id and its format, the EUR/USD smiles,
    and the units every tool uses.
    """
    problem =market.gbp_problem("linear")  # the quotes are the same for every interpolator
    rates = [
        {
            "name": curve.name,
            "role": "discount" if curve.name == problem.discount_curve else "forward",
            "quotes_pct": {
                label: float(problem.q0[i]) / PERCENT
                for i, label in zip(range(*curve.param_slice), curve.labels)
            },
        }
        for curve in problem.curves
    ]
    return {
        "rates": {
            "currency": "GBP",
            "valuation_date": market.RATES_VALUATION_DATE.isoformat(),
            "interpolators": list(ids.INTERPOLATORS),
            "default_curve_id": DEFAULT_CURVE_ID,
            "curve_id_format": f"{ids.BASE_MARKET}:<interpolator>[:<quote label>=<shift bp>,...]",
            "curves": rates,
            "swap_conventions": "GBP fixed 6M vs LIBOR 6M, starting `start` after spot, "
                                "for a whole number of years",
        },
        "fx": market.fx_summary(),
        "units": {
            "rate quotes": "percent; shifts in bp",
            "vol quotes": "vol points (6.59 means 6.59%); shifts in vol points",
            "pv01": "GBP per bp, per quote",
            "cross_gamma": "GBP per bp^2; second-order P&L is 0.5 * d' G d with d in bp",
            "fx vega": "USD per vol point, per quote",
        },
        "resources": RESOURCES,
    }


# The MCP resources, by URI. The same content as these functions return, for
# clients that show resources to the agent; list_market_data stays for those
# that don't.
RATES_MARKET_URI = f"market://{ids.BASE_MARKET}/curves"
FX_MARKET_URI = "market://eurusd/smiles"
CURVES_URI_TEMPLATE = "curves://{+curve_id}"

RESOURCES = {
    RATES_MARKET_URI: "GBP curve definitions: each curve's role, day count, extrapolation, "
                      "interpolator per setting, and nodes with instrument type, convention, "
                      "tenor and base quote",
    FX_MARKET_URI: "EUR/USD smiles: per tenor the forward, expiry, five quotes, and the five "
                   "smile points' strikes and vols",
    CURVES_URI_TEMPLATE: "Calibrated curve nodes (quote and zero rate) for a curve_id, e.g. "
                         f"curves://{DEFAULT_CURVE_ID}",
}

_INTERPOLATOR_NOTES = {
    "linear": "linear in zero rate",
    "dq": "double quadratic",
    "ncs": "natural cubic spline",
}


def rates_market() -> dict:
    """
    The GBP curve definitions and base quotes, for the market resource: the
    curve group, each curve's role and settings, the interpolator each
    setting uses, and every node's instrument, convention, tenor, time in
    years and quote in percent.
    """
    problem = market.gbp_problem("linear")
    definitions = {name: market.gbp_definition(name) for name in ids.INTERPOLATORS}
    base = definitions["linear"]
    index = {label: i for i, label in enumerate(problem.quote_labels)}
    curves = []
    for spec in problem.curves:
        definition = base.curves[spec.name]
        settings = definition.settings
        curves.append({
            "name": spec.name,
            "role": "discount" if spec.name == problem.discount_curve else "forward",
            "used_for": [f"{e.curve_type} {e.reference}" for e in base.entries
                         if e.curve_name == spec.name],
            "value_type": settings.value_type,
            "day_count": settings.day_count,
            "extrapolation": {"left": settings.left_extrapolator,
                              "right": settings.right_extrapolator},
            "interpolator_by_setting": {
                name: d.curves[spec.name].settings.interpolator for name, d in definitions.items()
            },
            "nodes": [
                {
                    "label": node.label,
                    "instrument": node.node_type,
                    "convention": node.convention,
                    "tenor": node.time,
                    "time_years": float(x),
                    "quote_pct": float(problem.q0[index[node.label]]) / PERCENT,
                }
                for node, x in zip(definition.nodes, np.asarray(spec.x_nodes))
            ],
        })
    return {
        "currency": "GBP",
        "valuation_date": market.RATES_VALUATION_DATE.isoformat(),
        "curve_group": base.group_name,
        "interpolators": _INTERPOLATOR_NOTES,
        "default_curve_id": DEFAULT_CURVE_ID,
        "curve_id_format": f"{ids.BASE_MARKET}:<interpolator>[:<quote label>=<shift bp>,...]",
        "curves": curves,
    }


def fx_market() -> dict:
    """
    The EUR/USD market, for the market resource: spot, rates, and per tenor
    the forward, expiry, quotes (vol points) and the five smile points'
    strikes and vols, with the quoting conventions.
    """
    summary = market.fx_summary()
    for row in summary["tenors"]:
        s = market.fx_slice(row["tenor"])
        strikes, vols = smile_from_quotes(jnp.asarray(s.quotes), s.forward, s.expiry_years)
        row["smile_points"] = [
            {"point": p, "strike": float(k), "vol_pct": float(v) / VOL_POINT}
            for p, k, v in zip(SMILE_POINTS, np.asarray(strikes), np.asarray(vols))
        ]
    summary["conventions"] = ("forward deltas, premium unadjusted, delta-neutral ATM strike, "
                              "butterflies as smile strangles; prices in USD per EUR")
    return summary


def curve_nodes(curve_id: str) -> dict:
    """
    The calibrated nodes for a curve_id, for the curves:// resource: the
    same content as calibrate_curves, keyed by the canonical ID.
    """
    interpolator, shifts = ids.decode(curve_id)
    return calibrate_curves(interpolator, shifts)


# --------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------

def _shifted_quotes(problem, shifts_bp: Mapping[str, float]) -> jax.Array:
    index = {label: i for i, label in enumerate(problem.quote_labels)}
    q = np.array(problem.q0, dtype=np.float64)
    for label, bp in shifts_bp.items():
        q[index[label]] += float(bp) * BP
    return jnp.asarray(q)


@lru_cache(maxsize=256)
def _curve_set(curve_id: str) -> tuple[tuple[float, ...], int, float]:
    """
    Calibrate the curves a canonical ID describes. Returns plain data (node
    zero rates, Newton iterations, largest residual), so the cache could
    move to an external store unchanged.
    """
    interpolator, shifts = ids.decode(curve_id)
    problem = market.gbp_problem(interpolator)
    z, iterations, max_residual = _calibrate_curves(problem, _shifted_quotes(problem, shifts))
    return tuple(float(x) for x in np.asarray(z)), int(iterations), float(max_residual)


def _resolve_curve(curve_id: str | None):
    """(canonical ID, problem, quotes) for an ID, checking the fit converged."""
    interpolator, shifts = ids.decode(curve_id or DEFAULT_CURVE_ID)
    problem = market.gbp_problem(interpolator)
    canonical = ids.encode(interpolator, shifts, problem.quote_labels)
    _, _, max_residual = _curve_set(canonical)
    if not max_residual <= CURVE_TOLERANCE:
        raise InputError(
            f"curves {canonical} did not calibrate (largest residual {max_residual:.3g}); "
            "the shifts may be too large"
        )
    return canonical, problem, _shifted_quotes(problem, shifts)


def calibrate_curves(interpolator: str = "linear", shifts_bp: Mapping[str, float] | None = None) -> dict:
    """
    Calibrate the GBP curves with optional quote shifts (bp, by label).
    Returns the curve_id, convergence diagnostics, and each node's quote and
    zero rate in percent.
    """
    name =ids.interpolator_name(interpolator)
    problem = market.gbp_problem(name)
    curve_id = ids.encode(name, shifts_bp or {}, problem.quote_labels)
    _, shifts = ids.decode(curve_id)
    zero_rates, iterations, max_residual = _curve_set(curve_id)
    q = np.asarray(_shifted_quotes(problem, shifts))
    return {
        "curve_id": curve_id,
        "converged": max_residual <= CURVE_TOLERANCE,
        "newton_iterations": iterations,
        "max_residual": max_residual,
        "curves": [
            {
                "name": curve.name,
                "nodes": [
                    {
                        "quote_label": label,
                        "quote_pct": float(q[i]) / PERCENT,
                        "zero_rate_pct": zero_rates[i] / PERCENT,
                    }
                    for i, label in zip(range(*curve.param_slice), curve.labels)
                ],
            }
            for curve in problem.curves
        ],
    }


# --------------------------------------------------------------------------
# Swaps
# --------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _swap_arrays_cached(years: int, start_months: int, notional: float, rate: float, pay_fixed: bool):
    trade = create_test_swap(
        market.RATES_VALUATION_DATE,
        start_months,
        years,
        BuySell.BUY if pay_fixed else BuySell.SELL,  # BUY pays fixed
        notional,
        rate,
    )
    return resolve_swap(trade, market.RATES_VALUATION_DATE)


def _swap_arrays(swap: Swap):
    return _swap_arrays_cached(
        tenor_years(swap.tenor),
        tenor_months(swap.start),
        notional_amount(swap.notional.model_dump(), "GBP", 10_000_000.0),
        swap.fixed_rate_pct * PERCENT,
        swap.direction == "pay_fixed",
    )


def _labelled(problem, vector) -> dict[str, float]:
    return rates_risk.as_labelled(problem, vector)


def swap_pv01(swap: Swap, curve_id: str | None = None) -> dict:
    """PV (GBP) and market-quote PV01 (GBP per bp, by quote label) of one swap."""
    curve_id,problem, q = _resolve_curve(curve_id)
    arrays = _swap_arrays(swap)
    pv01 = _labelled(problem, _swap_pv01(problem, arrays, q))
    return {
        "curve_id": curve_id,
        "pv_gbp": float(_swap_pv(problem, arrays, q)),
        "pv01_gbp_per_bp": pv01,
        "total_pv01_gbp_per_bp": sum(pv01.values()),
    }


def parallel_pv01(swap: Swap, curve_id: str | None = None) -> dict:
    """PV change (GBP) of one swap for a 1bp move in every quote at once."""
    curve_id,problem, q = _resolve_curve(curve_id)
    return {
        "curve_id": curve_id,
        "parallel_pv01_gbp_per_bp": float(_parallel_pv01(problem, _swap_arrays(swap), q)),
    }


def cross_gamma(swap: Swap, curve_id: str | None = None, labels: Sequence[str] | None = None) -> dict:
    """
    Market-quote cross-gamma of one swap in GBP per bp^2, as a nested dict
    by label, restricted to `labels` if given.
    """
    curve_id,problem, q = _resolve_curve(curve_id)
    all_labels = list(problem.quote_labels)
    keep = list(labels) if labels else all_labels
    unknown = sorted(set(keep) - set(all_labels))
    if unknown:
        raise InputError(f"unknown quote labels {unknown}; see list_market_data")
    gamma = np.asarray(_cross_gamma(problem, _swap_arrays(swap), q))
    index = [all_labels.index(label) for label in keep]
    return {
        "curve_id": curve_id,
        "units": "GBP per bp^2",
        "gamma": {
            row: {col: float(gamma[i, j]) for col, j in zip(keep, index)}
            for row, i in zip(keep, index)
        },
    }


def portfolio_pv01(swaps: Sequence[Swap], curve_id: str | None = None) -> dict:
    """Total PV (GBP) and aggregate market-quote PV01 (GBP per bp) of several swaps."""
    if not swaps:
        raise InputError("at least one swap is required")
    curve_id, problem, q = _resolve_curve(curve_id)
    arrays = [_swap_arrays(s) for s in swaps]
    pv01 = _labelled(problem, _portfolio_pv01(problem, arrays, q))
    return {
        "curve_id": curve_id,
        "n_trades": len(arrays),
        "pv_gbp": sum(float(_swap_pv(problem, a, q)) for a in arrays),
        "pv01_gbp_per_bp": pv01,
        "total_pv01_gbp_per_bp": sum(pv01.values()),
    }


def _par_rate_pct(swap: Swap, problem, q) -> float:
    """The fixed rate (percent) that gives `swap` zero PV. PV is linear in the rate."""
    pv0 = float(_swap_pv(problem, _swap_arrays(swap.model_copy(update={"fixed_rate_pct": 0.0})), q))
    pv1 = float(_swap_pv(problem, _swap_arrays(swap.model_copy(update={"fixed_rate_pct": 1.0})), q))
    return pv0 / (pv0 - pv1)


def default_hedges() -> list[HedgeSwap]:
    """Spot-starting par swaps at every LIBOR 6M swap tenor on the curves."""
    labels = market.gbp_problem("linear").quote_labels
    return [HedgeSwap(tenor=label.rsplit("-", 1)[1].lower()) for label in labels
            if label.startswith("GBP-IRS6M-")]


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def hedge(book: Sequence[Swap], hedges: Sequence[HedgeSwap] | None = None,
          curve_id: str | None = None, ridge: float = 0.0) -> dict:
    """
    Notionals of the candidate swaps that best flatten the book's market-quote
    PV01, by least squares on the per-quote PV01s (pv01_jax.hedge). Reports
    each hedge trade, the risk before and after, and the hedge trades as swap
    specs, so `portfolio_pv01` on book plus hedges can confirm the residual.
    """
    if not book:
        raise InputError("the book needs at least one swap")
    if not ridge >= 0:
        raise InputError("ridge must be zero or positive")
    candidates = list(hedges) if hedges else default_hedges()
    curve_id, problem, q = _resolve_curve(curve_id)
    labels = list(problem.quote_labels)

    r = np.zeros(len(labels))
    book_pv = 0.0
    for swap in book:
        arrays = _swap_arrays(swap)
        r += np.asarray(_swap_pv01(problem, arrays, q))
        book_pv += float(_swap_pv(problem, arrays, q))

    specs, columns = [], []
    for candidate in candidates:
        source = "given" if candidate.fixed_rate_pct is not None else "par"
        rate = candidate.fixed_rate_pct if source == "given" else _par_rate_pct(
            Swap(**candidate.model_dump(exclude={"fixed_rate_pct"})), problem, q)
        swap = Swap(**{**candidate.model_dump(), "fixed_rate_pct": rate})
        arrays = _swap_arrays(swap)
        columns.append(np.asarray(_swap_pv01(problem, arrays, q)))
        specs.append((swap, source, float(_swap_pv(problem, arrays, q))))
    H = np.stack(columns, axis=1)

    w = np.asarray(_hedge_ratios(jnp.asarray(r), jnp.asarray(H), ridge=float(ridge)))
    residual = r + H @ w
    flip = {"pay_fixed": "receive_fixed", "receive_fixed": "pay_fixed"}
    trades, rows = [], []
    for (swap, source, pv), units, column in zip(specs, w, H.T):
        amount = abs(float(units)) * swap.notional.amount
        direction = swap.direction if units >= 0 else flip[swap.direction]
        trade = {"type": "swap", "tenor": swap.tenor, "start": swap.start,
                 "notional": {"amount": amount, "currency": "GBP"},
                 "fixed_rate_pct": swap.fixed_rate_pct, "direction": direction}
        trades.append(trade)
        rows.append({
            **{k: trade[k] for k in ("tenor", "start", "direction", "fixed_rate_pct")},
            "notional_gbp": amount,
            "rate_source": source,
            "units_of_candidate": float(units),
            "pv_gbp": float(units) * pv,
            "total_pv01_gbp_per_bp": float(units) * float(column.sum()),
        })
    largest = sorted(labels, key=lambda k: -abs(residual[labels.index(k)]))[:3]
    return {
        "curve_id": curve_id,
        "ridge": ridge,
        "book": {"n_trades": len(book), "pv_gbp": book_pv,
                 "pv01_gbp_per_bp": dict(zip(labels, map(float, r))),
                 "total_pv01_gbp_per_bp": float(r.sum()), "rms_pv01_gbp_per_bp": _rms(r)},
        "hedges": rows,
        "residual": {"pv01_gbp_per_bp": dict(zip(labels, map(float, residual))),
                     "total_pv01_gbp_per_bp": float(residual.sum()),
                     "rms_pv01_gbp_per_bp": _rms(residual),
                     "largest": {k: float(residual[labels.index(k)]) for k in largest}},
        "hedge_trades": trades,
        "check": "portfolio_pv01 on the book plus hedge_trades reproduces the residual PV01",
    }


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------

_GREEKS_UNITS = {
    "price": "per unit notional",
    "delta": "d price / d forward",
    "gamma": "d2 price / d forward^2",
    "vega": "per vol point",
    "theta": "per calendar day",
    "rho": "per 1% rate move",
}


def price_option(options: Sequence[BlackOption]) -> dict:
    """
    Black-76 price and Greeks per unit notional, in the order given. One
    option uses `compute_greeks_single`; several use `batch_price_and_greeks`,
    one batch per option type.
    """
    if not options:
        raise InputError("at least one option is required")
    results: list[dict | None] = [None] * len(options)
    if len(options) == 1:
        o = options[0]
        greeks = _black_one(o.forward, o.strike, o.expiry_years, o.rate_pct * PERCENT,
                            o.vol_pct * PERCENT, is_call=o.option_type == "call")
        results[0] = {k: float(v) for k, v in greeks.items()}
    else:
        for option_type in ("call", "put"):
            idx = [i for i, o in enumerate(options) if o.option_type == option_type]
            if not idx:
                continue
            column = lambda f: jnp.array([f(options[i]) for i in idx], dtype=jnp.float64)  # noqa: E731
            greeks = batch_price_and_greeks(
                column(lambda o: o.forward),
                column(lambda o: o.strike),
                column(lambda o: o.expiry_years),
                column(lambda o: o.rate_pct * PERCENT),
                column(lambda o: o.vol_pct * PERCENT),
                option_type=option_type,
            )
            for n, i in enumerate(idx):
                results[i] = {k: float(v[n]) for k, v in greeks.items()}
    return {"units": _GREEKS_UNITS, "results": results}


def _fit_smile(tenor: str, beta: float, exclude: Sequence[str]) -> dict:
    s = market.fx_slice(tenor)
    unknown = sorted(set(exclude) - set(SMILE_POINTS))
    if unknown:
        raise InputError(f"unknown smile points {unknown}; use {list(SMILE_POINTS)}")
    keep = np.array([p not in exclude for p in SMILE_POINTS])
    if keep.sum() < 3:
        raise InputError("SABR has three free parameters, so keep at least three smile points")

    strikes, vols = smile_from_quotes(jnp.asarray(s.quotes), s.forward, s.expiry_years)
    fit = calibrate_sabr(s.forward, strikes[keep], s.expiry_years, vols[keep], beta, _SABR_LR,
                         steps=_SABR_STEPS, newton_steps=_SABR_NEWTON_STEPS)
    n = len(SMILE_POINTS)
    model = sabr_implied_vol(jnp.full(n, s.forward), strikes, jnp.full(n, s.expiry_years),
                             fit["alpha"], fit["beta"], fit["rho"], fit["nu"])
    fitted_residuals = np.asarray(model - vols)[keep]
    arbitrage = _butterfly_check(s.forward, np.asarray(strikes), s.expiry_years,
                                 float(fit["alpha"]), float(fit["beta"]), float(fit["rho"]),
                                 float(fit["nu"]))
    return {
        "tenor": s.tenor,
        "expiry_years": s.expiry_years,
        "forward": s.forward,
        "alpha": float(fit["alpha"]),
        "beta": float(fit["beta"]),
        "rho": float(fit["rho"]),
        "nu": float(fit["nu"]),
        "converged": bool(fit["converged"]),
        "final_loss": float(fit["final_loss"]),
        "rmse_bp": float(np.sqrt(np.mean(fitted_residuals**2))) / VOL_POINT * 100,
        "points": [
            {
                "point": point,
                "strike": float(strikes[i]),
                "market_vol_pct": float(vols[i]) / VOL_POINT,
                "model_vol_pct": float(model[i]) / VOL_POINT,
                "residual_vol_points": float(model[i] - vols[i]) / VOL_POINT,
                "excluded": not bool(keep[i]),
            }
            for i, point in enumerate(SMILE_POINTS)
        ],
        "arbitrage": arbitrage,
    }


# Strike grid for the butterfly check: from 20% below the 10-delta put strike
# to 25% above the 10-delta call strike.
_DENSITY_GRID = (0.8, 1.25, 201)


def _butterfly_check(forward, strikes, expiry, alpha, beta, rho, nu) -> dict:
    """Where the fitted smile's risk-neutral density (by AD) is negative, if anywhere."""
    low, high, n = _DENSITY_GRID
    K = np.linspace(low * strikes.min(), high * strikes.max(), n)
    g = np.asarray(_sabr_density(forward, jnp.asarray(K), expiry, alpha, beta, rho, nu))
    # Far-wing densities are ~0; ignore rounding noise below 1e-10 of the peak.
    negative = g < -1e-10 * g.max()
    # Contiguous runs of negative density, as [first strike, last strike] pairs.
    edges = np.flatnonzero(np.diff(np.concatenate([[0], negative.astype(int), [0]])))
    intervals = [[float(K[a]), float(K[b - 1])] for a, b in zip(edges[::2], edges[1::2])]
    return {
        "butterfly_ok": not intervals,
        "min_density": float(g.min()),
        "min_density_strike": float(K[g.argmin()]),
        "negative_density_strikes": intervals or None,
        "strike_grid": {"from": float(K[0]), "to": float(K[-1]), "points": n},
        "method": "density d2C/dK2 of the undiscounted call at the SABR vol, by AD; negative "
                  "means a butterfly of calls in that strike range has negative cost",
    }


def _calendar_check(smiles: Sequence[dict]) -> dict:
    """ATM total variance (vol^2 * T) must not fall with expiry; list where it does."""
    variance = [(s["tenor"], (s["points"][0]["market_vol_pct"] / 100) ** 2 * s["expiry_years"])
                for s in smiles]
    falling = [{"from": a, "to": b, "total_variance": [va, vb]}
               for (a, va), (b, vb) in zip(variance, variance[1:]) if vb < va]
    return {"calendar_ok": not falling, "atm_total_variance": dict(variance),
            "decreasing": falling}


def calibrate_smile(tenor: str, beta: float = 1.0, exclude: Sequence[str] | None = None) -> dict:
    """
    SABR fit to the EUR/USD smile for one tenor, or every tenor with 'all'.
    `exclude` drops smile points from the fit; every point's residual (model
    minus market, vol points) is still reported. `rmse_bp` is over the fitted
    points, in bp of vol (1 bp = 0.01 vol points). Each fit carries a
    butterfly-arbitrage check on its density; 'all' adds a calendar check on
    ATM total variance.
    """
    exclude =list(exclude or [])
    if str(tenor).strip().lower() == "all":
        smiles = [_fit_smile(t, beta, exclude) for t in market.fx_tenors()]
        return {"pair": market.FX_PAIR, "smiles": smiles, "calendar": _calendar_check(smiles)}
    return {"pair": market.FX_PAIR, **_fit_smile(tenor, beta, exclude)}


def _fx_args(option: FxOption, quotes=None):
    s = market.fx_slice(option.tenor)
    q = jnp.asarray(s.quotes if quotes is None else quotes)
    return s, (q, s.forward, option.strike, s.expiry_years, s.rate_domestic, option.beta)


def fx_option_quote_vega(option: FxOption) -> dict:
    """
    PV (USD), sensitivity (USD per vol point) and cross-gamma (USD per vol
    point squared) to each EUR/USD smile quote, through the SABR calibration,
    scaled by the EUR notional.
    """
    notional =notional_amount(option.notional.model_dump(), "EUR", 1_000_000.0)
    s, args = _fx_args(option)
    is_call = option.option_type == "call"
    pv = float(_fx_pv(*args, is_call=is_call)) * notional
    vega = np.asarray(_fx_vega(*args, is_call=is_call)) * notional
    gamma = np.asarray(_fx_gamma(*args, is_call=is_call)) * notional
    if not (math.isfinite(pv) and np.all(np.isfinite(vega)) and np.all(np.isfinite(gamma))):
        raise InputError(f"the SABR fit for {s.tenor} did not converge")
    return {
        "pair": market.FX_PAIR,
        "tenor": s.tenor,
        "pv_usd": pv,
        "vega_usd_per_vol_point": dict(zip(QUOTE_LABELS, (float(v) for v in vega))),
        "total_vega_usd_per_vol_point": float(vega.sum()),
        "gamma_usd_per_vol_point2": _labelled_matrix(gamma, QUOTE_LABELS),
    }


def _labelled_matrix(matrix, rows, cols=None) -> dict[str, dict[str, float]]:
    cols = rows if cols is None else cols
    matrix = np.asarray(matrix)
    return {r: {c: float(matrix[i, j]) for j, c in enumerate(cols)} for i, r in enumerate(rows)}


# --------------------------------------------------------------------------
# Greeks
# --------------------------------------------------------------------------

def black_greeks(option: BlackGreeksOption, order: int = 2) -> dict:
    """
    Black-76 Greeks per unit notional up to `order` (1, 2 or 3), as raw
    derivatives plus the usual market units. From a forward: delta, dual
    delta, dV/dT, rho (forward held fixed) and vega. From spot and a foreign
    rate: spot delta and separate domestic and foreign rho. Order 2 adds the
    Hessian over every input except the strike, with gamma, vanna and volga
    named; order 3 adds speed, zomma, color and ultima.
    """
    if order not in (1, 2, 3):
        raise InputError("order must be 1, 2 or 3")
    is_call = option.option_type == "call"
    if option.forward is not None and option.spot is None:
        form = "forward"
        x = [option.forward, option.strike, option.expiry_years, option.rate_pct * PERCENT,
             option.vol_pct * PERCENT]
        labels = ("forward", "strike", "expiry", "rate", "vol")
    elif option.spot is not None and option.forward is None:
        if option.foreign_rate_pct is None:
            raise InputError("a spot-based option needs foreign_rate_pct")
        form = "spot"
        x = [option.spot, option.strike, option.expiry_years, option.rate_pct * PERCENT,
             option.foreign_rate_pct * PERCENT, option.vol_pct * PERCENT]
        labels = ("spot", "strike", "expiry", "rate_domestic", "rate_foreign", "vol")
    else:
        raise InputError("give exactly one of forward or spot")
    x = jnp.asarray(x, dtype=jnp.float64)
    fns = _BLACK[form]
    g = dict(zip(labels, (float(v) for v in fns[1](x, is_call=is_call))))
    underlying = labels[0]

    if form == "forward":
        first = {"delta": g["forward"], "dual_delta": g["strike"], "dprice_dT": g["expiry"],
                 "rho": g["rate"], "vega": g["vol"]}
        market_units = {"rho_per_1pct": PERCENT * g["rate"]}
    else:
        first = {"spot_delta": g["spot"], "dual_delta": g["strike"], "dprice_dT": g["expiry"],
                 "domestic_rho": g["rate_domestic"], "foreign_rho": g["rate_foreign"],
                 "vega": g["vol"]}
        market_units = {"domestic_rho_per_1pct": PERCENT * g["rate_domestic"],
                        "foreign_rho_per_1pct": PERCENT * g["rate_foreign"]}
    market_units.update({"vega_per_vol_point": VOL_POINT * g["vol"],
                         "theta_per_day": -g["expiry"] / 365.0})
    result = {
        "inputs": {"form": form, **dict(zip(labels, (float(v) for v in x)))},
        "price": float(fns[0](x, is_call=is_call)),
        "first_order": first,
        "market_units": market_units,
        "units": "per unit notional; first, second and third order are raw derivatives in "
                 "decimal rates and vols (vega per 1.00 of vol, rho per 1.00 of rate); "
                 "market_units scales them to per vol point, per 1% and per calendar day",
    }
    i = {label: n for n, label in enumerate(labels)}
    if order >= 2:
        keep = [label for label in labels if label != "strike"]
        H = np.asarray(fns[2](x, is_call=is_call))
        sub = H[np.ix_([i[k] for k in keep], [i[k] for k in keep])]
        result["second_order"] = {
            "gamma": float(H[i[underlying], i[underlying]]),
            "vanna": float(H[i[underlying], i["vol"]]),
            "volga": float(H[i["vol"], i["vol"]]),
            "hessian": _labelled_matrix(sub, keep),
        }
    if order == 3:
        D = np.asarray(fns[3](x, is_call=is_call))
        u, v, t = i[underlying], i["vol"], i["expiry"]
        result["third_order"] = {
            "speed": float(D[u, u, u]),
            "zomma": float(D[u, u, v]),
            "color": float(D[u, u, t]),
            "ultima": float(D[v, v, v]),
            "definitions": f"speed d3V/d{underlying}3, zomma d3V/d{underlying}2 dvol, "
                           f"color d3V/d{underlying}2 dT (gamma's change per year of expiry), "
                           "ultima d3V/dvol3",
        }
    return result


def _resolve_smile(smile: Smile, need_rate: bool, need_quotes: bool = True):
    """
    (quotes as decimals or None, forward, expiry, rate or None, inputs echo)
    for a Smile. Quotes may be missing only when `need_quotes` is false.
    """
    if smile.tenor is not None:
        base = market.fx_slice(smile.tenor)
        quotes = dict(zip(QUOTE_LABELS, base.quotes))
        forward, expiry, rate = base.forward, base.expiry_years, base.rate_domestic
    else:
        quotes, forward, expiry, rate = {}, None, None, None
    overrides = smile.quotes_vol_points or {}
    unknown = sorted(set(overrides) - set(QUOTE_LABELS))
    if unknown:
        raise InputError(f"unknown smile quotes {unknown}; use {list(QUOTE_LABELS)}")
    quotes.update({k: VOL_POINT * float(v) for k, v in overrides.items()})
    forward = smile.forward if smile.forward is not None else forward
    expiry = smile.expiry_years if smile.expiry_years is not None else expiry
    rate = smile.rate_pct * PERCENT if smile.rate_pct is not None else rate
    missing = [name for name, v in (("forward", forward), ("expiry_years", expiry)) if v is None]
    absent = [f"quotes_vol_points.{k}" for k in QUOTE_LABELS if k not in quotes]
    if need_quotes or len(absent) < len(QUOTE_LABELS):
        missing += absent  # a partial set of quotes is always an error
    if need_rate and rate is None:
        missing.append("rate_pct")
    if missing:
        raise InputError(f"give a tenor or these inputs: {missing}")
    q = None if absent else jnp.asarray([quotes[k] for k in QUOTE_LABELS])
    echo = {
        "tenor": smile.tenor,
        "forward": float(forward),
        "expiry_years": float(expiry),
        "rate_pct": None if rate is None else float(rate) / PERCENT,
        "beta": smile.beta,
        "quotes_vol_points": None if q is None else {
            k: float(v) / VOL_POINT for k, v in zip(QUOTE_LABELS, q)},
    }
    return q, float(forward), float(expiry), rate, echo


def _resolve_strike(strike, q, forward, expiry) -> tuple[float, str | None]:
    if isinstance(strike, str):
        point = strike.strip().lower()
        if point not in SMILE_POINTS:
            raise InputError(f"strike {strike!r} is not a number or one of {list(SMILE_POINTS)}")
        if q is None:
            raise InputError("a smile-point strike needs the smile quotes; give a tenor or "
                             "quotes_vol_points, or a numeric strike")
        strikes, _ = smile_from_quotes(q, forward, expiry)
        return float(strikes[SMILE_POINTS.index(point)]), point
    return float(strike), None


def _sabr_parameters(q, forward, expiry, beta) -> tuple[float, float, float]:
    alpha, rho, nu = (float(v) for v in _fx_fit(q, forward, expiry, beta))
    if not all(math.isfinite(v) for v in (alpha, rho, nu)):
        raise InputError("the SABR fit did not converge for this smile")
    return alpha, rho, nu


def sabr_greeks(smile: Smile, strike, option_type: str = "call") -> dict:
    """
    SABR Greeks through the formula, per unit notional, with (alpha, rho, nu)
    calibrated to the smile, or as given in `smile.parameters`: price, the
    SABR vol at the strike, the naive, SABR and Bartlett deltas, dV/dalpha,
    dV/drho, dV/dnu, and the Hessian in (F, alpha, rho, nu). Raw derivatives.
    """
    fixed = smile.parameters
    q, forward, expiry, rate, echo = _resolve_smile(
        smile, need_rate=True, need_quotes=fixed is None or isinstance(strike, str))
    K, point = _resolve_strike(strike, q, forward, expiry)
    if fixed is None:
        alpha, rho, nu = _sabr_parameters(q, forward, expiry, smile.beta)
    else:
        alpha, rho, nu = fixed.alpha, fixed.rho, fixed.nu
    g = _sabr_greeks(forward, K, expiry, rate, alpha, smile.beta, rho, nu,
                     is_call=option_type == "call")
    return {
        "inputs": {**echo, "strike": K, "smile_point": point, "option_type": option_type},
        "parameters": {"alpha": alpha, "beta": smile.beta, "rho": rho, "nu": nu,
                       "source": "calibrated" if fixed is None else "given"},
        "price": float(g["price"]),
        "vol_pct": float(g["vol"]) / PERCENT,
        "deltas": {"naive": float(g["naive_delta"]), "sabr": float(g["sabr_delta"]),
                   "bartlett": float(g["bartlett_delta"])},
        "parameter_sensitivities": {"dV_dalpha": float(g["dV_dalpha"]),
                                    "dV_drho": float(g["dV_drho"]),
                                    "dV_dnu": float(g["dV_dnu"])},
        "hessian": _labelled_matrix(g["hessian"], HESSIAN_LABELS),
        "units": "per unit notional (USD per EUR for EUR/USD); raw derivatives. naive: Black "
                 "delta at a fixed vol; sabr: alpha fixed, the vol moves along the backbone; "
                 "bartlett: sabr plus the alpha move implied by rho",
    }


def sabr_quote_risk(smile: Smile, strike=None, option_type: str = "call") -> dict:
    """
    Risk through the SABR calibration, by the implicit function theorem: the
    change in (alpha, rho, nu) per vol point in each quote, and with a strike,
    the option's price, vega to each quote per vol point and quote cross-gamma
    per vol point squared, per unit notional.
    """
    if smile.parameters is not None:
        raise InputError("sabr_quote_risk differentiates through the fit to the quotes, so it "
                         "can't take fixed parameters; leave smile.parameters out")
    q, forward, expiry, rate, echo = _resolve_smile(smile, need_rate=strike is not None)
    alpha, rho, nu = _sabr_parameters(q, forward, expiry, smile.beta)
    J = _fx_jacobian(q, forward, expiry, smile.beta)
    result = {
        "inputs": echo,
        "parameters": {"alpha": alpha, "beta": smile.beta, "rho": rho, "nu": nu},
        "parameter_jacobian_per_vol_point": _labelled_matrix(J, ("alpha", "rho", "nu"),
                                                             QUOTE_LABELS),
    }
    if strike is not None:
        K, point = _resolve_strike(strike, q, forward, expiry)
        args = (q, forward, K, expiry, rate, smile.beta)
        is_call = option_type == "call"
        vega = np.asarray(_fx_vega(*args, is_call=is_call))
        result["inputs"].update({"strike": K, "smile_point": point, "option_type": option_type})
        result["price"] = float(_fx_pv(*args, is_call=is_call))
        result["vega_per_vol_point"] = dict(zip(QUOTE_LABELS, (float(v) for v in vega)))
        result["gamma_per_vol_point2"] = _labelled_matrix(_fx_gamma(*args, is_call=is_call),
                                                          QUOTE_LABELS)
    return result


def blog_examples(example_id: str | None = None) -> dict:
    """
    The blog posts' worked examples as tool calls, with the values each post
    prints, so an agent can reproduce a post and check its numbers.
    """
    examples = _blog.list_examples(example_id)
    if example_id is not None and not examples:
        raise InputError(f"no blog example {example_id!r}; call blog_examples without an id")
    return {
        "how_to_use": "Make each call with its arguments unchanged, then compare the value at "
                      "each published path (dots between keys, numbers for list items, "
                      "[key=value] to pick a list item) with the published value at its printed "
                      "decimals.",
        "examples": examples,
    }


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------

def _what_if_swap(swap: Swap, shifts: Mapping[str, float], curve_id: str | None) -> dict:
    base_id, problem, q_base = _resolve_curve(curve_id)
    interpolator, base_shifts = ids.decode(base_id)
    unknown = sorted(set(shifts) - set(problem.quote_labels))
    if unknown:
        raise InputError(f"unknown quote labels {unknown}; see list_market_data")
    combined = dict(base_shifts)
    for label, bp in shifts.items():
        combined[label] = combined.get(label, 0.0) + float(bp)
    scenario_id = ids.encode(interpolator, combined, problem.quote_labels)
    arrays = _swap_arrays(swap)
    pv_base = float(_swap_pv(problem, arrays, q_base))
    try:
        scenario_id, _, q_scenario = _resolve_curve(scenario_id)
    except InputError as exc:
        return {"status": "failed", "instrument": "swap", "reason": str(exc)}
    pv_scenario = float(_swap_pv(problem, arrays, q_scenario))
    return {
        "status": "ok",
        "instrument": "swap",
        "base_curve_id": base_id,
        "scenario_curve_id": scenario_id,
        "shifts_bp": dict(shifts),
        "pv_base_gbp": pv_base,
        "pv_scenario_gbp": pv_scenario,
        "pv_change_gbp": pv_scenario - pv_base,
    }


def _what_if_fx(option: FxOption, shifts: Mapping[str, float]) -> dict:
    unknown = sorted(set(shifts) - set(QUOTE_LABELS))
    if unknown:
        raise InputError(f"unknown smile quotes {unknown}; use {list(QUOTE_LABELS)}")
    notional = notional_amount(option.notional.model_dump(), "EUR", 1_000_000.0)
    s = market.fx_slice(option.tenor)
    shifted = tuple(
        q + VOL_POINT * float(shifts.get(label, 0.0)) for label, q in zip(QUOTE_LABELS, s.quotes)
    )
    is_call = option.option_type == "call"
    pv_base = float(_fx_pv(*_fx_args(option)[1], is_call=is_call)) * notional
    pv_scenario = float(_fx_pv(*_fx_args(option, shifted)[1], is_call=is_call)) * notional
    if not (math.isfinite(pv_base) and math.isfinite(pv_scenario)):
        which = "base" if not math.isfinite(pv_base) else "scenario"
        return {"status": "failed", "instrument": "fx_option",
                "reason": f"the SABR fit for the {which} {s.tenor} smile did not converge"}
    return {
        "status": "ok",
        "instrument": "fx_option",
        "pair": market.FX_PAIR,
        "tenor": s.tenor,
        "shifts_vol_points": dict(shifts),
        "quotes_scenario_vol_points": {
            label: q / VOL_POINT for label, q in zip(QUOTE_LABELS, shifted)
        },
        "pv_base_usd": pv_base,
        "pv_scenario_usd": pv_scenario,
        "pv_change_usd": pv_scenario - pv_base,
    }


def what_if(instrument: Swap | FxOption, shifts: Mapping[str, float],
            curve_id: str | None = None) -> dict:
    """
    Full revaluation under shifted quotes. A swap takes bp shifts by curve
    quote label, added to any in `curve_id`; an FX option takes vol-point
    shifts by smile quote. A market that doesn't calibrate gives
    status 'failed' with a reason, never a number.
    """
    if isinstance(instrument, Swap):
        return _what_if_swap(instrument, shifts, curve_id)
    if curve_id is not None:
        raise InputError("curve_id applies to swaps only; FX options use the EURUSD smile")
    return _what_if_fx(instrument, shifts)


__all__ = [
    "DEFAULT_CURVE_ID",
    "SMILE_POINTS",
    "RATES_MARKET_URI",
    "FX_MARKET_URI",
    "CURVES_URI_TEMPLATE",
    "RESOURCES",
    "list_market_data",
    "rates_market",
    "fx_market",
    "curve_nodes",
    "calibrate_curves",
    "swap_pv01",
    "parallel_pv01",
    "cross_gamma",
    "portfolio_pv01",
    "default_hedges",
    "hedge",
    "price_option",
    "calibrate_smile",
    "fx_option_quote_vega",
    "what_if",
    "black_greeks",
    "sabr_greeks",
    "sabr_quote_risk",
    "blog_examples",
]
