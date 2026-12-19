"""
The base market data the server prices against, loaded once per process.

Rates: Strata's GBP CalibrationInterpolationExample on 2016-08-01, an OIS
discount curve and a LIBOR 6M forward curve, in three interpolator settings.

FX: the sample EUR/USD market in `jax_finance.fx.data`. That data carries no
date, so expiries are measured from FX_VALUATION_DATE, a fixed assumption.
Leaving the date to `tenor_to_year_fraction`'s default (today) would make
every FX number change from day to day.
"""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import QuantLib as ql

from jax_finance.fx import get_forwards, tenor_to_year_fraction
from jax_finance.fx import data as fx_data
from jax_finance.sabr_risk import QUOTE_LABELS
from pv01_examples.common import VALUATION_DATE, load_example_inputs
from pv01_jax.resolve import resolve_calibration_problem

from .ids import INTERPOLATORS
from .units import VOL_POINT, InputError

RATES_VALUATION_DATE = VALUATION_DATE
FX_VALUATION_DATE = date(2026, 1, 2)  # assumed: the sample data has no date
FX_PAIR = "EURUSD"


@lru_cache(maxsize=None)
def _gbp_inputs(interpolator: str):
    config, market_data, _ = load_example_inputs(INTERPOLATORS[interpolator])
    return config, market_data


@lru_cache(maxsize=None)
def gbp_problem(interpolator: str):
    """The CalibrationProblem for one interpolator ('linear', 'dq' or 'ncs')."""
    return resolve_calibration_problem(*_gbp_inputs(interpolator), RATES_VALUATION_DATE)


def gbp_definition(interpolator: str):
    """The curve group definition (curves, settings, nodes) for one interpolator."""
    return _gbp_inputs(interpolator)[0]


@dataclass(frozen=True)
class FxSlice:
    """One EUR/USD expiry, with rates and vols as decimals."""

    tenor: str
    expiry_years: float
    forward: float
    quotes: tuple[float, ...]  # in the order of QUOTE_LABELS
    rate_domestic: float       # USD (SOFR): EUR/USD prices are in USD


def fx_tenors() -> list[str]:
    """The EUR/USD expiry tenors with smile quotes, shortest first."""
    return list(fx_data.atm)


@lru_cache(maxsize=None)
def fx_slice(tenor: str) -> FxSlice:
    """Forward, expiry, smile quotes and USD rate for one EUR/USD tenor."""
    key =str(tenor).strip().lower()
    if key not in fx_data.atm:
        raise InputError(f"EURUSD tenor {tenor!r} is not one of {fx_tenors()}")
    forwards = get_forwards(fx_data.spot, fx_data.FWD_Points)
    quotes_vol_points = (
        fx_data.atm[key],
        fx_data.rrs["25d"][key],
        fx_data.bfs["25d"][key],
        fx_data.rrs["10d"][key],
        fx_data.bfs["10d"][key],
    )
    valuation = ql.Date(FX_VALUATION_DATE.day, FX_VALUATION_DATE.month, FX_VALUATION_DATE.year)
    return FxSlice(
        tenor=key,
        expiry_years=float(tenor_to_year_fraction(key, valuation)),
        forward=float(forwards[key]),
        quotes=tuple(VOL_POINT * float(q) for q in quotes_vol_points),
        rate_domestic=float(fx_data.rates["sofr"]),  # already a decimal
    )


def fx_summary() -> dict:
    """The EUR/USD market in market units (vols in vol points, rates in percent)."""
    return {
        "pair": FX_PAIR,
        "valuation_date": FX_VALUATION_DATE.isoformat(),
        "valuation_date_note": "assumed; the sample data carries no date",
        "spot": fx_data.spot,
        "rate_domestic_pct": 100 * fx_data.rates["sofr"],
        "rate_foreign_pct": 100 * fx_data.rates["estr"],
        "quote_labels": list(QUOTE_LABELS),
        "tenors": [
            {
                "tenor": s.tenor,
                "expiry_years": s.expiry_years,
                "forward": s.forward,
                "quotes_vol_points": {
                    label: q / VOL_POINT for label, q in zip(QUOTE_LABELS, s.quotes)
                },
            }
            for s in (fx_slice(t) for t in fx_tenors())
        ],
    }


__all__ = [
    "RATES_VALUATION_DATE",
    "FX_VALUATION_DATE",
    "FX_PAIR",
    "gbp_problem",
    "gbp_definition",
    "FxSlice",
    "fx_tenors",
    "fx_slice",
    "fx_summary",
]
