"""
JIT warm-up. The first call to each kernel compiles it (seconds); later calls
take milliseconds. Warming up when the server starts moves that cost off the
agent's first questions.

Swap tenors change array shapes, so each tenor compiles separately. Set
JAX_FINANCE_MCP_WARM_TENORS (e.g. "8y,10y") to choose which to warm; quote
shifts never recompile.
"""

import logging
import os
import time

from . import ids, service
from .models import BlackGreeksOption, BlackOption, FxOption, Smile, Swap

log = logging.getLogger(__name__)

DEFAULT_TENORS = ("8y",)


def _timed(label: str, fn, *args, **kwargs):
    start = time.perf_counter()
    fn(*args, **kwargs)
    log.info("warm-up %-40s %6.2fs", label, time.perf_counter() - start)


def _warm_rates(interpolator: str, tenors) -> None:
    curve_id = f"{ids.BASE_MARKET}:{interpolator}"
    _timed(f"calibrate_curves {interpolator}", service.calibrate_curves, interpolator)
    for tenor in tenors:
        swap = Swap(tenor=tenor)
        tag = f"{interpolator} {tenor}"
        _timed(f"swap_pv01 {tag}", service.swap_pv01, swap, curve_id)
        _timed(f"parallel_pv01 {tag}", service.parallel_pv01, swap, curve_id)
        _timed(f"cross_gamma {tag}", service.cross_gamma, swap, curve_id)
        _timed(f"what_if {tag}", service.what_if, swap, {}, curve_id)


def warm_up(tenors=None) -> None:
    """
    Call every tool's kernels once, so they compile now, not on the agent's
    first question. Covers each interpolator for the given swap tenors
    (default: JAX_FINANCE_MCP_WARM_TENORS, else 8y), one FX tenor, Black,
    the Greek tools, and the default hedge candidates on the linear curves.
    Logs timings to stderr. A failure is logged, not raised: the kernels then
    compile on first use.
    """
    if tenors is None:
        env = os.environ.get("JAX_FINANCE_MCP_WARM_TENORS", "")
        tenors = [t.strip() for t in env.split(",") if t.strip()] or list(DEFAULT_TENORS)
    start = time.perf_counter()
    try:
        # The default (linear) curves and FX first (about 30s), then the Greek
        # tools and hedge candidates. dq and ncs compile more slowly (about
        # 90s together on a laptop CPU).
        _timed("list_market_data", service.list_market_data)
        _warm_rates("linear", tenors)
        option = FxOption(tenor="3m", strike=1.11)
        _timed("calibrate_smile 3m", service.calibrate_smile, "3m")
        _timed("fx_option_quote_vega 3m", service.fx_option_quote_vega, option)
        _timed("what_if fx_option 3m", service.what_if, option, {"atm": 0.0})
        _timed("price_option", service.price_option,
               [BlackOption(forward=1.1, strike=1.1, expiry_years=0.5, rate_pct=3.5, vol_pct=6.5)])
        for form in ({"forward": 1.085}, {"spot": 1.08, "foreign_rate_pct": 3.0}):
            _timed(f"black_greeks {next(iter(form))}", service.black_greeks,
                   BlackGreeksOption(**form, strike=1.08, expiry_years=0.25, rate_pct=5.0,
                                     vol_pct=10.0), 3)
        _timed("sabr_greeks 1y", service.sabr_greeks, Smile(tenor="1y"), "atm")
        _timed("sabr_quote_risk 1y", service.sabr_quote_risk, Smile(tenor="1y"), 1.15)
        # Each default hedge tenor is a new swap shape: about 35s on the linear curves.
        _timed("hedge (default candidates) linear", service.hedge, [Swap(tenor=tenors[0])])
        for interpolator in ids.INTERPOLATORS:
            if interpolator != "linear":
                _warm_rates(interpolator, tenors)
    except Exception:  # a failed warm-up must not take the server down
        log.exception("warm-up failed; kernels will compile on first use")
        return
    log.info("warm-up done in %.1fs", time.perf_counter() - start)


__all__ = ["warm_up", "DEFAULT_TENORS"]
