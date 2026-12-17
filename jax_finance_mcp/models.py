"""
Instrument inputs, in market units. Pydantic models, so any front end (MCP
now, REST or GraphQL later) gets the same validation and JSON schema.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class Notional(BaseModel):
    amount: float = Field(description="Notional amount, in `currency`")
    currency: str = Field(description="ISO currency code, e.g. 'GBP' or 'EUR'")


class Swap(BaseModel):
    """A GBP fixed 6M vs LIBOR 6M swap. The defaults are the example 8y swap."""

    type: Literal["swap"] = "swap"
    tenor: str = Field("8y", description="Length after the start date, whole years, e.g. '10y'")
    start: str = Field("6m", description="Forward start after spot, e.g. '0m' or '6m'")
    notional: Notional = Field(
        default_factory=lambda: Notional(amount=10_000_000.0, currency="GBP"),
        description="Must be in GBP",
    )
    fixed_rate_pct: float = Field(2.5, description="Fixed rate in percent, e.g. 2.5")
    direction: Literal["pay_fixed", "receive_fixed"] = "pay_fixed"


class FxOption(BaseModel):
    """A European EUR/USD option, priced off the SABR smile for its tenor."""

    type: Literal["fx_option"] = "fx_option"
    pair: Literal["EURUSD"] = "EURUSD"
    tenor: str = Field(description="Expiry tenor from list_market_data, e.g. '3m'")
    strike: float = Field(description="Strike, USD per EUR, e.g. 1.11")
    option_type: Literal["call", "put"] = "call"
    notional: Notional = Field(
        default_factory=lambda: Notional(amount=1_000_000.0, currency="EUR"),
        description="Must be in EUR",
    )
    beta: float = Field(1.0, description="SABR beta; 1 is the usual FX choice")


Instrument = Annotated[Swap | FxOption, Field(discriminator="type")]


class BlackOption(BaseModel):
    """A European option under Black-76, per unit notional."""

    forward: float
    strike: float
    expiry_years: float
    rate_pct: float = Field(description="Continuously compounded discount rate, percent")
    vol_pct: float = Field(description="Black volatility, percent, e.g. 6.59")
    option_type: Literal["call", "put"] = "call"


class BlackGreeksOption(BaseModel):
    """
    A European option under Black-76, per unit notional, given either a forward or,
    for FX, a spot and a foreign rate (F = S exp((r_d - r_f) T)).
    """

    forward: float | None = Field(None, description="Forward; give this or spot")
    spot: float | None = Field(None, description="FX spot; give this or forward")
    foreign_rate_pct: float | None = Field(
        None, description="Foreign (base currency) rate in percent; required with spot")
    strike: float
    expiry_years: float
    rate_pct: float = Field(description="Domestic discount rate, percent")
    vol_pct: float = Field(description="Black volatility, percent, e.g. 10")
    option_type: Literal["call", "put"] = "call"


class Smile(BaseModel):
    """
    A SABR smile: a EUR/USD tenor from the market data, an explicit market, or a tenor
    with some inputs overridden (e.g. the blog's 5% rate). Explicit fields win.
    """

    tenor: str | None = Field(None, description="EUR/USD tenor, e.g. '1y'")
    quotes_vol_points: dict[str, float] | None = Field(
        None, description="Smile quotes in vol points keyed atm, rr25, bf25, rr10, bf10; "
                          "with a tenor, any subset overrides it")
    forward: float | None = None
    expiry_years: float | None = None
    rate_pct: float | None = Field(None, description="Domestic discount rate, percent")
    beta: float = Field(1.0, description="SABR beta; 1 is the usual FX choice")


StrikeSpec = Annotated[
    float | str,
    Field(description="A strike, or a smile point: atm, 25d_call, 25d_put, 10d_call, 10d_put"),
]


__all__ = [
    "Notional",
    "Swap",
    "FxOption",
    "Instrument",
    "BlackOption",
    "BlackGreeksOption",
    "Smile",
    "StrikeSpec",
]
