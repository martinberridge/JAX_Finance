"""
Conversions between the market units tools take and return and the decimals
the JAX kernels use.

At the boundary: tenors are strings such as "8y" or "6m", rate quotes are
in percent and their shifts in basis points, vol quotes are in vol points
(6.59 for 6.59%), and notionals carry a currency. Inside, every rate and vol
is a decimal.
"""

import re

BP = 1e-4          # one basis point, as a decimal
VOL_POINT = 0.01   # one vol point, as a decimal
PERCENT = 0.01


class InputError(ValueError):
    """Bad tool input. The server passes the message back to the agent."""


_TENOR = re.compile(r"^\s*(\d+)\s*([dwmy])\s*$", re.IGNORECASE)


def _split_tenor(tenor: str) -> tuple[int, str]:
    match = _TENOR.match(str(tenor))
    if not match:
        raise InputError(f"tenor {tenor!r} is not of the form '<n>d', '<n>w', '<n>m' or '<n>y'")
    return int(match.group(1)), match.group(2).lower()


def tenor_years(tenor: str) -> int:
    """'8y' -> 8. Swaps are built in whole years, so '18m' is accepted and '6m' is not."""
    n, unit = _split_tenor(tenor)
    if unit == "y":
        return n
    if unit == "m" and n % 12 == 0:
        return n // 12
    raise InputError(f"swap tenor {tenor!r} must be a whole number of years, e.g. '10y'")


def tenor_months(tenor: str) -> int:
    """'6m' -> 6, '1y' -> 12. Used for a swap's forward start."""
    n, unit = _split_tenor(tenor)
    if unit == "m":
        return n
    if unit == "y":
        return 12 * n
    raise InputError(f"forward start {tenor!r} must be in months or years, e.g. '6m'")


def notional_amount(notional: dict | None, currency: str, default: float) -> float:
    """The amount of a {amount, currency} notional, checking the currency."""
    if notional is None:
        return default
    ccy = str(notional.get("currency", currency)).upper()
    if ccy != currency:
        raise InputError(f"notional currency must be {currency}, got {ccy}")
    return float(notional["amount"])


__all__ = [
    "BP",
    "VOL_POINT",
    "PERCENT",
    "InputError",
    "tenor_years",
    "tenor_months",
    "notional_amount",
]
