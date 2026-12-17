"""
Self-describing curve IDs.

A curve set is fully determined by the base market (fixed), the interpolator
and any quote shifts. The ID spells those out, so any process can decode it
and recalibrate after a cache miss or restart. A hash could not be turned
back into its inputs.

    gbp-20160801:linear
    gbp-20160801:linear:GBP-IRS6M-10Y=+5,GBP-IRS6M-30Y=+8

Shifts are in basis points, listed in quote order, zero shifts dropped, so
equal inputs always give equal IDs.
"""

from collections.abc import Mapping, Sequence

from .units import InputError

BASE_MARKET = "gbp-20160801"

# ID name -> settings-file suffix (pv01_examples.paths.SETTINGS_SUFFIXES)
INTERPOLATORS = {
    "linear": "-linear-settings",
    "dq": "-dq-settings",
    "ncs": "-ncs-settings",
}
_ALIASES = {
    "double_quadratic": "dq",
    "doublequadratic": "dq",
    "natural_cubic_spline": "ncs",
    "naturalcubicspline": "ncs",
}


def interpolator_name(name: str) -> str:
    """The ID name ('linear', 'dq' or 'ncs') for an interpolator name or alias."""
    key =str(name).strip().lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in INTERPOLATORS:
        raise InputError(f"interpolator {name!r} is not one of {sorted(INTERPOLATORS)}")
    return key


def _format_bp(value: float) -> str:
    return format(float(value), "+.12g")


def encode(interpolator: str, shifts_bp: Mapping[str, float], labels: Sequence[str]) -> str:
    """The ID for these inputs. Every shifted label must be in `labels`."""
    interpolator = interpolator_name(interpolator)
    unknown = sorted(set(shifts_bp) - set(labels))
    if unknown:
        raise InputError(f"unknown quote labels {unknown}; see list_market_data")
    parts = [
        f"{label}={_format_bp(shifts_bp[label])}"
        for label in labels
        if label in shifts_bp and float(shifts_bp[label]) != 0.0
    ]
    curve_id = f"{BASE_MARKET}:{interpolator}"
    return f"{curve_id}:{','.join(parts)}" if parts else curve_id


def decode(curve_id: str) -> tuple[str, dict[str, float]]:
    """(interpolator, shifts in bp) from an ID."""
    pieces = str(curve_id).strip().split(":")
    if len(pieces) not in (2, 3) or pieces[0] != BASE_MARKET:
        raise InputError(
            f"curve_id {curve_id!r} is not of the form '{BASE_MARKET}:<interpolator>[:<label>=<bp>,...]'"
        )
    interpolator = interpolator_name(pieces[1])
    shifts: dict[str, float] = {}
    if len(pieces) == 3 and pieces[2]:
        for item in pieces[2].split(","):
            label, sep, value = item.partition("=")
            try:
                shifts[label] = float(value)
            except ValueError:
                sep = ""
            if not sep or not label:
                raise InputError(f"curve_id shift {item!r} is not of the form '<label>=<bp>'")
    return interpolator, shifts


def canonical(curve_id: str, labels: Sequence[str]) -> str:
    """Re-encode an ID, so hand-written ones map to the same cache entry."""
    interpolator, shifts = decode(curve_id)
    return encode(interpolator, shifts, labels)


__all__ = ["BASE_MARKET", "INTERPOLATORS", "interpolator_name", "encode", "decode", "canonical"]
