"""
The worked examples from the "autodiff for Greeks" blog posts, as tool calls.

Each example names a post, the tool calls that reproduce it (arguments ready
to pass unchanged), and the values the post prints, at the precision it
prints them. tests/test_mcp.py runs every call through the MCP server and
checks each published value, so the posts' numbers are the tools' contract.

A published value's `path` locates it in the tool's result: keys separated by
dots, a list index as a number, or `[key=value]` to pick the list item whose
`key` equals `value` (e.g. `smiles[tenor=1y].rmse_bp`).
"""

import re
from typing import Any

_POSTS = {
    3: {
        "part": 3,
        "title": "Autodiff Greeks in JAX: reading the gradient program and compiling it",
        "date": "2026-11-19",
        "status": "published",
        "source": "docs/_posts/2026-11-19-Autodiff-Greeks-In-JAX.md",
    },
    4: {
        "part": 4,
        "title": "Autodiff Greeks in JAX: composing transformations, and where it goes wrong",
        "date": "2026-11-23",
        "status": "published",
        "source": "docs/_posts/2026-11-23-Autodiff-Greeks-In-JAX-Composing.md",
    },
    6: {
        "part": 6,
        "title": "SABR in JAX: calibration as training",
        "date": "2026-12-03",
        "status": "published",
        "source": "docs/_posts/2026-12-03-SABR-In-JAX-Calibration.md",
    },
    7: {
        "part": 7,
        "title": "SABR in JAX: Greeks and quote risk through the calibration",
        "date": "2026-12-10",
        "status": "published",
        "source": "docs/_posts/2026-12-10-SABR-In-JAX-Risk.md",
    },
}

# Part 3's running example: a 3-month EUR/USD call.
_PART3_OPTION = {"forward": 1.085, "strike": 1.08, "expiry_years": 0.25, "rate_pct": 5.0,
                 "vol_pct": 10.0}


def _value(path: str, value: float, decimals: int) -> dict:
    return {"path": path, "value": value, "decimals": decimals}


def _ladder() -> dict:
    rows = [  # strike, price, delta, gamma, vega per vol point, theta per day
        (1.06, 0.035725, 0.679814, 6.437012, 0.001894, -0.000099),
        (1.07, 0.029448, 0.611526, 6.935685, 0.002041, -0.000108),
        (1.08, 0.023882, 0.539929, 7.212566, 0.002123, -0.000113),
        (1.09, 0.019042, 0.467430, 7.246165, 0.002133, -0.000114),
        (1.10, 0.014919, 0.396460, 7.039680, 0.002072, -0.000111),
    ]
    options = [{**_PART3_OPTION, "strike": row[0]} for row in rows]
    published = [
        _value(f"results.{i}.{key}", row[j + 1], 6)
        for i, row in enumerate(rows)
        for j, key in enumerate(("price", "delta", "gamma", "vega", "theta"))
    ]
    return {"tool": "price_option", "arguments": {"options": options}, "published": published}


def _rmse_example(beta: float, row: dict[str, float]) -> dict:
    return {
        "tool": "calibrate_smile",
        "arguments": {"tenor": "all", "beta": beta},
        "published": [_value(f"smiles[tenor={t}].rmse_bp", v, 2) for t, v in row.items()],
    }


def _delta_call(beta: float, point: str, hagan: float, bartlett: float) -> dict:
    # The post's naive delta is Black at the market vol for the strike; the
    # tool's is Black at the SABR vol, so it isn't compared (see part7-deltas).
    return {
        "tool": "sabr_greeks",
        "arguments": {"smile": {"tenor": "1y", "rate_pct": 5.0, "beta": beta}, "strike": point},
        "published": [
            _value("deltas.sabr", hagan, 3),
            _value("deltas.bartlett", bartlett, 3),
        ],
    }


def _jacobian_values() -> list[dict]:
    table = {
        "alpha": ([0.0099, -0.0002, 0.0054, -0.0002, -0.0035], 4),
        "rho": ([0.003, 0.107, 0.000, 0.081, 0.013], 3),
        "nu": ([-0.051, -0.005, -0.068, -0.002, 0.286], 3),
    }
    quotes = ("atm", "rr25", "bf25", "rr10", "bf10")
    return [
        _value(f"parameter_jacobian_per_vol_point.{param}.{q}", v, decimals)
        for param, (values, decimals) in table.items()
        for q, v in zip(quotes, values)
    ]


EXAMPLES: list[dict[str, Any]] = [
    {
        "id": "part3-first-order-greeks",
        "post": _POSTS[3],
        "description": "The running example, a 3-month EUR/USD call: price and every first-order "
                       "Greek from one reverse-mode pass, matching the closed forms to every printed "
                       "digit. Also the post's market-unit conversions (vega and rho per 1%, theta "
                       "per day).",
        "calls": [{
            "tool": "black_greeks",
            "arguments": {"option": _PART3_OPTION, "order": 1},
            "published": [
                _value("price", 0.0238821419, 10),
                _value("first_order.delta", 0.5399286386, 10),
                _value("first_order.dual_delta", -0.5203152139, 10),
                _value("first_order.vega", 0.2122703392, 10),
                _value("first_order.rho", -0.0059705355, 10),
                _value("first_order.dprice_dT", 0.0412599607, 10),
                _value("market_units.vega_per_vol_point", 0.002123, 6),
                _value("market_units.rho_per_1pct", -0.000060, 6),
                _value("market_units.theta_per_day", -0.000113, 6),
            ],
        }],
    },
    {
        "id": "part4-second-order-block",
        "post": _POSTS[4],
        "description": "jax.hessian over (F, sigma) for the same option: gamma, vanna and volga in "
                       "one call, checked in the post against their closed forms.",
        "calls": [{
            "tool": "black_greeks",
            "arguments": {"option": _PART3_OPTION, "order": 2},
            "published": [
                _value("second_order.gamma", 7.2126, 4),
                _value("second_order.vanna", -0.2636, 4),
                _value("second_order.volga", 0.0168, 4),
            ],
        }],
    },
    {
        "id": "part4-strike-ladder",
        "post": _POSTS[4],
        "description": "A strike ladder from 1.06 to 1.10 by vmap: price, delta, gamma, vega per "
                       "vol point and theta per day at each strike.",
        "calls": [_ladder()],
    },
    {
        "id": "part4-spot-rho",
        "post": _POSTS[4],
        "description": "Autodiff answers the question the graph encodes: priced from spot, "
                       "F = S exp((r_d - r_f) T), the rates move the forward too, giving spot delta "
                       "and separate domestic and foreign rho (per unit rate, not per 1%).",
        "calls": [{
            "tool": "black_greeks",
            "arguments": {"option": {"spot": 1.08, "strike": 1.08, "expiry_years": 0.25,
                                     "rate_pct": 5.0, "foreign_rate_pct": 3.0, "vol_pct": 10.0},
                          "order": 1},
            "published": [
                _value("first_order.spot_delta", 0.5456, 4),
                _value("first_order.domestic_rho", 0.1413, 4),
                _value("first_order.foreign_rho", -0.1473, 4),
            ],
        }],
    },
    {
        "id": "part6-fit-rmse",
        "post": _POSTS[6],
        "description": "SABR fit error for EUR/USD at beta = 0.5 and 1, RMSE in bp of vol "
                       "(1 bp = 0.01 vol points). Beta = 1 fits the longer expiries better.",
        "calls": [
            _rmse_example(0.5, {"on": 0.94, "1w": 0.70, "1m": 0.63, "3m": 0.75, "1y": 1.10,
                                "2y": 1.38, "5y": 2.05}),
            _rmse_example(1.0, {"on": 0.93, "1w": 0.67, "1m": 0.53, "3m": 0.53, "1y": 0.36,
                                "2y": 0.14, "5y": 0.79}),
        ],
    },
    {
        "id": "part6-beta-rho-compensation",
        "post": _POSTS[6],
        "description": "Beta and rho compensate: at 1y, beta = 0, 0.5 and 1 give rho = +0.025, "
                       "-0.024 and -0.074 while nu stays at 0.77, almost the same smile.",
        "calls": [
            {"tool": "calibrate_smile", "arguments": {"tenor": "1y", "beta": beta},
             "published": [_value("rho", rho, 3), _value("nu", 0.77, 2)]}
            for beta, rho in ((0.0, 0.025), (0.5, -0.024), (1.0, -0.074))
        ],
    },
    {
        "id": "part7-deltas",
        "post": _POSTS[7],
        "description": "Beta changes the Hagan delta (deltas.sabr: alpha held fixed) but far less "
                       "the Bartlett delta: discounted call deltas at the 1y 25-delta put, ATM and "
                       "25-delta call strikes, with r = 5%. The post's naive delta (0.713, 0.476, "
                       "0.238) is Black at the market vol for each strike; the tool's deltas.naive "
                       "is Black at the SABR vol, so it differs by the fit's residual (0.714 at the "
                       "25-delta put) and isn't compared.",
        "calls": [
            _delta_call(0.5, "25d_put", 0.749, 0.744),
            _delta_call(0.5, "atm", 0.470, 0.463),
            _delta_call(0.5, "25d_call", 0.194, 0.189),
            _delta_call(1.0, "25d_put", 0.759, 0.741),
            _delta_call(1.0, "atm", 0.484, 0.462),
            _delta_call(1.0, "25d_call", 0.203, 0.186),
        ],
    },
    {
        "id": "part7-formula-greeks",
        "post": _POSTS[7],
        "description": "The 1y 1.15 call at beta = 1, r = 5%: the fitted parameters, the SABR vol "
                       "at the strike, the price, and the price's sensitivity to alpha, rho and nu "
                       "through the formula (raw derivatives, per unit notional).",
        "calls": [{
            "tool": "sabr_greeks",
            "arguments": {"smile": {"tenor": "1y", "rate_pct": 5.0, "beta": 1.0}, "strike": 1.15},
            "published": [
                _value("parameters.alpha", 0.0629, 4),
                _value("parameters.rho", -0.0735, 4),
                _value("parameters.nu", 0.773, 3),
                _value("vol_pct", 6.77, 2),
                _value("price", 0.011524, 6),
                _value("parameter_sensitivities.dV_dalpha", 0.3505, 4),
                _value("parameter_sensitivities.dV_drho", 0.006195, 6),
                _value("parameter_sensitivities.dV_dnu", 0.004821, 6),
            ],
        }],
    },
    {
        "id": "part7-parameter-jacobian",
        "post": _POSTS[7],
        "description": "Part 5's rule of thumb, measured: the change in each SABR parameter per 1 "
                       "vol point in each quote, 1y, beta = 1, by the implicit function theorem. "
                       "rho follows the risk reversals; nu follows the 10-delta butterfly.",
        "calls": [{
            "tool": "sabr_quote_risk",
            "arguments": {"smile": {"tenor": "1y", "beta": 1.0}},
            "published": _jacobian_values(),
        }],
    },
    {
        "id": "part7-quote-vega",
        "post": _POSTS[7],
        "description": "The 1y 1.15 call's price change per vol point in each quote, through the "
                       "calibration, with r = 5%. The ATM vega dominates, then the 25-delta "
                       "butterfly. The post's bump table prints the ATM value unscaled, 0.3252 per "
                       "unit of quote, 100 times larger.",
        "calls": [{
            "tool": "sabr_quote_risk",
            "arguments": {"smile": {"tenor": "1y", "rate_pct": 5.0, "beta": 1.0}, "strike": 1.15},
            "published": [
                _value("price", 0.011524, 6),
                *(_value(f"vega_per_vol_point.{q}", v, 6) for q, v in (
                    ("atm", 0.003252), ("rr25", 0.000575), ("bf25", 0.001581),
                    ("rr10", 0.000428), ("bf10", 0.000247))),
            ],
        }],
    },
]


def list_examples(example_id: str | None = None) -> list[dict]:
    """Every example, or the one with `example_id`."""
    if example_id is None:
        return EXAMPLES
    return [e for e in EXAMPLES if e["id"] == example_id]


_SELECT = re.compile(r"^(\w+)\[(\w+)=([^\]]+)\]$")


def lookup(result: Any, path: str) -> Any:
    """The value at `path` in a tool result (see the module docstring for the syntax)."""
    value = result
    for part in path.split("."):
        match = _SELECT.match(part)
        if match:
            key, field, wanted = match.groups()
            value = next(item for item in value[key] if str(item[field]) == wanted)
        elif isinstance(value, list):
            value = value[int(part)]
        else:
            value = value[part]
    return value


def matches(actual: float, published: dict) -> bool:
    """Whether `actual` rounds to the published value at its printed precision."""
    return abs(float(actual) - published["value"]) <= 0.5 * 10.0 ** -published["decimals"] + 1e-12


__all__ = ["EXAMPLES", "list_examples", "lookup", "matches"]
