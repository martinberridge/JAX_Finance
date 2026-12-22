"""
Scripted scenarios with known answers, for evaluating an agent on the
packaged workflows.

Each scenario renders one workflow prompt (`prompts.PROMPTS`) and lists the
numbers a correct answer must contain, each with a tolerance. `answer_key`
recomputes those numbers from the service layer, and tests/test_mcp_workflows.py
checks the stored values against it, so the key can't drift from the tools.

`grade` checks an answer's text: every expected number must appear, in any
format (1,634.57 or 1634.6; a sign or not; "GBP 4,988,000"), within its
tolerance. Signs are ignored, because "a loss of 11.56" and "-11.56" are the
same answer. examples/run_mcp_evals.py runs the scenarios through Claude
Code and grades the replies.
"""

import re
from collections.abc import Callable

import numpy as np

from . import prompts, service
from .models import BlackOption, FxOption, HedgeSwap, Swap

_BOOK = [Swap(), Swap(tenor="5y", start="0m", fixed_rate_pct=1.0, direction="receive_fixed")]
_FX_CALL = FxOption(tenor="3m", strike=1.11)


def _swap_pnl() -> dict[str, float]:
    shifts = {"GBP-IRS6M-10Y": 5.0, "GBP-IRS6M-30Y": 8.0}
    labels = list(shifts)
    d = np.array([shifts[k] for k in labels])
    pv01 = service.swap_pv01(Swap())["pv01_gbp_per_bp"]
    g = service.cross_gamma(Swap(), None, labels)["gamma"]
    first = sum(pv01[k] * shifts[k] for k in labels)
    second = 0.5 * d @ np.array([[g[r][c] for c in labels] for r in labels]) @ d
    full = service.what_if(Swap(), shifts, None)["pv_change_gbp"]
    return {"first-order term": first, "second-order term": float(second),
            "estimate": first + float(second), "full revaluation": full}


def _fx_pnl() -> dict[str, float]:
    shifts = {"atm": 1.0, "rr25": -0.5}
    labels = list(shifts)
    d = np.array([shifts[k] for k in labels])
    risk = service.fx_option_quote_vega(_FX_CALL)
    g = risk["gamma_usd_per_vol_point2"]
    first = sum(risk["vega_usd_per_vol_point"][k] * shifts[k] for k in labels)
    second = 0.5 * d @ np.array([[g[r][c] for c in labels] for r in labels]) @ d
    full = service.what_if(_FX_CALL, shifts, None)["pv_change_usd"]
    return {"vega term": first, "gamma term": float(second),
            "estimate": first + float(second), "full revaluation": full}


def _hedge() -> dict[str, float]:
    result = service.hedge(_BOOK, [HedgeSwap(tenor=t) for t in ("2y", "5y", "10y")])
    notional = {row["tenor"]: row["notional_gbp"] for row in result["hedges"]}
    return {"5y hedge notional": notional["5y"], "10y hedge notional": notional["10y"],
            "RMS PV01 before": result["book"]["rms_pv01_gbp_per_bp"],
            "RMS PV01 after": result["residual"]["rms_pv01_gbp_per_bp"],
            "6M fixing residual": result["residual"]["pv01_gbp_per_bp"]["GBP-FIX-L6M"]}


def _calibration_qa() -> dict[str, float]:
    fit = service.calibrate_smile("3m", 1.0)
    point = {p["point"]: p for p in fit["points"]}
    refit = service.calibrate_smile("3m", 1.0, ["25d_put"])
    missed = next(p for p in refit["points"] if p["point"] == "25d_put")
    return {"rmse_bp": fit["rmse_bp"], "25d_put residual": point["25d_put"]["residual_vol_points"],
            "leave-one-out miss": missed["residual_vol_points"], "rho": fit["rho"]}


def _explain_gamma() -> dict[str, float]:
    ladder = [{"forward": 1.085, "strike": k, "expiry_years": 0.25, "rate_pct": 5.0,
               "vol_pct": 10.0} for k in (1.06, 1.07, 1.08, 1.09, 1.10)]
    gamma = [r["gamma"] for r in service.price_option([BlackOption(**o) for o in ladder])["results"]]
    return {"gamma at 1.08": gamma[2], "gamma at 1.09": gamma[3], "gamma at 1.06": gamma[0]}


# id -> prompt, expected numbers {what: (value, tolerance)}, and the function
# that recomputes them. Values are rounded as a good answer would print them.
SCENARIOS: list[dict] = [
    {
        "id": "pnl-swap-10y-30y",
        "prompt": ("pnl_explain", {"scenario": "the 10y swap rate rises 5bp and the 30y rises "
                                               "8bp; what happens to the example swap?"}),
        "expected": {"first-order term": (29540.65, 0.5), "second-order term": (-1.35, 0.05),
                     "estimate": (29539.30, 0.5), "full revaluation": (29539.30, 0.5)},
        "key": _swap_pnl,
    },
    {
        "id": "pnl-fx-3m-call",
        "prompt": ("pnl_explain", {"scenario": "a 3-month EUR/USD call struck at 1.11 on EUR 1m; "
                                               "ATM vol rises 1 point and the 25-delta risk "
                                               "reversal falls 0.5"}),
        "expected": {"vega term": (1552.91, 0.5), "gamma term": (81.66, 0.5),
                     "estimate": (1634.57, 0.5), "full revaluation": (1623.01, 0.5)},
        "key": _fx_pnl,
    },
    {
        "id": "hedge-two-swap-book",
        "prompt": ("hedge_book", {"book": "the example 8y swap (6m forward start, paying 2.5% on "
                                          "GBP 10m) and a 5y spot-starting swap receiving 1% on "
                                          "GBP 10m",
                                  "hedge_instruments": "spot-starting par swaps at 2y, 5y and 10y"}),
        "expected": {"5y hedge notional": (4988000, 1500), "10y hedge notional": (6011000, 1500),
                     "RMS PV01 before": (1477.25, 1.0), "RMS PV01 after": (142.47, 0.5),
                     "6M fixing residual": (503.77, 0.5)},
        "key": _hedge,
    },
    {
        "id": "calibration-qa-3m",
        "prompt": ("calibration_qa", {"tenor": "3m", "beta": "1"}),
        "expected": {"rmse_bp": (0.53, 0.01), "25d_put residual": (0.0075, 0.0005),
                     "leave-one-out miss": (0.013, 0.001), "rho": (0.150, 0.002)},
        "key": _calibration_qa,
    },
    {
        "id": "explain-gamma-peak",
        "prompt": ("explain_greeks", {"question": "Why is gamma largest near the money? Show it "
                                                  "with the Part 4 strike ladder."}),
        "expected": {"gamma at 1.08": (7.2126, 0.0005), "gamma at 1.09": (7.2462, 0.0005),
                     "gamma at 1.06": (6.4370, 0.0005)},
        "key": _explain_gamma,
    },
]


def render(scenario: dict) -> str:
    """The prompt text a scenario sends to the agent."""
    name, arguments = scenario["prompt"]
    return prompts.PROMPTS[name](**arguments)


def answer_key(scenario: dict) -> dict[str, float]:
    """The scenario's expected numbers, recomputed from the service layer."""
    key: Callable[[], dict[str, float]] = scenario["key"]
    return key()


_NUMBER = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def numbers_in(text: str) -> list[float]:
    """Every number in `text`, with thousands separators and unicode minus handled."""
    found = []
    for token in _NUMBER.findall(text):
        try:
            found.append(float(token.replace(",", "").replace("−", "-")))
        except ValueError:
            pass
    return found


def grade(scenario: dict, answer: str) -> dict:
    """Which expected numbers appear in the answer, ignoring sign, within tolerance."""
    values = [abs(x) for x in numbers_in(answer)]
    checks = {}
    for what, (value, tolerance) in scenario["expected"].items():
        checks[what] = any(abs(x - abs(value)) <= tolerance for x in values)
    return {"id": scenario["id"], "passed": all(checks.values()), "checks": checks}


__all__ = ["SCENARIOS", "render", "answer_key", "numbers_in", "grade"]
