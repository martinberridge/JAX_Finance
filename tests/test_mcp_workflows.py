"""
Tests for the Phase 3 workflows on the MCP server: the hedge tool, the
calibration arbitrage checks, the workflow prompts, and the eval scenarios'
answer keys and grader. Tool and prompt calls go through a real MCP client.

Skipped unless the `[mcp]` extra, pv01_jax and QuantLib are installed.
"""

import pytest

pytest.importorskip("mcp")
pytest.importorskip("pv01_jax")
pytest.importorskip("QuantLib")

import anyio  # noqa: E402
import numpy as np  # noqa: E402
from mcp import Client  # noqa: E402

from jax_finance_mcp import evals, prompts, service  # noqa: E402
from jax_finance_mcp.server import server  # noqa: E402

BOOK = [{}, {"tenor": "5y", "start": "0m", "fixed_rate_pct": 1.0, "direction": "receive_fixed"}]


def calls(*requests):
    """Make several tool calls in one MCP session; return their results (errors included)."""

    async def _run():
        async with Client(server) as client:
            return [await client.call_tool(name, args) for name, args in requests]

    return anyio.run(_run)


def ok(name, arguments=None):
    """One tool's structured result, failing the test if the call errored."""
    (result,) = calls((name, arguments or {}))
    assert not result.is_error, result.content[0].text
    return result.structured_content


# --------------------------------------------------------------------------
# hedge
# --------------------------------------------------------------------------

def test_hedge_with_default_candidates_flattens_the_swap_buckets():
    """Par swaps at every LIBOR tenor remove all the swap-quote risk they can reach."""
    result = ok("hedge", {"book": BOOK})
    assert [h["tenor"] for h in result["hedges"]] == ["1y", "2y", "3y", "5y", "10y", "15y", "20y", "30y"]
    assert all(h["rate_source"] == "par" for h in result["hedges"])
    residual = result["residual"]["pv01_gbp_per_bp"]
    for label in ("GBP-IRS6M-5Y", "GBP-IRS6M-10Y"):
        assert abs(residual[label]) < 1.0, label
    assert result["residual"]["rms_pv01_gbp_per_bp"] < 0.1 * result["book"]["rms_pv01_gbp_per_bp"]
    # Spot-starting swaps can't hedge the 6M fixing the forward-starting swap carries.
    assert residual["GBP-FIX-L6M"] == pytest.approx(result["book"]["pv01_gbp_per_bp"]["GBP-FIX-L6M"],
                                                    rel=0.05)


def test_hedge_directions_and_notionals_are_consistent():
    """A negative ratio flips the candidate's direction; notionals are |ratio| x 10m."""
    result = ok("hedge", {"book": BOOK, "hedges": [{"tenor": "5y"}, {"tenor": "10y"}]})
    for row in result["hedges"]:
        flipped = row["units_of_candidate"] < 0
        assert row["direction"] == ("receive_fixed" if flipped else "pay_fixed")
        assert row["notional_gbp"] == pytest.approx(abs(row["units_of_candidate"]) * 10_000_000)


def test_ridge_shrinks_near_duplicate_hedges():
    """9y and 10y candidates: the ridge keeps their notionals from offsetting wildly."""
    near_duplicates = [{"tenor": "9y"}, {"tenor": "10y"}, {"tenor": "5y"}]
    plain = ok("hedge", {"book": BOOK, "hedges": near_duplicates})
    ridged = ok("hedge", {"book": BOOK, "hedges": near_duplicates, "ridge": 1e-3})
    size = lambda r: sum(h["notional_gbp"] for h in r["hedges"])  # noqa: E731
    assert size(ridged) < size(plain)
    assert ridged["residual"]["rms_pv01_gbp_per_bp"] >= plain["residual"]["rms_pv01_gbp_per_bp"]


def test_hedge_with_a_given_rate_is_not_at_par():
    """A candidate with fixed_rate_pct keeps it, so the hedge has a PV."""
    result = ok("hedge", {"book": BOOK, "hedges": [{"tenor": "10y", "fixed_rate_pct": 2.0}]})
    (row,) = result["hedges"]
    assert row["rate_source"] == "given" and row["fixed_rate_pct"] == 2.0
    assert abs(row["pv_gbp"]) > 1000


def test_hedge_input_errors_reach_the_agent():
    """An empty book or a negative ridge comes back as a readable tool error."""
    empty, negative = calls(("hedge", {"book": []}), ("hedge", {"book": BOOK, "ridge": -1}))
    assert empty.is_error and "at least one swap" in empty.content[0].text
    assert negative.is_error and "ridge must be zero or positive" in negative.content[0].text


# --------------------------------------------------------------------------
# Calibration arbitrage checks
# --------------------------------------------------------------------------

def test_eurusd_smiles_pass_the_arbitrage_checks():
    """Every fitted EUR/USD smile has a positive density, and ATM total variance rises."""
    result = ok("calibrate_smile", {"tenor": "all"})
    assert result["calendar"]["calendar_ok"] and not result["calendar"]["decreasing"]
    for smile in result["smiles"]:
        assert smile["arbitrage"]["butterfly_ok"], smile["tenor"]
        assert smile["arbitrage"]["negative_density_strikes"] is None


def test_butterfly_check_flags_a_bad_smile():
    """Long expiry and high vol of vol: the check finds the negative low-strike density."""
    check = service._butterfly_check(0.03, np.array([0.01, 0.03, 0.06]), 10.0, 0.03, 0.5, -0.4, 0.8)
    assert not check["butterfly_ok"]
    intervals = check["negative_density_strikes"]
    assert all(low <= high for low, high in intervals)
    assert intervals[0][0] < 0.03  # the low-strike wing
    assert check["min_density"] < 0 and check["min_density_strike"] < 0.03


def test_calendar_check_flags_falling_total_variance():
    """A longer expiry with less ATM total variance is reported."""
    smiles = [{"tenor": "1m", "expiry_years": 1 / 12, "points": [{"market_vol_pct": 10.0}]},
              {"tenor": "2m", "expiry_years": 2 / 12, "points": [{"market_vol_pct": 6.0}]}]
    check = service._calendar_check(smiles)
    assert not check["calendar_ok"]
    assert check["decreasing"][0]["from"] == "1m"


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

def test_prompts_are_served_with_their_arguments():
    """The server lists the four workflows, and get_prompt renders prompts.py's text."""

    async def _run():
        async with Client(server) as client:
            listed = await client.list_prompts()
            got = await client.get_prompt("hedge_book", {"book": "my book",
                                                         "hedge_instruments": "5y and 10y"})
            return listed, got

    listed, got = anyio.run(_run)
    assert {p.name for p in listed.prompts} == set(prompts.PROMPTS)
    arguments = {p.name: {a.name: a.required for a in p.arguments} for p in listed.prompts}
    assert arguments["hedge_book"] == {"book": True, "hedge_instruments": False}
    text = got.messages[0].content.text
    assert text == prompts.hedge_book("my book", "5y and 10y")


# The tools each workflow's steps name. A renamed or removed tool fails the test.
WORKFLOW_TOOLS = {
    "pnl_explain": {"list_market_data", "swap_pv01", "fx_option_quote_vega", "cross_gamma",
                    "what_if"},
    "hedge_book": {"portfolio_pv01", "hedge"},
    "calibration_qa": {"calibrate_smile"},
    "explain_greeks": {"blog_examples", "black_greeks", "price_option", "sabr_greeks",
                       "sabr_quote_risk"},
}


def test_prompts_name_tools_the_server_has():
    """Each workflow names its tools, and every one of them is on the server."""

    async def _run():
        async with Client(server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    tools = anyio.run(_run)
    assert set(WORKFLOW_TOOLS) == set(prompts.PROMPTS)
    for scenario in evals.SCENARIOS:
        name, _ = scenario["prompt"]
        text = evals.render(scenario)
        assert WORKFLOW_TOOLS[name] <= tools, WORKFLOW_TOOLS[name] - tools
        assert all(tool in text for tool in WORKFLOW_TOOLS[name]), name


# --------------------------------------------------------------------------
# Evals
# --------------------------------------------------------------------------

@pytest.mark.parametrize("scenario", evals.SCENARIOS, ids=lambda s: s["id"])
def test_eval_answer_key_matches_the_tools(scenario):
    """Each stored expected number is what the tools produce now, within its tolerance."""
    key = evals.answer_key(scenario)
    assert set(key) == set(scenario["expected"])
    for what, (value, tolerance) in scenario["expected"].items():
        assert abs(abs(key[what]) - abs(value)) <= tolerance, (what, key[what], value)


def test_grader_accepts_a_correct_answer_and_rejects_a_wrong_one():
    """Formatting and sign don't matter; a missing or wrong number fails."""
    scenario = next(s for s in evals.SCENARIOS if s["id"] == "pnl-fx-3m-call")
    good = ("| Vega term | +1,552.91 USD |\n| Gamma term | 81.66 |\n| Estimate | 1,634.57 |\n"
            "| Full revaluation | 1623.0 |\nThe gap is −11.56.")
    assert evals.grade(scenario, good)["passed"]
    wrong = good.replace("81.66", "18.66")
    graded = evals.grade(scenario, wrong)
    assert not graded["passed"] and graded["checks"] == {
        "vega term": True, "gamma term": False, "estimate": True, "full revaluation": True}


def test_eval_prompts_render():
    """Every scenario renders to its workflow prompt with the scenario's text in it."""
    for scenario in evals.SCENARIOS:
        text = evals.render(scenario)
        name, arguments = scenario["prompt"]
        assert all(str(v) in text for v in arguments.values())
        assert text == prompts.PROMPTS[name](**arguments)
