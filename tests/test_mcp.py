"""
Tests for the MCP server in jax_finance_mcp. Tool calls go through a real
MCP client session (in-process, or over stdio for the smoke test), so they
check the numbers an agent would see, not just the service functions.

Skipped unless the `[mcp]` extra and pv01_jax (`pip install -e jax_pv01`)
are installed.
"""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("mcp")
pytest.importorskip("pv01_jax")
pytest.importorskip("QuantLib")

import anyio  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402

from jax_finance_mcp import blog_examples, ids, market, service  # noqa: E402
from jax_finance_mcp.models import Swap  # noqa: E402
from jax_finance_mcp.server import server  # noqa: E402
from pv01_jax.risk import bump_market_quote_pv01  # noqa: E402

LABELS = market.gbp_problem("linear").quote_labels


def call(name, arguments=None, target=server):
    """Call one tool through an MCP client session; return the result."""

    async def run():
        async with Client(target) as client:
            return await client.call_tool(name, arguments or {})

    return anyio.run(run)


def ok(name, arguments=None):
    """A tool's structured result, failing the test if the call errored."""
    result = call(name, arguments)
    assert not result.is_error, result.content[0].text
    return result.structured_content


# --------------------------------------------------------------------------
# Curve IDs
# --------------------------------------------------------------------------

def test_curve_id_round_trip():
    shifts = {"GBP-IRS6M-30Y": 8.0, "GBP-IRS6M-10Y": 5.0}
    curve_id = ids.encode("linear", shifts, LABELS)
    assert curve_id == "gbp-20160801:linear:GBP-IRS6M-10Y=+5,GBP-IRS6M-30Y=+8"
    assert ids.decode(curve_id) == ("linear", shifts)


def test_equal_inputs_give_equal_ids():
    a = ids.encode("ncs", {"GBP-OIS-5Y": -2.5, "GBP-OIS-1Y": 0.0}, LABELS)
    b = ids.encode("natural_cubic_spline", {"GBP-OIS-5Y": -2.5}, LABELS)
    assert a == b == "gbp-20160801:ncs:GBP-OIS-5Y=-2.5"
    assert ids.canonical("gbp-20160801:ncs:GBP-OIS-5Y=-2.50", LABELS) == a


def test_cleared_cache_recalibrates_identically():
    shifts = {"GBP-IRS6M-10Y": 5.0}
    first = service.calibrate_curves("dq", shifts)
    service._curve_set.cache_clear()
    assert service.calibrate_curves("dq", shifts) == first
    assert first["converged"]


# --------------------------------------------------------------------------
# Numbers through the tool interface
# --------------------------------------------------------------------------

def test_swap_pv01_matches_bump_and_recalibrate():
    result = ok("swap_pv01", {"swap": {"tenor": "8y"}})
    problem = market.gbp_problem("linear")
    bumped = np.asarray(bump_market_quote_pv01(
        problem, service._swap_arrays(Swap(tenor="8y")), problem.q0
    ))
    ad = np.array([result["pv01_gbp_per_bp"][label] for label in LABELS])
    np.testing.assert_allclose(ad, bumped, rtol=1e-6, atol=1e-3)


def test_quote_pv01s_add_up_to_parallel_pv01():
    pv01 = ok("swap_pv01")["total_pv01_gbp_per_bp"]
    parallel = ok("parallel_pv01")["parallel_pv01_gbp_per_bp"]
    assert pv01 == pytest.approx(parallel, rel=1e-12)


def test_swap_what_if_matches_second_order_taylor():
    shifts = {"GBP-IRS6M-5Y": 1.0, "GBP-IRS6M-10Y": 2.0}
    labels = list(shifts)
    d = np.array([shifts[label] for label in labels])

    pv01 = ok("swap_pv01")["pv01_gbp_per_bp"]
    gamma = ok("cross_gamma", {"labels": labels})["gamma"]
    G = np.array([[gamma[r][c] for c in labels] for r in labels])
    taylor = sum(pv01[label] * shifts[label] for label in labels) + 0.5 * d @ G @ d

    revalued = ok("what_if", {"instrument": {"type": "swap"}, "shifts": shifts})
    assert revalued["status"] == "ok"
    assert revalued["scenario_curve_id"] == ids.encode("linear", shifts, LABELS)
    assert revalued["pv_change_gbp"] == pytest.approx(taylor, rel=1e-6)


def test_what_if_adds_to_shifts_in_curve_id():
    curve_id = ids.encode("linear", {"GBP-IRS6M-10Y": 3.0}, LABELS)
    revalued = ok("what_if", {"instrument": {"type": "swap"},
                              "shifts": {"GBP-IRS6M-10Y": 2.0}, "curve_id": curve_id})
    assert revalued["scenario_curve_id"] == ids.encode("linear", {"GBP-IRS6M-10Y": 5.0}, LABELS)


def test_fx_what_if_matches_first_order_vega():
    option = {"type": "fx_option", "tenor": "3m", "strike": 1.11}
    vega = ok("fx_option_quote_vega", {"option": option})["vega_usd_per_vol_point"]
    for label in ("atm", "rr25"):
        revalued = ok("what_if", {"instrument": option, "shifts": {label: 0.01}})
        assert revalued["status"] == "ok"
        assert revalued["pv_change_usd"] == pytest.approx(0.01 * vega[label], rel=2e-3)


def test_smile_exclusion_reports_every_point():
    smile = ok("calibrate_smile", {"tenor": "3m", "exclude": ["10d_put"]})
    assert smile["converged"]
    excluded = [p["point"] for p in smile["points"] if p["excluded"]]
    assert excluded == ["10d_put"]
    assert len(smile["points"]) == 5


def test_input_errors_reach_the_agent():
    result = call("swap_pv01", {"swap": {"tenor": "6m"}})
    assert result.is_error
    assert "whole number of years" in result.content[0].text

    result = call("what_if", {"instrument": {"type": "swap"}, "shifts": {"GBP-IRS6M-11Y": 1.0}})
    assert result.is_error
    assert "unknown quote labels" in result.content[0].text


def test_fx_what_if_matches_second_order_taylor():
    option = {"type": "fx_option", "tenor": "3m", "strike": 1.11}
    shifts = {"atm": 1.0, "rr25": -0.5}
    risk = ok("fx_option_quote_vega", {"option": option})
    labels = list(shifts)
    d = np.array([shifts[k] for k in labels])
    G = np.array([[risk["gamma_usd_per_vol_point2"][r][c] for c in labels] for r in labels])
    estimate = sum(risk["vega_usd_per_vol_point"][k] * shifts[k] for k in labels) + 0.5 * d @ G @ d
    revalued = ok("what_if", {"instrument": option, "shifts": shifts})["pv_change_usd"]
    # First order alone misses by about 4%; with the quote gamma it is within 1%.
    assert revalued == pytest.approx(estimate, rel=1e-2)


# --------------------------------------------------------------------------
# Greeks and the blog's published numbers
# --------------------------------------------------------------------------

@pytest.mark.parametrize("example", blog_examples.EXAMPLES, ids=lambda e: e["id"])
def test_blog_example_reproduces_published_values(example):
    for call in example["calls"]:
        result = ok(call["tool"], call["arguments"])
        for published in call["published"]:
            actual = blog_examples.lookup(result, published["path"])
            assert blog_examples.matches(actual, published), (
                f"{example['id']}: {published['path']} = {actual}, post prints {published['value']}"
            )


def test_blog_examples_tool_lists_every_example():
    listed = ok("blog_examples")["examples"]
    assert [e["id"] for e in listed] == [e["id"] for e in blog_examples.EXAMPLES]
    one = ok("blog_examples", {"example_id": "part4-spot-rho"})["examples"]
    assert len(one) == 1 and one[0]["post"]["part"] == 4


def test_greek_input_errors_reach_the_agent():
    both = {"forward": 1.085, "spot": 1.08, "strike": 1.08, "expiry_years": 0.25,
            "rate_pct": 5.0, "vol_pct": 10.0}
    result = call("black_greeks", {"option": both})
    assert result.is_error and "exactly one of forward or spot" in result.content[0].text

    result = call("sabr_greeks", {"smile": {"beta": 1.0}, "strike": "atm"})
    assert result.is_error and "give a tenor or these inputs" in result.content[0].text

    result = call("sabr_greeks", {"smile": {"tenor": "1y"}, "strike": "30d_call"})
    assert result.is_error and "not a number or one of" in result.content[0].text


# --------------------------------------------------------------------------
# stdio
# --------------------------------------------------------------------------

def test_stdio_server_round_trip():
    """Launch the real server process. Anything printed to stdout would break this."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "jax_finance_mcp"],
        env={**os.environ, "JAX_FINANCE_MCP_SKIP_WARMUP": "1"},
    )

    async def run():
        async with Client(params) as client:
            tools = await client.list_tools()
            result = await client.call_tool("parallel_pv01", {})
            return {t.name for t in tools.tools}, result

    names, result = anyio.run(run)
    assert {"what_if", "swap_pv01", "fx_option_quote_vega"} <= names
    assert not result.is_error
    assert result.structured_content["parallel_pv01_gbp_per_bp"] == pytest.approx(
        ok("parallel_pv01")["parallel_pv01_gbp_per_bp"], rel=1e-12
    )
