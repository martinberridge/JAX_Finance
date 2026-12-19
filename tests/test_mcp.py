"""
Tests for the MCP server in jax_finance_mcp. Tool calls go through a real
MCP client session (in-process, or over stdio for the smoke test), so they
check the numbers an agent would see, not just the service functions.

Skipped unless the `[mcp]` extra and pv01_jax (`pip install -e jax_pv01`)
are installed.
"""

import json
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

    async def _run():
        async with Client(target) as client:
            return await client.call_tool(name, arguments or {})

    return anyio.run(_run)


def ok(name, arguments=None):
    """A tool's structured result, failing the test if the call errored."""
    result = call(name, arguments)
    assert not result.is_error, result.content[0].text
    return result.structured_content


def read(uri):
    """Read one JSON resource through an MCP client session."""

    async def _run():
        async with Client(server) as client:
            return await client.read_resource(uri)

    (content,) = anyio.run(_run).contents
    assert content.mime_type == "application/json"
    return json.loads(content.text)


# --------------------------------------------------------------------------
# Curve IDs
# --------------------------------------------------------------------------

def test_curve_id_round_trip():
    """A curve_id encodes the interpolator and shifts and decodes back to them."""
    shifts = {"GBP-IRS6M-30Y": 8.0, "GBP-IRS6M-10Y": 5.0}
    curve_id = ids.encode("linear", shifts, LABELS)
    assert curve_id == "gbp-20160801:linear:GBP-IRS6M-10Y=+5,GBP-IRS6M-30Y=+8"
    assert ids.decode(curve_id) == ("linear", shifts)


def test_equal_inputs_give_equal_ids():
    """Aliases, zero shifts and number formats map to one canonical ID."""
    a = ids.encode("ncs", {"GBP-OIS-5Y": -2.5, "GBP-OIS-1Y": 0.0}, LABELS)
    b = ids.encode("natural_cubic_spline", {"GBP-OIS-5Y": -2.5}, LABELS)
    assert a == b == "gbp-20160801:ncs:GBP-OIS-5Y=-2.5"
    assert ids.canonical("gbp-20160801:ncs:GBP-OIS-5Y=-2.50", LABELS) == a


def test_cleared_cache_recalibrates_identically():
    """A cache miss recalibrates from the ID to the same numbers."""
    shifts = {"GBP-IRS6M-10Y": 5.0}
    first = service.calibrate_curves("dq", shifts)
    service._curve_set.cache_clear()
    assert service.calibrate_curves("dq", shifts) == first
    assert first["converged"]


# --------------------------------------------------------------------------
# Numbers through the tool interface
# --------------------------------------------------------------------------

def test_swap_pv01_matches_bump_and_recalibrate():
    """AD PV01 through the tool matches bump-and-recalibrate."""
    result = ok("swap_pv01", {"swap": {"tenor": "8y"}})
    problem = market.gbp_problem("linear")
    bumped = np.asarray(bump_market_quote_pv01(
        problem, service._swap_arrays(Swap(tenor="8y")), problem.q0
    ))
    ad = np.array([result["pv01_gbp_per_bp"][label] for label in LABELS])
    np.testing.assert_allclose(ad, bumped, rtol=1e-6, atol=1e-3)


def test_quote_pv01s_add_up_to_parallel_pv01():
    """The per-quote PV01s sum to the parallel PV01."""
    pv01 = ok("swap_pv01")["total_pv01_gbp_per_bp"]
    parallel = ok("parallel_pv01")["parallel_pv01_gbp_per_bp"]
    assert pv01 == pytest.approx(parallel, rel=1e-12)


def test_swap_what_if_matches_second_order_taylor():
    """Swap what_if matches PV01 plus gamma for a small move."""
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
    """what_if shifts add to those already in the curve_id."""
    curve_id = ids.encode("linear", {"GBP-IRS6M-10Y": 3.0}, LABELS)
    revalued = ok("what_if", {"instrument": {"type": "swap"},
                              "shifts": {"GBP-IRS6M-10Y": 2.0}, "curve_id": curve_id})
    assert revalued["scenario_curve_id"] == ids.encode("linear", {"GBP-IRS6M-10Y": 5.0}, LABELS)


def test_fx_what_if_matches_first_order_vega():
    """FX what_if matches the quote vega for a small move."""
    option = {"type": "fx_option", "tenor": "3m", "strike": 1.11}
    vega = ok("fx_option_quote_vega", {"option": option})["vega_usd_per_vol_point"]
    for label in ("atm", "rr25"):
        revalued = ok("what_if", {"instrument": option, "shifts": {label: 0.01}})
        assert revalued["status"] == "ok"
        assert revalued["pv_change_usd"] == pytest.approx(0.01 * vega[label], rel=2e-3)


def test_smile_exclusion_reports_every_point():
    """An excluded smile point is still reported, marked excluded."""
    smile = ok("calibrate_smile", {"tenor": "3m", "exclude": ["10d_put"]})
    assert smile["converged"]
    excluded = [p["point"] for p in smile["points"] if p["excluded"]]
    assert excluded == ["10d_put"]
    assert len(smile["points"]) == 5


def test_input_errors_reach_the_agent():
    """Swap input errors come back as tool errors the agent can read."""
    result = call("swap_pv01", {"swap": {"tenor": "6m"}})
    assert result.is_error
    assert "whole number of years" in result.content[0].text

    result = call("what_if", {"instrument": {"type": "swap"}, "shifts": {"GBP-IRS6M-11Y": 1.0}})
    assert result.is_error
    assert "unknown quote labels" in result.content[0].text


def test_fx_what_if_matches_second_order_taylor():
    """FX what_if matches vega plus quote gamma to within 1%."""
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
    """Every value a blog post prints is reproduced at its printed precision."""
    for call in example["calls"]:
        result = ok(call["tool"], call["arguments"])
        for published in call["published"]:
            actual = blog_examples.lookup(result, published["path"])
            assert blog_examples.matches(actual, published), (
                f"{example['id']}: {published['path']} = {actual}, post prints {published['value']}"
            )


def test_blog_examples_tool_lists_every_example():
    """blog_examples lists every example, or the one asked for."""
    listed = ok("blog_examples")["examples"]
    assert [e["id"] for e in listed] == [e["id"] for e in blog_examples.EXAMPLES]
    one = ok("blog_examples", {"example_id": "part4-spot-rho"})["examples"]
    assert len(one) == 1 and one[0]["post"]["part"] == 4


def test_greek_input_errors_reach_the_agent():
    """Greek tool input errors come back as readable tool errors."""
    both = {"forward": 1.085, "spot": 1.08, "strike": 1.08, "expiry_years": 0.25,
            "rate_pct": 5.0, "vol_pct": 10.0}
    result = call("black_greeks", {"option": both})
    assert result.is_error and "exactly one of forward or spot" in result.content[0].text

    result = call("sabr_greeks", {"smile": {"beta": 1.0}, "strike": "atm"})
    assert result.is_error and "give a tenor or these inputs" in result.content[0].text

    result = call("sabr_greeks", {"smile": {"tenor": "1y"}, "strike": "30d_call"})
    assert result.is_error and "not a number or one of" in result.content[0].text


def test_sabr_parameters_input_errors_reach_the_agent():
    """Fixed SABR parameters are rejected where they can't apply."""
    fixed = {"forward": 1.1, "expiry_years": 1.0, "rate_pct": 5.0,
             "parameters": {"alpha": 0.06, "rho": -0.07, "nu": 0.77}}
    result = call("sabr_greeks", {"smile": fixed, "strike": "atm"})
    assert result.is_error and "give a tenor or these inputs" in result.content[0].text

    result = call("sabr_quote_risk", {"smile": {"tenor": "1y", "parameters": fixed["parameters"]}})
    assert result.is_error and "can't take fixed parameters" in result.content[0].text


# --------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------

def test_resources_are_listed():
    """The server lists both market resources and the curves template."""
    async def _run():
        async with Client(server) as client:
            return await client.list_resources(), await client.list_resource_templates()

    resources, templates = anyio.run(_run)
    assert {r.uri for r in resources.resources} == {service.RATES_MARKET_URI, service.FX_MARKET_URI}
    assert [t.uri_template for t in templates.resource_templates] == [service.CURVES_URI_TEMPLATE]
    assert set(ok("list_market_data")["resources"]) == set(service.RESOURCES)


def test_rates_resource_matches_market_data():
    """The rates resource has the same labels and quotes as list_market_data."""
    rates = read(service.RATES_MARKET_URI)
    listed = {c["name"]: c["quotes_pct"] for c in ok("list_market_data")["rates"]["curves"]}
    assert [n["label"] for c in rates["curves"] for n in c["nodes"]] == list(LABELS)
    for curve in rates["curves"]:
        assert {n["label"]: n["quote_pct"] for n in curve["nodes"]} == listed[curve["name"]]
        times = [n["time_years"] for n in curve["nodes"]]
        assert times == sorted(times)
        assert set(curve["interpolator_by_setting"]) == set(ids.INTERPOLATORS)
    assert [c["role"] for c in rates["curves"]] == ["discount", "forward"]


def test_fx_resource_matches_the_smile_fits():
    """The FX resource has the same quotes, strikes and vols as the tools."""
    fx = read(service.FX_MARKET_URI)
    listed = ok("list_market_data")["fx"]["tenors"]
    assert [t["quotes_vol_points"] for t in fx["tenors"]] == [t["quotes_vol_points"] for t in listed]
    three_month = next(t for t in fx["tenors"] if t["tenor"] == "3m")
    fit = ok("calibrate_smile", {"tenor": "3m"})
    for resource_point, fitted in zip(three_month["smile_points"], fit["points"]):
        assert resource_point["point"] == fitted["point"]
        assert resource_point["strike"] == pytest.approx(fitted["strike"], rel=1e-14)
        assert resource_point["vol_pct"] == pytest.approx(fitted["market_vol_pct"], rel=1e-14)


def test_curve_resource_matches_calibrate_curves():
    """curves://<id> returns calibrate_curves' result, keyed by the canonical ID."""
    nodes = read("curves://gbp-20160801:linear:GBP-IRS6M-10Y=+5.0")  # not canonical as written
    tool = ok("calibrate_curves", {"shifts_bp": {"GBP-IRS6M-10Y": 5.0}})
    assert nodes == tool
    assert nodes["curve_id"] == "gbp-20160801:linear:GBP-IRS6M-10Y=+5"
    assert nodes["converged"]


def test_bad_curve_resource_says_why():
    """A bad curve_id in a resource URI gets an error naming the problem."""
    async def _run():
        async with Client(server) as client:
            try:
                await client.read_resource("curves://gbp-20160801:linear:GBP-IRS6M-11Y=+5")
            except Exception as exc:  # the client raises the server's error
                return str(exc)
            return "no error"

    assert "unknown quote labels ['GBP-IRS6M-11Y']" in anyio.run(_run)


def test_pnl_explain_runs_on_resource_data():
    """Phase 2's exit criterion: the Phase 1 demo, with quote labels found in a resource."""
    rates = read(service.RATES_MARKET_URI)
    forward_curve = next(c for c in rates["curves"] if c["role"] == "forward")
    by_tenor = {n["tenor"]: n["label"] for n in forward_curve["nodes"]}
    shifts = {by_tenor["10Y"]: 5.0, by_tenor["30Y"]: 8.0}
    labels = list(shifts)
    d = np.array([shifts[k] for k in labels])

    pv01 = ok("swap_pv01")["pv01_gbp_per_bp"]
    gamma = ok("cross_gamma", {"labels": labels})["gamma"]
    G = np.array([[gamma[r][c] for c in labels] for r in labels])
    estimate = sum(pv01[k] * shifts[k] for k in labels) + 0.5 * d @ G @ d
    revalued = ok("what_if", {"instrument": {"type": "swap"}, "shifts": shifts})
    assert revalued["pv_change_gbp"] == pytest.approx(estimate, rel=1e-6)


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

    async def _run():
        async with Client(params) as client:
            tools = await client.list_tools()
            resources = await client.list_resources()
            rates = await client.read_resource(service.RATES_MARKET_URI)
            result = await client.call_tool("parallel_pv01", {})
            return {t.name for t in tools.tools}, resources, rates, result

    names, resources, rates, result = anyio.run(_run)
    assert {"what_if", "swap_pv01", "fx_option_quote_vega"} <= names
    assert service.RATES_MARKET_URI in {r.uri for r in resources.resources}
    assert json.loads(rates.contents[0].text) == read(service.RATES_MARKET_URI)
    assert not result.is_error
    assert result.structured_content["parallel_pv01_gbp_per_bp"] == pytest.approx(
        ok("parallel_pv01")["parallel_pv01_gbp_per_bp"], rel=1e-12
    )
