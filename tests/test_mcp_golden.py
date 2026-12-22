"""
Phase 2 contract tests for the MCP server: the reference values the library
is tested against, checked again through a real MCP client, so a number the
agent reports is the same verified number the library produces.

- Goldens: the PV01 baselines in jax_pv01/tests/golden, the Black-76
  baseline (tests/golden/black_v0.csv) and QuantLib's SABR vols
  (tests/golden/sabr_vol_ref.csv, and QuantLib called directly on every
  fitted smile).
- Bump versus AD: each sensitivity tool against central differences of full
  revaluations made through the tools themselves.

`GOLDEN_COVERAGE` names the check for every tool, and a test fails if a tool
is added without one.

Skipped unless the `[mcp]` extra, pv01_jax and QuantLib are installed.
"""

import numpy as np
import pytest

pytest.importorskip("mcp")
pytest.importorskip("pv01_jax")
ql = pytest.importorskip("QuantLib")

import anyio  # noqa: E402
from mcp import Client  # noqa: E402
from pv01_examples.export_utils import read_mqs, read_pv  # noqa: E402
from pv01_examples.paths import CONFIG_STR, PROJECT_DIR  # noqa: E402

from conftest import read_golden  # noqa: E402
from jax_finance_mcp import ids  # noqa: E402
from jax_finance_mcp.server import server  # noqa: E402

PV01_GOLDEN_DIR = PROJECT_DIR / "tests" / "golden"
QUOTES = ("atm", "rr25", "bf25", "rr10", "bf10")

# Every tool, and what checks its numbers against an independent reference.
GOLDEN_COVERAGE = {
    "list_market_data": "test_mcp.py: matches the market resources and the source data",
    "calibrate_curves": "golden PV and PV01 of the example swap on its curves; resource equality",
    "swap_pv01": "jax_pv01 PV and PV01 goldens, all interpolators; bump-and-recalibrate",
    "parallel_pv01": "central difference of what_if over every quote",
    "cross_gamma": "second differences of what_if",
    "portfolio_pv01": "sum of swap_pv01 over the trades",
    "hedge": "portfolio_pv01 of book plus hedges; residual orthogonal to each hedge's swap_pv01",
    "price_option": "tests/golden/black_v0.csv",
    "black_greeks": "tests/golden/black_v0.csv; blog Parts 3 and 4",
    "calibrate_smile": "QuantLib sabrVolatility at the fitted parameters; blog Part 6 RMSE",
    "sabr_greeks": "QuantLib vols (tests/golden/sabr_vol_ref.csv); bumps in F, alpha, rho, nu",
    "sabr_quote_risk": "bump-and-recalibrate on each quote; blog Part 7",
    "fx_option_quote_vega": "central differences of what_if on each quote",
    "what_if": "base PV against the goldens; Taylor checks in test_mcp.py",
    "blog_examples": "test_mcp.py: every published value reproduced",
}


def calls(*requests):
    """Make several tool calls in one MCP session; return their structured results."""

    async def _run():
        async with Client(server) as client:
            return [await client.call_tool(name, args) for name, args in requests]

    results = anyio.run(_run)
    for (name, _), result in zip(requests, results):
        assert not result.is_error, f"{name}: {result.content[0].text}"
    return [r.structured_content for r in results]


def test_every_tool_has_a_golden_check():
    """GOLDEN_COVERAGE names exactly the server's tools."""
    async def _run():
        async with Client(server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert anyio.run(_run) == set(GOLDEN_COVERAGE)


# --------------------------------------------------------------------------
# Rates: the jax_pv01 goldens for the example swap
# --------------------------------------------------------------------------

@pytest.mark.parametrize("interpolator", list(ids.INTERPOLATORS))
def test_swap_pv01_matches_pv01_goldens(interpolator):
    """The example swap's PV and PV01 match the jax_pv01 goldens."""
    stem = PV01_GOLDEN_DIR / f"{CONFIG_STR}{ids.INTERPOLATORS[interpolator]}"
    expected_pv = read_pv(f"{stem}-pv.csv")
    expected_mqs = read_mqs(f"{stem}-mqs.csv")
    curve_id = f"{ids.BASE_MARKET}:{interpolator}"

    risk, revalued = calls(
        ("swap_pv01", {"curve_id": curve_id}),
        ("what_if", {"instrument": {"type": "swap"}, "shifts": {}, "curve_id": curve_id}),
    )
    assert list(risk["pv01_gbp_per_bp"]) == list(expected_mqs)
    assert risk["pv_gbp"] == pytest.approx(expected_pv, abs=0.01)
    assert revalued["pv_base_gbp"] == pytest.approx(expected_pv, abs=0.01)
    for label, value in expected_mqs.items():
        assert risk["pv01_gbp_per_bp"][label] == pytest.approx(value, abs=0.01), label


def test_parallel_pv01_matches_bumped_what_if():
    """parallel_pv01 matches a central difference of what_if over every quote."""
    labels = list(read_mqs(PV01_GOLDEN_DIR / f"{CONFIG_STR}{ids.INTERPOLATORS['linear']}-mqs.csv"))
    h = 0.1
    swap = {"type": "swap"}
    parallel, up, down = calls(
        ("parallel_pv01", {}),
        ("what_if", {"instrument": swap, "shifts": {k: h for k in labels}}),
        ("what_if", {"instrument": swap, "shifts": {k: -h for k in labels}}),
    )
    bumped = (up["pv_change_gbp"] - down["pv_change_gbp"]) / (2 * h)
    assert parallel["parallel_pv01_gbp_per_bp"] == pytest.approx(bumped, rel=1e-7)


def test_cross_gamma_matches_bumped_what_if():
    """cross_gamma matches second differences of what_if."""
    i, j = "GBP-IRS6M-5Y", "GBP-IRS6M-10Y"
    h = 1.0
    swap = {"type": "swap"}
    shifts = [{i: h}, {i: -h}, {j: h}, {j: -h},
              {i: h, j: h}, {i: h, j: -h}, {i: -h, j: h}, {i: -h, j: -h}]
    gamma, *moves = calls(("cross_gamma", {"labels": [i, j]}),
                          *(("what_if", {"instrument": swap, "shifts": s}) for s in shifts))
    d = [m["pv_change_gbp"] for m in moves]
    G = gamma["gamma"]
    assert G[i][i] == pytest.approx((d[0] + d[1]) / h**2, rel=1e-5)
    assert G[j][j] == pytest.approx((d[2] + d[3]) / h**2, rel=1e-5)
    assert G[i][j] == pytest.approx(G[j][i], rel=1e-12)
    assert G[i][j] == pytest.approx((d[4] - d[5] - d[6] + d[7]) / (4 * h * h), rel=1e-5)


def test_portfolio_pv01_is_the_sum_of_its_swaps():
    """A book's PV and PV01 are the sums over its swaps."""
    payer = {}
    receiver = {"tenor": "5y", "start": "0m", "fixed_rate_pct": 1.0, "direction": "receive_fixed"}
    book, a, b = calls(("portfolio_pv01", {"swaps": [payer, receiver]}),
                       ("swap_pv01", {"swap": payer}),
                       ("swap_pv01", {"swap": receiver}))
    assert book["pv_gbp"] == pytest.approx(a["pv_gbp"] + b["pv_gbp"], rel=1e-12)
    for label, value in book["pv01_gbp_per_bp"].items():
        expected = a["pv01_gbp_per_bp"][label] + b["pv01_gbp_per_bp"][label]
        assert value == pytest.approx(expected, rel=1e-10, abs=1e-8), label


def test_hedge_matches_portfolio_pv01_and_is_least_squares():
    """The hedged book's PV01 through portfolio_pv01 is the reported residual, and the
    residual has no component along any hedge's own PV01 (the least-squares condition)."""
    book = [{}, {"tenor": "5y", "start": "0m", "fixed_rate_pct": 1.0,
                 "direction": "receive_fixed"}]
    candidates = [{"tenor": t} for t in ("2y", "5y", "10y")]
    (result,) = calls(("hedge", {"book": book, "hedges": candidates}))
    hedged, *each = calls(("portfolio_pv01", {"swaps": book + result["hedge_trades"]}),
                          *(("swap_pv01", {"swap": t}) for t in result["hedge_trades"]))
    residual = result["residual"]["pv01_gbp_per_bp"]
    for label, value in hedged["pv01_gbp_per_bp"].items():
        assert value == pytest.approx(residual[label], rel=1e-9, abs=1e-6), label
    for trade, risk in zip(result["hedge_trades"], each):
        assert trade["fixed_rate_pct"] == pytest.approx(
            next(h["fixed_rate_pct"] for h in result["hedges"] if h["tenor"] == trade["tenor"]))
        dot = sum(residual[k] * v for k, v in risk["pv01_gbp_per_bp"].items())
        norm = sum(v * v for v in risk["pv01_gbp_per_bp"].values())
        assert abs(dot) <= 1e-8 * norm, trade["tenor"]
        assert abs(risk["pv_gbp"]) < 1e-6 * trade["notional"]["amount"], "hedges are at par"


# --------------------------------------------------------------------------
# Black-76: the v0 baseline
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def black_golden():
    """The Black-76 baseline, one dict per row, inputs in the tools' units."""
    g = read_golden("black_v0.csv")
    return [
        {
            "option": {"forward": float(g["F"][n]), "strike": float(g["K"][n]),
                       "expiry_years": float(g["T"][n]), "rate_pct": 100 * float(g["r"][n]),
                       "vol_pct": 100 * float(g["sigma"][n]), "option_type": str(g["option_type"][n])},
            "expected": {k: float(g[k][n]) for k in ("price", "delta", "gamma", "vega", "theta", "rho")},
        }
        for n in range(len(g["F"]))
    ]


def _close(actual, expected, what):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14, err_msg=what)


def test_price_option_matches_black_golden(black_golden):
    """price_option matches the Black-76 baseline, every row."""
    (result,) = calls(("price_option", {"options": [row["option"] for row in black_golden]}))
    for row, greeks in zip(black_golden, result["results"]):
        for key, expected in row["expected"].items():
            _close(greeks[key], expected, f"{row['option']} {key}")


def test_black_greeks_matches_black_golden(black_golden):
    """black_greeks matches the Black-76 baseline, every row."""
    results = calls(*(("black_greeks", {"option": row["option"], "order": 2}) for row in black_golden))
    for row, g in zip(black_golden, results):
        actual = {
            "price": g["price"],
            "delta": g["first_order"]["delta"],
            "gamma": g["second_order"]["gamma"],
            "vega": g["market_units"]["vega_per_vol_point"],
            "theta": g["market_units"]["theta_per_day"],
            "rho": g["market_units"]["rho_per_1pct"],
        }
        for key, expected in row["expected"].items():
            _close(actual[key], expected, f"{row['option']} {key}")


# --------------------------------------------------------------------------
# SABR: QuantLib
# --------------------------------------------------------------------------

def _ql_vol(F, K, T, alpha, beta, rho, nu):
    # QuantLib's argument order is (strike, forward, expiry, alpha, beta, nu, rho).
    return ql.sabrVolatility(K, F, T, alpha, beta, nu, rho)


def test_sabr_greeks_vol_matches_quantlib_golden():
    """sabr_greeks with fixed parameters gives QuantLib's SABR vols."""
    g = read_golden("sabr_vol_ref.csv")
    rows = range(len(g["F"]))
    requests = [
        ("sabr_greeks", {
            "smile": {"forward": float(g["F"][n]), "expiry_years": float(g["T"][n]),
                      "rate_pct": 0.0, "beta": float(g["beta"][n]),
                      "parameters": {"alpha": float(g["alpha"][n]), "rho": float(g["rho"][n]),
                                     "nu": float(g["nu"][n])}},
            "strike": float(g["K"][n]),
        })
        for n in rows
    ]
    for n, result in zip(rows, calls(*requests)):
        assert result["parameters"]["source"] == "given"
        assert result["vol_pct"] / 100 == pytest.approx(float(g["vol"][n]), rel=1e-10), n


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_calibrate_smile_vols_match_quantlib(beta):
    """Every fitted smile's model vols are QuantLib's at the fitted parameters."""
    (result,) = calls(("calibrate_smile", {"tenor": "all", "beta": beta}))
    for smile in result["smiles"]:
        assert smile["converged"], smile["tenor"]
        for p in smile["points"]:
            expected = 100 * _ql_vol(smile["forward"], p["strike"], smile["expiry_years"],
                                     smile["alpha"], smile["beta"], smile["rho"], smile["nu"])
            assert p["model_vol_pct"] == pytest.approx(expected, rel=1e-10), (smile["tenor"], p)
            assert p["residual_vol_points"] == pytest.approx(
                p["model_vol_pct"] - p["market_vol_pct"], abs=1e-12)


# --------------------------------------------------------------------------
# SABR Greeks: bumps through the tools
# --------------------------------------------------------------------------

def test_sabr_greeks_match_bumps():
    """SABR deltas, parameter sensitivities and Hessian match bumps; naive and Bartlett check out."""
    base_smile = {"tenor": "1y", "rate_pct": 5.0, "beta": 1.0}
    (base,) = calls(("sabr_greeks", {"smile": base_smile, "strike": 1.15}))
    params = {k: base["parameters"][k] for k in ("alpha", "rho", "nu")}
    forward = base["inputs"]["forward"]

    def fixed(forward=forward, **change):
        """The 1y smile with its fitted parameters held fixed, some of them moved."""
        return {"smile": {**base_smile, "forward": forward, "parameters": {**params, **change}},
                "strike": 1.15}

    h_f, h_p = 1e-5, 1e-6
    bumps = [fixed(forward + h_f), fixed(forward - h_f)]
    for name in ("alpha", "rho", "nu"):
        bumps += [fixed(**{name: params[name] + h_p}), fixed(**{name: params[name] - h_p})]
    held, *moved = calls(("sabr_greeks", fixed()), *(("sabr_greeks", b) for b in bumps))
    price = [m["price"] for m in moved]

    # Holding the fitted parameters fixed reproduces the calibrated result.
    assert held["price"] == pytest.approx(base["price"], rel=1e-14)
    assert base["deltas"]["sabr"] == pytest.approx((price[0] - price[1]) / (2 * h_f), rel=1e-6)
    sens = base["parameter_sensitivities"]
    for n, name in enumerate(("alpha", "rho", "nu")):
        bumped = (price[2 + 2 * n] - price[3 + 2 * n]) / (2 * h_p)
        assert sens[f"dV_d{name}"] == pytest.approx(bumped, rel=1e-6), name

    # Second order: the forward-forward Hessian entry against bumped SABR deltas.
    delta = [m["deltas"]["sabr"] for m in moved[:2]]
    assert base["hessian"]["F"]["F"] == pytest.approx((delta[0] - delta[1]) / (2 * h_f), rel=1e-5)

    # Bartlett is Hagan's delta plus rho nu / F^beta dV/dalpha.
    p = base["parameters"]
    assert base["deltas"]["bartlett"] == pytest.approx(
        base["deltas"]["sabr"] + p["rho"] * p["nu"] / forward ** p["beta"] * sens["dV_dalpha"],
        rel=1e-12)

    # Naive is Black's delta at the SABR vol, held fixed.
    (black,) = calls(("black_greeks", {
        "option": {"forward": forward, "strike": 1.15, "expiry_years": base["inputs"]["expiry_years"],
                   "rate_pct": 5.0, "vol_pct": base["vol_pct"]},
        "order": 1}))
    assert base["deltas"]["naive"] == pytest.approx(black["first_order"]["delta"], rel=1e-12)


def test_sabr_quote_risk_matches_bump_and_recalibrate():
    """Quote vega and the parameter Jacobian match bump-and-recalibrate."""
    smile = {"tenor": "1y", "rate_pct": 5.0, "beta": 1.0}
    (base,) = calls(("sabr_quote_risk", {"smile": smile, "strike": 1.15}))
    quotes = base["inputs"]["quotes_vol_points"]
    h = 0.01
    requests = []
    for q in QUOTES:
        for sign in (1, -1):
            moved = {**smile, "quotes_vol_points": {q: quotes[q] + sign * h}}
            requests.append(("sabr_quote_risk", {"smile": moved, "strike": 1.15}))
    results = calls(*requests)
    J = base["parameter_jacobian_per_vol_point"]
    for n, q in enumerate(QUOTES):
        up, down = results[2 * n], results[2 * n + 1]
        vega = (up["price"] - down["price"]) / (2 * h)
        assert base["vega_per_vol_point"][q] == pytest.approx(vega, rel=1e-5, abs=1e-9), q
        for name in ("alpha", "rho", "nu"):
            bumped = (up["parameters"][name] - down["parameters"][name]) / (2 * h)
            assert J[name][q] == pytest.approx(bumped, rel=1e-4, abs=1e-7), (name, q)


# --------------------------------------------------------------------------
# FX option quote risk: bumps through what_if
# --------------------------------------------------------------------------

def test_fx_option_quote_vega_matches_bumped_what_if():
    """FX quote vega and gamma match central differences of what_if."""
    option = {"type": "fx_option", "tenor": "3m", "strike": 1.11}
    h = 0.01
    requests = [("fx_option_quote_vega", {"option": option})]
    for q in QUOTES:
        requests += [("what_if", {"instrument": option, "shifts": {q: h}}),
                     ("what_if", {"instrument": option, "shifts": {q: -h}})]
    risk, *moves = calls(*requests)
    for n, q in enumerate(QUOTES):
        up, down = moves[2 * n]["pv_change_usd"], moves[2 * n + 1]["pv_change_usd"]
        assert risk["vega_usd_per_vol_point"][q] == pytest.approx((up - down) / (2 * h), rel=1e-5), q
        assert risk["gamma_usd_per_vol_point2"][q][q] == pytest.approx(
            (up + down) / h**2, rel=1e-4, abs=1e-3), q
