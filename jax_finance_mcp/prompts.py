"""
The packaged workflows, as prompt text. Each function returns the user
message that starts one workflow: the steps to follow with the tools, and the
report to write. The server serves them as MCP prompts (Claude Code lists
them as /mcp__jax-finance__<name>); the evals in `evals.py` render the same
text, so the prompts are what gets evaluated.

No MCP imports, so another front end can serve the same workflows.
"""

_NUMBERS_RULE = (
    "Every number you report must come from a tool result in this conversation; never "
    "compute prices or risk yourself, only add up terms the tools returned."
)


def pnl_explain(scenario: str) -> str:
    """
    P&L explain for a market move: first- and second-order estimates from the
    sensitivity tools, the full revaluation from what_if, and the gap.
    """
    return f"""\
Explain the P&L of this scenario with the jax-finance tools: {scenario}

Steps:
1. Work out the instrument and the quote shifts. Rates shifts are in bp, keyed by exact
   quote labels such as GBP-IRS6M-10Y (list_market_data or the market://gbp-20160801/curves
   resource has them); FX smile shifts are in vol points, keyed atm, rr25, bf25, rr10, bf10.
   If the scenario doesn't name an instrument, use the tool defaults and say so.
2. First order: for a swap, swap_pv01 and sum(pv01 * shift); for an FX option,
   fx_option_quote_vega and sum(vega * shift).
3. Second order: 0.5 * d' G d over the shifted quotes only, with G from cross_gamma
   (swaps; pass labels to restrict it) or gamma_usd_per_vol_point2 (FX).
4. Full revaluation: what_if with the same instrument and shifts. If its status is
   'failed', report the reason and stop.
5. Gap = full revaluation - (first order + second order).

Report a table with rows: first-order term, second-order term, estimate, full revaluation,
gap (absolute and as a % of the revaluation), in the instrument's currency. Then two or
three sentences on what drives the P&L and whether the gap is small for this move size.
If a shifted quote has zero sensitivity, say why the instrument doesn't depend on it.
{_NUMBERS_RULE}"""


def hedge_book(book: str, hedge_instruments: str = "") -> str:
    """
    Hedge a swap book: its risk, a least-squares hedge with the hedge tool,
    a check of the hedged book, and the risk left over.
    """
    instruments = (f"Use these hedge instruments: {hedge_instruments}." if hedge_instruments
                   else "Choose the hedge instruments; the hedge tool's default is spot-starting "
                        "par swaps at every LIBOR 6M swap tenor.")
    return f"""\
Hedge this GBP swap book with the jax-finance tools: {book}

{instruments}

Steps:
1. portfolio_pv01 on the book: its PV, total PV01 and the largest PV01 buckets.
2. hedge with the book and the candidates (ridge 0 unless candidates are near duplicates,
   such as 9y and 10y; then try ridge 1e-4 and compare).
3. Check: portfolio_pv01 on the book plus the returned hedge_trades. Its PV01 must match
   the hedge result's residual; say whether it does.
4. Explain the residual risk: which buckets are left, and why the chosen instruments
   can't remove them (for example, spot-starting swaps can't hedge the 6M LIBOR fixing,
   and LIBOR swaps don't hedge the OIS discount quotes one-for-one).

Report: a table of hedge trades (tenor, direction, notional in GBP, fixed rate), the
book's total and RMS PV01 before and after, the three largest residual buckets, and the
check from step 3. Keep notionals to the nearest GBP 1,000.
{_NUMBERS_RULE}"""


def calibration_qa(tenor: str = "all", beta: str = "1") -> str:
    """
    Calibration QA for the EUR/USD SABR smiles: fit quality, arbitrage
    checks, a leave-one-out refit of the worst point, and a write-up.
    """
    return f"""\
Run a calibration QA on the EUR/USD SABR smile(s) with the jax-finance tools.
Tenor: {tenor}. Beta: {beta}.

Steps:
1. calibrate_smile with that tenor and beta. Note convergence, alpha, rho, nu and rmse_bp
   for each smile.
2. Flag each smile point whose |residual_vol_points| is above 0.02 (2 bp of vol), and each
   smile whose rmse_bp is above 1.
3. Arbitrage: report each smile's arbitrage.butterfly_ok and, if false, the strike range
   with negative density. For tenor 'all', report calendar.calendar_ok and any tenors
   where ATM total variance falls.
4. For the worst-fitting point of each flagged smile (or, if none is flagged, the worst
   point of the first smile), refit with exclude set to that point. Report how far the
   refit misses the excluded quote and how alpha, rho and nu move. A point the other four
   predict to within its original residual is consistent with the smile; one they miss by
   much more is suspect.
5. Recommend: keep the fit, or refit without a named point, with the reason.

Report a table per smile (tenor, rmse_bp, worst point and residual, butterfly_ok), the
flags, the leave-one-out results, and the recommendation. Note that per-quote weights
aren't available yet; excluding is the only way to down-weight a quote.
{_NUMBERS_RULE}"""


def explain_greeks(question: str) -> str:
    """
    The blog explainer: answer a reader's question by running the code the
    posts use and quoting its outputs, checked against the published values.
    """
    return f"""\
A reader of the "autodiff for Greeks" blog asks: {question}

Answer by running the jax-finance tools, not from memory:
1. Call blog_examples and find the examples closest to the question. Run their calls with
   the arguments unchanged and check the published values you rely on.
2. If the question needs more than an example shows, vary the inputs with black_greeks,
   price_option, sabr_greeks or sabr_quote_risk (for example a strike ladder, or a second
   beta) and quote those outputs.
3. Say which blog post (part and title) covers the topic.

Answer in plain language for a reader who knows options but not autodiff. Quote the tool
numbers you use, at the precision the post prints them, and say what each one shows. If a
tool's number differs from a post's, say so and explain the difference rather than picking
one.
{_NUMBERS_RULE}"""


PROMPTS = {
    "pnl_explain": pnl_explain,
    "hedge_book": hedge_book,
    "calibration_qa": calibration_qa,
    "explain_greeks": explain_greeks,
}

__all__ = ["PROMPTS", "pnl_explain", "hedge_book", "calibration_qa", "explain_greeks"]
