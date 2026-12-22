# Release notes

## Unreleased: MCP server and SABR Greeks

This release adds an MCP server, so an AI agent such as Claude Code can price and risk
swaps and FX options with the repo's JAX kernels. It also adds Black and SABR Greeks to
the `jax_finance` library. Existing functions are unchanged; everything here is new.

### MCP server (`jax_finance_mcp`)

A read-only server over the [Model Context Protocol](https://modelcontextprotocol.io).
The agent chooses what to compute and explains the result; every number comes from the
JAX kernels, with sensitivities by automatic differentiation. No tool books or changes a
trade.

```bash
pip install -e jax_pv01 && pip install -e ".[mcp]"
claude mcp add jax-finance -- "$PWD/jax_env/bin/python" -m jax_finance_mcp
```

[`examples/mcp_demo.md`](examples/mcp_demo.md) is a 20-minute walkthrough with the
expected answer to each question.

**Tools**

| Area | Tools |
|---|---|
| Market data | `list_market_data`: GBP curve quotes (2016-08-01), EUR/USD smiles, units |
| Rates | `calibrate_curves`, `swap_pv01`, `parallel_pv01`, `cross_gamma`, `portfolio_pv01` |
| Options | `price_option`, `black_greeks` (to third order, from a forward or FX spot) |
| SABR | `calibrate_smile`, `sabr_greeks`, `sabr_quote_risk`, `fx_option_quote_vega` |
| Scenarios | `what_if`: full revaluation of a swap or FX option under shifted quotes |
| Hedging | `hedge`: least-squares hedge of a swap book's PV01 with par swaps, with an optional ridge |
| Blog | `blog_examples`: each post's worked examples as tool calls, with the published values |

**Prompts** (workflows; in Claude Code, type `/mcp__jax-finance__<name>`)

| Prompt | Runs |
|---|---|
| `pnl_explain` | PV01 and gamma estimate vs full revaluation for a scenario |
| `hedge_book` | Hedge a book, check the residual with `portfolio_pv01`, explain what's left |
| `calibration_qa` | Fit quality, arbitrage checks, and a refit without the worst point |
| `explain_greeks` | A Greek question answered from the tools and the blog examples |

**Resources** (JSON; in Claude Code, mention one as `@jax-finance:<uri>`)

| Resource | Holds |
|---|---|
| `market://gbp-20160801/curves` | GBP curve definitions, nodes and base quotes |
| `market://eurusd/smiles` | EUR/USD forwards, quotes, and smile-point strikes and vols by tenor |
| `curves://{curve_id}` | Calibrated nodes for a curve set |

**What it can do**

- **P&L explain.** An agent can estimate a scenario's P&L from PV01 or vega plus the
  gamma term, revalue it in full with `what_if`, and report the gap. Both swaps and FX
  options have a second-order term; for FX it comes from the smile-quote cross-gamma
  through the SABR calibration.
- **Risk to the quoted instruments.** Swap risk is per market quote in GBP per bp, from
  one reverse-mode pass through the curve calibration. FX option risk is per smile quote
  (ATM, 25- and 10-delta risk reversals and butterflies) in USD per vol point.
- **Three SABR deltas side by side:** naive (Black at a fixed vol), SABR (the vol moves
  along the backbone) and Bartlett (plus the α move that ρ implies). They're available for
  a smile fitted to the quotes, or for fixed α, ρ, ν (`smile.parameters`).
- **Scenario curves by name.** A `curve_id` such as
  `gbp-20160801:linear:GBP-IRS6M-10Y=+5` spells out the interpolator and quote shifts, so
  any server process can rebuild the curves from it.
- **Hedging.** `hedge` solves for the par-swap notionals that minimise the book's
  residual PV01 (least squares, optional ridge for collinear candidates), and returns the
  hedge trades ready to check with `portfolio_pv01`. A warm call takes about 30 ms.
- **Calibration QA.** `calibrate_smile` checks each fit for butterfly arbitrage (the
  SABR density, by AD, over a strike grid) and, for `tenor="all"`, calendar arbitrage in
  ATM total variance. Every EUR/USD fit passes.
- **Scripted evals.** `jax_finance_mcp/evals.py` holds five scenarios with known
  answers; `examples/run_mcp_evals.py` sends them to Claude Code and grades the replies.
  It's a dry run unless given `--run`, because a run costs money.
- **Reproducing the blog.** `blog_examples` covers Parts 3, 4, 6 and 7: 101 published
  values, all of which the tools reproduce at the precision the posts print them. One
  value is deliberately left out: Part 7's naive delta uses the market vol at each
  strike, while `sabr_greeks` uses the SABR vol, so at the 25-delta put the tool gives
  0.714 where the post prints 0.713.

**Configuration**

| Environment variable | Effect |
|---|---|
| `JAX_FINANCE_MCP_LOG_FILE` | Also write the log to this file. The log records each tool call, its duration and any rejected input. |
| `JAX_FINANCE_MCP_SKIP_WARMUP=1` | Don't compile the kernels at start-up; each compiles on first use instead. |
| `JAX_FINANCE_MCP_WARM_TENORS` | Swap tenors to compile at start-up, e.g. `8y,10y`. |

### Library additions (`jax_finance`)

- **`black_price_from_spot`** prices from FX spot and the two rates. Its derivatives give
  spot delta and separate domestic and foreign rho.
- **`jax_finance.sabr_greeks`** (new module): `sabr_price`, and `sabr_greeks`, which
  returns the price, the SABR vol at the strike, the naive, SABR and Bartlett deltas,
  dV/dα, dV/dρ, dV/dν and the Hessian in (F, α, ρ, ν).
- **`sabr_risk.market_quote_parameter_jacobian`**: how α, ρ and ν move per vol point in
  each smile quote, by the implicit function theorem.
- **`sabr_risk.market_quote_gamma`**: the option's cross-gamma to the smile quotes,
  through the calibration.
- **`sabr_greeks.sabr_density`**: the risk-neutral density implied by a SABR smile, as
  the second strike derivative of the call price by AD (Breeden–Litzenberger).

All are exported from `jax_finance`.

### Library additions (`pv01_jax`)

- **`pv01_jax.hedge`** (new module): `hedge_ratios`, a least-squares hedge with an
  optional ridge, and `hedge_from_quotes`, which goes from market quotes to hedge ratios
  in one differentiable JAX function.

### Packaging

- New `[mcp]` extra: `mcp>=2.3,<3`, plus the `[fx]` dependencies.
- `requirements.txt` pins `mcp==2.3.0`.
- `pv01_jax` remains a separate editable install (`pip install -e jax_pv01`).

### Tests

- **`tests/test_mcp.py`** calls the tools through a real MCP client and checks:
  - bump-and-recalibrate against AD PV01
  - `what_if` against the second-order Taylor estimate, for swaps and FX options
  - every published blog value
  - input errors reaching the agent
  - the resources, against the tools and the source data
  - a stdio round trip with the real server process
- **`tests/test_mcp_golden.py`** checks every tool against an independent reference,
  through the server:
  - the `jax_pv01` PV and PV01 goldens, for all three interpolators
  - the Black-76 baseline
  - QuantLib's SABR vols
  - central differences of full revaluations for every sensitivity

  A test fails if a tool is added without such a check.
- **`tests/test_mcp_workflows.py`** checks the hedge tool, the arbitrage checks, the
  prompts, and every eval answer key against the tools.
- **`tests/test_sabr_greeks.py`** checks the new library functions against bumps and
  against the Part 7 outline's tables.
- **`jax_pv01/tests/jax_port/test_hedge.py`** checks the hedge solver: least-squares
  conditions, the ridge, and derivatives of the ratios against a bump.
- The full root suite passes: 166 tests in about 8 minutes.

### Known limitations

- **Start-up takes time.** The server compiles its kernels in the background. On a
  laptop CPU the default curves and FX are ready in about 30 s, the Greek tools in about
  40 s, `hedge` with its default candidates in about 75 s, and the `dq` and `ncs`
  interpolators in about 3 minutes. A tool called sooner compiles on first use, and so
  does each new swap tenor. Quote shifts never recompile.
- **The market data is fixed.** GBP curves are as of 2016-08-01. FX expiries are measured
  from 2026-01-02, an assumed date, because the sample EUR/USD data has none.
- **Swaps run a whole number of years.**
- **`calibrate_smile` can exclude points but not weight them.** Weights need a change to
  `calibrate_sabr`.
- **Transport is stdio only.** HTTP transport isn't built yet.
- **Hedges are spot-starting LIBOR par swaps.** They can't reach the 6M fixing or the OIS
  discount buckets, so some residual risk stays.
- **The evals haven't been run against a live model yet.**
  [`notes/mcp-layer-plan.md`](notes/mcp-layer-plan.md) lists the remaining work
  (Phases 4–5).
