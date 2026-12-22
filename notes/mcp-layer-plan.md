# MCP risk server and analyst agent: high-level plan

Drawn up on 2026-11-30 from [`agentic-layer-ideas.md`](agentic-layer-ideas.md). It covers
roadmap item 10 ("Add services layer for REST/GQL/MCP") in the top-level README.

**Status (2026-12-03):** Phases 0–1 are built, in [`jax_finance_mcp/`](../jax_finance_mcp/)
with tests in [`tests/test_mcp.py`](../tests/test_mcp.py). The README's "MCP server"
section says how to run it, and [`examples/mcp_demo.md`](../examples/mcp_demo.md) is a
guided demo.

**Update (2026-12-04):** the Greek tools and the blog examples from Phase 3 item 4 are
built ahead of the rest of Phase 3; see that item.

**Update (2026-12-19):** Phase 2 is built: three resources, and golden tests through the
server in [`tests/test_mcp_golden.py`](../tests/test_mcp_golden.py). See that phase.

**Update (2026-12-19, later):** Phase 3 is built: the hedge solver and tool, calibration
arbitrage checks, four workflow prompts and scripted evals. See that phase. Phases 4–5
are not started.

**Goal:** add a read-only MCP server that wraps the existing JAX pricing and risk code.
The agent decides what to compute and explains the result. The JAX code does all the
maths.

**How the phases are ordered:** by dependency, not by kind of work. Each phase ends with
something you can demo:

| Phase | Ends with |
|---|---|
| 1 | The what-if and P&L explain demo, from a cold start |
| 2 | The same demo, with market data the agent can find and numbers backed by golden tests |
| 3 | The hedging demo: the capstone |
| 4–5 | Portfolio state if needed, then GPU batching and cloud deployment |

## Phase 0: Decisions and scaffolding
- Add a `jax_finance_mcp/` package and an optional `mcp` dependency in `pyproject.toml`.
- **Choose defaults for version 1.** These are easy to change later:
  - Use the stdio transport. Switching to stateless Streamable HTTP is a start-up
    argument (`server.run(transport=...)`), not a rewrite; see Phase 5.
  - Built on `mcp` 2.x, where FastMCP is now `MCPServer`.
  - Keep one long-lived process with `jax_enable_x64` switched on.
  - Make no tool rely on state held in one process's memory. Use self-describing IDs
    (below) and a cache that holds only values recomputable from their key. This is
    what keeps the transport switch cheap.
- **Commit to the tool interface.** This part is hard to change once agents and tests
  depend on it:
  - Tool names and signatures.
  - Units at the boundary: tenors are strings such as `"10y"`, curve-quote shifts are
    in bp, smile-quote shifts are in vol points, notionals carry a currency, and outputs
    are labelled dicts built with `as_labelled`, not raw arrays.
  - How tools that serve more than one instrument say which one they mean: `what_if`
    takes an instrument with an explicit type (`swap` or `fx_option`); see Phase 1.
  - How IDs are built: self-describing, not hashed. A hash can't be turned back into
    its inputs, so a process that missed it couldn't recalibrate. The base market is
    fixed, so the inputs are just the interpolator and quote shifts, and the ID spells
    them out: `gbp-20160801:linear:GBP-IRS6M-10Y=+5,GBP-IRS6M-30Y=+8` (bp, quote order,
    zero shifts dropped, so equal inputs give equal IDs).
  - Read-only scope: pricing and risk only, with no booking or execution tools.

## Phase 1: Core server and the what-if demo
- **Option tools:**
  - `price_option` wraps `compute_greeks_single` and `batch_price_and_greeks`.
  - `calibrate_smile` builds the five smile points with `smile_from_quotes` and fits
    them with `calibrate_sabr`, per tenor or for `"all"`. It takes `exclude`, a subset
    of points to leave out, and still reports every point's residual. Per-quote
    **weights** are deferred: `calibrate_sabr` has no weights argument, so they need a
    library change. It doesn't use `calibrate_sabr_surface_from_df`, because the frame
    that function reads measures expiries from today's date.
  - EUR/USD expiries are measured from a fixed, assumed valuation date, 2026-01-02. The
    sample data has no date, and `tenor_to_year_fraction` defaults to today, which
    would make every FX number change from day to day.
- **Curve tools:**
  - `calibrate_curves` wraps `resolve_calibration_problem` and `calibrate_with_info`,
    and returns a self-describing `curve_id`.
  - The cache is `functools.lru_cache` on the canonical ID. It holds plain data (node
    zero rates, iterations, largest residual), so it could move to an external store
    by replacing one decorator.
  - If an ID isn't in the cache, the server decodes it and recalibrates (milliseconds).
- **Swap risk tools:** `swap_pv01` (`market_quote_pv01`), `parallel_pv01`,
  `cross_gamma` and `portfolio_pv01` (`portfolio_market_quote_pv01`), all from
  `jax_pv01/pv01_jax/risk.py`.
- **FX option risk tool:** `fx_option_quote_vega` wraps `market_quote_vega` from
  `jax_finance/sabr_risk.py`. It gives the option's sensitivity to each smile quote
  (ATM, RR25, BF25, RR10, BF10) per vol point, taken through the SABR calibration.
- **`what_if`** reprices one instrument under shifted quotes. It covers both kinds of
  risk and picks the function from the instrument's type:
  - `swap`: `pv01_jax.risk.pv_from_quotes`, with the curve quotes shifted in bp.
  - `fx_option`: `jax_finance.sabr_risk.pv_from_quotes`, with the smile quotes shifted
    in vol points (converted to decimals at the boundary). It recalibrates SABR to the
    shifted quotes, so it's a full revaluation through the smile.

  If a shifted smile fit doesn't converge, `sabr_risk` returns NaN. `what_if` should
  report that as a failed scenario, not as a number.
- **Discovery:** a small `list_market_data` tool that returns the available curves,
  tenors, quote dates and vol expiries, so the agent doesn't have to guess them.
- **Warm-up:** JIT-compile every kernel when the server starts, in a background thread
  so the client's handshake isn't held up (MCP clients time out slow starts). Measured
  on a laptop CPU (2026-12-04): the linear curves and FX are ready in about 30 s, the
  Greek tools in about 40 s, and all three interpolators in about 2 minutes. Warm calls take milliseconds. Each new swap tenor compiles
  once, because it changes array shapes; quote shifts never recompile.
- **One correctness check at the MCP level:** a bump-versus-AD test on `swap_pv01`
  through the tool interface. The full golden suite comes in Phase 2.

**Exit criterion: the what-if and P&L explain demo.** From a cold start, connected to
Claude Code or Claude Desktop, the agent answers "if the 10y swap rate rises 5bp and the
curve steepens, what's my P&L, and how much of it do PV01 and gamma explain?". It chains
`calibrate_curves`, `swap_pv01`, `cross_gamma` and `what_if` by itself. It then reports
the Taylor estimate, the full revaluation and the gap between them. No workflow code is
needed. The MCP Inspector can show the same tool calls without an LLM.

An FX option version of the demo ("ATM vol up 1 point and the 25-delta risk reversal
down 0.5: what's my P&L?") works to first order with `fx_option_quote_vega` and
`what_if`. Since 2026-12-04, `fx_option_quote_vega` also returns the smile-quote
cross-gamma, so the FX P&L explain has a second-order term too: for that scenario it cuts
the gap to the full revaluation from about 4% to 0.7%.

## Phase 2: Resources and test contracts
- Expose the market data as MCP resources:
  - the GBP curve configs and the 2016-08-01 quotes
  - the EURUSD vol surface from `jax_finance.fx.data`
  - the curve nodes, as `curves://{id}`

  Keep `list_market_data` as well, because some clients don't show resources to the
  agent.
- Turn the existing goldens into MCP-level tests: the QuantLib SABR values, the
  closed-form Black prices and the bump-versus-AD checks. These show that a number the
  agent reports is the same verified number the library produces.

**Exit criterion:** the Phase 1 demo runs on market data the agent finds through
resources, and every tool it calls is covered by a golden test.

**Built 2026-12-19:**
- **Resources**, each JSON:
  - `market://gbp-20160801/curves`: the curve definitions. For each curve: its role, day
    count, extrapolation and the interpolator in each setting; for each node: its
    instrument, convention, tenor, time in years and quote.
  - `market://eurusd/smiles`: per tenor, the forward, expiry and quotes, plus the five
    smile points' strikes and vols.
  - `curves://{+curve_id}`: the same content as `calibrate_curves`. It needs RFC 6570
    reserved expansion (`{+…}`), because a plain `{curve_id}` won't match the `,`, `=`
    and `+` in a shifted ID.

  `list_market_data` lists them. A bad `curve_id` comes back as a resource error naming
  the problem.
- **Golden tests through the server** (`tests/test_mcp_golden.py`):
  - the jax_pv01 PV and PV01 goldens for the example swap, all three interpolators
  - `tests/golden/black_v0.csv` through both `price_option` and `black_greeks`
  - QuantLib's SABR vols through `sabr_greeks`: the 68-row golden, plus QuantLib called
    directly at every fitted smile from `calibrate_smile`, for β = 0.5 and 1
  - central differences of full revaluations, made through the tools themselves, for
    `parallel_pv01`, `cross_gamma`, `fx_option_quote_vega`, `sabr_greeks` and
    `sabr_quote_risk`

  `GOLDEN_COVERAGE` names each tool's independent check, and a test fails if a tool is
  added without one.
- **One interface addition:** `Smile.parameters` (α, ρ, ν). With it, `sabr_greeks`
  evaluates fixed parameters instead of a fit to the quotes. The QuantLib and bump tests
  need it, and an agent can use it to price a smile it was given.
  `sabr_quote_risk` rejects it, because its risk is taken through the fit.
- **Not done:** the SABR calibration-recovery golden (`sabr_calib_*.csv`). It fits
  13-strike synthetic smiles, and no tool fits arbitrary strikes. `calibrate_smile` is
  covered by QuantLib at its fitted parameters and by Part 6's RMSE table instead.
- **Exit criterion met in tests:** `test_pnl_explain_runs_on_resource_data` runs the P&L
  explain using quote labels read from the rates resource, and step 1 of the demo uses the
  resource in Claude Code. It hasn't been run with a live agent.

## Phase 3: Workflow packaging and new workflows
1. **Package the what-if workflow.** Add an MCP prompt template or a short skill that
   fixes the steps and the report format (estimate, revaluation, gap), plus a few
   scripted scenarios with known answers as evals.
2. **Hedge construction.**
   - Add a hedge solver in JAX, for example `pv01_jax/hedge.py` beside `risk.py`. It
     finds the hedge notionals `w` that minimise ‖r + H·w‖², where `r` is the book's
     PV01 vector and the columns of `H` are the candidate hedges' PV01 vectors. One
     `jnp.linalg.lstsq` call solves it, with a small ridge penalty or SVD cutoff for
     collinear hedges such as 9y and 10y swaps.
   - Writing it in JAX lets the chain from quotes to sensitivities to hedge ratios be
     JIT-compiled as one function, keeps everything in float64, allows `vmap` over
     scenarios, and makes the hedge ratios differentiable.
   - Wrap it as a `hedge` MCP tool. The agent picks the candidate instruments, calls
     the tool and explains the residual risk `r + H·w`.
   - Leave constraints (position limits, costs, round lots) and gamma-aware hedging
     for later. Both are possible in JAX, with `optax` or Newton steps using
     `jax.hessian`.
3. **Calibration QA.** The agent fits a SABR smile, reads each strike's residual, flags
   quotes that fit badly or suggest arbitrage, refits with the `exclude` subset
   `calibrate_smile` already accepts (weights need the library change noted in
   Phase 1), and writes up what it changed and why.
4. **Blog explainer agent.** It answers readers' questions, such as "why is vega largest
   at the money?", by running the code and quoting real outputs from `black.py`.
   - **Built 2026-12-04:** the tools it needs.
     - `black_greeks`: Black-76 to third order, from a forward or from FX spot.
     - `sabr_greeks`: naive, SABR and Bartlett deltas, parameter sensitivities and the
       Hessian, through the formula.
     - `sabr_quote_risk`: the parameter Jacobian dθ/dq, quote vega and quote cross-gamma,
       through the calibration.
     - `blog_examples`: each post's worked examples (Parts 3, 4, 6 and 7) as
       ready-made tool calls, with the values the post prints.
   - The maths is in the library, not the server: `jax_finance/sabr_greeks.py`,
     `black_price_from_spot` in `black.py`, and `market_quote_parameter_jacobian` and
     `market_quote_gamma` in `sabr_risk.py`, tested in `tests/test_sabr_greeks.py`.
   - `tests/test_mcp.py` runs every blog example through the server and checks all 101
     published values at their printed precision, so the posts' numbers are the tools'
     contract. That is part of Phase 2's "goldens as MCP tests" too.
   - 2026-12-17: Part 7 was published on 2026-12-10 and the examples now follow the post,
     not the outline. The post's naive delta is Black at the market vol for the strike;
     `sabr_greeks` keeps Black at the SABR vol, so that value isn't compared (0.714
     against the post's 0.713 at the 25-delta put). The demo explains the difference.
   - The Greek tools take explicit inputs (forward, expiry, rate) as well as a tenor,
     because the blog uses r = 5% and the server's market uses SOFR.
   - The explainer itself is the `explain_greeks` prompt (built 2026-12-19, below).

**Exit criterion: the hedging demo**, "an agent that hedges a swap book in 30 seconds,
where every number comes from one reverse-mode pass".

**Built 2026-12-19:**
- **Hedge solver** in `jax_pv01/pv01_jax/hedge.py`, which settles the open question:
  - `hedge_ratios(r, H, ridge)`: one `lstsq` call. For a ridge it solves the augmented
    system `[H; √λ I]`, with λ relative to H's column norms so that `ridge` has no units.
    The square root is split so that derivatives stay finite at `ridge = 0`.
  - `hedge_from_quotes`: the whole chain from quotes to curves to PV01s to hedge ratios
    in one JAX function, with the PV01s from one `jacrev` of the stacked PVs. Its ratios
    are differentiable in the quotes, and a test checks `jacfwd` against a bump.
  - Tests are in `jax_pv01/tests/jax_port/test_hedge.py`.
- **`hedge` tool:**
  - Candidates are `HedgeSwap`s: spot-starting and at par unless a rate is given. The
    default is par swaps at every LIBOR tenor.
  - It reports each hedge trade (direction and notional), the PV01 before and after, the
    largest residual buckets, and `hedge_trades` ready for `portfolio_pv01` as a check.
  - It reuses each tenor's compiled PV01, not `hedge_from_quotes`, so a new combination
    of book and candidates doesn't recompile. A warm call takes about 30 ms.
  - Its golden test checks the result against `portfolio_pv01` and the least-squares
    condition.
- **Calibration QA:**
  - `calibrate_smile` now reports a butterfly check: the SABR density by AD over a strike
    grid, using `sabr_density` in `jax_finance/sabr_greeks.py`, with any negative
    intervals.
  - `tenor="all"` adds a calendar check on ATM total variance. Every EUR/USD fit passes
    both.
  - Per-quote weights are still deferred: they need the `calibrate_sabr` change.
- **Workflows as MCP prompts:** `pnl_explain`, `hedge_book`, `calibration_qa` and
  `explain_greeks`, in `jax_finance_mcp/prompts.py`. Claude Code shows them as
  `/mcp__jax-finance__<name>`. MCP prompts were chosen over a skill, so any MCP client
  gets them.
- **Evals:**
  - `jax_finance_mcp/evals.py` has five scenarios with known answers. Each renders a
    workflow prompt and lists the numbers a correct reply must contain.
  - `tests/test_mcp_workflows.py` recomputes every answer key from the tools.
  - `examples/run_mcp_evals.py` sends the scenarios through `claude -p` and grades the
    replies. It's a dry run unless given `--run`, because it costs money, and it hasn't
    been run yet.
- **Hedging demo:** step 14 of the demo hedges the two-swap book with 2y, 5y and 10y par
  swaps. The RMS PV01 falls from 1,477 to 142 GBP/bp. The residual is the 6M fixing and
  the OIS buckets, which spot-starting LIBOR swaps can't reach.
- **Exit criterion:** the tool side is met. A warm `hedge` call takes milliseconds, and
  the agent's turn is mostly model time. It hasn't yet been timed with a live agent.
- **Warm-up:** the default hedge candidates add about 37 s. `hedge` is ready after about
  75 s, and everything after about 3 minutes.

## Phase 4: Portfolio state (only if needed)
- Start with the agent keeping the trade list in its own context.
- Add `create_portfolio` → `portfolio_id`, backed by SQLite or Redis, only if workflows
  really need it. Keep it in an external store, not in process memory, so it doesn't
  tie the server to one process.
- This, not curves, is where Redis earns its place: a portfolio can't be rebuilt from
  its ID. A curve recalibrates in about the time a Redis round trip takes.

## Phase 5: Link to roadmap items 9 and 11
- **Item 9 (GPU):** add a batch scenario tool that reprices thousands of scenarios in
  one `vmap`'d call. The hedge solver can be batched the same way.
- **Item 11 (cloud):** move to Streamable HTTP with `stateless_http=True`, and run the
  warm-up when the container starts. The tool functions don't change. The
  self-describing IDs already make it safe to run as several replicas.
- **Cold starts:** JIT compilation, not calibration, is the costly state, and it can't
  live in Redis. JAX's persistent compilation cache
  (`jax.config.update("jax_compilation_cache_dir", ...)`) keeps compiled programs on
  disk or a shared volume, so a new container skips most of the 2-minute warm-up.
- REST and GraphQL front ends can wrap the same service functions.

## Deliverable
A capstone blog post built on the Phase 3 hedging demo.

## Open questions
- None open. (Settled 2026-12-19: the hedge solver lives in `pv01_jax`; see Decisions.)

## Decisions
- 2026-11-30: `what_if` handles both swaps and FX options. The instrument's type
  decides which `pv_from_quotes` it uses: `pv01_jax.risk` for swaps,
  `jax_finance.sabr_risk` for FX options.
- 2026-12-02: Phases 0–1 first. The server ships as an `[mcp]` extra on jax-finance;
  `pv01_jax` stays a separate editable install.
- 2026-12-02: curve IDs are self-describing, not hashed (see Phase 0).
- 2026-12-02: the curve cache is `functools.lru_cache` holding plain data, so a Redis
  port is a one-decorator change if it's ever needed. Redis is reserved for Phase 4
  portfolio state.
- 2026-12-04: SABR Greeks report all three deltas (naive, SABR, Bartlett) side by side,
  as the Part 7 outline does, rather than choosing one convention.
- 2026-12-04: the smile-quote gamma question is closed. Second derivatives through
  `lax.custom_root` match a bumped `market_quote_vega` (`tests/test_sabr_risk.py` and
  `tests/test_sabr_greeks.py`), so `market_quote_gamma` is in the library and the FX P&L
  explain uses it.
- 2026-12-04: the blog examples are served by a `blog_examples` tool, so the agent reads
  each post's inputs from the server instead of quoting them from memory.
- 2026-12-17: `sabr_greeks` keeps its naive delta as Black at the SABR vol. Part 7 uses
  the market vol, so that value isn't compared in `blog_examples`; the demo explains the
  difference.
- 2026-12-19: SABR vols are tested against QuantLib through `sabr_greeks`, given fixed
  parameters (`Smile.parameters`), rather than through a separate `sabr_vol` tool. That
  keeps one SABR tool and also allows bump tests with the parameters held fixed.
- 2026-12-19: the hedge solver is in `pv01_jax/hedge.py`, because it's generic risk
  maths. The `hedge` tool wraps it, using each tenor's cached compiled PV01 so that a new
  mix of book and candidates doesn't recompile.
- 2026-12-19: the workflows are MCP prompts, not a Claude Code skill, so any MCP client
  gets them and they ship with the server.
- 2026-12-19: the eval runner is a dry run by default. `--run` calls the model and costs
  money.
