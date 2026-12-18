# Agentic AI / MCP layer: ideas

Suggestions from a Claude Code session on 2026-11-23, in answer to "what application/layer
could I build using MCP/Agentic AI and this codebase", plus the follow-up on server state.
Nothing here has been built yet. It relates to roadmap item 9 ("Add services layer for
REST/GQL/MCP") in the top-level README.

## The proposal

Your roadmap already has "Add services layer for REST/GQL/MCP" as item 9, and the code is well suited to it. Every pricer is a pure function: market inputs in, numbers out, with exact sensitivities included. LLMs are weak at arithmetic and good at deciding what to compute and explaining the result. So the split that works is that the agent never does the maths. It calls your JAX kernels and reasons over what they return.

### What I'd build: an MCP risk server, with an analyst agent on top

#### Layer 1: MCP server
This would be a thin `jax_finance_mcp/` package, using FastMCP from the official Python `mcp` SDK, that wraps your existing risk-layer functions.

| MCP tool | Wraps | What the agent gets |
|---|---|---|
| `price_option` | `compute_greeks_single`, `batch_price_and_greeks` | Price, delta, gamma, vega, theta, rho |
| `calibrate_smile` | `calibrate_sabr_single_expiry`, `calibrate_sabr_surface_from_df` | α, ρ, ν, fit residuals per strike |
| `calibrate_curves` | `resolve_calibration_problem` / `synthetic_problem` + calibrate | A **handle** to a calibrated curve set, kept on the server |
| `swap_pv01` | `market_quote_pv01`, `as_labelled` | PV01 per quote, labelled by tenor, in GBP/bp |
| `parallel_pv01`, `cross_gamma` | same names in `risk.py` | Scalar PV01 and the quote × quote gamma matrix |
| `portfolio_pv01` | `portfolio_market_quote_pv01` | Aggregated risk across a list of trades |
| `what_if` | `pv_from_quotes` with shifted quotes | Full revaluation under a scenario |

**MCP resources** would expose the market data: the GBP curve configs and the 2016-08-01 quotes, the EURUSD vol surface from `jax_finance.fx.data`, and the curve nodes. The agent can then read the inputs, not just the outputs.

#### Layer 2: agent workflows this enables
1. **What-if and P&L explain.** For example: "If the 10y swap rate moves +5bp and the curve steepens, what's my P&L, and how much of it do PV01 and gamma explain?" The agent calls `swap_pv01` and `cross_gamma` for the Taylor estimate, then `what_if` for the full revaluation, and reports the gap. This is your series' argument (AD gives you everything cheaply) turned into a product.
2. **Hedge construction.** AD gives the full PV01 vector for the book and for each candidate hedge instrument. The agent picks the hedges, a tool solves the least-squares hedge ratios, and the agent explains the residual risk. That works because the sensitivities are exact and take milliseconds.
3. **Calibration QA.** The agent calibrates a SABR smile, reads the residuals, flags quotes that don't fit or look like arbitrage, reweights or drops them, refits, and writes up what it changed and why.
4. **Explainer agent for the blog.** It runs the examples live and answers "why is vega largest at the money?" with real numbers from `black.py`, not prose from memory.

### Design points specific to this codebase
- **Keep the server long-lived and warm it at startup.** JIT compilation costs 2–20 s per interpolator, but the warm calls take about 0.7 ms. A per-request process would be dominated by compile time.
- **Keep state on the server, behind handles.** Store calibrated curve sets and SABR fits on the server and return a `curve_id`. The agent passes that ID instead of shipping arrays through the context window.
- **Use market units at the boundary.** Take tenors as strings (`"10y"`), shifts in bp and notionals with currency, and return labelled dicts via `as_labelled`, not raw arrays. The agent's accuracy depends heavily on this.
- **`jax_enable_x64` is process-wide.** That's fine in a dedicated server process, but it's a reason not to embed the kernels inside some other app's process.
- **Keep it read-only.** Pricing and risk only, with no booking or execution tools, so the agent can't do harm.
- **Use the tests as tool contracts.** Your goldens (QuantLib SABR, closed-form Black, bump-vs-AD) can become MCP-level tests, so you can show the agent's numbers are the verified numbers.

### How it fits the roadmap
- **Item 9** is the MCP server above. REST or GraphQL can wrap the same service functions, so MCP is just one more front end on that layer.
- **Item 8 (GPU)** becomes the reason for a batch tool. One `vmap`'d call can reprice or risk thousands of scenarios at once.
- **Item 10 (cloud)** deploys the server with warm-up done at container start.

The demo-and-blog angle would be something like "an agent that hedges a swap book in 30 seconds, where every number comes from one reverse-mode pass". That's a natural capstone to the series.


## Follow-up: does the MCP server maintain state?

Not by default. MCP keeps a session between client and server, but the protocol gives you nowhere to store data. Any state is whatever you keep in your own server process, so whether it survives depends on the transport and how you deploy.

### What MCP itself gives you
- **stdio transport** (local, e.g. Claude Code or Claude Desktop launching your server): the client starts one server process and keeps it running for the whole client session. Python objects you hold in memory last across tool calls, but they're lost when the client restarts or the process dies. Each client gets its own process, so nothing is shared between users.
- **Streamable HTTP transport** (remote or cloud): the server can run **stateful**, tying calls together with an `Mcp-Session-Id` header. Or it can run **stateless** (FastMCP's `stateless_http=True`), where each request stands alone. Stateless is what you'd want behind a load balancer on cloud deployment (item 10), and then any state has to live outside the process, such as Redis, or be recomputed.
- **Resources** can *expose* state, for example `curves://{id}`, and clients can subscribe to change notifications. They're a way to read state, not a store for it.

### What that means for this codebase
There are two kinds of state, and they need different treatment.

1. **The JIT compilation cache.** This is the one that really matters. First calls take 2–20 s to compile and later calls about 0.7 ms. It lives in the process, so you get it for free in any long-lived process: stdio, or an HTTP server warmed at startup. It's the main reason not to run one process per request.
2. **Domain state** (calibrated curves, SABR fits). This matters less than it looks, because recomputing is cheap: a curve calibration takes about 0.5 ms. That changes my earlier suggestion. Rather than random session handles, I'd use **content-addressed IDs**:
   - The ID is a hash of (curve config, quote vector, interpolator), and the tool keeps a cache keyed on it.
   - If the cache has it, use it. If not (after a restart, or on another replica), recalibrate from the inputs. The quotes are part of the key, so the result is deterministic.
   - That keeps the server effectively stateless and safe to scale horizontally. The agent still passes a short ID instead of arrays.

The one case that needs real persistent state is something the agent builds up over a conversation, like a hypothetical book of trades it assembles step by step. For that, either the agent keeps the trade list in its context and sends it on each call (simplest, and it stays visible), or you add an explicit `create_portfolio` → `portfolio_id` tool backed by SQLite or Redis.

For a first version: use stdio, an in-memory cache keyed by content hash, and warm-up at startup. That needs no infrastructure and carries over unchanged to stateless HTTP later.
