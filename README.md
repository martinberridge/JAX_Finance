# JAX_Finance

Companion code for the [autodiff for Greeks](https://martinberridge.github.io/JAX_Finance/)
blog series: derivatives pricing written as pure JAX functions, with the risk taken by
automatic differentiation instead of by hand or by bumping. It covers three problems:

- **Black-76 options:** price and all Greeks from one reverse-mode pass.
- **SABR:** Hagan implied vols, an Adam and Newton calibration compiled as one function, and
  FX quote risk taken through it by the implicit function theorem.
- **Swap PV01 through curve calibration:** sensitivity to every market quote, with the
  derivative taken through the Newton calibration by the implicit function theorem.

## Repository layout

```
├── jax_finance/   Black-76 and SABR kernels; FX market-data helpers in jax_finance.fx
├── jax_pv01/      Swap PV01: the pv01_jax kernel, its NumPy reference, data, tests, benchmarks
├── jax_finance_mcp/  Read-only MCP server over both kernels, for agents (see "MCP server")
├── examples/      Runnable demos: black.py, sabr.py, pv01.py
├── tests/         Tests for jax_finance
├── docs/          Source of the GitHub Pages blog, plus the PV01 write-up
└── notes/         Working history: refactor plan and build prompts. Not needed for review.
```

`jax_finance` and `jax_pv01` install separately, each with its own `pyproject.toml`, because
`jax_pv01` carries a Strata-style input layer that the Black and SABR code doesn't need.
[`jax_pv01/README.md`](jax_pv01/README.md) describes its packages and tests.

## Reviewing this code

A suggested order, smallest first:

1. **[`jax_finance/black.py`](jax_finance/black.py)** with
   [`tests/test_black.py`](tests/test_black.py): the whole pattern in about 120 lines.
2. **[`jax_finance/sabr.py`](jax_finance/sabr.py)** with
   [`tests/test_sabr.py`](tests/test_sabr.py) and
   [`tests/test_regression.py`](tests/test_regression.py).
3. **[`jax_pv01/pv01_jax/risk.py`](jax_pv01/pv01_jax/risk.py)** and
   [`calibrate.py`](jax_pv01/pv01_jax/calibrate.py): AD through the calibration, with
   [`test_implicit_derivatives`](jax_pv01/tests/jax_port/test_implicit_derivatives.py) and
   [`test_bump`](jax_pv01/tests/jax_port/test_bump.py).
4. **[`jax_pv01/benchmarks/`](jax_pv01/benchmarks/)**: how the numbers below were measured.

What the tests compare against:

| Code | Independent reference |
|---|---|
| Black-76 Greeks | Closed forms written with `math.erf` |
| SABR vols | QuantLib `sabrVolatility`, captured in [`tests/golden/`](tests/golden/) |
| SABR calibration | Recovery of known parameters; `scan` against a ported Python loop |
| SABR quote risk | Bump-and-recalibrate on the converged fit |
| FX helpers | Delta and strike round trips; quoted forwards against the rate differential |
| PV01 | Hand-coded sensitivities, bump-and-recalibrate, finite differences |

The PV01 goldens are regression baselines from this code, not Strata output, and a direct
comparison with Strata hasn't been run. [`docs/pv01_jax.md`](docs/pv01_jax.md) lists the known
convention differences.

## Architecture: kernel → transform → risk

Each problem has the same three layers.

| Layer | What it is | Where |
|---|---|---|
| **Kernel** | A pure function from inputs to a price, with no derivative code in it | `black_price`, `sabr_implied_vol`, `pv_swap`, `residuals` |
| **Transform** | JAX turning that function into its derivative, batch or compiled form | `jax.grad`, `jax.jvp`, `jax.vmap`, `jax.jit`, `lax.scan`, `lax.custom_root` |
| **Risk** | The Greeks or PV01 in market units | `compute_greeks_single`, `calibrate_sabr`, `market_quote_vega`, `market_quote_pv01`, `parallel_pv01` |

**Black-76** ([`jax_finance/black.py`](jax_finance/black.py)). With $\omega = +1$ for a
call and $-1$ for a put,

$$V = e^{-rT}\left[\omega F N(\omega d_1) - \omega K N(\omega d_2)\right], \qquad d_{1,2} = \frac{\ln(F/K) \pm \tfrac12\sigma^2 T}{\sigma\sqrt T}.$$

`value_and_grad` gives the price with delta, vega, theta and rho in one pass, and
`grad(grad)` gives gamma. The tests check them against the closed forms to 1e-10.

**SABR** ([`jax_finance/sabr.py`](jax_finance/sabr.py)). The Hagan (2002) lognormal vol,
with $z/x(z)$ replaced by its series near the money and a "double where", so values and
gradients stay finite at $K = F$. The formula is in the module docstring.

**PV01 through calibration** ([`jax_pv01/pv01_jax`](jax_pv01/pv01_jax)). The
curves' zero rates $z$ are calibrated so that each instrument's par rate matches its
quote: $r(z, q) = \mathrm{par}(z) - q = 0$, solved by Newton. The PV01 to the quotes is

$$\frac{\partial\,\mathrm{PV}}{\partial q} = \frac{\partial\,\mathrm{PV}}{\partial z}\,\frac{dz}{dq}, \qquad \frac{dz}{dq} = -\left(\frac{\partial r}{\partial z}\right)^{-1}\frac{\partial r}{\partial q} = \left(\frac{\partial\,\mathrm{par}}{\partial z}\right)^{-1}.$$

`lax.custom_root` applies this implicit-function rule, so reverse mode never
differentiates through the Newton iterations: it costs one transposed solve with the
Jacobian Newton already uses. The minimal path is two functions in
[`pv01_jax/risk.py`](jax_pv01/pv01_jax/risk.py):

```python
from pv01_jax.risk import market_quote_pv01, pv_from_quotes

pv = pv_from_quotes(problem, swap, q)        # calibrate the curves, then price the swap
pv01 = market_quote_pv01(problem, swap, q)   # jax.grad of pv_from_quotes, in GBP per bp
```

`problem` comes from `pv01_jax.resolve.resolve_calibration_problem` (the Strata example
configuration) or `pv01_jax.synthetic.synthetic_problem` (any size).
[`examples/pv01.py`](examples/pv01.py) runs the whole sequence, and
[`docs/pv01_jax.md`](docs/pv01_jax.md) maps the modules.

## Benchmark: AD costs about one extra calibration; bumping costs 2N

![Median time per market-quote PV01 against the number of quotes, log-log: the two AD lines rise from 0.3 to 7 ms between 10 and 160 quotes, the two bump-and-recalibrate lines from 0.6–2.7 ms to 1.8–2.3 s](docs/assets/pv01_scaling.png)

Reverse-mode AD costs 1.3–1.4 calibrations, whatever the number of quotes N. Bumping
each quote up and down costs 2N recalibrations: 297 calibrations' worth at N = 160,
against 320. Both run on **the same compiled JAX pricer and calibrator**, so the gap is
the method, not the implementation. From 10 to 160 quotes, AD gets 23× slower and
bumping 657–3,836× slower.

On the real 19-quote GBP configuration with linear interpolation:

| Method | Median time |
|---|---:|
| One calibration and price (`pv_from_quotes`) | 0.51 ms |
| AD, reverse mode (`market_quote_pv01`) | 0.70 ms |
| JAX bump and recalibrate, `vmap` | 3.1 ms |
| JAX bump and recalibrate, `lax.map` | 10.5 ms |
| Legacy NumPy bump (`pv01_pricer.bump_pv01`) | 18.4 s |

The NumPy row is legacy context: a hand-written, uncompiled NumPy port of the Strata
pipeline, so its gap mixes method and implementation. It isn't the comparison the chart
makes. Timings are medians of 20 runs after compilation, on CPU (JAX 0.10.0, WSL2), and
vary between runs. The full tables are in
[`real_config.md`](jax_pv01/benchmarks/results/real_config.md) and
[`scaling.md`](jax_pv01/benchmarks/results/scaling.md).

## Roadmap

| # | Post/TODO | Status | Code |
|---|---|---|---|
| 1 | [Getting the Greeks from autodiff: why options look like neural networks](docs/_posts/2026-11-07-Get-The-Greeks-Using_Autodiff.md) | Published 2026-11-07 | Concepts behind [`jax_finance/black.py`](jax_finance/black.py) |
| 2 | [Inside the autodiff engine: pullbacks, pushforwards and the backward sweep](docs/_posts/2026-11-16-Inside-The-Autodiff-Engine.md) | Published 2026-11-16 | JVP and VJP: `compute_greeks_single` in [`jax_finance/black.py`](jax_finance/black.py), `jax.jvp` and `jax.grad` in [`pv01_jax/risk.py`](jax_pv01/pv01_jax/risk.py) |
| 3 | [Autodiff Greeks in JAX: reading the gradient program and compiling it](docs/_posts/2026-11-19-Autodiff-Greeks-In-JAX.md) | Published 2026-11-19 | [`jax_finance/black.py`](jax_finance/black.py), benchmark [`examples/black_benchmark.py`](examples/black_benchmark.py) |
| 4 | [Autodiff Greeks in JAX: composing transformations, and where it goes wrong](docs/_posts/2026-11-23-Autodiff-Greeks-In-JAX-Composing.md) | Published 2026-11-23 | `hessian`, `jacfwd` and `vmap` over [`jax_finance/black.py`](jax_finance/black.py) |
| 5 | [What SABR Is For, and Why Automatic Differentiation Suits It](docs/_posts/2026-11-26-SABR-Autodiff.md) | Published 2026-11-26 | Concepts behind [`jax_finance/sabr.py`](jax_finance/sabr.py) |
| 6 | [Calibrating SABR in JAX and differentiating through the fit](docs/sabr-implementation-outline.md) | Published 2026-12-03 |  [`jax_finance/sabr.py`](jax_finance/sabr.py), [`examples/sabr_figures_plot.py`](examples/sabr_figures_plot.py), [`examples/sabr_figures_calibrate.py`](examples/sabr_figures_calibrate.py) |
| 7 | SABR in JAX: Greeks and quote risk through the calibration | Draft | [`jax_finance/sabr.py`](jax_finance/sabr.py) |
| 8 | PV01 by AD through curve calibration | Write-up in [`docs/pv01_jax.md`](docs/pv01_jax.md) | [`jax_pv01/pv01_jax`](jax_pv01/pv01_jax), demo [`examples/pv01.py`](examples/pv01.py) |
| 9 | Scale and Serve JAX Models on NVIDIA GPUs | - | - |
| 10 | Add services layer for REST/GQL/MCP | MCP server built (plan Phases 0–3); see [`notes/mcp-layer-plan.md`](notes/mcp-layer-plan.md) | [`jax_finance_mcp/`](jax_finance_mcp/) |
| 11 | Setup for deployment to cloud | - | - |

## Quickstart

```bash
python3 -m venv jax_env
source jax_env/bin/activate
pip install -e ".[fx,dev]"           # jax_finance, the FX helpers (QuantLib, SciPy, Polars), pytest
pip install -e "jax_pv01[bench]"     # pv01_jax and the Strata-port layers, matplotlib

pytest                               # root suite: Black, SABR, FX and regression tests (about eight minutes)
(cd jax_pv01 && python -m unittest discover -s tests -t .)
python examples/pv01.py              # PV and PV01 table for each interpolator
python examples/black.py             # Black-76 price and Greeks
python examples/sabr.py              # SABR calibration: synthetic smiles, then EURUSD
(cd jax_pv01 && python -m benchmarks.real_config)
(cd jax_pv01 && python -m benchmarks.scaling)
```

- The jax_pv01 package must be an editable install: its example CSVs are read from the
  source tree.
- `RUN_SLOW=1` adds the legacy bump-and-recalibrate comparisons to the jax_pv01 suite, which
  then takes about an hour. `benchmarks.real_config --slow` adds the slow legacy NCS bump.
- Importing `jax_finance` or `pv01_jax` turns on 64-bit floats (`jax_enable_x64`), which
  is a process-wide JAX setting.
- The first call of each compiled function includes JIT compilation, 2–20 s per
  interpolator for the PV01 functions.

## MCP server

[`jax_finance_mcp/`](jax_finance_mcp/) serves the pricing and risk functions to an AI agent
over the [Model Context Protocol](https://modelcontextprotocol.io). The agent decides what
to compute and explains the result; every number comes from the JAX kernels. The tools are
read-only: nothing books or changes a trade.

```bash
pip install -e jax_pv01 && pip install -e ".[mcp]"
python -m jax_finance_mcp            # stdio server; logs go to stderr

# Register it with Claude Code, then ask it questions
claude mcp add jax-finance -- "$PWD/jax_env/bin/python" -m jax_finance_mcp

# Or call the tools by hand, without an LLM
npx @modelcontextprotocol/inspector jax_env/bin/python -m jax_finance_mcp
```

| Tool | What it returns |
|---|---|
| `list_market_data` | GBP curve quotes and labels, EUR/USD smiles, conventions and units |
| `calibrate_curves` | A `curve_id`, convergence, and node quotes and zero rates |
| `swap_pv01`, `parallel_pv01`, `cross_gamma`, `portfolio_pv01` | Swap PV and market-quote risk in GBP per bp (per bp² for gamma) |
| `hedge` | Least-squares hedge of a swap book's PV01 with candidate swaps (default: par swaps at every LIBOR tenor), with the residual risk and the hedge trades |
| `price_option` | Black-76 price and Greeks |
| `black_greeks` | Black-76 Greeks to third order, from a forward or from spot and a foreign rate, as raw derivatives and in market units |
| `calibrate_smile` | SABR fit to a EUR/USD smile, with per-point residuals, RMSE, and butterfly and calendar arbitrage checks; points can be excluded |
| `sabr_greeks` | Naive, SABR and Bartlett deltas, dV/dα, dV/dρ, dV/dν and the Hessian, for a fitted smile or fixed α, ρ, ν; the strike can be a smile point such as `25d_put` |
| `sabr_quote_risk` | Change in α, ρ, ν per vol point in each smile quote and, given a strike, the option's quote vega and cross-gamma |
| `fx_option_quote_vega` | FX option PV, USD per vol point to each smile quote, and the quote cross-gamma |
| `what_if` | Full revaluation of a swap or FX option under shifted quotes |
| `blog_examples` | The blog posts' worked examples as ready-made tool calls, with the values each post prints |

The market data is also served as MCP resources, as JSON. In Claude Code, mention one as
`@jax-finance:market://eurusd/smiles`.

| Resource | What it holds |
|---|---|
| `market://gbp-20160801/curves` | GBP curve definitions: role, day count, extrapolation, the interpolator in each setting, and each node's instrument, convention, tenor and quote |
| `market://eurusd/smiles` | EUR/USD per tenor: forward, expiry, the five quotes, and the five smile points' strikes and vols |
| `curves://{curve_id}` | Calibrated nodes (quote and zero rate) for a `curve_id`, the same as `calibrate_curves` |

Four workflows are served as MCP prompts. Each fixes the steps and the report format. In
Claude Code they're slash commands, e.g. `/mcp__jax-finance__calibration_qa 3m 1`.

| Prompt | Workflow |
|---|---|
| `pnl_explain` | P&L explain: first- and second-order estimate, full revaluation, gap |
| `hedge_book` | Hedge a swap book, check it with `portfolio_pv01`, explain the residual |
| `calibration_qa` | SABR fit quality, arbitrage checks, a leave-one-out refit, a recommendation |
| `explain_greeks` | Answer a blog reader's question by running the posts' examples |

`python examples/run_mcp_evals.py` lists five scripted scenarios with known answers, one or
more per workflow. `--run` sends them through `claude -p` and grades each reply on the
numbers it must contain; that calls a model, so it costs money (capped per scenario by
`--max-budget-usd`).

Try: *"If the 10y swap rate rises 5bp and the 30y 8bp, what's the P&L on the example swap,
and how much of it do PV01 and gamma explain?"*

- A `curve_id` such as `gbp-20160801:linear:GBP-IRS6M-10Y=+5` spells out the interpolator
  and quote shifts, so any server process can rebuild the curves from it.
- The server compiles its kernels in the background when it starts. On a laptop CPU the
  linear curves and FX are ready in about 30 s, the Greek tools in about 40 s, `hedge`
  with its default candidates in about 75 s, and the `dq` and `ncs` interpolators in
  about 3 minutes. A tool called earlier compiles on first use. Set
  `JAX_FINANCE_MCP_SKIP_WARMUP=1` to skip it, or `JAX_FINANCE_MCP_WARM_TENORS=8y,10y` to
  choose the swap tenors it warms.
- Set `JAX_FINANCE_MCP_LOG_FILE` to a path to keep the server's log there as well as on
  stderr.
- FX expiries are measured from 2026-01-02, an assumed date: the sample EUR/USD data has
  none.
- `pytest tests/test_mcp.py tests/test_mcp_golden.py` checks the numbers through a real
  MCP client. Every tool is checked against an independent reference:
  - the PV01 goldens for all three interpolators
  - the Black-76 baseline and QuantLib's SABR vols
  - bump-and-revalue for every sensitivity
  - every value in `blog_examples` against the post that prints it

  The tests also cover the resources and a stdio round trip. A test fails if a tool is
  added without such a check. `tests/test_mcp_workflows.py` covers the hedge tool, the
  arbitrage checks, the prompts and the evals' answer keys.
- [`examples/mcp_demo.md`](examples/mcp_demo.md) is a 20-minute walkthrough with expected
  answers.
