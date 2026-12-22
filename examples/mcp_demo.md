# jax-finance MCP demo

A 20-minute walkthrough of the jax-finance MCP server in Claude Code. You ask questions in
plain English; the agent calls the pricing and risk tools and explains the results. Every
number comes from the JAX kernels, with sensitivities from automatic differentiation, so
you can check each answer against the expected values below.

The tools are read-only. Nothing here books or changes a trade.

## Setup (once)

From the repo root, in the project's virtual environment:

```bash
pip install -e jax_pv01 && pip install -e ".[mcp]"
claude mcp add jax-finance -- "$PWD/jax_env/bin/python" -m jax_finance_mcp
```

Copy the second command exactly: the module name is `jax_finance_mcp`, with nothing after
it. Then:

1. **Open a new Claude Code session in this repo.** In VS Code, open a new Claude Code tab;
   in a terminal, run `claude` from the repo root. The server is registered for this
   folder only, and a session started before you registered it won't see the tools.
2. **Check the connection:** type `/mcp`. `jax-finance` should show as connected.
3. **Give it about 40 seconds.** Claude Code starts the server itself (you don't run it),
   and the server compiles its kernels in the background. The default curves and FX are
   ready after about 30 s, the Greek tools after about 40 s and `hedge` (step 14) after
   about 75 s; a question asked sooner still works, just slowly.
4. **Allow the tools** when Claude Code first asks. "Always allow" for this server saves
   prompts for the rest of the demo.

## The market and the example swap

- **Rates:** GBP OIS discount and LIBOR 6M forward curves on 2016-08-01, 19 quotes in all,
  with three interpolators: `linear` (the default), `dq` (double quadratic) and `ncs`
  (natural cubic spline).
- **FX:** EUR/USD smiles for 16 expiries, from overnight to 5y, each fitted with SABR.
  Expiries are measured from 2026-01-02, an assumed date; the sample data has none.
- **The example swap**, used whenever you don't describe one: an 8-year GBP swap starting
  6 months after spot, paying 2.5% fixed on GBP 10m.

## The script

Each step gives the question to type, what the agent should do, and what a correct answer
shows. The agent's wording will vary; the numbers shouldn't.

### 1. Look around

> What market data does jax-finance have?

**The agent should** call `list_market_data`.

**A correct answer** lists two GBP curves (10 OIS quotes, 9 LIBOR 6M quotes), the three
interpolators, and 16 EUR/USD tenors with forwards and smile quotes.

**The same data as resources.** Type `@` and pick `jax-finance:market://gbp-20160801/curves`
from the list, or type it in full:

> @jax-finance:market://gbp-20160801/curves What instrument is each LIBOR curve node, and
> what's the 10-year quote?

**A correct answer,** read from the resource without a tool call: the LIBOR 6M curve has
one fixing (`GBP-FIX-L6M`, 0.57969%) and eight swaps (`GBP-IRS6M-1Y` to `-30Y`, convention
`GBP-FIXED-6M-LIBOR-6M`). The 10-year swap is `GBP-IRS6M-10Y` at 0.84%. Both curves are
Act/365F with flat extrapolation. The other resources are `market://eurusd/smiles`, with
each tenor's strikes and vols, and `curves://<curve_id>`, with a curve set's calibrated
nodes.

### 2. Price and risk a swap

> What's the PV of the example swap, and its PV01 to each market quote?

**The agent should** call `swap_pv01`.

**A correct answer:**

| | Value |
|---|---|
| PV | −1,367,900.79 GBP |
| Total PV01 | +8,554.36 GBP per bp |
| Largest buckets | 10y swap +5,908.13, 5y swap +2,496.15, 6m LIBOR fixing −503.77 |

**Point to make:** all 19 sensitivities come from one reverse-mode pass through the curve
calibration, not 19 bump-and-recalibrate runs.

### 3. Explain a P&L

> If the 5y swap rate rises 3bp and the 10y rises 5bp, what's the P&L on the example swap,
> and how much of it do PV01 and gamma explain?

**The agent should** call `swap_pv01`, `cross_gamma` (restricted to the two quotes it
shifts) and `what_if`, then compare.

**A correct answer:**

| | GBP |
|---|---|
| PV01 term (3 × 2,496.15 + 5 × 5,908.13) | +37,029.10 |
| Gamma term (½ dᵀGd) | −0.40 |
| Estimate | +37,028.71 |
| Full revaluation (`what_if`) | +37,028.71 |
| Gap | about 0.00005 |

**Point to make:** the AD sensitivities are exact, so for a move this size the estimate
and the full revaluation agree to a fraction of a penny.

### 4. Push it harder

> Now try 50bp on the 5y and 100bp on the 10y. How good is the estimate?

**A correct answer:** PV01 term +715,620.57, gamma term −184.05, full revaluation
+715,437.00. The gap is about 0.47 GBP. Even a large move is almost entirely first and
second order for this swap.

### 5. Same swap, three interpolators

> Compare the example swap's PV01 under the linear, dq and ncs curves.

**The agent should** call `swap_pv01` three times, with `curve_id`s
`gbp-20160801:linear`, `gbp-20160801:dq` and `gbp-20160801:ncs`.

**A correct answer:**

| Interpolator | PV (GBP) | Total PV01 (GBP/bp) | 10y bucket | 5y bucket | 3y bucket |
|---|---|---|---|---|---|
| linear | −1,367,900.79 | 8,554.36 | 5,908.13 | 2,496.15 | −1.3 |
| dq | −1,366,361.40 | 8,552.87 | 6,780.3 | 3,185.3 | −931.6 |
| ncs | −1,368,040.96 | 8,553.27 | 6,750.4 | 4,539.0 | −3,422.8 |

**Point to make:** the total risk barely changes, but where it sits does. The cubic spline
puts large offsetting risk on quotes the swap doesn't obviously depend on, which matters
when you hedge bucket by bucket.

### 6. A trap: risk the swap doesn't have

> What happens to the example swap if the 30y rate rises 8bp?

**A correct answer:** zero P&L, with an explanation that an 8-year swap starting in 6
months has no exposure to the 30y quote (its 30y PV01 is zero on the linear curves). A
weaker answer reports the number without saying why.

### 7. A small book

> Add a 5-year spot-starting swap receiving 1% fixed on GBP 10m. What are the PV and PV01
> of the two swaps together?

**The agent should** call `portfolio_pv01` with both swaps.

**A correct answer:** total PV −1,148,761.98 GBP, total PV01 +3,513.76 GBP per bp. The
receiver offsets roughly 60% of the payer's rate risk.

### 8. An FX option scenario

> For a 3-month EUR/USD call struck at 1.11 on EUR 1m: if ATM vol rises 1 point and the
> 25-delta risk reversal falls 0.5, what's the P&L, and how close is the vega estimate?

**The agent should** call `fx_option_quote_vega` (which returns vega and the quote
cross-gamma) and `what_if` with an `fx_option`.

**A correct answer:**

| | USD |
|---|---|
| PV | 5,038.69 |
| Vega to ATM / rr25 / bf25 / rr10 / bf10 (per vol point) | 1,707.01 / 308.21 / 837.17 / 240.62 / 169.58 |
| Vega term (1 × 1,707.01 − 0.5 × 308.21) | +1,552.91 |
| Gamma term (½ dᵀGd, ATM and rr25 only) | +81.66 |
| Estimate | +1,634.57 |
| Full revaluation (`what_if`) | +1,623.01 |
| Gap | about −11.56, or 0.7% |

**Point to make:** vega alone misses by about 70 (4%), much more than for the swap, because
an option's value is strongly curved in vol. The quote gamma, taken through the SABR
calibration by the implicit function theorem, recovers most of it.

### 9. Check a smile fit

> Fit SABR to the 3-month EUR/USD smile. Which point fits worst? Refit without the 25-delta
> put and tell me how well the fit predicts it.

**The agent should** call `calibrate_smile` for `3m`, then again with
`exclude: ["25d_put"]`.

**A correct answer:** α ≈ 0.0568, ρ ≈ −0.150, ν ≈ 1.339, and every residual is under 0.01
vol points; the worst is the 25-delta put at −0.0075. Refitted without it, the model
misses that point by −0.013 vol points: the other four quotes predict it to about a
hundredth of a vol point.

### 10. A bad input

> What's the PV01 of a 6-month swap?

**A correct answer:** the tool rejects it (swaps here run a whole number of years) and the
agent says so, or asks whether a 1-year swap would do. It should not invent a number.

### 11. Reproduce a blog post

> Reproduce the second-order Greeks from Part 4 of the blog and check them against the post.

**The agent should** call `blog_examples`, find `part4-second-order-block`, and make its
`black_greeks` call unchanged.

**A correct answer:** gamma 7.2126, vanna −0.2636 and volga 0.0168 for the 3-month
EUR/USD call (F 1.0850, K 1.0800, T 0.25, r 5%, σ 10%), matching the post to every printed
digit. Any of the other examples works the same way; ask *"Which blog examples can you
reproduce?"* for the list.

### 12. SABR deltas

> Using the Part 7 inputs, compare the naive, Hagan and Bartlett deltas at the 1-year
> 25-delta put, ATM and 25-delta call strikes, for beta 0.5 and beta 1. What does the
> comparison show?

**The agent should** call `sabr_greeks` six times (three strikes, two βs), with
`smile: {tenor: "1y", rate_pct: 5, beta: 0.5}` or beta 1, and `strike` set to `"25d_put"`,
`"atm"` or `"25d_call"`. Or it can call `blog_examples` and use `part7-deltas`.

**A correct answer** (β = 0.5 / β = 1):

| 1y strike | Naive | Hagan (`deltas.sabr`) | Bartlett |
|---|---|---|---|
| 25Δ put | 0.714 / 0.714 | 0.749 / 0.759 | 0.744 / 0.741 |
| ATM | 0.476 / 0.476 | 0.470 / 0.484 | 0.463 / 0.462 |
| 25Δ call | 0.238 / 0.238 | 0.194 / 0.203 | 0.189 / 0.186 |

The Hagan and Bartlett columns match Part 7's table exactly. The tool returns the Hagan
delta as `deltas.sabr`: the SABR delta with α held fixed, so the vol moves along the
backbone.

**The naive delta differs from the post at the 25Δ put: 0.714 here, 0.713 in Part 7.**
Both are the Black delta at a fixed vol, but at different vols. The post uses the market
vol for that strike; the tool uses the SABR vol at the strike, because it prices off the
fitted smile. The fit sits below the market vol at the 25Δ put, by 1.5 bp of vol at
β = 0.5 and 0.6 bp at β = 1, and a lower vol gives a slightly higher in-the-money delta:
0.7138 and 0.7136 here, against 0.7134 at the market vol, which the post rounds to 0.713.
At ATM and the 25Δ call the two agree to the printed digits. A good agent spots the difference
and explains it, rather than calling either number wrong.

**Point to make:** the choice of β moves the Hagan delta (by 0.014 at ATM), but hardly
moves Bartlett's (0.001). The smile fits almost equally well at either β, because ρ
compensates, so a hedge that depends on β is a hedge that depends on an assumption the
market can't pin down.

**Follow-up:** *"And the formula Greeks of a 1y 1.15 call at beta 1?"* The agent calls
`sabr_greeks` with `strike: 1.15`. Part 7 prints the same values: α 0.0629, ρ −0.0735,
ν 0.773, SABR vol 6.77%, price 0.011524, ∂V/∂α 0.3505, ∂V/∂ρ 0.006195, ∂V/∂ν 0.004821
(raw derivatives, per unit notional).

### 13. Which quote drives which parameter

> For the 1-year EUR/USD smile at beta 1, how much does each SABR parameter move when each
> market quote moves 1 vol point?

**The agent should** call `sabr_quote_risk` with `smile: {tenor: "1y", beta: 1}` and no
strike.

**A correct answer** (change per vol point; the largest in each row in bold):

| | ATM | rr25 | bf25 | rr10 | bf10 |
|---|---|---|---|---|---|
| α | **0.0099** | −0.0002 | 0.0054 | −0.0002 | −0.0035 |
| ρ | 0.003 | **0.107** | 0.000 | 0.081 | 0.013 |
| ν | −0.051 | −0.005 | −0.068 | −0.002 | **0.286** |

This is Part 7's table, to every printed digit.

**Point to make:** the usual rule of thumb (α is the level, ρ the skew, ν the wings) comes
out of the implicit function theorem as numbers: ρ follows the risk reversals and ν the
10-delta butterfly.

**Follow-up:** *"And the vega of a 1y 1.15 call to each quote, with a 5% rate?"* The agent
adds `strike: 1.15` and `rate_pct: 5`. A correct answer, per unit notional per vol point,
matching Part 7:

| ATM | rr25 | bf25 | rr10 | bf10 |
|---|---|---|---|---|
| 0.003252 | 0.000575 | 0.001581 | 0.000428 | 0.000247 |

The ATM vega dominates, then the 25-delta butterfly, because a 1.15 strike sits out
towards the 25-delta call where the smile's curvature matters. Part 7's bump-versus-IFT
table prints the ATM value as 0.3252: that's per unit of decimal vol, 100 times larger.

### 14. Hedge the book (the capstone)

> Hedge the two-swap book from step 7 with spot-starting par swaps at 2y, 5y and 10y.
> What do I trade, how much risk is left, and why can't those swaps remove it?

**The agent should** call `portfolio_pv01` on the book, then `hedge` with the book and
three candidates (`{tenor: "2y"}`, `{tenor: "5y"}`, `{tenor: "10y"}`). It should then call
`portfolio_pv01` again on the book plus the returned `hedge_trades`, to check the result.
The packaged workflow does the same: type `/mcp__jax-finance__hedge_book`.

**A correct answer:**

| Hedge | Direction | Notional (GBP) | Rate |
|---|---|---|---|
| 5y par swap | pay fixed | about 4,988,000 | 0.56% |
| 10y par swap | receive fixed | about 6,011,000 | 0.84% |
| 2y par swap | pay fixed | about 1,000 (negligible) | 0.48% |

| | Before | After |
|---|---|---|
| RMS PV01 per quote (GBP/bp) | 1,477.25 | 142.47 |
| Largest buckets left | | 6M fixing −503.77, OIS 5y +294.97, OIS 10y +199.52 |

The check matches: `portfolio_pv01` on book plus hedges reproduces the residual.

**Point to make:** every number comes from AD PV01 vectors and one least-squares solve,
and a warm server answers in milliseconds. The agent's job is the judgement. The swaps
flatten the 5y and 10y swap buckets but can't touch what's left: the 6M LIBOR fixing
belongs to the forward-starting swap and needs a 6M instrument, and the OIS buckets are
discounting risk that LIBOR swaps don't carry one-for-one. A good answer says so instead
of adding more swaps.

**Try also:** add 9y to the candidates. 9y and 10y are near duplicates, so the plain solve
pays fixed on about 22.6m of 9y and receives on 22.4m of 10y, to cut the residual RMS from
142.47 only to 142.12. With `ridge: 1e-4` it receives 0.43m of 9y and 5.70m of 10y, for a
residual of 142.48: almost the same hedge quality from far smaller trades.

### 15. A packaged calibration QA

> /mcp__jax-finance__calibration_qa 3m 1

**The agent should** follow the workflow's steps: `calibrate_smile` for 3m, flags,
arbitrage checks, and a refit without the worst point.

**A correct answer:** RMSE 0.53 bp of vol, nothing flagged (every residual is under 2 bp),
`butterfly_ok` true. The worst point is the 25-delta put at −0.0075 vol points. Refitted
without it, the other four miss it by −0.013 vol points: within a few bp, so it's
consistent with the smile. Recommendation: keep the fit. The other workflows are
`pnl_explain`, `hedge_book` and `explain_greeks`; type `/mcp__jax-finance__` to list them.

## Checking the agent

- **Compare every number with the tables above.** The tool outputs are exact; differences
  come from the agent.
- **Watch the arithmetic in steps 3, 4 and 8.** The agent adds the PV01 and gamma terms
  itself. If its sum differs from the tables, that's the model's arithmetic, not the
  server's.
- **Watch which tools it calls.** A good run starts with `list_market_data` when unsure,
  uses exact quote labels such as `GBP-IRS6M-10Y`, and restricts `cross_gamma` to the
  quotes it shifts.
- **Watch the units in steps 11–13.** The Greek tools return raw derivatives per unit
  notional, as the posts print them, alongside market units. An agent that mixes the two
  will be off by a factor of 100 (per vol point against per unit of vol) or of the
  notional.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Failed to reconnect to jax-finance: CONNECTION_CLOSED` | Run `claude mcp get jax-finance` and check the command ends `-m jax_finance_mcp`, with nothing after it. The server's own error is in the newest file under `~/.cache/claude-cli-nodejs/*/mcp-logs-jax-finance/`. |
| The agent doesn't seem to have the tools | Start a new session in the repo root, then check `/mcp`. |
| The first answer takes a minute | The server is still compiling. Everything, including the `dq` and `ncs` curves, is ready after about 3 minutes. |
| Different numbers for FX | The expected values assume expiries from 2026-01-02, set in `jax_finance_mcp/market.py`. |
| You want to see what the server did | Register it with a log file: `claude mcp add jax-finance -e JAX_FINANCE_MCP_LOG_FILE="$HOME/.cache/jax-finance-mcp/server.log" -- "$PWD/jax_env/bin/python" -m jax_finance_mcp`. The log has each tool call, its duration, and any rejected input. |
| The `@` list has no `jax-finance:` resources | The session is running an older copy of the server; reconnect it in `/mcp`. |
| The demo's tools are missing (`black_greeks`, `sabr_greeks`, …) | The session is running an older copy of the server. Reconnect it in `/mcp`, or start a new session. |
