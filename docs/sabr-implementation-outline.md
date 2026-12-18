---
title: "Outline: SABR in JAX (Part 6)"
published: false
---

# Outline: calibrating SABR in JAX and differentiating through the fit

Working outline for Part 6 of `autodiff-for-greeks`. Last updated 24 November 2026.

**Part 5** is the explainer, *What SABR Is For, and Why Automatic Differentiation Suits It*
(draft: `sabr-post-1.md`, not in this repo). It ends by promising: Hagan's formula as a pure
function, the ATM case, calibration to delta-quoted smiles, and the full set of Greeks,
including through the calibration. Part 6 has to deliver exactly that.

- **Thesis:** one pure function, differentiated three ways: for calibration, for Greeks, and
  through the calibration.
- **Reader:** has finished Parts 1–5. Part 5 covers why a smile model is needed, the SDEs, the
  parameters and the Hagan caveats, so none of that is repeated here.
- **Length:** about 4,300 words (Part 3 was 4,299). If it overruns, split after section 5 into
  calibration and risk.
- **Running example:** EUR/USD 1y from `jax_finance.fx.data`, β = 1. The risk example is a
  1.15 call with a 5% discount rate.

## 1. Recap and the kernel (700 words)

- Open on Part 5's last paragraph. The quote risk it calls the hardest layer is where this
  post ends up.
- Walk through `sabr_implied_vol` in [`sabr.py`](../jax_finance/sabr.py) in three pieces: the
  prefactor and `D`, `z/x(z)`, and the time adjustment.
- It's a pure function with no derivative code, like `black_price`. The calibration loss built
  on it is 103 jaxpr equations; value plus gradient is 227.
- **The 0/0 at the money**, which pays off Part 4's forward reference to the double `where`:

| `z/x(z)` at K = F | Value | Gradient |
|---|---|---|
| Direct formula | NaN | NaN |
| Single `where` | 1.0 | NaN |
| Double `where` | 1.0 | finite |

- **The NaN isn't the only problem.** The direct formula also loses digits near the money: at
  K/F − 1 = 1e-10 it's wrong by 2e-8. The series threshold `_Z_SERIES = 1e-4` balances
  truncation against cancellation.
- **A clip on its own kink.** β was once clipped to [0, 1]. At β = 0 and β = 1, the usual
  choices, JAX returned half the β derivative: 0.0054 instead of 0.0108 at β = 1.

## 2. Trusting the formula (300 words)

- Independent reference: QuantLib's `sabrVolatility`, four β values at 17 strikes each, from
  0.5F to 2F. `check_grads` covers first and second order in both modes.
- **War story:** the first version returned its `eps` floor for every K > F, because
  `maximum(xz, eps)` destroyed a legitimately negative x(z). Its (1−β)²/24 coefficients were
  also a factor of 4 too small.
- **Lesson:** Part 5 says AD gives exact derivatives of the approximation. It also gives exact
  derivatives of the *wrong formula*.

## 3. From delta quotes to a smile (300 words)

- ATM, risk reversals and butterflies to five strikes and vols: `smile_from_quotes` in
  [`sabr_risk.py`](../jax_finance/sabr_risk.py).
- It has to be JAX rather than the SciPy and QuantLib version in `fx/utils.py`, because quote
  risk differentiates it. A moving quote moves the strikes as well as the vols.
- State the conventions: forward delta, premium unadjusted, delta-neutral ATM, smile rather
  than market strangles.

## 4. Calibration as training (900 words)

Part 4 closed by calling this "a similar problem to training an MLP", so map the vocabulary:

| Neural network | SABR calibration |
|---|---|
| Weights | (α, ρ, ν) |
| Training data | Strikes and quoted vols |
| Forward pass | Hagan formula |
| Loss | Weighted squared vol error |
| Optimiser | Adam |
| Mini-batch axis | Expiries |

- **Constraints:** optimise unconstrained values through softplus and tanh. Autodiff handles
  the chain rule.
- **Initialisation:** the code starts at `log(x)`, but softplus's inverse is `log(expm1(x))`,
  so ν starts at 0.405 rather than 0.5. Harmless, but worth owning up to.
- **Weighting:** the code weights squared vol error by vega; a price-error loss would use
  vega². For delta-quoted strikes the weights are constants, because fixing the delta fixes
  d1: 1.44 at ATM, 1.15 at 25Δ, 0.63 at 10Δ.
- **Shape rule:** three inputs and one loss make this reverse mode.
- **Adam in pure JAX:** parameters as a pytree, updated with `jax.tree.map`.
- **`scan`:** one compiled training run instead of 1,200 dispatches. Explain carry versus
  stacked output. `steps` is static because it fixes the length.
- **`vmap`:** every expiry at once.
- **Distinction to stress:** the gradient is taken *inside* each step. Nothing differentiates
  *through* the scan.

| 1,200 Adam steps | Adam alone | With 20 Newton steps |
|---|---:|---:|
| One expiry, Python loop over jitted steps | 66 ms | – |
| One expiry, `scan` | 2.7 ms | 3.1 ms |
| 16 expiries, `scan`, one at a time | 45 ms | 46 ms |
| 16 expiries, `vmap` of `scan` | 7.0 ms | 8.9 ms |

**Newton polish.** Adam finds the neighbourhood of the minimum, then Newton on the 3×3 Hessian
(`jax.hessian` of the same loss) finishes the job.

- Overnight, Adam alone stops at ν = 7.04 with 10.6 bp RMSE. The polished fit is ν = 9.74 with
  0.9 bp. Adam moves each raw parameter by about `lr` per step, and ν starts near 0.4.
- It needs a guard. From 200 or 600 Adam steps, plain Newton landed on a wrong overnight
  solution. `newton_polish` uses |eigenvalues|, caps the step, and rejects steps that raise the
  loss.
- Every tenor converges at β = 0, 0.5 and 1 from 200 Adam steps upward.
- **Levenberg–Marquardt:** Part 5 mentions it. A throwaway prototype reached the same 1y loss
  in about 10 iterations, so Adam isn't the most efficient choice for three parameters; it's
  the one that makes the training analogy concrete. LM needs the residual Jacobian (5 outputs,
  3 inputs), which is `jacfwd`'s shape.

## 5. Results (400 words)

- Synthetic smiles: known parameters recovered to 1e-8.
- EUR/USD, 16 tenors, all converged. RMSE in bp of vol (1 bp = 0.01 vol points):

| | on | 1w | 1m | 3m | 1y | 2y | 5y |
|---|---:|---:|---:|---:|---:|---:|---:|
| β = 0.5 | 0.94 | 0.70 | 0.63 | 0.75 | 1.10 | 1.38 | 2.05 |
| β = 1 | 0.93 | 0.67 | 0.53 | 0.53 | 0.36 | 0.14 | 0.79 |

- **β against ρ**, backing Part 5's point that they compensate. At 1y, β = 0, 0.5 and 1 give
  ρ = +0.025, −0.024 and −0.074, while ν stays at 0.77.
- **Figures:** market and fitted smiles at 1w, 3m, 1y and 5y; term structures of ρ and ν.

## 6. Greeks through the formula (600 words)

- `grad` of `black_price(F, K, T, r, sabr_vol(F, ...))` is the SABR delta. Bartlett's adds
  ρν/F^β times ∂V/∂α, from the same backward pass.
- Parameter sensitivities, and `jax.hessian` for second order.

Part 5 says β changes the delta. It does for SABR's, but far less for Bartlett's:

| 1y strike (call delta, discounted) | Naive | SABR, β = 0.5 / 1 | Bartlett, β = 0.5 / 1 |
|---|---:|---:|---:|
| 25Δ put strike | 0.714 | 0.749 / 0.759 | 0.744 / 0.741 |
| ATM | 0.476 | 0.470 / 0.484 | 0.463 / 0.462 |
| 25Δ call strike | 0.238 | 0.194 / 0.203 | 0.189 / 0.186 |

Same lesson as Part 4's rho: autodiff answers the question the graph encodes.

## 7. Greeks through the calibration (900 words)

- Five quotes and three parameters have no exact fit, so the condition to differentiate is
  that the *gradient of the loss* is zero. Then dθ/dq = −(∂²L/∂θ²)⁻¹ ∂²L/∂θ∂q, a 3×3 solve.
- `lax.custom_root` applies it. Nothing is differentiated through Adam or Newton.
- `pv_from_quotes` and `market_quote_vega`, named to match the PV01 module.

**Part 5's rule of thumb, measured.** Change in each parameter per 1 vol point in each quote,
1y, β = 1. ρ follows the risk reversals cleanly. ν follows the *10Δ* butterfly, with the
opposite sign on the 25Δ one.

| | ATM | RR25 | BF25 | RR10 | BF10 |
|---|---:|---:|---:|---:|---:|
| α | **0.0099** | −0.0002 | 0.0054 | −0.0002 | −0.0035 |
| ρ | 0.003 | **0.107** | 0.000 | **0.081** | 0.013 |
| ν | −0.051 | −0.005 | −0.068 | −0.002 | **0.286** |

**Bumping is noisy.** dPV/dATM of the 1.15 call, by central differences:

| Method | Bump 1e-4 | Bump 1e-5 | Bump 1e-6 |
|---|---:|---:|---:|
| Adam 1,200 steps | 0.3252 | 0.3252 | 0.3252 |
| Adam 3,000 steps | 0.3252 | **0.783** | **3.73** |
| Adam 6,000 steps | **0.352** | 0.3252 | 0.3237 |
| Adam 1,200 steps + Newton | 0.3252 | 0.3252 | 0.3252 |
| Implicit function theorem (no bump) | 0.3252 | | |

Longer Adam runs are worse: at a constant learning rate Adam never settles. To reproduce these
rows, bump `calibrate_sabr(..., newton_steps=0)` directly, because `pv_from_quotes` returns NaN
for a fit that hasn't converged. The exact wrong values depend on rounding, so they'll differ on
other machines.

**Cost**, with 1,200 Adam and 20 Newton steps:

| | Median time |
|---|---:|
| Price | 1.4 ms |
| Price + 5 quote sensitivities, AD | 1.6 ms |
| Bump the 5 quotes, `vmap` | 8.0 ms |
| Bump the 5 quotes, one at a time | 13.7 ms |

- **It needs a converged fit.** Overnight after 1,200 Adam steps and no polish, dθ/dq is wrong
  by a factor of up to about 4. So an unconverged fit returns NaN for both price and risk.
- **The sequel to the double `where`:** the code *multiplies* by NaN. Selecting it with
  `jnp.where` gave NaN prices but zero gradients, a silent zero risk.
- `jax.hessian` of `pv_from_quotes` gives quote cross-gammas, through the calibration.

## 8. Limits and takeaway (200 words)

- Hagan is an expansion and can imply negative densities. Here, at β = 0.5 and 1, the density
  stays positive to ±8 standard deviations at 1w, 1y and 5y.
- Not covered: broken dates (interpolating parameters between pillars), premium-adjusted
  deltas, market strangles.
- One kernel, differentiated three ways. Point ahead to PV01: the same theorem, for a root-find
  instead of a minimum.

## References

Hagan et al. 2002; Bartlett 2006; Kingma and Ba 2015; Clark on FX smile conventions.

## To do

**Explainer (Part 5), by line in `sabr-post-1.md`**

- [ ] L109: say that r is the gradient of the calibration loss, so ∂r/∂θ is its 3×3 Hessian.
- [ ] L74 and L80: write ∂V_Black/∂F and ∂V_Black/∂σ_B. L69 defines V as the full composite, so
  ∂V/∂F is already the SABR delta. V_Black also needs the discount rate.
- [ ] L103 and L106–107: shorten and link to Parts 1, 2 and 4.
- [ ] L108: add a line saying that calibration is training, to keep Part 4's promise.
- [ ] L113: narrow "all of this"; Part 6 doesn't cover broken dates (L11).
- [ ] Move the four-panel parameter figure here. Add front matter with `part: 5`.

**Code**

- [x] β derivative at β = 0 and 1, FX default β = 1, Newton polish, quote risk and tests.
- [ ] Pin a valuation date. Tenors use today's date, so T and every number here can drift.
- [ ] Clean up the synthetic demo in `examples/sabr.py`: unseeded noise, a repeated block, and
  α = 0.25, which is a 2.5% ATM vol.

**Series**

- [ ] README roadmap: two SABR posts (5 and 6), and PV01 after them.

**Numbers:** measured on 24 November 2026 on CPU (JAX 0.10.0, WSL2). Timings are medians after
compilation.
