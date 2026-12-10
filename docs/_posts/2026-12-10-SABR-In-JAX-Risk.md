---
layout: post
title: "SABR in JAX: Greeks and quote risk through the calibration"
date: 2026-12-10
categories: [quant-finance, autodiff]
series: autodiff-for-greeks
part: 7
---
[Part 6]({{ site.baseurl }}{% post_url 2026-12-03-SABR-In-JAX-Calibration %}) wrote Hagan's formula as a pure function, checked it against QuantLib and calibrated it to EUR/USD delta-quoted smiles. That was the first of three ways to differentiate one formula: inside each training step, to fit the parameters. This post takes the other two, and ends with the risk a trader actually hedges:

1. **Greeks through the formula (section 1).** Feed the formula's vol into Black-76 to get a price, and differentiating that price gives the SABR delta, vega and the parameter sensitivities. We compare Hagan's delta with Bartlett's, see how much each depends on β, and turn ∂V/∂α into vega as a trader quotes it.
2. **Greeks through the calibration (section 2).** Traders hedge the quotes, not α, ρ and ν. The implicit function theorem turns the fitted parameters into a differentiable function of the five market quotes, so a price's sensitivity to each quote comes out of one backward pass. We use it to test the rule of thumb that ATM drives α, risk reversals drive ρ and butterflies drive ν, show why bumping and recalibrating gives noisy answers, measure what each approach costs, and make an unconverged fit fail loudly instead of returning a silent zero.

Section 3 lists what a production system would still need.

Three pieces from Part 6 carry the weight here:

- **`sabr_implied_vol`,** whose double where keeps the gradient finite at the money. Vega needs exactly that gradient.
- **`calibrate_sabr`'s `converged` flag.** Adam gets near the minimum and guarded Newton steps finish the fit. The implicit function theorem needs a true minimum, and the flag says whether we have one.
- **`smile_from_quotes`,** which turns the five quotes into strikes and vols in JAX, so that quote risk can differentiate through it.

The running example is the 1y EUR/USD expiry from `jax_finance.fx.data`, with β = 1. The risk example is a 1y EUR/USD call struck at 1.15, discounted at 5%. [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) explained why a smile model needs its own deltas, and why traders hedge quotes rather than parameters. In this post we compute both.

## 1. Greeks through the formula

The SABR price $$V$$ of an option is Black-76 evaluated at the SABR vol:

$$
V(F, K, T, r, \alpha, \beta, \rho, \nu) = V_{\text{Black}}\big(F, K, T, r, \sigma_B(F, K, T, \alpha, \beta, \rho, \nu)\big)
$$

In code that's one composition (one function's output fed in as another's input, here the SABR vol as Black-76's vol), and `grad` of it is the SABR delta. The forward now reaches the price along two routes, directly and through the vol, and the backward sweep adds them, just as Part 4's spot-based rho added the forward's two routes:

$$
\Delta_{\text{SABR}} = \frac{\partial V_{\text{Black}}}{\partial F} + \frac{\partial V_{\text{Black}}}{\partial \sigma_B}\frac{\partial \sigma_B}{\partial F}
$$

```python
def sabr_price(F, K, T, r, alpha, beta, rho, nu):
    return black_price(F, K, T, r, sabr_implied_vol(F, K, T, alpha, beta, rho, nu))

delta, dV_dalpha = jax.grad(sabr_price, argnums=(0, 4))(F, K, T, r, alpha, beta, rho, nu)
```

**Bartlett's delta.** Hagan's delta assumes α stays put when the forward moves. Under the SABR dynamics, though, α and F are correlated, so a move in F comes with an expected move in α. Bartlett's correction adds that:

$$
\Delta_{\text{Bartlett}} = \Delta_{\text{SABR}} + \frac{\rho\,\nu}{F^{\beta}}\,\frac{\partial V}{\partial \alpha}
$$

∂V/∂α is already in the same backward pass, so Bartlett's delta costs nothing extra. The rest of the first-order risk comes from the same call, after a look at what β does to the delta.

**What β does to the delta.** [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) said that β changes the delta even when the smile is the same. To test that, we fit the 1y smile twice, once with β = 0.5 and once with β = 1. The two fits give almost the same smile, because ρ adjusts to make up for the different β. Then we compute three discounted call deltas at three strikes:

| 1y strike | Naive | Hagan, β = 0.5 / 1 | Bartlett, β = 0.5 / 1 |
|---|---:|---:|---:|
| 25Δ put strike | 0.713 | 0.749 / 0.759 | 0.744 / 0.741 |
| ATM | 0.476 | 0.470 / 0.484 | 0.463 / 0.462 |
| 25Δ call strike | 0.238 | 0.194 / 0.203 | 0.189 / 0.186 |

"Naive" is the Black delta at the market vol for that strike, held fixed. Hagan is the SABR delta from the code above, which holds α fixed when the forward moves. Bartlett adds the expected move in α. The table comes from [`examples/sabr_beta_delta.py`](https://github.com/martinberridge/JAX_Finance/blob/main/examples/sabr_beta_delta.py).

Part 5's claim holds for Hagan's delta but hardly at all for Bartlett's. At the ATM strike, Hagan's delta moves by 0.014 between the two values of β, while Bartlett's moves by 0.001. The wings show the same pattern.

The reason is that β and ρ both control how the vol moves when the forward moves. Change β, and the fit changes ρ to compensate, so the smile stays put. Hagan's delta holds α fixed, so it sees β change but misses ρ's compensating effect on α. Bartlett's delta includes how α moves with the forward, so it sees both, and the two cancel. Same smile, nearly the same Bartlett delta.

It's the same lesson as Part 4's rho. Autodiff gives exactly the derivative the code asks for. Each column holds different quantities fixed, so each is a different "delta". Choosing which one you want is a modelling decision, not a computational one.

### Vega and the parameter sensitivities

The same backward pass that gives delta gives the price's sensitivity to every parameter. With β fixed, that's three numbers, and each has a trading meaning:

- **∂V/∂α** moves the level of the smile. α sets the ATM vol, so this is the raw material for vega.
- **∂V/∂ρ** tilts the smile. Hagan et al. call it **vanna risk**, because ρ controls how vol moves with the forward.
- **∂V/∂ν** changes the smile's curvature. They call it **volga risk**, because ν is the vol of vol.

∂V/∂α isn't vega as a trader quotes it, though, because nobody hedges a 1-unit move in α. Hagan's convention is to move α by whatever it takes to move the *ATM vol* by one vol point, with ρ and ν held fixed, and reprice:

$$
\text{vega}_{\text{SABR}} = \frac{\partial V}{\partial \alpha}\left(\frac{\partial \sigma_{ATM}}{\partial \alpha}\right)^{-1}\times 0.01
$$

∂σ_ATM/∂α is the gradient of the vol formula at $$K = F$$, which is exactly where $$z/x(z)$$ is $$0/0$$. That's the double where from [Part 6]({{ site.baseurl }}{% post_url 2026-12-03-SABR-In-JAX-Calibration %}) paying off a second time: without it, this gradient is NaN and so is vega.

```python
V, (dV_dF, dV_dalpha, dV_drho, dV_dnu) = jax.value_and_grad(
    sabr_price, argnums=(0, 4, 6, 7)
)(F, K, T, r, alpha, beta, rho, nu)

# vega: the price change for a 1 vol point move in the ATM vol, via alpha
atm_vol = lambda a: sabr_implied_vol(F, F, T, a, beta, rho, nu)
vega_sabr = dV_dalpha / jax.grad(atm_vol)(alpha) * 0.01

# Bartlett's delta, from the same backward pass
delta_bartlett = dV_dF + rho * nu / F**beta * dV_dalpha

# second order: forward, alpha, rho and nu together
x = jnp.array([F, alpha, rho, nu])
H = jax.hessian(lambda x: sabr_price(x[0], K, T, r, x[1], beta, x[2], x[3]))(x)
```

For comparison, the simplest vega is Black's, ∂V_Black/∂σ_B at the SABR vol. It assumes only this option's vol moves. SABR vega moves the whole smile, through α, so the two differ away from the money.

For the 1y 1.15 call at β = 1:

| Sensitivity | Value | Scaled |
|---|---:|---:|
| Price | 0.011524 | |
| ∂V/∂α | 0.3505 | |
| ∂V/∂ρ (vanna risk) | 0.006195 | 0.000062 per 0.01 in ρ |
| ∂V/∂ν (volga risk) | 0.004821 | 0.000048 per 0.01 in ν |
| SABR vega | | 0.003346 per vol point of ATM vol |
| Black vega at the SABR vol | | 0.003488 per vol point |

The fitted parameters are α = 0.0629, ρ = −0.0735 and ν = 0.773, giving a SABR vol of 6.77% at the 1.15 strike. The two vegas differ by about 4%: Black vega moves only this strike's vol, while SABR vega moves α, which shifts the whole smile and moves the vol at 1.15 slightly less than one-for-one.

The Hessian `H` is the second-order block: gamma in the top-left corner, then the cross-sensitivities between the forward and each parameter, and the parameters' own second derivatives. It's Part 4's gamma, vanna and volga, generalised to SABR's parameters, from one line.

All of these hold the parameters fixed while one moves. That's the right question for a model, but it isn't quite the one a trader hedges: when the market moves, the quotes move, and the parameters are refitted. The next section asks that question instead, and its market-quote vega is what goes on a risk report.

## 2. Greeks through the calibration

A trader doesn't hedge α, ρ and ν. They hedge the quotes: the ATM vol, the risk reversals and the butterflies. So the risk they need is the price's sensitivity to each quote, with the calibration rerun in between.

That's what "through the calibration" means. Section 1 held α, ρ and ν fixed. Here the derivative follows the whole chain a desk goes through when the market moves:

**quote moves → SABR is refitted → new α, ρ and ν → new smile → new price**

The obvious way to get that number is to bump each quote, recalibrate and reprice. This section gets it without recalibrating: the implicit function theorem says how the fitted parameters move when a quote moves, so the price's sensitivity to every quote comes out of one backward pass.

This section computes exactly five numbers for the 1.15 call: its **market-quote vegas**, one per quote in $$q = (\text{ATM}, \text{RR25}, \text{BF25}, \text{RR10}, \text{BF10})$$. Each one is the change in the option's price when that quote moves by 1 vol point, the other four stay put, and SABR is refitted to the new quotes. That's the vector a trader hedges with. By the chain rule, each has two parts:

$$
\frac{dV}{dq} = \frac{\partial V}{\partial q}\bigg|_{\theta} + \frac{\partial V}{\partial \theta}\,\frac{d\theta}{dq}
$$

The first term is the direct route, through the strikes and vols the quotes produce. The second is the route through the fitted parameters θ = (α, ρ, ν), and it needs dθ/dq, the derivative of the calibration's output with respect to its input.

### Differentiating a minimum

[Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) wrote the calibration as solving $$r(\theta, q) = 0$$. Five quotes and three parameters have no exact fit, so the residuals themselves (the gaps between the SABR vol and the market vol at the five smile points) aren't zero at the solution. What is zero is the **gradient of the loss**, so here r stands for that gradient rather than the residuals:

$$
r(\theta, q) = \nabla_\theta L(\theta, q) = 0
$$

The implicit function theorem then gives the derivative of the solution:

$$
\frac{d\theta}{dq} = -\left(\frac{\partial^2 L}{\partial \theta^2}\right)^{-1}\frac{\partial^2 L}{\partial \theta\,\partial q}
$$

So ∂r/∂θ is the 3×3 Hessian of the loss, the same matrix [Part 6]({{ site.baseurl }}{% post_url 2026-12-03-SABR-In-JAX-Calibration %})'s Newton polish already uses. The whole correction is one 3×3 linear solve.

`lax.custom_root` applies this. It takes a function whose root is wanted, a solver that finds the root, and a rule for solving the linear system. On the backward pass it uses the rule, so nothing is differentiated through Adam or Newton at all. Here's the heart of `calibrate_sabr_from_quotes` in `sabr_risk.py`:

```python
# The fit itself sees no tangents. All derivatives come from custom_root.
q0, F0, T0, beta0, lr0 = lax.stop_gradient((quotes, F, T, beta, lr))
K0, vols0 = smile_from_quotes(q0, F0, T0)
fit = calibrate_sabr(F0, K0, T0, vols0, beta0, lr0, steps=steps, newton_steps=newton_steps)
x0, unravel = ravel_pytree(fit["raw"])

def optimality(x):
    return jax.grad(lambda v: _quote_loss(unravel(v), quotes, F, T, beta))(x)

x = lax.custom_root(optimality, x0, lambda _, x_fit: x_fit, _tangent_solve)
```

Three details are worth spelling out:

- **The fit runs outside the derivative.** `lax.stop_gradient` cuts the calibration off from the inputs' tangents, so no backward pass ever goes through Adam's 1,200 steps.
- **The "solver" just hands back the answer.** `lambda _, x_fit: x_fit` ignores the function and returns the fit that has already been computed. `custom_root` doesn't care how the root was found, only that `optimality` is zero there.
- **`optimality` closes over the quotes.** It's the gradient of the loss with respect to the raw parameters, and it depends on the quotes, F, T and β. `custom_root` differentiates with respect to those closed-over values, which is exactly the ∂²L/∂θ∂q term.

The linear solve forms the 3×3 matrix from the linearised optimality condition and solves it:

```python
def _tangent_solve(linearized, value):
    return jnp.linalg.solve(jax.jacfwd(linearized)(jnp.zeros_like(value)), value)
```

The module has two entry points. `pv_from_quotes` calibrates and prices, and `market_quote_vega` is one reverse-mode pass over it, scaled to 1 vol point:

```python
def market_quote_vega(quotes, F, K, T, r_d, beta=1.0, is_call=True, **calibration):
    return 0.01 * jax.grad(pv_from_quotes)(
        jnp.asarray(quotes, dtype=float), F, K, T, r_d, beta, is_call, **calibration
    )
```

### The quote risk of the 1.15 call

For the 1y 1.15 call at β = 1, priced at 0.011524, `market_quote_vega` returns:

| | ATM | RR25 | BF25 | RR10 | BF10 |
|---|---:|---:|---:|---:|---:|
| Price change per vol point | 0.003252 | 0.000575 | 0.001581 | 0.000428 | 0.000247 |

These are the five Greeks this section is about. The ATM vega, 0.003252, is close to section 1's SABR vega of 0.003346 but not equal to it, and both are right. SABR vega moves α with ρ and ν held fixed. The quote vega moves the ATM quote and lets the calibration refit all three parameters. It's section 1's point about what "fixed" means again: different quantities held fixed, so a different vega. The ATM vega dominates, as you'd expect. The 25-delta butterfly comes next, because a 1.15 strike sits out towards the 25-delta call, where the smile's curvature matters. The rest of the section explains where the numbers come from, checks them against bumping, and shows when they can't be trusted.

### Part 5's rule of thumb, measured

[Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) gave the usual intuition: ATM drives α, risk reversals drive ρ, and butterflies drive ν. dθ/dq shows how far that holds. Each entry is the change in a parameter per 1 vol point in a quote, at 1y with β = 1:

| | ATM | RR25 | BF25 | RR10 | BF10 |
|---|---:|---:|---:|---:|---:|
| α | **0.0099** | −0.0002 | 0.0054 | −0.0002 | −0.0035 |
| ρ | 0.003 | **0.107** | 0.000 | **0.081** | 0.013 |
| ν | −0.051 | −0.005 | −0.068 | −0.002 | **0.286** |

The first two rows match the intuition. α follows ATM, and ρ follows both risk reversals cleanly. The third row is the surprise. ν follows the *10-delta* butterfly, and responds to the 25-delta butterfly with the *opposite* sign. With only three parameters for five quotes, raising the 25-delta butterfly alone is best fitted by a little more α and a little less ν. The rule of thumb describes which parameter each quote "belongs" to. dθ/dq is the whole matrix.

### Bumping is noisy

The obvious alternative is to bump each quote, recalibrate and reprice. Here's dV/dATM for the 1.15 call, by central differences at three bump sizes, against the implicit-function answer. These are unscaled, per unit of quote, so 0.3252 is the ATM vega above before multiplying by 0.01:

| Method | Bump 1e-4 | Bump 1e-5 | Bump 1e-6 |
|---|---:|---:|---:|
| Adam 1,200 steps | 0.3252 | 0.3252 | 0.3252 |
| Adam 3,000 steps | 0.3252 | **0.783** | **3.73** |
| Adam 6,000 steps | **0.352** | 0.3252 | 0.3237 |
| Adam 1,200 steps + Newton | 0.3252 | 0.3252 | 0.3252 |
| Implicit function theorem (no bump) | 0.3252 | | |

Running Adam longer makes it *worse*. At a constant learning rate, Adam never settles exactly at the minimum. It jitters around it by an amount set by `lr`, and two calibrations a tiny bump apart can stop at different points in that jitter. Divide that difference by a bump of $$10^{-6}$$ and you get 3.73 instead of 0.3252. A bumped sensitivity is only as good as the calibration's convergence, and the smaller the bump, the more that matters. The Newton-polished fit from [Part 6]({{ site.baseurl }}{% post_url 2026-12-03-SABR-In-JAX-Calibration %}) converges tightly enough for every bump size to agree.

To reproduce these rows, bump `calibrate_sabr(..., newton_steps=0)` directly. `pv_from_quotes` won't do it, because it returns NaN for a fit that hasn't converged (more on that below). The exact wrong values depend on floating-point rounding, so they'll differ on other machines.

### What it costs

With 1,200 Adam steps and 20 Newton steps:

| | Median time |
|---|---:|
| Price | 1.4 ms |
| Price + 5 quote sensitivities, AD | 1.6 ms |
| Bump the 5 quotes, `vmap` | 8.0 ms |
| Bump the 5 quotes, one at a time | 13.7 ms |

All five quote sensitivities cost 0.2 ms on top of the price, because the expensive part, the calibration, runs once, and the backward pass needs only a 3×3 solve. Bumping has to calibrate ten more times.

### It needs a converged fit

The implicit function theorem assumes θ really is a minimum. If it isn't, the formula still returns a number, and the number is wrong. Overnight, after 1,200 Adam steps with no polish, dθ/dq is off by a factor of up to about 4.

So `calibrate_sabr_from_quotes` checks the `converged` flag and returns NaN parameters when the fit hasn't converged, which makes the price and the risk NaN too. How it does that is the sequel to the double where. The first version selected with `jnp.where(converged, x, nan)`. That gave a NaN price for an unconverged fit, but a *zero* gradient. The selected branch was a NaN constant, which doesn't depend on any quote, so its derivative is zero, and the branch that did depend on the quotes was unselected, so it received zero too. The result was a silent zero risk, the worst kind of wrong answer.

The fix is to **multiply** by NaN instead:

```python
# Multiply rather than select with jnp.where: an unselected branch would
# have zero, not NaN, derivatives.
x = x * jnp.where(fit["converged"], 1.0, jnp.nan)
```

The flag is 1 when the fit has converged and NaN when it hasn't, and the NaN now flows into every derivative of the parameters, so price and risk fail together and nobody hedges with a zero. `test_unconverged_calibration_gives_nan_price_and_risk` in `tests/test_sabr_risk.py` checks both.

### Cross-gammas, through the calibration

Because `pv_from_quotes` is an ordinary differentiable function of the quotes, `jax.hessian` of it gives the quote cross-gammas, second derivatives through the calibration, with no new code. It's the same composability as Part 4, one level further out.

## 3. Limits and takeaway

The two posts leave out three things a production system needs: broken dates, which need parameters interpolated between the quoted expiries; premium-adjusted deltas, the convention for many currency pairs; and market strangles, which need an extra solve to convert into smile strangles.

The thesis held. One pure function, Hagan's formula, written with no derivative code, was differentiated three ways: inside each training step to calibrate it ([Part 6]({{ site.baseurl }}{% post_url 2026-12-03-SABR-In-JAX-Calibration %})), through Black-76 to get the Greeks, and through the calibration itself to get the quote risk a trader can hedge. Each layer took a few lines, and each needed care in the same places: kinks, branches and convergence.

The next posts take the same theorem from a minimum to a root-find. Building a yield curve solves for the curve that reprices every quote exactly, and the implicit function theorem gives a swap's PV01 to every quote through that calibration, in one backward pass.

## References

1. Hagan, P. S., Kumar, D., Lesniewski, A. S. and Woodward, D. E. (2002). Managing Smile Risk. *Wilmott Magazine*, September 2002, pp. 84–108.
2. Bartlett, B. (2006). Hedging under SABR Model. *Wilmott Magazine*, pp. 2–4.
