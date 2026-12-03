---
layout: post
title: "SABR in JAX: calibration as training"
date: 2026-12-03
categories: [quant-finance, autodiff]
series: autodiff-for-greeks
part: 6
---
[Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) explained what SABR is for and why automatic differentiation suits it. It ended with a promise: Hagan's formula implemented as a pure function (its output depends only on its inputs, with no hidden state or side effects, which is what lets JAX trace it) with safe handling at the money, calibration to delta-quoted smiles, and the full set of Greeks, including the quote sensitivities that run through the calibration itself. This post and the next deliver all of it.

The thesis is short. There is one pure function, Hagan's implied vol, and we differentiate it three ways:

1. **For calibration.** The gradient of a loss built on the formula trains the parameters, exactly as backpropagation trains a network.
2. **For Greeks.** Composed with Black-76, the formula gives the SABR delta, vega and the parameter sensitivities.
3. **Through the calibration.** The implicit function theorem turns the fitted parameters into a differentiable function of the market quotes, so a price's sensitivity to each quote comes out of one backward pass.

This post covers the first: the formula itself, how to trust it, how to turn FX delta quotes (ATM, risk reversals and butterflies) into the strikes and vols the formula takes, and how to calibrate it to them. Part 7 covers the other two.

The running example is EUR/USD from `jax_finance.fx.data`, mostly at the 1y expiry, with β = 1. [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) covered why a smile model is needed, the SDEs and the caveats of Hagan's expansion, so none of that is repeated here.

## 1. The formula

[`sabr_implied_vol`](https://github.com/martinberridge/JAX_Finance/blob/c674c29a72b4ac857599f426e4b8dbac759a0e1e/jax_finance/sabr.py#L83-L120) in `jax_finance/sabr.py` is Hagan's lognormal approximation. It's a product of three pieces:

$$
\sigma_B = \underbrace{\frac{\alpha}{(FK)^{(1-\beta)/2}\,D}}_{\text{prefactor}}
\times \underbrace{\frac{z}{x(z)}}_{\text{smile term}}
\times \underbrace{\left[1 + \left(\cdots\right)T\right]}_{\text{time adjustment}}
$$

Here α is the vol level, the starting volatility that mainly sets the ATM vol, and β is the backbone, which sets how the ATM vol moves when the forward moves (β = 1 is lognormal, β = 0 normal). [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) explains both, along with ρ and ν.

At the money, $$D = 1$$ and $$z/x(z) = 1$$, so the formula reduces to $$\sigma_{ATM} \approx \alpha/F^{1-\beta}$$ times the time adjustment. The prefactor sets the level of the smile, the smile term adds its skew and curvature, and the time adjustment corrects both for longer expiries. The code follows the same three pieces.

**The prefactor and $$D$$.** The prefactor divides α by $$(FK)^{(1-\beta)/2}$$ and by a correction $$D$$ in powers of $$\ln(F/K)$$:

```python
one_m_beta = 1.0 - beta
FK = F * K
log_fk = jnp.log(F / K)
FK_pow = FK ** (one_m_beta / 2.0)

log_fk2 = log_fk * log_fk
D = 1.0 + one_m_beta**2 * log_fk2 / 24.0 + one_m_beta**4 * log_fk2 * log_fk2 / 1920.0
```

**The smile term $$z/x(z)$$.** This is where ν and ρ shape the wings:

$$
z = \frac{\nu}{\alpha}(FK)^{(1-\beta)/2}\ln\frac{F}{K},
\qquad
x(z) = \ln\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}
$$

**The time adjustment.** A first-order correction in $$T$$, which matters more as expiries lengthen:

```python
time_adj = 1.0 + (
    one_m_beta**2 * alpha * alpha / (24.0 * FK**one_m_beta)
    + rho * beta * nu * alpha / (4.0 * FK_pow)
    + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0
) * T

sigma = alpha / (FK_pow * D) * zx * time_adj
```

Like `black_price` in Parts [3]({{ site.baseurl }}{% post_url 2026-11-19-Autodiff-Greeks-In-JAX %}) and [4]({{ site.baseurl }}{% post_url 2026-11-23-Autodiff-Greeks-In-JAX-Composing %}), it's a pure function of its inputs, with no derivative code anywhere. JAX derives everything that follows. The calibration loss built on it traces to a jaxpr (the program JAX records by tracing, introduced in [Part 2]({{ site.baseurl }}{% post_url 2026-11-16-Inside-The-Autodiff-Engine %}) and read line by line in [Part 3]({{ site.baseurl }}{% post_url 2026-11-19-Autodiff-Greeks-In-JAX %})) of 103 equations, and its value and gradient together to 227.

### Zero divided by zero at the money

At $$K = F$$, $$\ln(F/K) = 0$$, so $$z = 0$$ and $$x(z) = 0$$, and $$z/x(z)$$ is $$0/0$$. The limit is 1, and near zero the ratio has a series:

$$
\frac{z}{x(z)} \approx 1 - \frac{\rho z}{2} - \frac{(3\rho^2 - 2)\,z^2}{12}
$$

Part 4 met the same problem at option expiry and fixed it with the **double where**. SABR needs the same fix. The first `where` gives the direct formula a harmless dummy input whenever the series is used, and the second chooses the result:

```python
use_series = jnp.abs(z) < _Z_SERIES
z_safe = jnp.where(use_series, 1.0, z)          # where #1: no z = 0 reaches the log or the divide
xz = jnp.log((jnp.sqrt(1.0 - 2.0 * rho * z_safe + z_safe * z_safe) + z_safe - rho) / (1.0 - rho))
zx_series = 1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
zx = jnp.where(use_series, zx_series, z_safe / xz)   # where #2: choose the result
```

Each fix matters, and the table shows why:

| `z/x(z)` at K = F | Value | Gradient |
|---|---|---|
| Direct formula | NaN | NaN |
| Single `where` | 1.0 | NaN |
| Double `where` | 1.0 | finite |

The single `where` is the trap from Part 4's branch gotcha. It selects the series, so the value is right, but the direct branch still runs on $$z = 0$$. Its backward sweep produces NaN, and the `where` multiplies that by zero, which is still NaN.

**The NaN isn't the only problem.** Near the money, but not at it, the direct formula is finite and quietly inaccurate. $$x(z)$$ is a log of a ratio close to 1, so it loses digits to cancellation. At $$K/F - 1 = 10^{-10}$$ the direct ratio is wrong by about $$2\times10^{-8}$$. The threshold `_Z_SERIES = 1e-4` balances the two errors: below it, the series' truncation error is smaller than the cancellation error, and above it the reverse. Both are around $$10^{-12}$$ at the switch.

### When a safety clip breaks the β derivative

β is usually fixed at 0, 0.5 or 1. An early version clipped it to [0, 1] inside the formula, as a safety net. That clip sits exactly where the usual choices are. `jnp.clip` is built from `minimum` and `maximum`, and at a tie JAX splits the derivative evenly between the two arguments. In NumPy, `clip` only ever affects values, so a safety clip there is harmless. In JAX the same call is also differentiated, and its corners become part of the answer. So at β = 1, the derivative with respect to β came back halved: 0.0054 instead of 0.0108.

Nothing failed and no NaN appeared. The number was just wrong by a factor of two, at the one value of β the FX code uses by default. The fix is to enforce the range where β is chosen, not inside the formula being differentiated. `sabr_implied_vol` no longer clips β, and `test_beta_gradient_at_the_ends_of_its_range` in [`tests/test_sabr.py`](https://github.com/martinberridge/JAX_Finance/blob/main/tests/test_sabr.py) checks the β derivative at both ends against a one-sided finite difference. A clip, `abs` or `max` at a point you actually evaluate is a kink, and AD will report one side of it, or the average of both.

## 2. Trusting the formula

AD gives exact derivatives of the function you wrote. That's only useful if the function is right, so the formula needs an independent check before anything is built on it.

The reference is QuantLib's `sabrVolatility`. [`tests/golden/capture_v0.py`](https://github.com/martinberridge/JAX_Finance/blob/main/tests/golden/capture_v0.py) evaluates it for four parameter sets, one each at β = 0.5, 1, 0 and 0.7, at 17 strikes from 0.5F to 2F. The strikes crowd in towards the money (0.999F, 0.9999F, F, 1.0001F, 1.001F), because that's where the series takes over from the direct formula. QuantLib takes its arguments in a different order, which is easy to get wrong:

```python
def ql_sabr_vol(F, K, T, alpha, beta, rho, nu):
    # QuantLib's argument order is (strike, forward, expiry, alpha, beta, nu, rho).
    return ql.sabrVolatility(K, F, T, alpha, beta, nu, rho)
```

The vols are saved once to `sabr_vol_ref.csv`, and a regression test compares the JAX formula against them at every point:

```python
def test_sabr_vol_matches_quantlib(sabr_ref):
    s = sabr_ref
    vol = sabr_implied_vol(*(s[c] for c in SABR_INPUTS))
    np.testing.assert_allclose(np.asarray(vol), s["vol"], rtol=1e-10)
```

The two agree to $$6.5\times10^{-16}$$, which is float64 rounding.

The derivatives are checked with `jax.test_util.check_grads`, which compares JAX's derivatives with finite differences, here to second order in both forward and reverse mode. One detail matters. `check_grads` steps every input by the same absolute amount, which is far too coarse for F = 0.03 or α = 0.01 when it suits F = 100. So the test differentiates with respect to a scale factor `u` around 1, which perturbs each input relative to its own size, and steps β separately, because β can be 0:

```python
def vol(u, dbeta):
    F_, K_, T_, alpha_, rho_, nu_ = x0 * u
    return sabr_implied_vol(F_, K_, T_, alpha_, beta + dbeta, rho_, nu_)

check_grads(vol, (jnp.ones(6), 0.0), order=2, modes=["fwd", "rev"])
```

It runs at three parameter sets and five moneyness levels, from 0.8 to 1.25, including the money itself.

The check earned its keep. The first version of the formula passed every test that didn't compare against an outside reference, and had two bugs:

- **It returned its `eps` floor for every $$K > F$$.** The code guarded the log with `maximum(xz, eps)`. But $$x(z)$$ is legitimately negative whenever $$K > F$$, because $$z$$ is negative there. The guard replaced half the smile with a constant.
- **Its $$(1-\beta)^2/24$$ coefficients were a factor of 4 too small.**

Both produced smooth, plausible-looking smiles, and both had perfectly good derivatives. [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) said that AD gives exact derivatives of Hagan's approximation, not of the true SABR model. It's equally happy to give exact derivatives of the *wrong formula*. The test against an independent implementation is what tells you which one you've got.

## 3. From delta quotes to a smile

Before we can calibrate, the market data has to be in the form the formula takes: strikes and vols. FX vol isn't quoted by strike. Each expiry has an at-the-money vol, risk reversals and butterflies at 25 and 10 delta. The conventions here are forward delta, premium unadjusted, a delta-neutral straddle for ATM, and smile (not market) strangles. Under those, the five quotes become five vols:

$$
\sigma_{25C} = \sigma_{ATM} + BF_{25} + \tfrac12 RR_{25},
\qquad
\sigma_{25P} = \sigma_{ATM} + BF_{25} - \tfrac12 RR_{25}
$$

and the same at 10 delta. Each vol then sets its own strike. A forward delta fixes $$N(d_1)$$, and so $$d_1$$, and inverting $$d_1$$ for the strike gives

$$
K = F\exp\!\left(-d_1\,\sigma\sqrt{T} + \tfrac12\sigma^2 T\right),
\qquad
K_{ATM} = F\exp\!\left(\tfrac12\sigma_{ATM}^2 T\right)
$$

with $$d_1 = N^{-1}(0.25)$$ for the 25-delta call and $$d_1 = N^{-1}(0.75)$$ for the 25-delta put, whose delta is $$N(d_1) - 1 = -0.25$$.

`smile_from_quotes` in [`jax_finance/sabr_risk.py`](https://github.com/martinberridge/JAX_Finance/blob/main/jax_finance/sabr_risk.py) implements them in a few lines:

```python
# N(d1) at each smile point: ATM, 25d call, 25d put, 10d call, 10d put
_FORWARD_CALL_DELTAS = (0.50, 0.25, 0.75, 0.10, 0.90)

def smile_from_quotes(quotes, F, T):
    atm, rr25, bf25, rr10, bf10 = quotes
    vols = jnp.stack([
        atm,
        atm + bf25 + rr25 / 2.0,
        atm + bf25 - rr25 / 2.0,
        atm + bf10 + rr10 / 2.0,
        atm + bf10 - rr10 / 2.0,
    ])
    d1 = norm.ppf(jnp.array(_FORWARD_CALL_DELTAS))
    return F * jnp.exp(-d1 * vols * jnp.sqrt(T) + 0.5 * vols * vols * T), vols
```

The repo already has a version in `fx/utils.py`, built on SciPy and QuantLib, and it works fine for calibration. It can't be used for quote risk (we'll cover this in the next post). When the 25-delta risk reversal moves, the 25-delta vols move, and because the strike depends on the vol, so do the strikes. Quote risk has to differentiate through that, so the conversion has to use JAX's versions of every function in it: `jnp.stack` and `jnp.array` (and also `exp`, `sqrt` and `norm.ppf`).

## 4. Calibration as training

Part 4 closed by calling calibration "a similar problem to training an MLP", and [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) drew the analogy and its limits. In code, the vocabulary maps one to one:

| Neural network | SABR calibration |
|---|---|
| Weights | (α, ρ, ν) |
| Training data | Strikes and quoted vols |
| Forward pass | Hagan formula |
| Loss | Weighted squared vol error |
| Optimiser | Adam |
| Mini-batch axis | Expiries |

### Constraints by reparameterisation

α is the vol level from section 1. ν is the curvature, the volatility of the volatility, which lifts the wings of the smile; [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) explains it.

α and ν must be positive and ρ must lie in (−1, 1). Rather than constrain the optimiser, the code optimises unconstrained "raw" values and maps them through softplus and tanh:

```python
def sabr_params_from_raw(raw, beta_fixed):
    alpha = clamp_pos(raw["raw_alpha"])   # softplus(x) + eps
    nu = clamp_pos(raw["raw_nu"])
    rho = clamp_rho(raw["raw_rho"])       # tanh(x)
    beta = jnp.asarray(beta_fixed)
    return alpha, beta, rho, nu
```

Autodiff handles the chain rule through the transforms, so the optimiser never sees a bound.

One confession about the starting point. The code initialises ν at `log(0.5)`, which would be right for an exponential map. But the inverse of softplus is $$\log(e^x - 1)$$, `log(expm1(x))`, so ν actually starts at softplus(log 0.5) = log 1.5 = 0.405, not 0.5. It's harmless, because the optimiser moves on from there in a few steps, but it's the kind of slip that's easy to make when the transform and the initialisation live in different places.

### The loss, and why its weights are constants

The loss is the mean of squared vol errors, weighted by Black vega and normalised so the weights average to 1. Vega weighting makes a vol error count roughly in proportion to the price error it causes. A loss on price errors would weight squared vol errors by vega², so this is a compromise between fitting vols and fitting prices.

For delta-quoted strikes, the weights are constants. Vega is $$F\sqrt{T}\,n(d_1)$$, and fixing the forward delta $$N(d_1)$$ fixes $$d_1$$. So at every expiry the ATM, 25-delta and 10-delta strikes get the same relative weights: 1.44 at ATM, 1.15 at 25 delta and 0.63 at 10 delta. The wings count for less than half as much as the money.

### The shape rule, again

Three inputs and one loss make this a reverse-mode problem, by [Part 1]({{ site.baseurl }}{% post_url 2026-11-07-Get-The-Greeks-Using_Autodiff %})'s shape rule. One backward pass of `value_and_grad` gives the loss and all three partial derivatives.

### Adam in pure JAX

The optimiser is a dozen lines. The parameters are a pytree, a dict of three scalars, and `jax.tree.map` applies each update to every leaf:

> **Note:** a pytree is any nested structure of lists, tuples and dicts with arrays at its leaves, which JAX's transformations treat as a single value.

```python
def adam_update(params, grads, state, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1.0 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), state["v"], grads)
    m_hat = jax.tree.map(lambda m: m / (1.0 - b1 ** t), m)
    v_hat = jax.tree.map(lambda v: v / (1.0 - b2 ** t), v)
    params = jax.tree.map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return params, {"m": m, "v": v, "t": t}
```

### One compiled training run: `scan`

A Python loop over 1,200 jitted steps (each wrapped in `jax.jit`, so it's traced once, compiled by XLA, and then runs as machine code) dispatches 1,200 separate computations, and each trip from Python to the compiled code has a cost. Moving the Python loop *inside* `jit` doesn't help either: tracing unrolls it (i.e. it runs the loop in Python and records every pass, so the program contains a copy of the step for each pass, with no loop left in it), so JAX sees 1,200 copies of the step one after another, and the jaxpr and the compile time grow with them. `jax.lax.scan` is a single JAX primitive that means "repeat this body *n* times". The body is traced and compiled once, and the whole loop runs inside XLA without returning to Python:

```python
def step(carry, _):
    raw_params, state = carry
    loss_val, grads = value_and_grad(loss_only)(raw_params)
    raw_params, state = adam_update(raw_params, grads, state, lr=lr)
    alpha, _, rho, nu = sabr_params_from_raw(raw_params, beta)
    return (raw_params, state), (loss_val, alpha, rho, nu)

(raw_params, _), (losses, alphas, rhos, nus) = lax.scan(
    step, (raw, adam_init(raw)), None, length=steps
)
```

`scan` separates two kinds of output. The **carry**, here the parameters and Adam's state, is passed from each step to the next, and only its final value comes out. The **stacked output**, here the loss and the parameters at each step, is collected into arrays with one row per step, which is how the code records training histories at no extra cost. `steps` is a static argument, because it fixes the length of the loop, and a compiled program can't have a loop whose length depends on a traced value.

JAX has two other loop primitives. `lax.fori_loop` also runs a fixed number of steps but collects no per-step outputs, so the histories would be lost. `lax.while_loop` can stop as soon as a test is met, but JAX can't reverse-differentiate through it. That wouldn't matter here, but `scan` is the one that does everything this loop needs.

### Every expiry at once: `vmap`

Each expiry is an independent fit with the same shape, so `vmap` calibrates them all together, as one batched program. Expiries play the part of a mini-batch axis, except that each one trains its own weights:

```python
vmap(lambda f, k, t, m: calibrate_sabr(f, k, t, m, beta, lr, steps=steps))(F, Ks, T, market_ivs)
```

**One distinction to keep straight:** the gradient here is taken *inside* each step of the loop. Nothing differentiates *through* the scan. That's the difference between training a model and differentiating the trained model with respect to its data, which is Part 7's job.

### Newton polish

Adam gets every expiry close to its best fit, but close isn't always enough. It finds the neighbourhood of the minimum quickly and the minimum itself slowly. With a constant learning rate it moves each raw parameter by roughly `lr` per step, whatever the gradient, so a parameter that has a long way to go takes a long time to get there.

The overnight expiry shows it. ν starts near 0.4 and needs to reach nearly 10. After 1,200 steps Adam alone stops at ν = 7.04, with an RMSE of 10.6 bp of vol. Twenty Newton steps on the 3×3 Hessian finish the job, at ν = 9.74 with an RMSE of 0.9 bp. The Hessian is `jax.hessian` of the same loss, so no new derivative code is involved.

Speed isn't the only reason to polish. Close to the minimum, Adam has a second problem: at a constant learning rate it never settles exactly on the minimum, but keeps jittering around it by an amount set by `lr`. For drawing a smile, that's close enough. For risk it isn't. Part 7 differentiates the fitted parameters with respect to the market quotes, and that only gives the right answer at a true minimum. A fit that's merely nearby gives sensitivities that are wrong, sometimes badly.

Newton's method is the natural finisher. Near a minimum it converges quadratically, roughly doubling the number of correct digits with each step, so a handful of steps lands on the minimum to machine precision. It needs the Hessian, which for a neural network with millions of weights would be far too big to form. With three parameters it's a 3×3 matrix, cheap to compute and to solve. So the work divides naturally: Adam finds the neighbourhood, and Newton lands on the minimum.

Plain Newton needs a guard. Started from 200 or 600 Adam steps instead of 1,200, it landed on a wrong overnight solution, because far from the minimum the Hessian needn't be positive definite and a Newton step can head uphill. `newton_polish` in `sabr.py` adds three guards. The direction divides by the *absolute* values of the Hessian's eigenvalues, so it points downhill even at a saddle or a maximum:

```python
def newton_direction(loss, x):
    eigvals, Q = jnp.linalg.eigh(jax.hessian(loss)(x))
    scale = jnp.abs(eigvals)
    scale = jnp.maximum(scale, 1e-12 * jnp.max(scale) + jnp.finfo(x.dtype).tiny)
    return -Q @ ((Q.T @ jax.grad(loss)(x)) / scale), eigvals[0]
```

Each step is then capped at length 1. A step that raises the loss is rejected, and the next one is tried at a quarter of the size; an accepted step lets the size grow back. The steps run in their own `scan`:

```python
def step(carry, _):
    x, val, damping = carry
    direction, _ = newton_direction(loss, x)
    direction = direction / jnp.maximum(jnp.linalg.norm(direction), 1.0)
    x_new = x + damping * direction
    val_new = loss(x_new)
    accept = val_new <= val + 1e-9 * jnp.abs(val)
    x = jnp.where(accept, x_new, x)
    val = jnp.where(accept, val_new, val)
    damping = jnp.where(accept, jnp.minimum(4.0 * damping, 1.0), damping / 4.0)
    return (x, val, damping), None
```

The `1e-9` allows for rounding in the loss, whose residuals are differences of nearly equal vols. After the polish, `calibrate_sabr` computes one more Newton direction and reports the fit as `converged` if that step would move every raw parameter by less than $$10^{-8}$$ and the Hessian's smallest eigenvalue is positive, so the fit is at a minimum and not a saddle.

With the guard, every tenor converges at β = 0, 0.5 and 1 from 200 Adam steps upward.

Here's what each step buys, with and without the Newton polish:

| 1,200 Adam steps | Adam alone | With 20 Newton steps |
|---|---:|---:|
| One expiry, Python loop over jitted steps | 66 ms | – |
| One expiry, `scan` | 2.7 ms | 3.1 ms |
| 16 expiries, `scan`, one at a time | 45 ms | 46 ms |
| 16 expiries, `vmap` of `scan` | 7.0 ms | 8.9 ms |

`scan` is 24 times faster than the Python loop, for the same reason Part 3's un-jitted AD was slow: dispatch. `vmap` then calibrates 16 expiries in about two and a half times the cost of one. The Newton polish costs 0.4 ms on one expiry and 1.9 ms across all 16, a small price for fits that actually converge.

### Why not Levenberg–Marquardt?

[Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) mentioned Levenberg–Marquardt, and it's the natural tool for a small least-squares fit. A throwaway prototype reached the same 1y loss in about 10 iterations. So Adam isn't the most efficient optimiser for three parameters. It's the one that makes the training analogy concrete. LM needs the Jacobian of the residuals, 5 outputs by 3 inputs, which is the tall shape `jacfwd` is built for.

## 5. Results

On synthetic smiles generated from known parameters, the calibration recovers them to $$10^{-8}$$.

On EUR/USD, all 16 tenors converge. The fit error is small at both values of β, and β = 1 fits the longer expiries noticeably better. RMSE in bp of vol (1 bp = 0.01 vol points):

| | on | 1w | 1m | 3m | 1y | 2y | 5y |
|---|---:|---:|---:|---:|---:|---:|---:|
| β = 0.5 | 0.94 | 0.70 | 0.63 | 0.75 | 1.10 | 1.38 | 2.05 |
| β = 1 | 0.93 | 0.67 | 0.53 | 0.53 | 0.36 | 0.14 | 0.79 |

![Market quotes and fitted SABR smiles for EUR/USD at 1 week, 3 months, 1 year and 5 years, beta = 1. The fitted curve passes through or very close to all five quotes at each expiry.]({{ site.baseurl }}/assets/sabr_fitted_smiles.png)

*Market quotes (dots) and the calibrated SABR smile (line) at four expiries, β = 1. The dashed line marks the forward. RMSE is in bp of vol.*

**β and ρ compensate.** [Part 5]({{ site.baseurl }}{% post_url 2026-11-26-SABR-Autodiff %}) said that a day's smile can be fitted almost equally well with different values of β, with ρ adjusting to compensate, which is why β is usually fixed rather than fitted. The fits bear it out. At 1y, β = 0, 0.5 and 1 give ρ = +0.025, −0.024 and −0.074, while ν stays at 0.77. Changing β moves ρ to produce almost the same smile.

![Term structures of the fitted SABR parameters rho and nu across 16 EUR/USD expiries, at beta = 1 and beta = 0.5. Rho differs between the two betas, increasingly at longer expiries; nu is almost identical, falling from about 10 overnight to about 0.34 at 5 years.]({{ site.baseurl }}/assets/sabr_rho_nu_term_structure.png)

*Fitted ρ and ν across all 16 expiries. ρ shifts with β to compensate, while ν barely moves, falling from about 10 overnight to 0.34 at five years.*

## 6. Limits and takeaway

Hagan's formula is an expansion, and at long expiries or low strikes it can imply a negative probability density, which means arbitrage. For these fits it doesn't. At β = 0.5 and 1, the implied density stays positive out to ±8 standard deviations at 1w, 1y and 5y. That's a check on these fits, not a guarantee for all market data.

One pure function, written with no derivative code, checked against QuantLib to float64 rounding, and trained like a model: Adam inside a `scan` to reach the neighbourhood of the minimum, guarded Newton steps to land on it, and `vmap` to fit every expiry at once. The gradient was taken inside every training step, but nothing yet differentiates *through* the training.

### Coming up in Part 7

Part 7 takes the other two routes. Composed with Black-76, the formula gives Hagan's and Bartlett's deltas, vega and the parameter sensitivities, from one backward pass. Then the implicit function theorem differentiates through the calibration itself, giving an option's sensitivity to each of the five market quotes, and shows why bumping the quotes and recalibrating can get it badly wrong.

## References

1. Hagan, P. S., Kumar, D., Lesniewski, A. S. and Woodward, D. E. (2002). Managing Smile Risk. *Wilmott Magazine*, September 2002, pp. 84–108.
2. Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
3. Clark, I. J. (2011). *Foreign Exchange Option Pricing: A Practitioner's Guide*. Wiley.
