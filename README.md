# finoptions

Python implementation of the R package fOptions for use in energy trading. Changes include coverting the package to OOP as well as Finite Difference Methods for Option greeks for all Options.

Install finoptions with Python 3.7 or newer. On Python 3.10 and newer,
finoptions requires NumPy 2 or later.

```
pip install finoptions
```

## Working with finoptions

Vanilla Options are found at the root of the package. For example, to run a Generalized Black Scholes Option:

```python
import finoptions as fo

opt = fo.GBSOption(10.0, 8.0, 1.0, 0.02, 0.01, 0.1)

opt.call() # to get call price
opt.put() # to get put price
opt.summary() # for a printed summary of the option
opt.greeks() # to get the greeks for the option

# to calculate implied volatility, omit the sigma argument and then 
# call the volatility method
opt = fo.GBSOption(10.0, 8.0, 1.0, 0.02, 0.01)

opt.volatility(2)
```

All options follow the same format for calls, puts, greeks and summaries. GBSOption uses the analytic solution to calculate to the greeks, but for all other options the finite difference method is used.

## Calculating Options for Multiple Inputs

The vanilla options are capable of calculating calls, puts, vols and greeks for multiple inputs at the same time by passing numpy arrays of values as parameters. Currently this only works for the vanilla options.

```python
import finoptions as fo
import numpy as np

opt = fo.GBSOption(10.0, np.arange(5,15), 1.0, 0.02, 0.01, 0.1)

opt.call() # to get call price
opt.put() # to get put price
opt.summary() # for a printed summary of the option
opt.greeks() # to get the greeks for the option
```

## Implemented Methods

### Vanilla Options
- Black-Scholes-Merton Option
- Black 1976 Option
- Miltersen Schwartz Option

### American Options
- Roll-Geske-Whaley Calls on Dividend Paying Stocks
- Barone-Adesi and Whaley Approximation
- The Bjerksund and Stensland (1993) American Approximation Option

For `BAWAmericanApproxOption` and `BSAmericanApproxOption`, pass `call=False`
to calculate put Greeks. Calls remain the default. Vega measures
the price change per unit of volatility. Divide it by 100 to estimate the
effect of a one percentage point change.

```python
from finoptions.basic_american_options import BAWAmericanApproxOption

option = BAWAmericanApproxOption(S=85, K=100, t=1, r=0.06, b=0.06, sigma=0.2)
put_greeks = option.greeks(call=False)
option.gamma(call=False)  # 0.047562...
option.vega(call=False)   # 10.5590...
```

### Exotic Options

Use scalar inputs, annual rates and volatility in decimal form, and dates in years
from today. Each model supports `call()`, `put()`, `summary()` and `greeks(call=False)`
for put sensitivities. Greeks default to the call.

```python
from finoptions.exotic_options import (
    HolderExtendibleOption, LevyAsianApproxOption, RatchetOption, TimeSwitchOption,
)

asian = LevyAsianApproxOption(S=100, K=105, t=0.5, T=0.75, r=0.10, b=0.05, sigma=0.15, SA=100)
ratchet = RatchetOption(S=60, alpha=1.1, starts=[0.5, 0.75], ends=[0.75, 1],
                        r=0.08, b=0.04, sigma=0.30)
switch = TimeSwitchOption(S=100, K=110, t=1, r=0.06, b=0.06, sigma=0.26, A=5, dt=1/365)
holder = HolderExtendibleOption(S=100, K1=100, K2=105, t1=0.5, t2=0.75,
                                r=0.08, b=0.08, sigma=0.25, A=1)

asian.call()                # 0.3565
ratchet.call()              # 3.2132
switch.call()               # 1.3750
holder.call()               # 9.4233 today
holder.decision_value(100)  # 2.7292 at t1 if spot is 100
```

- **Levy Asian** approximates a continuous arithmetic average. `T` is the full
  averaging period, `t` is time remaining and `SA` is the realized average over
  the elapsed portion. Use `SA=0` at inception. Zero carry is supported.
- **Ratchet** prices a strip of forward-start options. Each strike is `alpha`
  times spot at its start. Pair each fixing in `starts` with a later payment
  in `ends`. Rmetrics 3042.80 calls these arrays `Time2` and `time1`, respectively.
- **Time switch** pays `A * dt` at maturity for each observation above the strike
  for a call or below it for a put. Set `m` to the number of past hits for that
  side. Future observations run from `dt` through `t` in whole intervals.
- **Holder extendible** lets the holder exercise, lapse or pay `A` at `t1` to
  extend to `t2` with strike `K2`. The R function gives the decision value at
  `t1`. Python integrates that decision over future spot prices for today's
  premium. For the example above, both integration and a binomial calculation
  give 9.4233, differing from 9.4029 in Haug (2nd ed., section 4.14.1).

Theta is the annualized price change at unchanged spot over the smaller of one
trading day and half the time to the next event. It rolls all dates together
and includes new Asian observations at spot. Elasticity is undefined (`NaN`)
at zero price. These four models use a smooth normal CDF to avoid spurious
gamma near the strike. This can change the last decimal places compared with
Rmetrics. R is only needed to regenerate the reference cases in
`pytest/foptions_exotics.R`.

### Garch Options
- The Heston-Nandi Garch Option Model

### Tree Options
- Cox, Ross and Rubinstein (1979) Binomial Tree Model
- Jarrow and Rudd (1983) Binomial Tree Model
- Tian (1993) Binomial Tree Model
- Trinomial Tree Model

### Spread Options
- Rubinstein Binomial Tree Generic Spread Option Model

#### Exchange options

A call receives `Q1` units of asset 1 and pays `Q2` units of asset 2. A put
reverses the exchange. This follows Rmetrics [fExoticOptions](https://github.com/cran/fExoticOptions/tree/3042.80)
and Haug (2nd ed., sections 5.4 and 5.5). Tree payoff 7 uses the opposite direction,
so its put corresponds to the exchange call.

```python
from finoptions.spread_options import AmericanExchangeOption, EuropeanExchangeOption

market = dict(S1=22, S2=20, t=0.1, r=0.1, b1=0.04, b2=0.06,
              sigma1=0.2, sigma2=0.25, rho=-0.5)
option = EuropeanExchangeOption(**market)
option.call()  # 2.2827 (Margrabe)
option.put()   # 0.3344
option.greeks(call=False)  # Put Greeks, including delta, gamma and vega for each leg
AmericanExchangeOption(**market).call()  # 2.2902 (Bjerksund and Stensland, 1993)
```

Use positive scalar prices, volatilities, quantities (both default to one) and
time in years. Correlation must lie in [-1, 1]. Equal volatilities at correlation
one give zero relative volatility and raise `ValueError`.

The American approximation can give a price below immediate exercise value,
as in Rmetrics. Compare it with the payoff before using it to decide whether
to exercise. Pricing raises `ArithmeticError` for a negative or nonfinite price
or an exercise trigger below the strike, which can occur at very low relative
volatility. R is only needed to regenerate the reference values in
`pytest/foptions_exchange.R`.

#### Bionomial Tree Spread Options
- Maximum Spread Option Model
- Minimum Spread Option Model
- Spread Option Model
- Dual-strike Option
- Reverse dual-strike option
- Portfolio options
- Options to exchange one asset for another
- Relative performance options
- Product options

### Monte Carlo Options
- Monte Carlo simulation framework (see example)

## Notebooks
To see example notebooks, please see github repo found here:

https://github.com/bbcho/finoptions-dev/tree/main/notebooks
