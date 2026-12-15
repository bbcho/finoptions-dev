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
