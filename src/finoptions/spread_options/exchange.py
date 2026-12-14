"""Two-asset exchange options from Haug, 2nd ed., sections 5.4 and 5.5."""

import numdifftools as _nd
import numpy as _np

from ..base import _FDMOption
from ..basic_american_options import BSAmericanApproxOption as _BSAmericanApproxOption
from ..vanillaoptions import GBSOption as _GBSOption
from .bitree3d import _SpreadGreeks


def _real_scalar(value: float) -> float:
    # Detach zero-dimensional arrays and widen fixed-width integers before multiplying.
    scalar = _np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
        raise ValueError("Exchange option inputs must be real scalars")
    result = float(scalar)
    if not _np.isfinite(result):
        raise ValueError("Exchange option inputs must be finite")
    return result


class _ExchangeGreeks(_SpreadGreeks):
    def _derivative(self, wrt, value, call, n=1, step=None):
        # Absolute bumps can cross zero for either price or volatility.
        if wrt in ("S1", "S2", "sigma1", "sigma2"):
            scale = value
            if wrt in ("sigma1", "sigma2"):
                # At perfect correlation, avoid crossing the zero of |sigma1 - sigma2|.
                scale = min(value, self._opt._relative_volatility())
            step = _nd.MaxStepGenerator(base_step=0.01, step_nom=scale)
        elif wrt == "t":
            step = min(step, value / 2)
        elif wrt == "r":
            step = 1e-5
        return super()._derivative(wrt, value, call, n=n, step=step)


class _ExchangeOption(_FDMOption):
    def __init__(
        self,
        S1: float,
        S2: float,
        t: float,
        r: float,
        b1: float,
        b2: float,
        sigma1: float,
        sigma2: float,
        rho: float,
        Q1: float = 1,
        Q2: float = 1,
    ):
        """Initialize two correlated lognormal assets with positive quantities."""
        inputs = (S1, S2, t, r, b1, b2, sigma1, sigma2, rho, Q1, Q2)
        S1, S2, t, r, b1, b2, sigma1, sigma2, rho, Q1, Q2 = map(_real_scalar, inputs)
        if min(S1, S2, Q1, Q2, sigma1, sigma2, t) <= 0:
            raise ValueError("S1, S2, Q1, Q2, sigma1, sigma2 and t must be positive")
        if not -1 <= rho <= 1:
            raise ValueError("rho must be between -1 and 1")
        if rho == 1 and sigma1 == sigma2:
            raise ValueError("Exchange options require positive relative volatility")

        self._S1, self._S2 = S1, S2
        self._Q1, self._Q2 = Q1, Q2
        self._t, self._r = t, r
        self._b1, self._b2 = b1, b2
        self._sigma1, self._sigma2 = sigma1, sigma2
        self._rho = rho
        self._greeks = _ExchangeGreeks(self)

    def get_params(self) -> dict:
        """Return the original two-asset inputs for copying and repricing."""
        return {
            "S1": self._S1,
            "S2": self._S2,
            "t": self._t,
            "r": self._r,
            "b1": self._b1,
            "b2": self._b2,
            "sigma1": self._sigma1,
            "sigma2": self._sigma2,
            "rho": self._rho,
            "Q1": self._Q1,
            "Q2": self._Q2,
        }

    def _relative_volatility(self) -> float:
        # This form avoids cancellation near perfect correlation.
        variance = (self._sigma1 - self._sigma2) ** 2 + (
            2 * self._sigma1 * self._sigma2 * (1 - self._rho)
        )
        return _np.sqrt(variance)

    def _equivalent(self, model):
        return model(
            S=self._Q1 * self._S1,
            K=self._Q2 * self._S2,
            t=self._t,
            r=self._r - self._b2,
            b=self._b1 - self._b2,
            sigma=self._relative_volatility(),
        )


class EuropeanExchangeOption(_ExchangeOption):
    """Margrabe (1978) European exchange option.

    Parameters
    ----------
    S1, S2 : float
        Positive prices of assets one and two.
    t : float
        Positive time to maturity in years.
    r : float
        Annual risk-free rate.
    b1, b2 : float
        Annual cost-of-carry rates.
    sigma1, sigma2 : float
        Positive annual volatilities.
    rho : float
        Return correlation in [-1, 1]. Relative volatility must be positive.
    Q1, Q2 : float, optional
        Positive quantities of each asset, both defaulting to one.

    Notes
    -----
    The call receives asset one, following Rmetrics EuropeanExchangeOption.
    This corresponds to the put direction of tree payoff 7.
    """

    __name__ = "EuropeanExchangeOption"
    __title__ = "European Exchange Option"

    def call(self) -> float:
        """Price the right to receive Q1 units of asset one for Q2 units of asset two."""
        return float(self._equivalent(_GBSOption).call())

    def put(self) -> float:
        """Price the reverse exchange at maturity."""
        return float(self._equivalent(_GBSOption).put())


class AmericanExchangeOption(_ExchangeOption):
    """Bjerksund and Stensland (1993) approximation with early exercise.

    The input parameters and exchange directions match EuropeanExchangeOption.
    Haug (2nd ed.), section 5.5, reduces the exchange to an American option
    on the first weighted asset with the second weighted asset as its strike.
    As in Rmetrics, the approximation can fall below immediate exercise value.
    A negative or nonfinite price or a trigger below strike raises ArithmeticError.
    """

    __name__ = "AmericanExchangeOption"
    __title__ = "American Exchange Option"

    def _price(self, call: bool) -> float:
        option = self._equivalent(_BSAmericanApproxOption)
        # Near zero relative volatility the approximation can overflow or give
        # an exercise boundary below the strike. Neither yields a usable price.
        error = "American exchange approximation failed for these inputs"
        try:
            with _np.errstate(over="raise", divide="raise", invalid="raise"):
                result = option.call() if call else option.put()
        except ArithmeticError as exc:
            raise ArithmeticError(error) from exc

        price = result["OptionPrice"]
        strike = self._Q2 * self._S2 if call else self._Q1 * self._S1
        # A NaN trigger denotes the European branch when early exercise is suboptimal.
        if not _np.isfinite(price) or price < 0 or result["TriggerPrice"] < strike:
            raise ArithmeticError(error)
        return float(price)

    def call(self) -> float:
        """Price the right to receive Q1 units of asset one for Q2 units of asset two."""
        return self._price(call=True)

    def put(self) -> float:
        """Price the reverse exchange with early exercise."""
        return self._price(call=False)
