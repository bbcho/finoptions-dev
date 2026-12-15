"""Holder-extendible options under generalized Black-Scholes dynamics."""

from math import exp, log, pi, sqrt

from scipy.integrate import quad as _quad
from scipy.optimize import brentq as _brentq
from scipy.special import ndtri as _ndtri

from ._base import _black, _ExoticOption, _nonnegative, _positive


class HolderExtendibleOption(_ExoticOption):
    """European option with one opportunity to pay for an extension.

    Parameters
    ----------
    S : float
        Spot price.
    K1, K2 : float
        Initial strike and new strike if extended.
    t1, t2 : float
        Years to the decision and final expiry, 0 < t1 < t2.
    r, b, sigma : float
        Annual risk-free rate, cost of carry and volatility.
    A : float
        Nonnegative extension fee payable at t1.

    Notes
    -----
    Longstaff (1990), Haug (2nd ed.) section 4.14.1. The Rmetrics function
    reports the decision value at t1. Call and put integrate that value
    over the risk-neutral distribution of spot at t1 and discount to today.
    """

    __name__ = "HolderExtendibleOption"
    __title__ = "Holder Extendible Option"

    def __init__(
        self,
        S: float,
        K1: float,
        K2: float,
        t1: float,
        t2: float,
        r: float,
        b: float,
        sigma: float,
        A: float,
    ):
        t1, t2 = _positive("t1", t1), _positive("t2", t2)
        if t2 <= t1:
            raise ValueError("t2 must be later than t1")
        K1, K2 = _positive("K1", K1), _positive("K2", K2)
        A = _nonnegative("A", A)
        super().__init__(S, r, b, sigma)
        self._K1, self._K2, self._A = K1, K2, A
        self._t1, self._t2 = t1, t2
        self._next_event = t1

    def get_params(self) -> dict:
        """Return both strikes and maturities, the fee and market inputs."""
        return {
            "S": self._S,
            "K1": self._K1,
            "K2": self._K2,
            "t1": self._t1,
            "t2": self._t2,
            "r": self._r,
            "b": self._b,
            "sigma": self._sigma,
            "A": self._A,
        }

    def _extension(self, spot, sign):
        tenor = self._t2 - self._t1
        vol = self._sigma * sqrt(tenor)
        forward = spot * exp(self._b * tenor)
        return exp(-self._r * tenor) * _black(forward, self._K2, vol, sign) - self._A

    def decision_value(self, spot: float, call: bool = True) -> float:
        """Value at t1 for a given spot, choosing exercise, extension or lapse."""
        spot = _positive("spot", spot)
        sign = 1 if call else -1
        return self._decision(spot, sign)

    def _decision(self, spot, sign):
        return float(max(0, sign * (spot - self._K1), self._extension(spot, sign)))

    def _price(self, call, elapsed):
        t = self._t1 - elapsed
        sign = 1 if call else -1
        drift = (self._b - self._sigma**2 / 2) * t
        vol = self._sigma * sqrt(t)

        def spot(z):
            return self._S * exp(drift + vol * z)

        def advantage(z):
            s = spot(z)
            return self._extension(s, sign) - max(0, sign * (s - self._K1))

        # Split at the strike and at any stationary point of the advantage.
        # Between these points a single root separates exercise/lapse from extension.
        # Cover both normal density and spot-weighted density out to 12 deviations.
        lower, upper = -12.0, 12.0 + vol
        splits = [(log(self._K1 / self._S) - drift) / vol]
        tenor = self._t2 - self._t1
        if self._b > self._r:
            d1 = sign * _ndtri(exp((self._r - self._b) * tenor))
            log_ratio = log(self._K2 / self._S) + d1 * self._sigma * sqrt(tenor)
            splits.append((log_ratio - (self._b + self._sigma**2 / 2) * tenor - drift) / vol)
        points = sorted(z for z in splits if lower < z < upper)
        boundaries = [lower, *points, upper]
        for left, right in zip(boundaries, boundaries[1:]):
            if advantage(left) * advantage(right) < 0:
                points.append(_brentq(advantage, left, right))

        # For a very short extension, the time value near K2 can be narrower
        # than the first quadrature panel. Resolve its transition explicitly.
        center = (log(self._K2 / self._S) - self._b * tenor - drift) / vol
        width = 10 * sqrt(tenor / t)
        points.extend(z for z in (center - width, center, center + width) if lower < z < upper)

        def integrand(z):
            return exp(-z * z / 2) * self._decision(spot(z), sign)

        value = _quad(integrand, lower, upper, points=points, epsabs=1e-11, epsrel=1e-12)[0]
        return exp(-self._r * t) * value / sqrt(2 * pi)
