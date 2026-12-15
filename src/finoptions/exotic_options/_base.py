"""Shared conventions for single-asset exotic options."""

from abc import abstractmethod
from math import isfinite, log

import numpy as _np
from scipy.special import ndtr as _ndtr

from ..base import GreeksFDM as _GreeksFDM
from ..base import _FDMOption


def _black(forward, strike, log_vol, sign):
    """Undiscounted lognormal payoff with total log standard deviation log_vol."""
    # The R polynomial CDF jumps at zero, which biases finite-difference gamma.
    d1 = log(forward / strike) / log_vol + log_vol / 2
    value = forward * _ndtr(sign * d1) - strike * _ndtr(sign * (d1 - log_vol))
    return max(sign * value, 0.0)


def _scalar(name, value):
    x = _np.asarray(value)
    if x.ndim or x.dtype.kind not in "iuf" or not isfinite(float(x)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(x)


def _positive(name, value):
    x = _scalar(name, value)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _nonnegative(name, value):
    x = _scalar(name, value)
    if x < 0:
        raise ValueError(f"{name} must be nonnegative")
    return x


class _ExoticGreeks(_GreeksFDM):
    def _derivative(self, wrt, value, call, n=1, step=None):
        # Use local bumps for positive parameters and keep the contract dates fixed.
        if wrt == "S":
            step = value * (1e-4 if n == 2 else 1e-5)
        elif wrt == "sigma":
            step = value * 1e-4
        elif wrt == "r":
            step = 1e-5
        return super()._derivative(wrt, value, call, n=n, step=step)

    def theta(self, call: bool = True) -> float:
        """Roll every date together without crossing a fixing or exercise date."""
        h = min(1 / 252, self._opt._next_event / 2)
        return (self._opt._price(call, h) - self._opt._price(call, 0.0)) / h

    def lamb(self, call: bool = True) -> float:
        """Elasticity is undefined when the option is worthless."""
        price = self._price(self._opt, call)
        return self.delta(call) * self._opt._S / price if price else _np.nan


class _ExoticOption(_FDMOption):
    def __init__(self, S: float, r: float, b: float, sigma: float):
        spot, vol = _positive("S", S), _positive("sigma", sigma)
        self._r, self._b = _scalar("r", r), _scalar("b", b)
        self._S, self._sigma = spot, vol
        self._greeks = _ExoticGreeks(self)

    @abstractmethod
    def _price(self, call: bool, elapsed: float) -> float:
        """Price at unchanged spot after a roll shorter than the next event."""

    def call(self) -> float:
        """Return the present value of the call."""
        return float(self._price(True, 0.0))

    def put(self) -> float:
        """Return the present value of the put."""
        return float(self._price(False, 0.0))
