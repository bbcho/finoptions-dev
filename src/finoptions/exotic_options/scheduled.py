"""Options with multiple fixing dates."""

from math import exp, isclose, log, sqrt
from typing import Sequence

import numpy as _np
from scipy.special import ndtr as _ndtr

from ._base import _black, _ExoticOption, _nonnegative, _positive


class RatchetOption(_ExoticOption):
    """A strip of forward-start options, also called a cliquet (Haug section 4.8).

    Parameters
    ----------
    S, alpha : float
        Spot and ratio of each strike to the spot at its fixing.
    starts, ends : sequence of float
        Paired fixing and payment times in years. Each start must be
        nonnegative and precede its end. A start of zero fixes at current spot.
    r, b, sigma : float
        Annual risk-free rate, cost of carry and volatility.

    Notes
    -----
    Rmetrics 3042.80 uses time1 for ends and Time2 for starts.
    """

    __name__ = "RatchetOption"
    __title__ = "Ratchet Option"

    def __init__(
        self,
        S: float,
        alpha: float,
        starts: Sequence[float],
        ends: Sequence[float],
        r: float,
        b: float,
        sigma: float,
    ):
        starts = tuple(_nonnegative("start", x) for x in starts)
        ends = tuple(_positive("end", x) for x in ends)
        if not starts or len(ends) != len(starts):
            raise ValueError("starts and ends must be nonempty sequences of equal length")
        if any(start >= end for start, end in zip(starts, ends)):
            raise ValueError("Each start must precede its end")
        alpha = _positive("alpha", alpha)
        super().__init__(S, r, b, sigma)
        self._alpha, self._starts, self._ends = alpha, starts, ends
        self._next_event = min(x for x in starts + ends if x > 0)

    def get_params(self) -> dict:
        """Return market inputs and immutable fixing and payment dates."""
        return {
            "S": self._S,
            "alpha": self._alpha,
            "starts": self._starts,
            "ends": self._ends,
            "r": self._r,
            "b": self._b,
            "sigma": self._sigma,
        }

    def _price(self, call, elapsed):
        value = 0.0
        for start, end in zip(self._starts, self._ends):
            fixing = max(start - elapsed, 0.0)
            tenor = end - start if start > 0 else end - elapsed
            forward = exp(self._b * tenor)
            leg = _black(forward, self._alpha, self._sigma * sqrt(tenor), 1 if call else -1)
            value += exp(self._b * fixing - self._r * (end - elapsed)) * leg
        return self._S * value


class TimeSwitchOption(_ExoticOption):
    """Discrete time switch (Pechtl, 1995, Haug section 4.11).

    Parameters
    ----------
    S, K : float
        Spot and threshold.
    t : float
        Remaining years, a positive whole number of monitoring intervals.
    r, b, sigma : float
        Annual risk-free rate, cost of carry and volatility.
    A : float
        Cash accrual per year. Each qualifying observation earns A * dt at expiry.
    dt : float
        Time between observations in years.
    m : int, optional
        Past qualifying observations for the chosen side, default zero.

    Notes
    -----
    Calls accrue above K and puts below K. Future observations run from dt to t.
    """

    __name__ = "TimeSwitchOption"
    __title__ = "Discrete Time Switch Option"

    def __init__(
        self,
        S: float,
        K: float,
        t: float,
        r: float,
        b: float,
        sigma: float,
        A: float,
        dt: float,
        m: int = 0,
    ):
        t, dt = _positive("t", t), _positive("dt", dt)
        count = t / dt
        if not _np.isfinite(count) or not isclose(count, round(count), rel_tol=1e-12):
            raise ValueError("t must be a positive whole number of dt intervals")
        m = _nonnegative("m", m)
        if not m.is_integer():
            raise ValueError("m must count whole observations")
        K, A = _positive("K", K), _nonnegative("A", A)
        super().__init__(S, r, b, sigma)
        self._K, self._t, self._A = K, t, A
        self._dt, self._m, self._n = dt, int(m), round(count)
        self._next_event = dt

    def get_params(self) -> dict:
        """Return market inputs, accrual and observation schedule."""
        return {
            "S": self._S,
            "K": self._K,
            "t": self._t,
            "r": self._r,
            "b": self._b,
            "sigma": self._sigma,
            "A": self._A,
            "dt": self._dt,
            "m": self._m,
        }

    def _price(self, call, elapsed):
        # Keep the count and cash per observation fixed during a theta roll.
        dates = self._dt * _np.arange(1, self._n + 1) - elapsed
        drift = self._b - self._sigma**2 / 2
        d2 = (log(self._S / self._K) + drift * dates) / (self._sigma * _np.sqrt(dates))
        hits = self._m + _ndtr(d2 if call else -d2).sum()
        return self._A * self._dt * exp(-self._r * (self._t - elapsed)) * hits
