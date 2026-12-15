"""Continuous arithmetic-average options."""

from math import exp, expm1, log1p, sqrt

from scipy.integrate import quad as _quad
from scipy.special import exprel as _exprel

from ._base import _black, _ExoticOption, _nonnegative, _positive


class LevyAsianApproxOption(_ExoticOption):
    """Levy (1992) moment match for a continuous arithmetic average.

    Parameters
    ----------
    S, K : float
        Spot and strike.
    t, T : float
        Remaining time and original averaging length in years, 0 < t <= T.
    r, b, sigma : float
        Annual risk-free rate, cost of carry and volatility.
    SA : float
        Realized average over T - t years. Ignored at inception.

    Notes
    -----
    Haug (2nd ed.), Table 4-25. Theta accrues the rolled interval at spot.
    """

    __name__ = "LevyAsianApproxOption"
    __title__ = "Levy Arithmetic Asian Approximation"

    def __init__(
        self, S: float, K: float, t: float, T: float, r: float, b: float, sigma: float, SA: float
    ):
        t, T = _positive("t", t), _positive("T", T)
        if t > T:
            raise ValueError("Remaining time t cannot exceed the averaging period T")
        K, SA = _positive("K", K), _nonnegative("SA", SA)
        super().__init__(S, r, b, sigma)
        self._K, self._SA = K, SA
        self._t, self._T = t, T
        self._next_event = t

    def get_params(self) -> dict:
        """Return market and averaging inputs."""
        return {
            "S": self._S,
            "K": self._K,
            "t": self._t,
            "T": self._T,
            "r": self._r,
            "b": self._b,
            "sigma": self._sigma,
            "SA": self._SA,
        }

    def _price(self, call, elapsed):
        t = self._t - elapsed
        realized = (self._T - self._t) * self._SA + elapsed * self._S
        strike = self._K - realized / self._T
        carry = self._b * t
        forward = self._S * (t / self._T) * _exprel(carry)
        discount = exp(-self._r * t)
        if strike <= 0:
            return discount * (forward - strike) if call else 0.0

        # Integrate the covariance over the lower triangle of the averaging window.
        # Cov(S_u,S_v) / S^2 = exp(b*(u+v)) * expm1(sigma^2 * min(u,v)).
        # exprel and expm1 avoid subtracting near-equal moments at zero carry.
        variance = self._sigma**2 * t

        def covariance(u):
            tail = (1 - u) * _exprel(carry * (1 - u))
            return exp(2 * carry * u) * expm1(variance * u) * tail

        relative_variance = 2 * _quad(covariance, 0, 1)[0] / _exprel(carry) ** 2
        log_vol = sqrt(log1p(relative_variance))
        return discount * _black(forward, strike, log_vol, 1 if call else -1)
