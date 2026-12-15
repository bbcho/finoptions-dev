import os
import sys

import numpy as np

import pytest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../src/")

from finoptions.spread_options import (
    AmericanExchangeOption,
    BionomialSpreadAllTypes,
    EuropeanExchangeOption,
)

MARKET = {
    "S1": 84,
    "S2": 125,
    "Q1": 1.25,
    "Q2": 0.8,
    "t": 0.5,
    "r": 0.08,
    "b1": 0.01,
    "b2": 0.04,
    "sigma1": 0.25,
    "sigma2": 0.20,
    "rho": -0.35,
}


@pytest.mark.parametrize(
    "sigma2, t, european, american",
    [
        (0.15, 0.1, [2.1251, 2.0446, 1.9736], [2.1357, 2.0592, 2.0001]),
        (0.15, 0.5, [2.7619, 2.4793, 2.1378], [2.8051, 2.5282, 2.2053]),
        (0.20, 0.1, [2.1986, 2.0913, 1.9891], [2.2074, 2.1032, 2.0110]),
        (0.20, 0.5, [2.9881, 2.6496, 2.2306], [3.0288, 2.6945, 2.2906]),
        (0.25, 0.1, [2.2827, 2.1520, 2.0189], [2.2902, 2.1618, 2.0359]),
        (0.25, 0.5, [3.2272, 2.8472, 2.3736], [3.2664, 2.8893, 2.4261]),
    ],
)
def test_exchange_calls_match_haug(sigma2, t, european, american):
    """Haug, 2nd ed., Tables 5-3 and 5-4, rounded to four decimals in foptions_exchange.R."""
    for model, expected in ((EuropeanExchangeOption, european), (AmericanExchangeOption, american)):
        prices = [
            model(
                S1=22, S2=20, t=t, r=0.1, b1=0.04, b2=0.06, sigma1=0.2, sigma2=sigma2, rho=rho
            ).call()
            for rho in (-0.5, 0, 0.5)
        ]
        np.testing.assert_allclose(prices, expected, rtol=0, atol=5e-5)


@pytest.mark.parametrize(
    "model, call, price, delta, gamma, vega, theta, rho",
    [
        (
            EuropeanExchangeOption,
            True,
            12.169695701029,
            (0.727278079, -0.391373304),
            (0.021126195, 0.009540252),
            (23.862137796, 21.438639424),
            -7.933812592,
            -6.084847850,
        ),
        (
            EuropeanExchangeOption,
            False,
            8.800994324660,
            (-0.479728691, 0.392785635),
            (0.021126195, 0.009540252),
            (23.862137794, 21.438639423),
            -11.110217783,
            -4.400497162,
        ),
        (
            AmericanExchangeOption,
            True,
            12.361046505570,
            (0.747159159, -0.403202583),
            (0.022609731, 0.010210193),
            (23.851423295, 21.429013115),
            -8.442663870,
            -4.097082267,
        ),
        (
            AmericanExchangeOption,
            False,
            8.801020991568,
            (-0.479733759, 0.392789254),
            (0.021127170, 0.009540692),
            (23.862830160, 21.439261473),
            -11.110610081,
            -4.395086007,
        ),
    ],
)
def test_weighted_exchange_prices_and_greeks_match_r(
    model, call, price, delta, gamma, vega, theta, rho
):
    """fExoticOptions 3042.80 prices and central differences from foptions_exchange.R."""
    option = model(**MARKET)
    actual = option.call() if call else option.put()
    greeks = option.greeks(call=call)

    assert actual == pytest.approx(price, rel=1e-11)
    assert greeks["delta"] == pytest.approx({"S1": delta[0], "S2": delta[1]}, rel=1e-7)
    assert greeks["gamma"] == pytest.approx({"S1": gamma[0], "S2": gamma[1]}, rel=1e-6)
    assert greeks["vega"] == pytest.approx({"sigma1": vega[0], "sigma2": vega[1]}, rel=1e-7)
    assert greeks["theta"] == pytest.approx(theta, rel=1e-8)
    assert greeks["rho"] == pytest.approx(rho, rel=1e-7)
    assert greeks["lambda"] == pytest.approx(
        {"S1": delta[0] * 84 / price, "S2": delta[1] * 125 / price}, rel=1e-7
    )
    assert option.get_params() == MARKET


def test_exchange_parity_uses_both_discounted_assets():
    """Margrabe (1978), also Haug section 5.4."""
    option = EuropeanExchangeOption(**MARKET)
    difference = 105 * np.exp(-0.07 * 0.5) - 100 * np.exp(-0.04 * 0.5)
    assert option.call() - option.put() == pytest.approx(difference, abs=1e-12)


def test_exchange_call_matches_reverse_tree_direction():
    """Haug sections 5.4 and 7.5 reverse the legs. Allow 0.01 for a 100-step lattice."""
    option = EuropeanExchangeOption(**MARKET)
    tree = BionomialSpreadAllTypes(**MARKET, option=7, n=100)
    assert tree.put() == pytest.approx(option.call(), abs=0.01)
    assert tree.call() == pytest.approx(option.put(), abs=0.01)


@pytest.mark.parametrize("model", [EuropeanExchangeOption, AmericanExchangeOption])
def test_changing_both_quantities_scales_both_prices(model):
    """Homogeneity of the exchange payoff in Haug sections 5.4 and 5.5."""
    option = model(**MARKET)
    scaled = option.copy()
    scaled.set_param("Q1", 2.5)
    scaled.set_param("Q2", 1.6)

    assert scaled.call() == pytest.approx(2 * option.call(), rel=1e-12)
    assert scaled.put() == pytest.approx(2 * option.put(), rel=1e-12)
    assert option.get_params() == MARKET


def test_immediate_exercise_returns_the_weighted_spread():
    """Bjerksund and Stensland (1993) exercise region, Haug section 5.5."""
    option = AmericanExchangeOption(**{**MARKET, "S1": 240})
    assert option.call() == pytest.approx(200, abs=1e-12)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"S1": 0}, "S1"),
        ({"Q2": -1}, "Q2"),
        ({"sigma2": -0.1}, "sigma2"),
        ({"t": -0.1}, "t"),
        ({"rho": 1.01}, "rho"),
        ({"r": np.nan}, "finite"),
        ({"S1": 1j}, "real"),
        ({"S1": "100"}, "real"),
        ({"S2": np.array([100])}, "scalar"),
        ({"rho": 1, "sigma1": 0.2}, "relative volatility"),
    ],
)
def test_invalid_exchange_inputs_fail_before_repricing(changes, message):
    with pytest.raises(ValueError, match=message):
        EuropeanExchangeOption(**{**MARKET, **changes})


@pytest.mark.parametrize("model", [EuropeanExchangeOption, AmericanExchangeOption])
def test_perfect_correlation_keeps_vega_on_the_same_side_of_equal_volatility(model):
    """Margrabe vega at equal spots and zero carry. Allow 1e-5 for the CDF approximation."""
    option = model(S1=100, S2=100, t=1, r=0, b1=0, b2=0, sigma1=0.2, sigma2=0.201, rho=1)
    vega = 100 * np.exp(-(0.0005**2) / 2) / np.sqrt(2 * np.pi)
    assert option.vega() == pytest.approx({"sigma1": -vega, "sigma2": vega}, rel=1e-5)


@pytest.mark.parametrize("rho", [0.999, 1])
def test_unstable_american_approximation_fails_explicitly(rho):
    """A right to exchange cannot have a negative or nonfinite price (Haug section 5.5)."""
    option = AmericanExchangeOption(19, 20, 0.1, 0.1, 0.04, 0.06, 0.2, 0.201, rho)
    with pytest.raises(ArithmeticError, match="American exchange approximation"):
        option.call()


def test_theta_bumps_stay_before_expiry():
    """Margrabe central difference using half the remaining time below one trading day."""
    option = EuropeanExchangeOption(**{**MARKET, "t": 0.002})
    earlier = EuropeanExchangeOption(**{**MARKET, "t": 0.003})
    later = EuropeanExchangeOption(**{**MARKET, "t": 0.001})
    assert option.theta() == pytest.approx((later.call() - earlier.call()) / 0.002, rel=1e-9)


@pytest.mark.parametrize(
    "model, price", [(EuropeanExchangeOption, 195.548408044562), (AmericanExchangeOption, 200)]
)
def test_numpy_scalar_inputs_preserve_weighted_prices(model, price):
    """foptions_exchange.R with a weighted spot larger than the uint8 range."""
    spot = np.array(100, dtype=np.uint8)
    option = model(spot, 100, 0.5, 0.05, 0.01, 0.02, 0.2, 0.3, 0.5, Q1=np.uint8(3))
    assert option.call() == pytest.approx(price, abs=1e-10)
    spot[...] = 0
    assert option.call() == pytest.approx(price, abs=1e-10)
    assert "S1 = 100" in option.summary(printer=False)
