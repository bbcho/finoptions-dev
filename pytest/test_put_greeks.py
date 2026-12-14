import os
import sys

import numdifftools as nd
import numpy as np

import pytest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../src/")

import finoptions as fo
from finoptions import binomial_tree_options as trees
from finoptions import spread_options as spreads


def test_fdm_uses_put_prices_for_both_derivatives():
    """BAW central differences at spot 100 in foptions_american_greeks.R."""
    option = fo.basic_american_options.BAWAmericanApproxOption(100, 100, 1, 0.06, 0.06, 0.2)
    calculator = fo.GreeksFDM(option)
    params = option.get_params()

    put = calculator.greeks(call=False)

    assert put["gamma"] == pytest.approx(0.023332834598, rel=1e-6)
    assert put["vega"] == pytest.approx(36.9549155671, rel=1e-7)
    assert calculator.gamma(call=False) == put["gamma"]
    assert calculator.vega(call=False) == put["vega"]
    assert option.get_params() == params


def put_gamma(model, params, key):
    """Use the same adaptive stencil on fresh puts since grid gamma depends on bump size."""

    def price(spot):
        return model(**{**params, key: spot}).put()

    return nd.Derivative(price, n=2)(params[key]).item()


@pytest.mark.parametrize(
    "model, style, put_vega, call_vega",
    [
        (trees.CRRBinomialTreeOption, "american", 23.3671424637, 27.4769978213),
        (trees.JRBinomialTreeOption, "american", 23.6649587081, 28.4245674348),
        (trees.TIANBinomialTreeOption, "american", 21.8411546054, 26.2805388817),
        (trees.TrinomialTreeOption, "american", 23.8646551147, 29.4739275786),
        (trees.CRRBinomialTreeOption, "european", 27.4769978211, 27.4769978213),
        (trees.JRBinomialTreeOption, "european", 28.4300322630, 28.4245674348),
        (trees.TIANBinomialTreeOption, "european", 26.2805388820, 26.2805388817),
        (trees.TrinomialTreeOption, "european", 29.4739275860, 29.4739275786),
    ],
)
def test_tree_greeks_follow_the_exercise_style_and_side(model, style, put_vega, call_vega):
    """R fOptions and its trinomial demo, differentiated in foptions_put_greeks.R."""
    params = {
        "S": 100,
        "K": 110,
        "t": 0.5,
        "r": 0.1,
        "b": 0.1,
        "sigma": 0.27,
        "type": style,
        "n": 30,
    }
    option = model(**params)

    put = option.greeks(call=False)
    call = option.greeks()

    assert put["gamma"] == pytest.approx(put_gamma(model, params, "S"), abs=1e-9)
    assert put["vega"] == pytest.approx(put_vega, rel=1e-7)
    assert call["vega"] == pytest.approx(call_vega, rel=1e-7)
    assert option.vega(call=False) == put["vega"]
    assert option.gamma(call=False) == put["gamma"]
    assert option.vega() == call["vega"]
    assert option.gamma() == call["gamma"]


def test_miltersen_schwartz_vega_preserves_factor_order_for_each_side():
    """R fOptions prices bumped in sigmaS, sigmaE, sigmaF order in foptions_put_greeks.R."""
    params = {
        "Pt": np.exp(-0.05 / 4),
        "FT": 95,
        "t": 0.25,
        "T": 0.5,
        "sigmaS": 0.266,
        "sigmaE": 0.249,
        "sigmaF": 0.0096,
        "rhoSE": 0.805,
        "rhoSF": 0.0805,
        "rhoEF": 0.1243,
        "KappaE": 1.045,
        "KappaF": 0.2,
    }

    option = fo.MiltersenSchwartzOption(K=np.array([80, 95]), **params)
    scalar = fo.MiltersenSchwartzOption(K=80, **params)

    put = option.greeks(call=False)
    call = option.greeks()

    expected_put = [
        [4.367600274, -0.895031475, 0.119360666],
        [18.215982215, -3.733117243, 0.513388264],
    ]
    expected_call = [
        [4.365371829, -0.893873986, 0.065538192],
        [18.213753769, -3.731959753, 0.459565790],
    ]
    np.testing.assert_allclose(put["vega"], expected_put, rtol=1e-7)
    np.testing.assert_allclose(call["vega"], expected_call, rtol=1e-7)
    np.testing.assert_allclose(scalar.vega(call=False), expected_put[0], rtol=1e-7)
    np.testing.assert_allclose(put["gamma"], [0.009467075079, 0.03943068561], rtol=1e-6)
    np.testing.assert_array_equal(option.vega(call=False), put["vega"])
    np.testing.assert_array_equal(option.vega(), call["vega"])
    np.testing.assert_array_equal(option.gamma(call=False), put["gamma"])
    np.testing.assert_array_equal(option.gamma(), call["gamma"])


SPREAD = {
    "S1": 98,
    "S2": 102,
    "r": 0.1,
    "b1": 0.06,
    "b2": -0.01,
    "sigma1": 0.25,
    "sigma2": 0.2,
    "rho": 0.35,
    "t": 0.5,
}


def spread_vega(model, params, price):
    def bumped(key, step):
        return price(model(**{**params, key: params[key] + step}))

    h = 1e-5
    return {k: (bumped(k, h) - bumped(k, -h)) / (2 * h) for k in ("sigma1", "sigma2")}


@pytest.mark.parametrize("style", ["american", "european"])
@pytest.mark.parametrize(
    "payoff, strike",
    [(1, 3), (2, 100), (3, 100), (4, 100), (5, 100), (6, 200), (7, 0), (8, 10000), (9, 10000)],
)
def test_spread_tree_put_greeks_follow_each_payoff(style, payoff, strike):
    """Compare with central differences of independently repriced puts on the same grid."""
    model = spreads.BionomialSpreadAllTypes
    params = dict(**SPREAD, K=strike, K2=102, n=5, otype=style, option=payoff)
    option = model(**params)

    put = option.greeks(call=False)

    assert put["vega"] == pytest.approx(spread_vega(model, params, model.put), abs=1e-6)
    assert option.vega(call=False) == put["vega"]
    assert option.gamma(call=False) == put["gamma"]
    expected = {key: put_gamma(model, params, key) for key in ("S1", "S2")}
    assert put["gamma"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "model, strike",
    [
        (spreads.BionomialSpreadOption, 3),
        (spreads.BionomialMaxOption, 100),
        (spreads.BionomialMinOption, 100),
        (spreads.SpreadApproxOption, 3),
    ],
)
def test_spread_models_default_to_call_and_support_puts(model, strike):
    """Reference each side to independently bumped option prices."""
    params = dict(**SPREAD, K=strike)
    option = model(**params)

    assert option.vega() == pytest.approx(spread_vega(model, params, model.call), abs=1e-6)
    assert option.vega(call=False) == pytest.approx(spread_vega(model, params, model.put), abs=1e-6)


def test_spread_put_vega_handles_a_zero_volatility_leg():
    """Bump the zero-volatility leg independently to check the limiting sensitivity."""
    model = spreads.SpreadApproxOption
    params = dict(SPREAD, K=3, sigma1=0)

    vega = model(**params).vega(call=False)

    assert vega == pytest.approx(spread_vega(model, params, model.put), abs=1e-6)
