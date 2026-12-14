import os
import sys

import numpy as np

import pytest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../src/")

from finoptions.spread_options import BionomialSpreadAllTypes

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
    "sigma2": 0.2,
    "rho": -0.35,
}


@pytest.mark.parametrize(
    "payoff, strike, call, put",
    [
        (1, 5, 35, 0),
        (2, 105, 15, 0),
        (3, 100, 0, 20),
        (4, 101, 19, 23),
        (5, 101, 23, 0),
        (6, 205, 0, 5),
        (7, None, 0, 40),
        (8, 1.05, 0.45, 0),
        (9, 10500, 0, 900),
    ],
)
def test_constant_assets_pay_intrinsic_value(payoff, strike, call, put):
    """Haug (2nd ed.), section 7.5, evaluated by hand at weighted levels 120 and 80."""
    option = BionomialSpreadAllTypes(
        S1=96,
        S2=100,
        Q1=1.25,
        Q2=0.8,
        K=strike,
        K2=103,
        option=payoff,
        t=1,
        n=1,
        r=0,
        b1=0,
        b2=0,
        sigma1=0,
        sigma2=0,
        rho=0,
    )

    assert option.call() == pytest.approx(call, abs=1e-12)
    assert option.put() == pytest.approx(put, abs=1e-12)


@pytest.mark.parametrize(
    "payoff, strike, european, american",
    [
        (1, 5, (9.852071488364, 11.288735270826), (9.985945232452, 11.288942572565)),
        (2, 105, (10.892423122999, 1.449988876078), (10.907171715888, 3.172823946844)),
        (3, 100, (1.657818839532, 8.656351007036), (2.018103354882, 8.824249327878)),
        (4, 101, (13.427695830653, 10.213202949346), (13.453976378290, 10.425175396877)),
        (5, 101, (12.103786128075, 8.237959543897), (12.163572143370, 8.256668170911)),
        (6, 205, (8.573507864428, 6.129605785011), (8.573507864428, 6.366139047608)),
        (7, None, (8.938815098444, 12.306098511743), (8.938815098444, 12.531408889125)),
        (8, 1.05, (0.114161484034, 0.100256503862), (0.114179105097, 0.102115940858)),
        (9, 10500, (810.900790238363, 645.748596035849), (810.900790238363, 666.105877444751)),
    ],
)
def test_tree_prices_match_all_four_step_paths(payoff, strike, european, american):
    """Independent R path enumeration in foptions_spread_payoffs.R, Haug section 7.5."""
    for style, expected in (("european", european), ("american", american)):
        option = BionomialSpreadAllTypes(
            **MARKET, option=payoff, K=strike, K2=103, n=4, otype=style
        )
        prices = option.call(), option.put()
        np.testing.assert_allclose(prices, expected, rtol=1e-10, err_msg=style)


@pytest.mark.parametrize("style", ["european", "american"])
def test_relative_performance_is_invariant_to_common_scaling(style):
    """The weighted ratio in Haug section 7.5 is unchanged at every node."""
    scaled = {**MARKET, "S1": 2 * MARKET["S1"], "S2": 2 * MARKET["S2"]}
    original = BionomialSpreadAllTypes(**MARKET, option=8, K=1.05, n=4, otype=style)
    doubled = BionomialSpreadAllTypes(**scaled, option=8, K=1.05, n=4, otype=style)

    assert doubled.call() == pytest.approx(original.call(), rel=1e-12)
    assert doubled.put() == pytest.approx(original.put(), rel=1e-12)


def test_european_ratio_approaches_the_lognormal_price():
    """Rmetrics fOptions GBSOption in foptions_spread_payoffs.R, allowing for tree error."""
    option = BionomialSpreadAllTypes(**MARKET, option=8, K=1.05, n=80, otype="european")

    assert option.call() == pytest.approx(0.11308247192829, abs=1e-4)
    assert option.put() == pytest.approx(0.099115269942362, abs=1e-4)


@pytest.mark.parametrize("field", ["S2", "Q2"])
def test_relative_performance_requires_a_nonzero_denominator(field):
    params = {**MARKET, field: 0}
    with pytest.raises(ValueError, match="Q2.*S2"):
        BionomialSpreadAllTypes(**params, option=8, K=1.05)


@pytest.mark.parametrize("call, sign", [(True, 1), (False, -1)])
def test_relative_performance_greeks_keep_the_denominator_away_from_zero(call, sign):
    """Differentiate the in-the-money payoff in Haug section 7.5 at S2 = 1."""
    option = BionomialSpreadAllTypes(
        S1=1.2,
        S2=1,
        K=1.2 - sign * 0.2,
        option=8,
        t=1,
        n=1,
        r=0,
        b1=0,
        b2=0,
        sigma1=0,
        sigma2=0,
        rho=0,
    )

    assert option.delta(call=call)["S2"] == pytest.approx(-sign * 1.2, rel=1e-8)
    assert option.gamma(call=call)["S2"] == pytest.approx(sign * 2.4, rel=1e-7)
