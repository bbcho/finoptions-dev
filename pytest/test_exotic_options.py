"""References from pytest/foptions_exotics.R, Rmetrics 3042.80 and Haug (2nd ed.)."""

import os
import sys
from math import exp, expm1, log, pi, sqrt

import numpy as np
from scipy.special import ndtr

import pytest

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../src/")

import finoptions as fo
from finoptions.exotic_options import (
    HolderExtendibleOption,
    LevyAsianApproxOption,
    RatchetOption,
    TimeSwitchOption,
)


@pytest.mark.parametrize(
    "option, call, put",
    [
        (
            LevyAsianApproxOption(100, 105, 0.5, 0.75, 0.1, 0.05, 0.15, 100),
            (
                0.35649211284,
                0.11111773084,
                0.026741948922,
                6.7399470835,
                -0.17824605878,
                -3.4406913982,
            ),
            (
                4.3133007951,
                -0.53102860323,
                0.026741948531,
                6.7399470835,
                -2.1566504012,
                0.15416881992,
            ),
        ),
        (
            RatchetOption(60, 1.1, [0.75, 0.5], [1, 0.75], 0.08, 0.04, 0.3),
            (3.2131918743, 0.053553197906, 0, 20.461224735, -2.8095346657, 0.12853787612),
            (13.532338513, 0.22553897522, 0, 20.461224735, -11.832338574, 0.54133650261),
        ),
        (
            TimeSwitchOption(100, 110, 1, 0.06, 0.06, 0.26, 5, 1 / 365),
            (
                1.375037333,
                0.090895306059,
                0.0038937985591,
                1.7945989943,
                -1.3750373353,
                -1.7788332543,
            ),
            (
                3.3337853349,
                -0.090895306062,
                -0.003893798608,
                -1.7945989943,
                -3.3337853405,
                2.0613742255,
            ),
        ),
        (
            HolderExtendibleOption(100, 100, 105, 0.5, 0.75, 0.08, 0.08, 0.25, 1),
            (
                9.4232992637,
                0.61935083781,
                0.020374533953,
                30.997794877,
                -4.9695863937,
                -10.580215233,
            ),
            (
                7.2042184187,
                -0.42444343776,
                0.018767320409,
                33.676600344,
                -5.5911811023,
                -1.8996905571,
            ),
        ),
    ],
)
def test_prices_and_shared_greeks_match_r_without_mutating_inputs(option, call, put):
    """R central differences and flat-spot calendar rolls from foptions_exotics.R.

    The R script uses local copies with pnorm for smooth derivatives.
    Allow for different finite-difference steps. Ratchet gamma is exactly zero.
    """
    params = option.get_params()
    for side, expected in [(True, call), (False, put)]:
        price, delta, gamma, vega, rho, theta = expected
        actual = option.call() if side else option.put()
        assert actual == pytest.approx(price, rel=1e-9)
        greeks = option.greeks(call=side)
        assert greeks["delta"] == pytest.approx(delta, rel=1e-7)
        assert greeks["gamma"] == pytest.approx(gamma, rel=1e-6, abs=1e-9)
        assert greeks["vega"] == pytest.approx(vega, rel=1e-6)
        assert greeks["rho"] == pytest.approx(rho, rel=1e-6)
        assert greeks["theta"] == pytest.approx(theta, rel=1e-6)
        assert greeks["lambda"] == pytest.approx(delta * params["S"] / price, rel=1e-7)
    assert option.get_params() == params
    assert "Option Price" in option.summary(printer=False)
    assert type(option)(**params).put() == pytest.approx(put[0], rel=1e-9)


@pytest.mark.parametrize(
    "sigma, K, expected",
    [
        (0.15, 95, [7.0544, 5.6731, 5.0806]),
        (0.15, 100, [3.7845, 1.9964, 0.6722]),
        (0.15, 105, [1.6729, 0.3565, 0.0004]),
        (0.35, 95, [10.1213, 6.9705, 5.1411]),
        (0.35, 100, [7.5038, 4.0687, 1.4222]),
        (0.35, 105, [5.4071, 2.1359, 0.1552]),
    ],
)
def test_asian_calls_match_haug_table_4_25(sigma, K, expected):
    """Allow half a unit in the fourth decimal place of the printed table."""
    prices = [
        LevyAsianApproxOption(100, K, t, 0.75, 0.1, 0.05, sigma, 100).call()
        for t in (0.75, 0.5, 0.25)
    ]
    np.testing.assert_allclose(prices, expected, atol=5e-5, rtol=0)


def test_asian_at_zero_carry_uses_the_limiting_second_moment():
    """Levy (1992), continuous average at inception with b=0 and S=K."""
    option = LevyAsianApproxOption(100, 100, 1, 1, 0.05, 0, 0.3, 0)
    v = 0.3**2
    log_vol = sqrt(log(2 * (expm1(v) - v) / v**2))
    expected = 100 * exp(-0.05) * (2 * ndtr(log_vol / 2) - 1)
    assert option.call() == pytest.approx(expected, abs=1e-11)
    assert option.put() == pytest.approx(expected, abs=1e-11)


def test_realized_average_can_guarantee_exercise():
    """Half the averaging period at 220 already contributes 110 to the average."""
    option = LevyAsianApproxOption(100, 100, 0.5, 1, 0.05, 0, 0.3, 220)
    assert option.call() == pytest.approx(60 * exp(-0.025), rel=1e-12)
    assert option.put() == 0
    assert np.isnan(option.lamb(call=False))


def test_ratchet_fixes_strikes_at_each_start_and_discounts_to_each_payment():
    """Haug (4.21), two unequal tenors including a spot reset."""
    starts = [0, 0.25]
    option = RatchetOption(90, 1.1, starts, [0.25, 1], 0.07, 0.03, 0.25)
    starts[0] = 5
    assert option.get_params()["starts"] == (0, 0.25)
    # GBSOption uses the R polynomial CDF on each leg.
    first = fo.GBSOption(90, 99, 0.25, 0.07, 0.03, 0.25)
    second = fo.GBSOption(90, 99, 0.75, 0.07, 0.03, 0.25)
    assert option.call() == pytest.approx(first.call() + exp(-0.01) * second.call(), abs=3e-5)
    assert option.put() == pytest.approx(first.put() + exp(-0.01) * second.put(), abs=3e-5)


def test_switch_pays_for_past_hits_at_expiry_and_includes_the_final_observation():
    """Haug equations 4.24 and 4.25. At b=sigma²/2 each future hit has probability 1/2."""
    option = TimeSwitchOption(100, 100, 0.3, 0.04, 0.5**2 / 2, 0.5, 5, 0.1, m=2)
    expected = 5 * 0.1 * (2 + 3 / 2) * exp(-0.04 * 0.3)
    assert option.call() == pytest.approx(expected, rel=1e-12)
    assert option.put() == pytest.approx(expected, rel=1e-12)


def test_prices_agree_with_original_r_functions():
    """Unmodified fExoticOptions, allowing for the polynomial CDF error of each leg."""
    asian = LevyAsianApproxOption(100, 105, 0.5, 0.75, 0.1, 0.05, 0.15, 100)
    ratchet = RatchetOption(60, 1.1, [0.75, 0.5], [1, 0.75], 0.08, 0.04, 0.3)
    switch = TimeSwitchOption(100, 110, 1, 0.06, 0.06, 0.26, 5, 1 / 365)
    assert (asian.call(), asian.put()) == pytest.approx((0.356490515, 4.313299197), abs=2e-6)
    assert (ratchet.call(), ratchet.put()) == pytest.approx((3.213199853, 13.532346492), abs=1e-5)
    assert (switch.call(), switch.put()) == pytest.approx((1.375037413, 3.333785255), abs=1e-7)


def test_holder_decision_matches_r_at_first_expiry():
    """Rmetrics HolderExtendibleOption, allowing for R's approximate normal CDF."""
    option = HolderExtendibleOption(100, 100, 105, 0.5, 0.75, 0.08, 0.08, 0.25, 1)
    assert option.decision_value(100) == pytest.approx(2.72921598997, abs=1e-5)
    assert option.decision_value(100, call=False) == pytest.approx(5.65007668718, abs=1e-5)
    assert option.decision_value(60) == 0
    assert option.decision_value(150) == 50


@pytest.mark.parametrize("fee, expiry", [(0, 1), (200, 0.5)])
def test_free_or_prohibitive_extension_reduces_to_a_vanilla_option(fee, expiry):
    """At zero rates and carry, a free extension is always optimal for either side."""
    option = HolderExtendibleOption(100, 100, 100, 0.5, 1, 0, 0, 0.2, fee)
    expected = 100 * (2 * ndtr(0.1 * sqrt(expiry)) - 1)
    assert option.call() == pytest.approx(expected, abs=1e-10)
    assert option.put() == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "model, inputs, message",
    [
        (LevyAsianApproxOption, (100, 100, 1, 0.5, 0.01, 0, 0.2, 100), "averaging period"),
        (LevyAsianApproxOption, (100, 100, 1, 1, 0.01, 0, 0, 0), "sigma"),
        (RatchetOption, (100, 1, [], [], 0, 0, 0.2), "nonempty"),
        (RatchetOption, (100, 1, [0], [0.5, 1], 0, 0, 0.2), "equal length"),
        (RatchetOption, (100, 1, [1], [0.5], 0, 0, 0.2), "precede"),
        (TimeSwitchOption, (100, 100, 1, 0, 0, 0.2, 1, 0.3), "whole number"),
        (TimeSwitchOption, (100, 100, 1, 0, 0, 0.2, 1, 0.5, 1.5), "whole observations"),
        (HolderExtendibleOption, (100, 100, 110, 1, 1, 0, 0, 0.2, 1), "later"),
        (HolderExtendibleOption, (100, 100, 110, 1, 2, 0, 0, 0.2, -1), "A must be nonnegative"),
    ],
)
def test_invalid_contracts_fail_before_pricing(model, inputs, message):
    with pytest.raises(ValueError, match=message):
        model(*inputs)


def test_very_short_free_extension_still_captures_the_extra_time_value():
    """Haug section 4.14.1, always extend at zero rates with an unchanged strike."""
    option = HolderExtendibleOption(100, 100, 100, 1, 1.000001, 0, 0, 0.2, 0)
    expected = 100 * (2 * ndtr(0.1 * sqrt(1.000001)) - 1)
    assert option.call() == pytest.approx(expected, abs=1e-10)


def test_far_out_of_money_ratchet_does_not_pay_a_negative_amount():
    """Haug (4.21) degenerates to a single Black-Scholes call at the first reset."""
    option = RatchetOption(100, 4.9, [0], [1], 0, 0, 0.2)
    assert option.call() == pytest.approx(0, abs=1e-12)
    assert option.call() >= 0


def test_switch_gamma_is_smooth_at_zero_log_drift():
    """Differentiate Haug (4.24) twice at d2 = 0, allowing for the 1 bp spot step."""
    option = TimeSwitchOption(100, 100, 1, 0.05, 0.02, 0.2, 100, 1)
    gamma = -100 * exp(-0.05) / (sqrt(2 * pi) * 0.2 * 100**2)
    assert option.gamma() == pytest.approx(gamma, rel=1e-6)
    assert option.gamma(call=False) == pytest.approx(-gamma, rel=1e-6)


def test_asian_gamma_is_smooth_when_the_matched_d2_is_zero():
    """GBS gamma for the zero-carry Levy lognormal moment match."""
    v = 0.3**2
    log_vol = sqrt(log(2 * (expm1(v) - v) / v**2))
    strike = 100 * exp(-(log_vol**2) / 2)
    option = LevyAsianApproxOption(100, strike, 1, 1, 0, 0, 0.3, 0)
    gamma = exp(-(log_vol**2) / 2) / (sqrt(2 * pi) * 100 * log_vol)
    assert option.gamma() == pytest.approx(gamma, rel=1e-6)
    assert option.gamma(call=False) == pytest.approx(gamma, rel=1e-6)
