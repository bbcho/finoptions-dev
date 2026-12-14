import sys
import os
import pytest


sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/../src/")

import finoptions as fo


def test_RollGeskeWhaleyOption():
    opt = fo.basic_american_options.RollGeskeWhaleyOption(
        S=80, K=82, t=1 / 3, td=1 / 4, r=0.06, D=4, sigma=0.30
    )

    assert (
        round(opt.call(), 5) == 4.38603
    ), "RollGeskeWhaleyOption call price does not match fOptions. RollGeskeWhaleyOption(S=80, K=82, t=1/3, td=1/4, r=0.06, D=4, sigma=0.30) should equal 4.38603"


def test_BAWAmericanApproxOption():
    opt = fo.basic_american_options.BAWAmericanApproxOption(
        S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25
    )

    assert (
        round(opt.call(), 5) == 12.44166
    ), "BAWAmericanApproxOption call price does not match fOptions. BAWAmericanApproxOption(S = 100, K = 90, t = 0.5, r = 0.10, b = 0, sigma = 0.25).call() should equal 12.44166"

    assert (
        round(opt.put(), 5) == 2.74361
    ), "BAWAmericanApproxOption put price does not match fOptions. BAWAmericanApproxOption(S = 100, K = 90, t = 0.5, r = 0.10, b = 0, sigma = 0.25).put() should equal 2.74361"


def test_BSAmericanApproxOption():

    opt = fo.basic_american_options.BSAmericanApproxOption(
        S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25
    )

    assert (
        round(opt.call()["OptionPrice"], 5) == 12.39889
    ), "BSAmericanApproxOption call price does not match fOptions. BSAmericanApproxOption(S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25).call()['OptionPrice'] should equal 12.39889"

    assert (
        round(opt.call()["TriggerPrice"], 5) == 115.27226
    ), "BSAmericanApproxOption call trigger price does not match fOptions. BSAmericanApproxOption(S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25).call()['TriggerPrice'] should equal 115.27226"

    assert (
        round(opt.put()["OptionPrice"], 6) == 2.714363
    ), "BSAmericanApproxOption put price does not match fOptions. BSAmericanApproxOption(S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25).call()['OptionPrice'] should equal 2.714363"

    assert (
        round(opt.put()["TriggerPrice"], 5) == 128.08029
    ), "BSAmericanApproxOption put trigger price does not match fOptions. BSAmericanApproxOption(S=100, K=90, t=0.5, r=0.10, b=0, sigma=0.25).call()['TriggerPrice'] should equal 128.08029"


@pytest.mark.parametrize(
    "model, spot, gamma, vega",
    [
        (fo.basic_american_options.BAWAmericanApproxOption, 85, 0.047562261667, 10.5590226481),
        (fo.basic_american_options.BAWAmericanApproxOption, 100, 0.023332834598, 36.9549155671),
        (fo.basic_american_options.BAWAmericanApproxOption, 115, 0.010659534784, 26.6245171144),
        (fo.basic_american_options.BSAmericanApproxOption, 85, 0.041591034314, 10.8601435203),
        (fo.basic_american_options.BSAmericanApproxOption, 100, 0.024371527232, 36.3273991583),
        (fo.basic_american_options.BSAmericanApproxOption, 115, 0.010787386344, 25.9312857817),
    ],
)
def test_american_put_greeks_match_put_price_differences(model, spot, gamma, vega):
    """Central differences of R fOptions prices from foptions_american_greeks.R."""
    option = model(S=spot, K=100, t=1, r=0.06, b=0.06, sigma=0.2)

    greeks = option.greeks(call=False)

    assert greeks["gamma"] == pytest.approx(gamma, rel=1e-6)
    assert greeks["vega"] == pytest.approx(vega, rel=1e-8)
    assert option.gamma(call=False) == greeks["gamma"]
    assert option.vega(call=False) == greeks["vega"]


@pytest.mark.parametrize(
    "model",
    [
        fo.basic_american_options.BAWAmericanApproxOption,
        fo.basic_american_options.BSAmericanApproxOption,
    ],
)
def test_american_greeks_default_to_call_price_differences(model):
    """Both calls reduce to GBS at b = r. See foptions_american_greeks.R."""
    option = model(S=85, K=100, t=1, r=0.06, b=0.06, sigma=0.2)

    greeks = option.greeks()

    assert greeks["gamma"] == pytest.approx(0.021550716376, rel=1e-6)
    assert greeks["vega"] == pytest.approx(31.1048403423, rel=1e-8)
    assert option.gamma() == option.gamma(call=True) == greeks["gamma"]
    assert option.vega() == option.vega(call=True) == greeks["vega"]
