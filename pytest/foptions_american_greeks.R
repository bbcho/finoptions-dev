library(fOptions)

# Rmetrics fOptions 3042.86, central differences for issue #8.
american_greeks <- function(model, side, S, sigma = 0.2) {
    price <- function(s, vol) model(side, s, 100, 1, 0.06, 0.06, vol)@price
    h <- 0.01
    # Keep the historical call step. Puts near exercise need a smaller bump.
    dv <- if (side == "c") sigma / 10 else sigma / 2000
    gamma <- (price(S + h, sigma) - 2 * price(S, sigma) + price(S - h, sigma)) / h^2
    vega <- (price(S, sigma + dv) - price(S, sigma - dv)) / (2 * dv)
    c(gamma = gamma, vega = vega)
}

for (model in list(BAWAmericanApproxOption, BSAmericanApproxOption)) {
    for (side in c("p", "c")) {
        for (S in c(85, 100, 115)) {
            print(c(S = S, american_greeks(model, side, S)), digits = 12)
        }
    }
}
