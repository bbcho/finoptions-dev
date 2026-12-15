library(fExoticOptions)

# Rmetrics fExoticOptions 3042.80 with fOptions 3042.86.
# Haug (2nd ed.), Tables 5-3 and 5-4, ordered by sigma2, maturity and correlation.
for (model in list(EuropeanExchangeOption, AmericanExchangeOption)) {
    for (sigma2 in c(0.15, 0.20, 0.25)) {
        for (t in c(0.1, 0.5)) {
            print(sapply(c(-0.5, 0, 0.5), function(rho) {
                model(22, 20, 1, 1, t, 0.1, 0.04, 0.06, 0.2, sigma2, rho)@price
            }), digits = 13)
        }
    }
}

# Reverse all asset-specific inputs for the put. R exposes one exchange direction.
market <- c(S1=84, S2=125, Q1=1.25, Q2=0.8, Time=0.5, r=0.08,
            b1=0.01, b2=0.04, sigma1=0.25, sigma2=0.20, rho=-0.35)
for (model in list(EuropeanExchangeOption, AmericanExchangeOption)) {
    for (side in c("call", "put")) {
        price <- function(p) {
            if (side == "put") {
                p[c("S1", "S2", "Q1", "Q2", "b1", "b2", "sigma1", "sigma2")] <-
                    p[c("S2", "S1", "Q2", "Q1", "b2", "b1", "sigma2", "sigma1")]
            }
            do.call(model, as.list(p))@price
        }
        sensitivity <- function(key, h, order = 1) {
            bump <- market * 0
            bump[key] <- h
            up <- price(market + bump)
            down <- price(market - bump)
            if (order == 2) return((up + down - 2 * price(market)) / h^2)
            (up - down) / (2 * h)
        }
        print(c(price = price(market),
                delta1 = sensitivity("S1", 0.001), delta2 = sensitivity("S2", 0.001),
                gamma1 = sensitivity("S1", 0.01, 2), gamma2 = sensitivity("S2", 0.01, 2),
                vega1 = sensitivity("sigma1", 1e-5), vega2 = sensitivity("sigma2", 1e-5),
                theta = -sensitivity("Time", 1/252), rho = sensitivity("r", 1e-5)),
              digits = 13)
    }
}

# Weighted price 300 exceeds the range of an unsigned byte.
for (model in list(EuropeanExchangeOption, AmericanExchangeOption)) {
    print(model(100, 100, 3, 1, 0.5, 0.05, 0.01, 0.02, 0.2, 0.3, 0.5)@price, digits = 15)
}
