library(fOptions)

# Run from the project root with Rmetrics fOptions 3042.86.
invisible(capture.output(source("pytest/foptions_trinomial_tests.R")))
h <- 1e-5
vega <- function(price, vol, direction = 1) {
    (price(vol + h * direction) - price(vol - h * direction)) / (2 * h)
}

for (style in c("a", "e")) {
    for (side in c("p", "c")) {
        flag <- paste0(side, style)
        for (model in list(CRRBinomialTreeOption, JRBinomialTreeOption, TIANBinomialTreeOption)) {
            price <- function(v) model(flag, 100, 110, 0.5, 0.1, 0.1, v, 30)@price
            print(c(flag, format(vega(price, 0.27), digits = 12)))
        }
        price <- function(v) TrinomialTreeOption(style, side, 100, 110, 0.5, 0.1, 0.1, v, 30)
        invisible(capture.output(value <- vega(price, 0.27)))
        print(c(flag, format(value, digits = 12)))
    }
}

for (strike in c(80, 95)) {
    for (side in c("p", "c")) {
        price <- function(v, FT = 95) MiltersenSchwartzOption(
            side, exp(-0.05 / 4), FT, strike, 0.25, 0.5, v[1], v[2], v[3],
            0.805, 0.0805, 0.1243, 1.045, 0.2
        )@price
        vol <- c(0.266, 0.249, 0.0096)
        print(apply(diag(3), 1, function(d) vega(price, vol, d)), digits = 12)
        gamma <- (price(vol, 95.01) - 2 * price(vol) + price(vol, 94.99)) / 0.01^2
        print(gamma, digits = 12)
    }
}
