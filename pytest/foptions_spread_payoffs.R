library(fOptions)

# Haug, The Complete Guide to Option Pricing Formulas, 2nd ed., section 7.5.
# Enumerate all 4^4 paths without merging nodes. Each payoff gives the signed
# exercise values of the call and put before the zero floor.
payoffs <- list(
    spread = function(x, y) c(x - y - 5, 5 + y - x),
    maximum = function(x, y) c(max(x, y) - 105, 105 - max(x, y)),
    minimum = function(x, y) c(min(x, y) - 100, 100 - min(x, y)),
    dual = function(x, y) c(max(x - 101, y - 103), max(101 - x, 103 - y)),
    reverse = function(x, y) c(max(x - 101, 103 - y), max(101 - x, y - 103)),
    portfolio = function(x, y) c(x + y - 205, 205 - x - y),
    # Haug gives one direction. The library's put exchanges the legs in reverse.
    exchange = function(x, y) c(y - x, x - y),
    relative = function(x, y) c(x / y - 1.05, 1.05 - x / y),
    product = function(x, y) c(x * y - 10500, 10500 - x * y)
)

spot <- c(84, 125) * c(1.25, 0.8)
vol <- c(0.25, 0.2)
carry <- c(0.01, 0.04)
rho <- -0.35
rate <- 0.08
expiry <- 0.5
steps <- 4
dt <- expiry / steps
shocks <- rbind(c(-1, -1, 1, 1), c(-1, 1, -1, 1))
moves <- t(chol(matrix(c(1, rho, rho, 1), 2))) %*% shocks
factors <- exp((carry - vol^2 / 2) * dt + vol * sqrt(dt) * moves)

value <- function(levels, remaining) {
    exercise <- t(vapply(payoffs, function(f) pmax(0, f(levels[1], levels[2])), numeric(2)))
    both <- cbind(exercise, exercise)
    if (remaining == 0) return(both)
    branches <- lapply(1:4, function(i) value(levels * factors[, i], remaining - 1))
    prices <- exp(-rate * dt) * Reduce("+", branches) / 4
    prices[, 3:4] <- pmax(prices[, 3:4], exercise)
    prices
}

prices <- value(spot, steps)
colnames(prices) <- c("euro_call", "euro_put", "american_call", "american_put")
print(prices, digits = 14)

# For the continuous European limit, log(X/Y) = log(X) - log(Y).
covariance <- rho * prod(vol)
ratio_vol <- sqrt(sum(vol^2) - 2 * covariance)
ratio_carry <- carry[1] - carry[2] + vol[2]^2 - covariance
for (side in c("c", "p")) {
    price <- GBSOption(side, spot[1] / spot[2], 1.05, expiry, rate, ratio_carry, ratio_vol)
    print(price@price, digits = 14)
}
