library(fExoticOptions)

# fExoticOptions 3042.80 with fOptions 3042.86. Haug (1997), chapters 2.3,
# 2.4, 2.7.1 and 2.12.2. R's RatchetOption takes the end dates first.
options(digits = 15)
levy <- list(S=100, SA=100, X=105, Time=0.75, time=0.5, r=0.1, b=0.05, sigma=0.15)
ratchet <- list(S=60, alpha=1.1, time1=c(1, 0.75), Time2=c(0.75, 0.5),
                r=0.08, b=0.04, sigma=0.3)
time_switch <- list(S=100, X=110, Time=1, r=0.06, b=0.06, sigma=0.26, A=5, m=0, dt=1/365)
holder <- list(S=100, X1=100, X2=105, time1=0.5, Time2=0.75, r=0.08, b=0.08,
               sigma=0.25, A=1)

# Keep the original package prices as independent compatibility checks.
for (side in c("c", "p")) {
    price <- function(f, x) do.call(f, c(list(side), x))@price
    print(c(levy=price(LevyAsianApproxOption, levy), strip=price(RatchetOption, ratchet),
            switch=price(TimeSwitchOption, time_switch),
            decision=price(HolderExtendibleOption, holder)))
}

# The polynomial CND has a jump at zero. Differentiate local copies with
# R's smooth normal CDF so a bump across zero does not introduce spurious gamma.
local({
    CND <- pnorm
    for (name in c("GBSOption", "ForwardStartOption", "RatchetOption", "LevyAsianApproxOption",
                   "TimeSwitchOption", "HolderExtendibleOption")) {
        f <- get(name)
        environment(f) <- environment()
        assign(name, f)
    }

    # The archived R function returns the decision at time1. For today's price,
    # integrate this decision under the lognormal density, splitting at the strike.
    holderPV <- function(TypeFlag, S, X1, X2, time1, Time2, r, b, sigma, A) {
        reward <- function(spot) {
            HolderExtendibleOption(TypeFlag, spot, X1, X2, time1, Time2, r, b, sigma, A)@price
        }
        density <- function(x) dlnorm(x, log(S) + (b - sigma^2/2)*time1, sigma*sqrt(time1))
        value <- function(x) vapply(x, reward, numeric(1)) * density(x)
        exp(-r*time1) * (integrate(value, 0, X1, rel.tol=1e-9)$value +
                         integrate(value, X1, Inf, rel.tol=1e-9)$value)
    }

    for (side in c("c", "p")) {
        report <- function(model, inputs) {
            price <- function(x) {
                result <- do.call(model, c(list(TypeFlag=side), x))
                if (is.numeric(result)) result else result@price
            }
            bump <- function(key, h) {
                x <- inputs
                x[[key]] <- x[[key]] + h
                price(x)
            }
            slope <- function(key, h) (bump(key, h) - bump(key, -h)) / (2*h)
            print(c(price=price(inputs), delta=slope("S", 0.001),
                    gamma=(bump("S", 0.01) + bump("S", -0.01) - 2*price(inputs))/0.01^2,
                    vega=slope("sigma", 1e-4), rho=slope("r", 1e-4)))
        }
        report(LevyAsianApproxOption, levy)
        report(RatchetOption, ratchet)
        report(TimeSwitchOption, time_switch)
        report(holderPV, holder)
        print(c(decision=do.call(HolderExtendibleOption, c(list(side), holder))@price))

        # Flat spot until min(one trading day, half the next observation interval).
        h <- 1/252
        asian <- function(dt) LevyAsianApproxOption(side, 100, 100, 105, 0.75, 0.5-dt,
                                                    0.10, 0.05, 0.15)@price
        strip <- function(dt) RatchetOption(side, 60, 1.1, c(1, 0.75)-dt, c(0.75, 0.5)-dt,
                                            0.08, 0.04, 0.30)@price
        extended <- function(dt) holderPV(side, 100, 100, 105, 0.5-dt, 0.75-dt, 0.08, 0.08, 0.25, 1)
        accrual <- function(dt) {
            times <- (1:365)/365 - dt
            z <- (log(100/110) + (0.06 - 0.26^2/2)*times)/(0.26*sqrt(times))
            5/365 * exp(-0.06*(1-dt)) * sum(CND(if (side == "c") z else -z))
        }
        roll <- function(f, step) (f(step) - f(0)) / step
        print(c(asian=roll(asian, h), strip=roll(strip, h), accrual=roll(accrual, 0.5/365),
                extended=roll(extended, h)))
    }
})
