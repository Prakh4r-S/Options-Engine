// Self-contained tests: no framework needed. Exits non-zero if any check fails.
#include "options_engine.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::cout << "FAIL: " << what << "\n";
    }
}

void checkNear(double actual, double expected, double tolerance, const std::string& what) {
    check(std::fabs(actual - expected) <= tolerance, // false for NaN
          what + ": got " + std::to_string(actual) + ", expected " + std::to_string(expected));
}

std::string describe(const OptionParams& p) {
    return std::string(p.isCall ? "call" : "put") + " K=" + std::to_string(p.K) +
           " sigma=" + std::to_string(p.sigma) + " T=" + std::to_string(p.T);
}

const OptionParams ATM{100.0, 100.0, 0.05, 0.20, 1.0, true};

void testBlackScholesReferencePrices() {
    BlackScholesEngine bs;
    OptionParams put = ATM;
    put.isCall = false;
    checkNear(bs.price(ATM).premium, 10.450584, 1e-6, "reference call");
    checkNear(bs.price(put).premium, 5.573526, 1e-6, "reference put");
}

void testPutCallParity() {
    BlackScholesEngine bs;
    for (double k : {60.0, 90.0, 100.0, 110.0, 160.0}) {
        OptionParams call = ATM.withStrike(k);
        OptionParams put = call;
        put.isCall = false;
        checkNear(bs.price(call).premium - bs.price(put).premium,
                  call.S0 - k * std::exp(-call.r * call.T), 1e-10, "parity " + describe(call));
    }
}

// Every Greek must match a central difference of the price itself.
void testGreeksMatchFiniteDifferences() {
    BlackScholesEngine bs;
    for (bool isCall : {true, false}) {
        for (double k : {80.0, 100.0, 120.0}) {
            OptionParams p = ATM.withStrike(k);
            p.isCall = isCall;
            const Greeks g = bs.price(p);

            auto slope = [&](double OptionParams::*field, double h) {
                OptionParams up = p, down = p;
                up.*field += h;
                down.*field -= h;
                return (bs.price(up).premium - bs.price(down).premium) / (2 * h);
            };
            OptionParams up = p, down = p;
            up.S0 += 0.01;
            down.S0 -= 0.01;
            double gamma = (bs.price(up).delta - bs.price(down).delta) / 0.02;

            checkNear(g.delta, slope(&OptionParams::S0, 0.01), 1e-6, "delta " + describe(p));
            checkNear(g.gamma, gamma, 1e-6, "gamma " + describe(p));
            checkNear(g.vega, slope(&OptionParams::sigma, 1e-4), 1e-4, "vega " + describe(p));
            checkNear(g.rho, slope(&OptionParams::r, 1e-4), 1e-4, "rho " + describe(p));
            checkNear(g.theta, -slope(&OptionParams::T, 1e-4), 1e-4, "theta " + describe(p));
        }
    }
}

// The engine is randomly seeded. The standard error here is about 0.05, so 0.3
// is roughly six standard errors and will not fail by chance.
void testMonteCarloMatchesBlackScholes() {
    checkNear(MonteCarloEngine(100000).price(ATM).premium,
              BlackScholesEngine().price(ATM).premium, 0.3, "Monte Carlo call");
}

// Price at a known volatility, then ask the solver to recover it.
void testImpliedVolatilityRoundTrip() {
    BlackScholesEngine bs;
    ImpliedVolatilitySolver solver;
    int solved = 0;

    for (bool isCall : {true, false})
        for (double k : {50.0, 60.0, 75.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 125.0, 150.0, 200.0})
            for (double sigma : {0.05, 0.10, 0.20, 0.40, 0.80, 1.50, 3.00})
                for (double t : {2.0 / 365.0, 7.0 / 365.0, 30.0 / 365.0, 0.25, 1.0, 2.0}) {
                    OptionParams p{100.0, k, 0.05, sigma, t, isCall};
                    const double price = bs.price(p).premium;
                    const double df = std::exp(-p.r * t);
                    const double floor = std::max(isCall ? 100.0 - k * df : k * df - 100.0, 0.0);
                    const double ceiling = isCall ? 100.0 : k * df;

                    p.sigma = 0.0; // the solver must not depend on the true value
                    auto [iv, converged] = solver.solve(price, p);
                    p.sigma = sigma;

                    if (price <= floor + 1e-8 || price >= ceiling - 1e-8) {
                        // No time value left: the price says nothing about volatility.
                        check(!converged && std::isnan(iv), "no time value " + describe(p));
                    } else {
                        ++solved;
                        check(converged, "converged " + describe(p));
                        checkNear(iv, sigma, 1e-5, "implied vol " + describe(p));
                    }
                }
    check(solved > 700, "round trip covers enough solvable cases: " + std::to_string(solved));
}

void testImpliedVolatilityRejectsBadInput() {
    ImpliedVolatilitySolver solver;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto rejects = [&](double price, OptionParams p, const std::string& what) {
        auto [iv, converged] = solver.solve(price, p);
        check(!converged && std::isnan(iv), "rejects " + what);
    };

    rejects(1.0, ATM, "price below intrinsic value");
    rejects(100.0, ATM, "price at or above spot");
    rejects(-1.0, ATM, "negative price");
    rejects(nan, ATM, "NaN price");
    rejects(99.5, ATM, "volatility above MAX_VOL");

    OptionParams p = ATM;
    p.T = 0.0;
    rejects(10.0, p, "expired option");
    p = ATM;
    p.S0 = -100.0;
    rejects(10.0, p, "negative spot");
    rejects(10.0, ATM.withStrike(0.0), "zero strike");
}

void testOptionChain() {
    BlackScholesEngine bs;
    auto chain = OptionChainGenerator(bs).generate(ATM, 5, 1.0);
    check(chain.size() == 11, "chain has 11 strikes");
    for (std::size_t i = 1; i < chain.size(); ++i) {
        check(chain[i].greeks.premium < chain[i - 1].greeks.premium, "call prices fall as strike rises");
    }
    check(OptionChainGenerator(bs).generate(ATM.withStrike(2.0), 5, 1.0).size() == 7,
          "chain skips non-positive strikes");
}

} // namespace

int main() {
    testBlackScholesReferencePrices();
    testPutCallParity();
    testGreeksMatchFiniteDifferences();
    testMonteCarloMatchesBlackScholes();
    testImpliedVolatilityRoundTrip();
    testImpliedVolatilityRejectsBadInput();
    testOptionChain();

    std::cout << checks - failures << " of " << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
