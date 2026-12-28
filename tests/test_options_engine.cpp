// Self-contained tests: no framework needed. Exits non-zero if any check fails.
#include "options_engine.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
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

// The seed is fixed, but the C++ standard does not fix how normal numbers are
// made from it, so Mac and Linux can give different prices for the same seed.
// Tests therefore compare with exact prices and error bars, never saved digits.
void testMonteCarloMatchesBlackScholes() {
    MonteCarloEngine mc(100000);
    BlackScholesEngine bs;
    for (bool isCall : {true, false}) {
        for (double k : {80.0, 100.0, 120.0}) {
            OptionParams p = ATM.withStrike(k);
            p.isCall = isCall;
            const Greeks g = mc.price(p);
            checkNear(g.premium, bs.price(p).premium, 5.0 * g.standard_error,
                      "Monte Carlo " + describe(p));
        }
    }
}

void testMonteCarloIsRepeatable() {
    const Greeks a = MonteCarloEngine(10000, 7).price(ATM);
    const Greeks b = MonteCarloEngine(10000, 7).price(ATM);
    const Greeks c = MonteCarloEngine(10000, 8).price(ATM);
    check(a.premium == b.premium && a.delta == b.delta && a.vega == b.vega,
          "same seed gives identical results");
    check(a.premium != c.premium, "different seeds give different results");
}

// Buying strikes K-1 and K+1 and selling two at K can never lose money, so it
// must never have a negative price.
void testMonteCarloChainHasNoFalseArbitrage() {
    for (bool isCall : {true, false}) {
        for (MonteCarloEngine::Seed seed = 1; seed <= 10; ++seed) {
            MonteCarloEngine mc(10000, seed);
            OptionParams p = ATM;
            p.isCall = isCall;
            auto chain = OptionChainGenerator(mc).generate(p, 10, 1.0);
            for (std::size_t i = 1; i + 1 < chain.size(); ++i) {
                double butterfly = chain[i - 1].greeks.premium - 2.0 * chain[i].greeks.premium +
                                   chain[i + 1].greeks.premium;
                check(butterfly >= -1e-9, "no arbitrage, seed " + std::to_string(seed) + " " +
                                              describe(p.withStrike(chain[i].strike)));
            }
        }
    }
}

void testMonteCarloErrorBar() {
    // Four times the paths should halve the error.
    const double few = MonteCarloEngine(25000).price(ATM).standard_error;
    const double many = MonteCarloEngine(100000).price(ATM).standard_error;
    checkNear(few / many, 2.0, 0.1, "error shrinks as 1/sqrt(N)");

    // A 95% range should contain the exact price in about 190 of 200 runs. The
    // limits are wide enough that a correct error bar will not fail by chance.
    const double exact = BlackScholesEngine().price(ATM).premium;
    int inside = 0;
    for (MonteCarloEngine::Seed seed = 1; seed <= 200; ++seed) {
        const Greeks g = MonteCarloEngine(5000, seed).price(ATM);
        if (std::fabs(g.premium - exact) < 1.96 * g.standard_error) ++inside;
    }
    check(inside >= 175 && inside <= 199,
          "95% range holds the exact price in " + std::to_string(inside) + " of 200 runs");

    check(std::isnan(BlackScholesEngine().price(ATM).standard_error),
          "exact price has no error bar");

    bool threw = false;
    try {
        MonteCarloEngine tooFew(1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "rejects fewer than 2 simulations");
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
    testMonteCarloIsRepeatable();
    testMonteCarloChainHasNoFalseArbitrage();
    testMonteCarloErrorBar();
    testImpliedVolatilityRoundTrip();
    testImpliedVolatilityRejectsBadInput();
    testOptionChain();

    std::cout << checks - failures << " of " << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
