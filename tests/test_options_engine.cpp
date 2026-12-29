// Self-contained tests: no framework needed. Exits non-zero if any check fails.
#include "options_engine.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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

std::string describe(const EuropeanOption& option, const BlackScholesModel& model,
                     const Market& market) {
    return std::string(option.isCall() ? "call" : "put") + " K=" + std::to_string(option.strike) +
           " sigma=" + std::to_string(model.volatility) + " T=" + std::to_string(option.expiry) +
           " q=" + std::to_string(market.dividendYield);
}

// One year at the money, used by most tests.
const EuropeanOption CALL{100.0, 1.0, OptionType::Call};
const EuropeanOption PUT{100.0, 1.0, OptionType::Put};
const Market MARKET{100.0, 0.05};
const Market DIVIDEND_MARKET{100.0, 0.05, 0.03}; // 3% dividend yield
const BlackScholesModel MODEL{0.20};

void testBlackScholesReferencePrices() {
    BlackScholesEngine bs;
    checkNear(bs.price(CALL, MARKET, MODEL).premium, 10.450584, 1e-6, "reference call");
    checkNear(bs.price(PUT, MARKET, MODEL).premium, 5.573526, 1e-6, "reference put");
    // Computed separately by integrating the payoff over the final price.
    checkNear(bs.price(CALL, DIVIDEND_MARKET, MODEL).premium, 8.652529, 1e-6, "dividend call");
    checkNear(bs.price(PUT, DIVIDEND_MARKET, MODEL).premium, 6.730918, 1e-6, "dividend put");
}

void testPutCallParity() {
    BlackScholesEngine bs;
    for (const Market& market : {MARKET, DIVIDEND_MARKET}) {
        for (double k : {60.0, 90.0, 100.0, 110.0, 160.0}) {
            const EuropeanOption call = CALL.withStrike(k);
            const EuropeanOption put = PUT.withStrike(k);
            checkNear(bs.price(call, market, MODEL).premium - bs.price(put, market, MODEL).premium,
                      market.spot * std::exp(-market.dividendYield * call.expiry) -
                          k * std::exp(-market.rate * call.expiry),
                      1e-10, "parity " + describe(call, MODEL, market));
        }
    }
}

void testDividends() {
    BlackScholesEngine bs;
    MonteCarloEngine mc(10000);

    // More dividends: a call loses value and a put gains value.
    check(bs.price(CALL, DIVIDEND_MARKET, MODEL).premium < bs.price(CALL, MARKET, MODEL).premium,
          "dividends lower a call");
    check(bs.price(PUT, DIVIDEND_MARKET, MODEL).premium > bs.price(PUT, MARKET, MODEL).premium,
          "dividends raise a put");

    // When the yield equals the interest rate, the stock has no expected drift,
    // so a call and a put struck at the spot price cost the same.
    const Market balanced{100.0, 0.05, 0.05};
    checkNear(bs.price(CALL, balanced, MODEL).premium, bs.price(PUT, balanced, MODEL).premium,
              1e-10, "call equals put when yield equals rate");

    // Paying a yield is the same as starting from a lower price without one.
    const Market lowerSpot{100.0 * std::exp(-0.03), 0.05};
    for (const EuropeanOption& option : {CALL, PUT}) {
        checkNear(bs.price(option, DIVIDEND_MARKET, MODEL).premium,
                  bs.price(option, lowerSpot, MODEL).premium, 1e-10, "Black-Scholes lower spot");
        checkNear(mc.price(option, DIVIDEND_MARKET, MODEL).premium,
                  mc.price(option, lowerSpot, MODEL).premium, 1e-9, "Monte Carlo lower spot");
    }
}

// Every Greek must match a central difference of the price itself.
void testGreeksMatchFiniteDifferences() {
    BlackScholesEngine bs;
    for (const Market& market : {MARKET, DIVIDEND_MARKET})
        for (const EuropeanOption& base : {CALL, PUT}) {
            for (double k : {80.0, 100.0, 120.0}) {
                const EuropeanOption option = base.withStrike(k);
                const Greeks g = bs.price(option, market, MODEL);
                const std::string name = describe(option, MODEL, market);

                // Price and delta with each input moved by a small step.
                auto at = [&](double dSpot, double dRate, double dVol, double dExpiry) {
                    EuropeanOption o = option;
                    o.expiry += dExpiry;
                    return bs.price(o, {market.spot + dSpot, market.rate + dRate, market.dividendYield},
                                    {MODEL.volatility + dVol});
                };
                const double dS = 0.01, h = 1e-4;

                checkNear(g.delta, (at(dS, 0, 0, 0).premium - at(-dS, 0, 0, 0).premium) / (2 * dS),
                          1e-6, "delta " + name);
                checkNear(g.gamma, (at(dS, 0, 0, 0).delta - at(-dS, 0, 0, 0).delta) / (2 * dS),
                          1e-6, "gamma " + name);
                checkNear(g.rho, (at(0, h, 0, 0).premium - at(0, -h, 0, 0).premium) / (2 * h),
                          1e-4, "rho " + name);
                checkNear(g.vega, (at(0, 0, h, 0).premium - at(0, 0, -h, 0).premium) / (2 * h),
                          1e-4, "vega " + name);
                checkNear(g.theta, -(at(0, 0, 0, h).premium - at(0, 0, 0, -h).premium) / (2 * h),
                          1e-4, "theta " + name);
            }
        }
}

// The seed is fixed, but the C++ standard does not fix how normal numbers are
// made from it, so Mac and Linux can give different prices for the same seed.
// Tests therefore compare with exact prices and error bars, never saved digits.
void testMonteCarloMatchesBlackScholes() {
    MonteCarloEngine mc(100000);
    BlackScholesEngine bs;
    for (const Market& market : {MARKET, DIVIDEND_MARKET})
        for (const EuropeanOption& base : {CALL, PUT}) {
            for (double k : {80.0, 100.0, 120.0}) {
                const EuropeanOption option = base.withStrike(k);
                const Greeks g = mc.price(option, market, MODEL);
                checkNear(g.premium, bs.price(option, market, MODEL).premium, 5.0 * g.standard_error,
                          "Monte Carlo " + describe(option, MODEL, market));
            }
        }
}

void testMonteCarloIsRepeatable() {
    const Greeks a = MonteCarloEngine(10000, 7).price(CALL, MARKET, MODEL);
    const Greeks b = MonteCarloEngine(10000, 7).price(CALL, MARKET, MODEL);
    const Greeks c = MonteCarloEngine(10000, 8).price(CALL, MARKET, MODEL);
    check(a.premium == b.premium && a.delta == b.delta && a.vega == b.vega,
          "same seed gives identical results");
    check(a.premium != c.premium, "different seeds give different results");
}

// Buying strikes K-1 and K+1 and selling two at K can never lose money, so it
// must never have a negative price.
void testMonteCarloChainHasNoFalseArbitrage() {
    for (const EuropeanOption& option : {CALL, PUT}) {
        for (MonteCarloEngine::Seed seed = 1; seed <= 10; ++seed) {
            MonteCarloEngine mc(10000, seed);
            auto chain = OptionChainGenerator(mc).generate(option, MARKET, MODEL, 10, 1.0);
            for (std::size_t i = 1; i + 1 < chain.size(); ++i) {
                double butterfly = chain[i - 1].greeks.premium - 2.0 * chain[i].greeks.premium +
                                   chain[i + 1].greeks.premium;
                check(butterfly >= -1e-9,
                      "no arbitrage, seed " + std::to_string(seed) + " " +
                          describe(option.withStrike(chain[i].strike), MODEL, MARKET));
            }
        }
    }
}

void testMonteCarloErrorBar() {
    // Four times the paths should halve the error.
    const double few = MonteCarloEngine(25000).price(CALL, MARKET, MODEL).standard_error;
    const double many = MonteCarloEngine(100000).price(CALL, MARKET, MODEL).standard_error;
    checkNear(few / many, 2.0, 0.1, "error shrinks as 1/sqrt(N)");

    // A 95% range should contain the exact price in about 190 of 200 runs. The
    // limits are wide enough that a correct error bar will not fail by chance.
    const double exact = BlackScholesEngine().price(CALL, MARKET, MODEL).premium;
    int inside = 0;
    for (MonteCarloEngine::Seed seed = 1; seed <= 200; ++seed) {
        const Greeks g = MonteCarloEngine(5000, seed).price(CALL, MARKET, MODEL);
        if (std::fabs(g.premium - exact) < 1.96 * g.standard_error) ++inside;
    }
    check(inside >= 175 && inside <= 199,
          "95% range holds the exact price in " + std::to_string(inside) + " of 200 runs");

    check(std::isnan(BlackScholesEngine().price(CALL, MARKET, MODEL).standard_error),
          "exact price has no error bar");

    bool threw = false;
    try {
        MonteCarloEngine tooFew(1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "rejects fewer than 2 simulations");
}

// A European option read from the last point of a path. It shows that a new
// contract plugs in without changing the engine.
class EuropeanOnPath : public PathContract {
public:
    EuropeanOnPath(const EuropeanOption& option, int steps) : option_(option), steps_(steps) {}
    double expiry() const override { return option_.expiry; }
    int steps() const override { return steps_; }
    double payoff(const std::vector<double>& path) const override {
        return option_.payoff(path.back());
    }

private:
    EuropeanOption option_;
    int steps_;
};

// The average of log prices is normally distributed, so the geometric Asian
// option has an exact price. Dates are equally spaced and end at expiry.
double exactGeometricAsian(const EuropeanOption& option, const Market& market,
                           const BlackScholesModel& model, int dates) {
    const double n = dates, T = option.expiry, sigma = model.volatility;
    const double mean = std::log(market.spot) +
                        (market.rate - market.dividendYield - 0.5 * sigma * sigma) * T *
                            (n + 1.0) / (2.0 * n);
    const double sd = sigma * std::sqrt(T * (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * n));
    const double d2 = (mean - std::log(option.strike)) / sd;
    const double d1 = d2 + sd;
    const double sign = option.isCall() ? 1.0 : -1.0;
    return std::exp(-market.rate * T) * sign *
           (std::exp(mean + 0.5 * sd * sd) * MathUtils::normCDF(sign * d1) -
            option.strike * MathUtils::normCDF(sign * d2));
}

void testAsianPayoff() {
    const std::vector<double> path{90.0, 95.0, 120.0};
    checkNear(AsianOption(100.0, 1.0, OptionType::Call, 3).payoff(path), 305.0 / 3.0 - 100.0, 1e-12,
              "Asian call payoff");
    checkNear(AsianOption(100.0, 1.0, OptionType::Put, 3).payoff(path), 0.0, 1e-12,
              "Asian put payoff");
    checkNear(AsianOption(100.0, 1.0, OptionType::Call, 3, AverageType::Geometric).payoff(path),
              std::cbrt(90.0 * 95.0 * 120.0) - 100.0, 1e-9, "geometric Asian call payoff");
    checkNear(EuropeanOnPath(CALL, 3).payoff(path), 20.0, 1e-12, "European payoff on a path");
}

void testPathMonteCarloMatchesExactPrices() {
    PathMonteCarlo mc(100000);
    BlackScholesEngine bs;
    for (const Market& market : {MARKET, DIVIDEND_MARKET}) {
        for (const EuropeanOption& base : {CALL, PUT}) {
            for (double k : {90.0, 100.0, 110.0}) {
                const EuropeanOption option = base.withStrike(k);
                const std::string name = describe(option, MODEL, market);

                const Estimate european = mc.price(EuropeanOnPath(option, 12), market, MODEL);
                checkNear(european.mean, bs.price(option, market, MODEL).premium,
                          5.0 * european.standardError, "European from paths " + name);

                const AsianOption asian(k, option.expiry, option.type, 12, AverageType::Geometric);
                const Estimate geometric = mc.price(asian, market, MODEL);
                checkNear(geometric.mean, exactGeometricAsian(option, market, MODEL, 12),
                          5.0 * geometric.standardError, "geometric Asian " + name);
            }
        }
    }
}

void testAsianOptionProperties() {
    PathMonteCarlo mc(20000);

    // With one date the average is the final price, so it is a European option.
    const Estimate oneDate = mc.price(AsianOption(100.0, 1.0, OptionType::Call, 1), MARKET, MODEL);
    checkNear(oneDate.mean, MonteCarloEngine(20000).price(CALL, MARKET, MODEL).premium, 1e-9,
              "one averaging date equals European");

    // Averaging reduces the spread of outcomes, and so the price.
    const Estimate monthly = mc.price(AsianOption(100.0, 1.0, OptionType::Call, 12), MARKET, MODEL);
    check(monthly.mean < oneDate.mean, "Asian call is cheaper than European");

    // An arithmetic average is never below the geometric one, on any path.
    const Estimate geometric = mc.price(
        AsianOption(100.0, 1.0, OptionType::Call, 12, AverageType::Geometric), MARKET, MODEL);
    check(monthly.mean >= geometric.mean, "arithmetic call is worth at least the geometric one");

    // Without volatility there is one path, so the price is known exactly.
    double average = 0.0;
    for (int i = 1; i <= 12; ++i) average += 100.0 * std::exp(0.05 * i / 12.0) / 12.0;
    const Estimate certain =
        mc.price(AsianOption(100.0, 1.0, OptionType::Call, 12), MARKET, {0.0});
    checkNear(certain.mean, std::exp(-0.05) * (average - 100.0), 1e-9, "zero volatility price");
    checkNear(certain.standardError, 0.0, 1e-6, "zero volatility has no error");

    // Every strike sees the same paths, so there is no false arbitrage.
    for (double k = 91.0; k < 110.0; k += 1.0) {
        auto price = [&](double strike) {
            return mc.price(AsianOption(strike, 1.0, OptionType::Call, 12), MARKET, MODEL).mean;
        };
        check(price(k - 1.0) - 2.0 * price(k) + price(k + 1.0) >= -1e-9,
              "Asian chain has no arbitrage at K=" + std::to_string(k));
    }
}

void testPathMonteCarloRejectsBadInput() {
    auto rejects = [](const AsianOption& option, const Market& market,
                      const BlackScholesModel& model, const std::string& what) {
        bool threw = false;
        try {
            PathMonteCarlo(100).price(option, market, model);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "rejects " + what);
    };
    const AsianOption asian(100.0, 1.0, OptionType::Call, 12);
    rejects(AsianOption(100.0, 1.0, OptionType::Call, 0), MARKET, MODEL, "no averaging dates");
    rejects(AsianOption(100.0, 0.0, OptionType::Call, 12), MARKET, MODEL, "expired Asian option");
    rejects(asian, {-100.0, 0.05}, MODEL, "negative spot in paths");
    rejects(asian, MARKET, {-0.2}, "negative volatility in paths");
}

// Each sample is rho times the last plus fresh noise, so the autocorrelation
// time is known exactly: rho + rho^2 + ... = rho / (1 - rho).
void testAutocorrelationTime() {
    std::mt19937 generator(1);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (double rho : {0.0, 0.5, 0.9}) {
        CorrelatedSampleStatistics correlated;
        SampleStatistics independent;
        double x = 0.0;
        for (int i = 0; i < 200000; ++i) {
            x = rho * x + std::sqrt(1.0 - rho * rho) * normal(generator);
            correlated.add(x);
            independent.add(x);
        }
        const CorrelatedEstimate estimate = correlated.estimate();
        const double tau = rho / (1.0 - rho);
        const std::string name = " at rho=" + std::to_string(rho);
        checkNear(estimate.autocorrelationTime, tau, 0.05 + 0.1 * tau, "autocorrelation time" + name);
        checkNear(estimate.standardError / independent.estimate().standardError,
                  std::sqrt(1.0 + 2.0 * tau), 0.05 + 0.05 * tau, "error bar inflation" + name);
    }

    CorrelatedSampleStatistics constant;
    for (int i = 0; i < 10; ++i) constant.add(0.1); // 0.1 is not exact in binary
    checkNear(constant.estimate().mean, 0.1, 1e-12, "mean of identical samples");
    check(constant.estimate().standardError == 0.0,
          "identical samples have no error");

    CorrelatedSampleStatistics trend; // memory longer than the whole run
    for (int i = 0; i < 100; ++i) trend.add(i);
    check(std::isnan(trend.estimate().standardError), "too short a run gives no error bar");
}

MetropolisSettings chainSettings(int sweeps, MetropolisPathSampler::Seed seed) {
    MetropolisSettings settings;
    settings.sweeps = sweeps;
    settings.burnIn = 1000;
    settings.seed = seed;
    return settings;
}

// price(contract, market) runs the Markov chain under test.
template <typename Price>
void checkChainMatchesExactPrices(const std::string& method, Price price) {
    BlackScholesEngine bs;
    const int dates = 4; // short paths, because Metropolis is slow on long ones
    for (const Market& market : {MARKET, DIVIDEND_MARKET}) {
        for (const EuropeanOption& option : {CALL, PUT}) {
            const std::string name = describe(option, MODEL, market);

            const CorrelatedEstimate european =
                price(EuropeanOnPath(option, dates), market);
            checkNear(european.mean, bs.price(option, market, MODEL).premium,
                      5.0 * european.standardError, method + " European " + name);
            check(european.standardError < 0.5, method + " error bar is useful " + name);

            const AsianOption geometric(option.strike, option.expiry, option.type, dates,
                                        AverageType::Geometric);
            const CorrelatedEstimate asian = price(geometric, market);
            checkNear(asian.mean, exactGeometricAsian(option, market, MODEL, dates),
                      5.0 * asian.standardError, method + " geometric Asian " + name);
        }
    }

    // The ordinary Asian option has no exact price, so compare the two samplers.
    const AsianOption asian(100.0, 1.0, OptionType::Call, dates);
    const CorrelatedEstimate chain = price(asian, MARKET);
    const Estimate direct = PathMonteCarlo(100000).price(asian, MARKET, MODEL);
    checkNear(chain.mean, direct.mean, 5.0 * std::hypot(chain.standardError, direct.standardError),
              method + " and direct sampling agree");
}

void testMetropolisMatchesExactPrices() {
    const MetropolisMonteCarlo metropolis(chainSettings(100000, 1));
    checkChainMatchesExactPrices("Metropolis",
                                 [&](const PathContract& contract, const Market& market) {
                                     return metropolis.price(contract, market, MODEL).price;
                                 });
}

void testHeatBathMatchesExactPrices() {
    const HeatBathMonteCarlo heatBath(chainSettings(100000, 1));
    checkChainMatchesExactPrices("Heat bath",
                                 [&](const PathContract& contract, const Market& market) {
                                     return heatBath.price(contract, market, MODEL);
                                 });
}

// The spread of the paths themselves, not only of a payoff: each step must have
// the right mean and variance, and steps must not influence each other.
void testHamiltonianMatchesExactPrices() {
    HamiltonianSettings settings;
    settings.sweeps = 100000;
    const HamiltonianMonteCarlo hamiltonian(settings);
    checkChainMatchesExactPrices("Hamiltonian",
                                 [&](const PathContract& contract, const Market& market) {
                                     return hamiltonian.price(contract, market, MODEL).price;
                                 });
}

template <typename Sampler>
void checkPathDistribution(const std::string& method, Sampler sampler) {
    for (int i = 0; i < 1000; ++i) sampler.next();
    const int n = 400000;
    double sum1 = 0.0, sum2 = 0.0, square1 = 0.0, square2 = 0.0, product = 0.0;
    for (int i = 0; i < n; ++i) {
        const std::vector<double>& path = sampler.next();
        const double first = std::log(path[0] / MARKET.spot);
        const double second = std::log(path[1] / path[0]);
        sum1 += first;
        sum2 += second;
        square1 += first * first;
        square2 += second * second;
        product += first * second;
    }
    const double mean1 = sum1 / n, mean2 = sum2 / n;
    checkNear(mean1, 0.015, 0.003, method + " first step mean");
    checkNear(mean2, 0.015, 0.003, method + " second step mean");
    checkNear(square1 / n - mean1 * mean1, 0.02, 0.0008, method + " first step variance");
    checkNear(square2 / n - mean2 * mean2, 0.02, 0.0008, method + " second step variance");
    checkNear(product / n - mean1 * mean2, 0.0, 0.0008, method + " steps are independent");
}

void testChainPathDistributions() {
    checkPathDistribution("Metropolis", MetropolisPathSampler(MARKET, MODEL, 1.0, 2, 2.5, 3));
    checkPathDistribution("Heat bath", HeatBathPathSampler(MARKET, MODEL, 1.0, 2, 3));
    checkPathDistribution("Hamiltonian",
                          HamiltonianPathSampler(MARKET, MODEL, 1.0, 2, 0.5, 2.0, 3));
}

// The corrected 95% range should hold the exact price in most runs. The range
// for independent samples is far too narrow, which is why the correction exists.
void testMetropolisErrorBarIsHonest() {
    const double exact = BlackScholesEngine().price(CALL, MARKET, MODEL).premium;
    int corrected = 0, uncorrected = 0;
    for (MetropolisPathSampler::Seed seed = 1; seed <= 100; ++seed) {
        const CorrelatedEstimate g = MetropolisMonteCarlo(chainSettings(10000, seed))
                                         .price(EuropeanOnPath(CALL, 4), MARKET, MODEL)
                                         .price;
        const double naive = g.standardError / std::sqrt(1.0 + 2.0 * g.autocorrelationTime);
        if (std::fabs(g.mean - exact) < 1.96 * g.standardError) ++corrected;
        if (std::fabs(g.mean - exact) < 1.96 * naive) ++uncorrected;
    }
    check(corrected >= 80, "corrected range holds the exact price in " +
                               std::to_string(corrected) + " of 100 runs");
    check(uncorrected <= 60, "uncorrected range holds the exact price in " +
                                 std::to_string(uncorrected) + " of 100 runs");
}

void testMetropolisSettings() {
    const AsianOption asian(100.0, 1.0, OptionType::Call, 4);
    auto run = [&](double moveSize, MetropolisPathSampler::Seed seed) {
        MetropolisSettings settings = chainSettings(20000, seed);
        settings.moveSize = moveSize;
        return MetropolisMonteCarlo(settings).price(asian, MARKET, MODEL);
    };
    check(run(2.5, 7).price.mean == run(2.5, 7).price.mean, "Metropolis repeats with the same seed");
    check(run(2.5, 7).price.mean != run(2.5, 8).price.mean, "Metropolis differs with another seed");
    check(run(0.2, 7).acceptanceRate > 0.9, "tiny moves are nearly always accepted");
    check(run(20.0, 7).acceptanceRate < 0.1, "huge moves are nearly always rejected");

    auto rejects = [&](int sweeps, double moveSize, double volatility, const std::string& what) {
        bool threw = false;
        try {
            MetropolisSettings settings = chainSettings(sweeps, 1);
            settings.moveSize = moveSize;
            MetropolisMonteCarlo(settings).price(asian, MARKET, {volatility});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Metropolis rejects " + what);
    };
    rejects(1, 2.5, 0.2, "a single sweep");
    rejects(100, 0.0, 0.2, "a zero move size");
    rejects(100, 2.5, 0.0, "zero volatility");
}

// The reason to use heat bath: it forgets where it was in far fewer sweeps.
void testHeatBathForgetsFaster() {
    const AsianOption asian(100.0, 1.0, OptionType::Call, 12);
    const ChainSettings settings; // the defaults, as in main.cpp
    const CorrelatedEstimate heatBath = HeatBathMonteCarlo(settings).price(asian, MARKET, MODEL);
    const CorrelatedEstimate metropolis = MetropolisMonteCarlo().price(asian, MARKET, MODEL).price;
    check(heatBath.autocorrelationTime < 0.6 * metropolis.autocorrelationTime,
          "heat bath memory is " + std::to_string(heatBath.autocorrelationTime) +
              " sweeps, Metropolis " + std::to_string(metropolis.autocorrelationTime));
}

void testHeatBathSettings() {
    const AsianOption asian(100.0, 1.0, OptionType::Call, 4);
    auto run = [&](std::mt19937::result_type seed) {
        return HeatBathMonteCarlo(chainSettings(1000, seed)).price(asian, MARKET, MODEL).mean;
    };
    check(run(7) == run(7), "heat bath repeats with the same seed");
    check(run(7) != run(8), "heat bath differs with another seed");

    // Without volatility there is only one path, so the answer has no error.
    const CorrelatedEstimate certain =
        HeatBathMonteCarlo(chainSettings(100, 1)).price(asian, MARKET, {0.0});
    const Estimate direct = PathMonteCarlo(100).price(asian, MARKET, {0.0});
    checkNear(certain.mean, direct.mean, 1e-9, "heat bath at zero volatility");
    checkNear(certain.standardError, 0.0, 1e-9, "heat bath at zero volatility has no error");

    bool threw = false;
    try {
        HeatBathMonteCarlo(chainSettings(1, 1)).price(asian, MARKET, MODEL);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "heat bath rejects a single sweep");
}

SpringChain randomChain(int beads, std::mt19937& generator) {
    std::normal_distribution<double> normal(0.0, 1.0);
    SpringChain chain(beads);
    for (int i = 1; i <= beads; ++i) {
        chain.position[i] = chain.position[i - 1] + normal(generator);
        chain.momentum[i] = normal(generator);
    }
    return chain;
}

// Detailed balance needs motion that can be undone: flip the momenta, run for
// the same time, and the chain must be back where it began.
void testLeapfrogIsReversible() {
    std::mt19937 generator(5);
    const SpringChain start = randomChain(12, generator);
    SpringChain chain = start;
    chain.leapfrog(0.5, 40);
    check(std::fabs(chain.position[12] - start.position[12]) > 0.01, "leapfrog moves the chain");
    for (double& momentum : chain.momentum) momentum = -momentum;
    chain.leapfrog(0.5, 40);
    for (int i = 0; i <= 12; ++i) {
        checkNear(chain.position[i], start.position[i], 1e-9, "leapfrog returns to its start");
        checkNear(chain.momentum[i], -start.momentum[i], 1e-9, "leapfrog reverses its momenta");
    }
}

// Leapfrog is a second-order method: half the time step, a quarter of the error.
void testLeapfrogEnergyError() {
    auto energyError = [](double timeStep, int count) {
        std::mt19937 generator(6);
        double sum = 0.0;
        const int runs = 200;
        for (int run = 0; run < runs; ++run) {
            SpringChain chain = randomChain(12, generator);
            const double before = chain.energy();
            chain.leapfrog(timeStep, count);
            const double error = chain.energy() - before;
            sum += error * error;
        }
        return std::sqrt(sum / runs);
    };
    const double coarse = energyError(0.2, 50);
    const double fine = energyError(0.1, 100);
    check(coarse < 0.3, "energy error is small: " + std::to_string(coarse));
    checkNear(coarse / fine, 4.0, 0.6, "energy error falls with the square of the time step");
}

// The point of moving the whole path: hardly any memory, even on longer paths.
void testHamiltonianForgetsFast() {
    HamiltonianSettings settings;
    settings.sweeps = 50000;
    for (int dates : {12, 24}) {
        const AsianOption asian(100.0, 1.0, OptionType::Call, dates);
        const ChainResult result = HamiltonianMonteCarlo(settings).price(asian, MARKET, MODEL);
        const std::string name = " with " + std::to_string(dates) + " dates";
        check(result.price.autocorrelationTime < 2.0,
              "Hamiltonian memory is " + std::to_string(result.price.autocorrelationTime) + name);
        check(result.acceptanceRate > 0.6 && result.acceptanceRate < 1.0,
              "Hamiltonian acceptance is " + std::to_string(result.acceptanceRate) + name);
    }
}

void testHamiltonianSettings() {
    const AsianOption asian(100.0, 1.0, OptionType::Call, 4);
    auto run = [&](HamiltonianPathSampler::Seed seed, double timeStep, double timePerDate,
                   double volatility) {
        HamiltonianSettings settings;
        settings.sweeps = 1000;
        settings.burnIn = 100;
        settings.seed = seed;
        settings.timeStep = timeStep;
        settings.timePerDate = timePerDate;
        return HamiltonianMonteCarlo(settings).price(asian, MARKET, {volatility}).price;
    };
    check(run(7, 0.5, 1.0, 0.2).mean == run(7, 0.5, 1.0, 0.2).mean,
          "Hamiltonian repeats with the same seed");
    check(run(7, 0.5, 1.0, 0.2).mean != run(8, 0.5, 1.0, 0.2).mean,
          "Hamiltonian differs with another seed");

    const Estimate direct = PathMonteCarlo(100).price(asian, MARKET, {0.0});
    checkNear(run(7, 0.5, 1.0, 0.0).mean, direct.mean, 1e-9, "Hamiltonian at zero volatility");

    auto rejects = [&](double timeStep, double timePerDate, const std::string& what) {
        bool threw = false;
        try {
            run(7, timeStep, timePerDate, 0.2);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "Hamiltonian rejects " + what);
    };
    rejects(0.0, 1.0, "a zero time step");
    rejects(1.0, 1.0, "an unstable time step");
    rejects(0.5, 0.0, "a zero running time");
}

// Price at a known volatility, then ask the solver to recover it.
void testImpliedVolatilityRoundTrip() {
    BlackScholesEngine bs;
    ImpliedVolatilitySolver solver;
    int solved = 0;

    for (const Market& market : {MARKET, DIVIDEND_MARKET})
        for (OptionType type : {OptionType::Call, OptionType::Put})
            for (double k : {50.0, 60.0, 75.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 125.0, 150.0, 200.0})
                for (double sigma : {0.05, 0.10, 0.20, 0.40, 0.80, 1.50, 3.00})
                    for (double t : {2.0 / 365.0, 7.0 / 365.0, 30.0 / 365.0, 0.25, 1.0, 2.0}) {
                        const EuropeanOption option{k, t, type};
                        const BlackScholesModel model{sigma};
                        const std::string name = describe(option, model, market);
                        const bool isCall = option.isCall();
                        const double price = bs.price(option, market, model).premium;
                        const double df = std::exp(-market.rate * t);
                        const double stock = market.spot * std::exp(-market.dividendYield * t);
                        const double floor = std::max(isCall ? stock - k * df : k * df - stock, 0.0);
                        const double ceiling = isCall ? stock : k * df;

                        auto [iv, converged] = solver.solve(price, option, market);

                        if (price <= floor + 1e-8 || price >= ceiling - 1e-8) {
                            // No time value left: the price says nothing about volatility.
                            check(!converged && std::isnan(iv), "no time value " + name);
                        } else {
                            ++solved;
                            check(converged, "converged " + name);
                            checkNear(iv, sigma, 1e-5, "implied vol " + name);
                        }
                    }
    check(solved > 1400, "round trip covers enough solvable cases: " + std::to_string(solved));
}

void testImpliedVolatilityRejectsBadInput() {
    ImpliedVolatilitySolver solver;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto rejects = [&](double price, const EuropeanOption& option, const Market& market,
                       const std::string& what) {
        auto [iv, converged] = solver.solve(price, option, market);
        check(!converged && std::isnan(iv), "rejects " + what);
    };

    rejects(1.0, CALL, MARKET, "price below intrinsic value");
    rejects(100.0, CALL, MARKET, "price at or above spot");
    rejects(-1.0, CALL, MARKET, "negative price");
    rejects(nan, CALL, MARKET, "NaN price");
    rejects(99.5, CALL, MARKET, "volatility above MAX_VOL");
    rejects(10.0, {100.0, 0.0, OptionType::Call}, MARKET, "expired option");
    rejects(10.0, CALL, {-100.0, 0.05}, "negative spot");
    rejects(10.0, CALL.withStrike(0.0), MARKET, "zero strike");
}

void testOptionChain() {
    BlackScholesEngine bs;
    auto chain = OptionChainGenerator(bs).generate(CALL, MARKET, MODEL, 5, 1.0);
    check(chain.size() == 11, "chain has 11 strikes");
    for (std::size_t i = 1; i < chain.size(); ++i) {
        check(chain[i].greeks.premium < chain[i - 1].greeks.premium, "call prices fall as strike rises");
    }
    check(OptionChainGenerator(bs).generate(CALL.withStrike(2.0), MARKET, MODEL, 5, 1.0).size() == 7,
          "chain skips non-positive strikes");
}

} // namespace

int main() {
    testBlackScholesReferencePrices();
    testPutCallParity();
    testDividends();
    testGreeksMatchFiniteDifferences();
    testMonteCarloMatchesBlackScholes();
    testMonteCarloIsRepeatable();
    testMonteCarloChainHasNoFalseArbitrage();
    testMonteCarloErrorBar();
    testAsianPayoff();
    testPathMonteCarloMatchesExactPrices();
    testAsianOptionProperties();
    testPathMonteCarloRejectsBadInput();
    testAutocorrelationTime();
    testMetropolisMatchesExactPrices();
    testHeatBathMatchesExactPrices();
    testHamiltonianMatchesExactPrices();
    testChainPathDistributions();
    testMetropolisErrorBarIsHonest();
    testMetropolisSettings();
    testHeatBathForgetsFaster();
    testHeatBathSettings();
    testLeapfrogIsReversible();
    testLeapfrogEnergyError();
    testHamiltonianForgetsFast();
    testHamiltonianSettings();
    testImpliedVolatilityRoundTrip();
    testImpliedVolatilityRejectsBadInput();
    testOptionChain();

    std::cout << checks - failures << " of " << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
