#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
 

class MathUtils {
public:
    static double normCDF(double x) {
        return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
    }
 
    static double normPDF(double x) {
        static const double INV_SQRT_2PI = 0.3989422804014327;
        return INV_SQRT_2PI * std::exp(-0.5 * x * x);
    }
};
 

// ----------------------------------------------------------------------------
// The three inputs to a price, split by who decides them:
//   EuropeanOption    the contract, agreed in advance
//   Market            what we observe
//   BlackScholesModel what we assume
// ----------------------------------------------------------------------------
enum class OptionType { Call, Put };
 
struct EuropeanOption {
    double strike;
    double expiry; // years from now
    OptionType type;
 
    bool isCall() const { return type == OptionType::Call; }
 
    // What the holder receives if the option ends with the stock at finalPrice.
    double payoff(double finalPrice) const {
        return isCall() ? std::max(finalPrice - strike, 0.0)
                        : std::max(strike - finalPrice, 0.0);
    }
 
    EuropeanOption withStrike(double newStrike) const {
        EuropeanOption option = *this;
        option.strike = newStrike;
        return option;
    }
};
 
struct Market {
    double spot; // stock price today
    double rate; // risk-free interest rate per year
    // Dividends paid per year as a fraction of the stock price, treated as a
    // steady flow. Shareholders receive them; option holders do not.
    double dividendYield = 0.0;
};
 
struct BlackScholesModel {
    double volatility; // per square root of a year
};
 
struct Greeks {
    double premium            = std::nan("");
    double standard_error     = std::nan(""); // of premium; NaN when the price is exact
    double delta              = std::nan("");
    double gamma              = std::nan("");
    double theta              = std::nan("");
    double vega                = std::nan("");
    double rho                  = std::nan("");
    double intrinsic_value       = std::nan("");
    double implied_volatility     = std::nan("");
    int    dte                     = 0;
};
 

// ----------------------------------------------------------------------------
class PricingEngine {
public:
    virtual ~PricingEngine() = default;
    virtual Greeks price(const EuropeanOption& option, const Market& market,
                         const BlackScholesModel& model) const = 0;
    virtual std::string name() const = 0;
};
 

class BlackScholesEngine : public PricingEngine {
public:
    Greeks price(const EuropeanOption& option, const Market& market,
                 const BlackScholesModel& model) const override {
        // The usual names from the formula, so the maths below reads like the textbook.
        const double S = market.spot, r = market.rate, q = market.dividendYield;
        const double K = option.strike, T = option.expiry;
        const double sigma = model.volatility;
        // Today's stock price without the dividends paid before expiry, which
        // the option holder never receives.
        const double dividendFactor = std::exp(-q * T);
        const double Sq = S * dividendFactor;
 
        Greeks g;
        g.dte = static_cast<int>(std::round(T * 365.2425));
        g.intrinsic_value = option.payoff(S);
 
        // Guard against expired options or zero volatility (log(S0/K)/sigma blows up otherwise)
        if (T <= 1e-8 || sigma <= 1e-8) {
            double df = std::exp(-r * T);
            g.premium = option.isCall() ? std::max(Sq - K * df, 0.0)
                                  : std::max(K * df - Sq, 0.0);
            g.delta = option.isCall() ? (S > K ? 1.0 : 0.0) : (S < K ? -1.0 : 0.0);
            g.gamma = g.theta = g.vega = g.rho = 0.0;
            g.implied_volatility = sigma;
            return g;
        }
 
        double sqrtT = std::sqrt(T);
        double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
        double d2 = d1 - sigma * sqrtT;
 
        double Nd1 = MathUtils::normCDF(d1);
        double Nd2 = MathUtils::normCDF(d2);
        double nd1 = MathUtils::normPDF(d1);
 
        if (option.isCall()) {
            g.premium = Sq * Nd1 - K * std::exp(-r * T) * Nd2;
            g.delta   = dividendFactor * Nd1;
            g.theta   = (-(Sq * nd1 * sigma) / (2 * sqrtT))
                        - r * K * std::exp(-r * T) * Nd2 + q * Sq * Nd1;
            g.rho     = K * T * std::exp(-r * T) * Nd2;
        } else {
            double Nmd1 = MathUtils::normCDF(-d1);
            double Nmd2 = MathUtils::normCDF(-d2);
            g.premium = K * std::exp(-r * T) * Nmd2 - Sq * Nmd1;
            g.delta   = dividendFactor * (Nd1 - 1.0);
            g.theta   = (-(Sq * nd1 * sigma) / (2 * sqrtT))
                        + r * K * std::exp(-r * T) * Nmd2 - q * Sq * Nmd1;
            g.rho     = -K * T * std::exp(-r * T) * Nmd2;
        }
 
        g.gamma = dividendFactor * nd1 / (S * sigma * sqrtT);
        g.vega  = Sq * nd1 * sqrtT;
        g.implied_volatility = sigma; // IV of the model's own theoretical price is trivially sigma
 
        return g;
    }
 
    std::string name() const override { return "Black-Scholes (analytic)"; }
};
 

// ----------------------------------------------------------------------------
// MonteCarloEngine — averages the discounted payoff over random final prices.
// The random shocks depend only on the seed and the number of simulations, so:
//   - the same engine and inputs always give the same result, and
//   - every strike in a chain sees the same final prices. Each payoff is convex
//     in the strike, so the simulated chain is convex too: no false arbitrage.
// ----------------------------------------------------------------------------
class MonteCarloEngine : public PricingEngine {
public:
    using Seed = std::mt19937::result_type;
    static constexpr Seed DEFAULT_SEED = 42;
 
    explicit MonteCarloEngine(int numSimulations = 100000, Seed seed = DEFAULT_SEED)
        : numSimulations_(numSimulations), seed_(seed) {
        if (numSimulations < 2) {
            throw std::invalid_argument("MonteCarloEngine needs at least 2 simulations");
        }
    }
 
    Greeks price(const EuropeanOption& option, const Market& market,
                 const BlackScholesModel& model) const override {
        Greeks g;
        g.dte = static_cast<int>(std::round(option.expiry * 365.2425));
        g.intrinsic_value = option.payoff(market.spot);
 
        if (option.expiry <= 1e-8 || model.volatility <= 1e-8) {
            BlackScholesEngine bs;
            return bs.price(option, market, model);
        }
 
        std::vector<double> z(numSimulations_);
        {
            std::mt19937 generator(seed_);
            std::normal_distribution<double> dist(0.0, 1.0);
            for (auto& v : z) v = dist(generator);
        }
 
        const Estimate base = simulateWithShocks(option, market, model, z);
        g.premium = base.mean;
        g.standard_error = base.standardError;
 
        // Bump sizes chosen so results line up with the analytic Black-Scholes
        // convention: delta/gamma per $1 of spot, vega per 1.0 (100%) of vol,
        // rho per 1.0 (100%) of rate, theta per year.
        const double dS = std::max(market.spot * 0.01, 0.01);
        Market spotUp = market; spotUp.spot += dS;
        Market spotDn = market; spotDn.spot -= dS;
        double upS  = simulateWithShocks(option, spotUp, model, z).mean;
        double dnS  = simulateWithShocks(option, spotDn, model, z).mean;
        g.delta = (upS - dnS) / (2 * dS);
        g.gamma = (upS - 2 * g.premium + dnS) / (dS * dS);
 
        const double dSigma = 0.01;
        BlackScholesModel volUp = model; volUp.volatility += dSigma;
        double vUp = simulateWithShocks(option, market, volUp, z).mean;
        g.vega = (vUp - g.premium) / dSigma;
 
        const double dT = 1.0 / 365.2425;
        EuropeanOption oneDayLess = option;
        oneDayLess.expiry = std::max(option.expiry - dT, 1e-6);
        double priceOneDayLater = simulateWithShocks(oneDayLess, market, model, z).mean;
        g.theta = (priceOneDayLater - g.premium) / dT;
 
        const double dR = 0.0001;
        Market rateUp = market; rateUp.rate += dR;
        double rUpPrice = simulateWithShocks(option, rateUp, model, z).mean;
        g.rho = (rUpPrice - g.premium) / dR;
 
        g.implied_volatility = std::nan(""); // no closed form; use ImpliedVolatilitySolver
 
        return g;
    }
 
    std::string name() const override {
        return "Monte Carlo (" + std::to_string(numSimulations_) + " paths)";
    }
 
private:
    struct Estimate {
        double mean;
        double standardError;
    };
 
    int numSimulations_;
    Seed seed_;
 
    Estimate simulateWithShocks(const EuropeanOption& option, const Market& market,
                                const BlackScholesModel& model, const std::vector<double>& z) const {
        const double sigma = model.volatility, T = option.expiry;
        double payoffSum = 0.0;
        double payoffSquaredSum = 0.0;
        double drift = (market.rate - market.dividendYield - 0.5 * sigma * sigma) * T;
        double diffusionCoeff = sigma * std::sqrt(T);
 
        for (double zi : z) {
            double ST = market.spot * std::exp(drift + diffusionCoeff * zi);
            double payoff = option.payoff(ST);
            payoffSum += payoff;
            payoffSquaredSum += payoff * payoff;
        }
        const double n = static_cast<double>(z.size());
        const double avgPayoff = payoffSum / n;
        // Sample variance of one payoff; the average of n of them has variance / n.
        const double variance =
            std::max(payoffSquaredSum - n * avgPayoff * avgPayoff, 0.0) / (n - 1.0);
        const double df = std::exp(-market.rate * T);
        return {df * avgPayoff, df * std::sqrt(variance / n)};
    }
};
 
// ----------------------------------------------------------------------------
// ImpliedVolatilitySolver — Newton-Raphson kept inside a bisection bracket.
// The Black-Scholes price rises with sigma, so the root always stays between
// the two bracket ends. Newton gives speed near the money; bisection takes over
// where vega is too small for a Newton step to be trusted.
// Always solves against the analytic Black-Scholes formula (the standard
// convention), regardless of which engine produced the market price.
// ----------------------------------------------------------------------------
class ImpliedVolatilitySolver {
public:
    static constexpr double MIN_VOL = 1e-4;
    static constexpr double MAX_VOL = 5.0;
 
    // tolerance is the accuracy of the returned volatility (1e-6 = 0.0001%).
    explicit ImpliedVolatilitySolver(double tolerance = 1e-6, int maxIterations = 100)
        : tolerance_(tolerance), maxIterations_(maxIterations) {}
 
    // Returns {impliedVol, converged}. impliedVol is NaN whenever converged is
    // false: the inputs are invalid, the price violates no-arbitrage bounds, or
    // the volatility lies outside [MIN_VOL, MAX_VOL].
    std::pair<double, bool> solve(double marketPrice, const EuropeanOption& option,
                                  const Market& market) const {
        const std::pair<double, bool> failed{std::nan(""), false};
        const double S = market.spot, r = market.rate, q = market.dividendYield;
        const double K = option.strike, T = option.expiry;
 
        if (!std::isfinite(marketPrice) || !std::isfinite(S) || !std::isfinite(K) ||
            !std::isfinite(r) || !std::isfinite(q) || !std::isfinite(T) ||
            S <= 0.0 || K <= 0.0 || T <= 0.0) {
            return failed;
        }
 
        double df = std::exp(-r * T);
        double Sq = S * std::exp(-q * T); // stock price without future dividends
        double minPrice = option.isCall() ? std::max(0.0, Sq - K * df)
                                    : std::max(0.0, K * df - Sq);
        double maxPrice = option.isCall() ? Sq : K * df;
 
        if (marketPrice <= minPrice + 1e-8 || marketPrice >= maxPrice - 1e-8) {
            return failed;
        }
 
        BlackScholesEngine bs;
        double lo = MIN_VOL, hi = MAX_VOL;
        if (bs.price(option, market, {lo}).premium > marketPrice) return failed;
        if (bs.price(option, market, {hi}).premium < marketPrice) return failed;
 
        double sigma = 0.20; // initial guess
        double previousStep = hi - lo;
 
        for (int i = 0; i < maxIterations_; ++i) {
            Greeks g = bs.price(option, market, {sigma});
            double diff = marketPrice - g.premium;
            if (diff == 0.0) return {sigma, true};
 
            if (diff > 0.0) lo = sigma; else hi = sigma;
 
            // Bisect if Newton would leave the bracket or is not at least
            // halving its step. Written so that a zero vega also bisects.
            double next = sigma + diff / g.vega;
            if (!(next > lo && next < hi) ||
                std::fabs(next - sigma) > 0.5 * std::fabs(previousStep)) {
                next = 0.5 * (lo + hi);
            }
 
            previousStep = next - sigma;
            sigma = next;
            if (std::fabs(previousStep) < tolerance_) return {sigma, true};
        }
        return failed;
    }
 
private:
    double tolerance_;
    int maxIterations_;
};
 
// ----------------------------------------------------------------------------
// OptionChainGenerator — builds a strike ladder around a center strike using
// whatever PricingEngine it's handed.
// ----------------------------------------------------------------------------
class OptionChainGenerator {
public:
    explicit OptionChainGenerator(const PricingEngine& engine) : engine_(engine) {}
 
    struct Row {
        double strike;
        Greeks greeks;
    };
 
    std::vector<Row> generate(const EuropeanOption& center, const Market& market,
                              const BlackScholesModel& model, int strikesEachSide,
                              double strikeStep) const {
        std::vector<Row> chain;
        for (int i = -strikesEachSide; i <= strikesEachSide; ++i) {
            double k = center.strike + i * strikeStep;
            if (k <= 0.0) continue; // skip non-positive strikes
            chain.push_back({k, engine_.price(center.withStrike(k), market, model)});
        }
        return chain;
    }
 
private:
    const PricingEngine& engine_;
};
