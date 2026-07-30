
 
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <algorithm>
#include <sstream>
 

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
 

struct OptionParams {
    double S0;      // spot price
    double K;        // strike
    double r;         // risk-free rate
    double sigma;      // volatility
    double T;            // time to maturity (years)
    bool isCall;
 
    OptionParams withStrike(double newK) const {
        OptionParams p = *this;
        p.K = newK;
        return p;
    }
};
 
struct Greeks {
    double premium            = std::nan("");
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
    virtual Greeks price(const OptionParams& p) const = 0;
    virtual std::string name() const = 0;
};
 

class BlackScholesEngine : public PricingEngine {
public:
    Greeks price(const OptionParams& p) const override {
        Greeks g;
        g.dte = static_cast<int>(std::round(p.T * 365.2425));
 
        // Guard against expired options or zero volatility (log(S0/K)/sigma blows up otherwise)
        if (p.T <= 1e-8 || p.sigma <= 1e-8) {
            double df = std::exp(-p.r * p.T);
            g.premium = p.isCall ? std::max(p.S0 - p.K * df, 0.0)
                                  : std::max(p.K * df - p.S0, 0.0);
            g.intrinsic_value = p.isCall ? std::max(p.S0 - p.K, 0.0)
                                          : std::max(p.K - p.S0, 0.0);
            g.delta = p.isCall ? (p.S0 > p.K ? 1.0 : 0.0) : (p.S0 < p.K ? -1.0 : 0.0);
            g.gamma = g.theta = g.vega = g.rho = 0.0;
            g.implied_volatility = p.sigma;
            return g;
        }
 
        double sqrtT = std::sqrt(p.T);
        double d1 = (std::log(p.S0 / p.K) + (p.r + 0.5 * p.sigma * p.sigma) * p.T) / (p.sigma * sqrtT);
        double d2 = d1 - p.sigma * sqrtT;
 
        double Nd1 = MathUtils::normCDF(d1);
        double Nd2 = MathUtils::normCDF(d2);
        double nd1 = MathUtils::normPDF(d1);
 
        if (p.isCall) {
            g.premium = p.S0 * Nd1 - p.K * std::exp(-p.r * p.T) * Nd2;
            g.delta   = Nd1;
            g.theta   = (-(p.S0 * nd1 * p.sigma) / (2 * sqrtT))
                        - p.r * p.K * std::exp(-p.r * p.T) * Nd2;
            g.rho     = p.K * p.T * std::exp(-p.r * p.T) * Nd2;
            g.intrinsic_value = std::max(p.S0 - p.K, 0.0);
        } else {
            double Nmd1 = MathUtils::normCDF(-d1);
            double Nmd2 = MathUtils::normCDF(-d2);
            g.premium = p.K * std::exp(-p.r * p.T) * Nmd2 - p.S0 * Nmd1;
            g.delta   = Nd1 - 1.0;
            g.theta   = (-(p.S0 * nd1 * p.sigma) / (2 * sqrtT))
                        + p.r * p.K * std::exp(-p.r * p.T) * Nmd2;
            g.rho     = -p.K * p.T * std::exp(-p.r * p.T) * Nmd2;
            g.intrinsic_value = std::max(p.K - p.S0, 0.0);
        }
 
        g.gamma = nd1 / (p.S0 * p.sigma * sqrtT);
        g.vega  = p.S0 * nd1 * sqrtT;
        g.implied_volatility = p.sigma; // IV of the model's own theoretical price is trivially sigma
 
        return g;
    }
 
    std::string name() const override { return "Black-Scholes (analytic)"; }
};
 

class MonteCarloEngine : public PricingEngine {
public:
    explicit MonteCarloEngine(int numSimulations = 100000)
        : numSimulations_(numSimulations) {}
 
    Greeks price(const OptionParams& p) const override {
        Greeks g;
        g.dte = static_cast<int>(std::round(p.T * 365.2425));
        g.intrinsic_value = p.isCall ? std::max(p.S0 - p.K, 0.0)
                                      : std::max(p.K - p.S0, 0.0);
 
        if (p.T <= 1e-8 || p.sigma <= 1e-8) {
            BlackScholesEngine bs;
            return bs.price(p);
        }
 
        std::vector<double> z(numSimulations_);
        {
            static thread_local std::mt19937 generator(std::random_device{}());
            std::normal_distribution<double> dist(0.0, 1.0);
            for (auto& v : z) v = dist(generator);
        }
 
        g.premium = simulateWithShocks(p, p.S0, z);
 
        // Bump sizes chosen so results line up with the analytic Black-Scholes
        // convention: delta/gamma per $1 of spot, vega per 1.0 (100%) of vol,
        // rho per 1.0 (100%) of rate, theta per year.
        const double dS = std::max(p.S0 * 0.01, 0.01);
        double upS  = simulateWithShocks(p, p.S0 + dS, z);
        double dnS  = simulateWithShocks(p, p.S0 - dS, z);
        g.delta = (upS - dnS) / (2 * dS);
        g.gamma = (upS - 2 * g.premium + dnS) / (dS * dS);
 
        const double dSigma = 0.01;
        OptionParams volUp = p; volUp.sigma += dSigma;
        double vUp = simulateWithShocks(volUp, p.S0, z);
        g.vega = (vUp - g.premium) / dSigma;
 
        const double dT = 1.0 / 365.2425;
        OptionParams tDn = p; tDn.T = std::max(p.T - dT, 1e-6);
        double priceOneDayLater = simulateWithShocks(tDn, p.S0, z);
        g.theta = (priceOneDayLater - g.premium) / dT;
 
        const double dR = 0.0001;
        OptionParams rUp = p; rUp.r += dR;
        double rUpPrice = simulateWithShocks(rUp, p.S0, z);
        g.rho = (rUpPrice - g.premium) / dR;
 
        g.implied_volatility = std::nan(""); // no closed form; use ImpliedVolatilitySolver
 
        return g;
    }
 
    std::string name() const override {
        return "Monte Carlo (" + std::to_string(numSimulations_) + " paths)";
    }
 
private:
    int numSimulations_;
 
    double simulateWithShocks(const OptionParams& p, double spot, const std::vector<double>& z) const {
        double payoffSum = 0.0;
        double drift = (p.r - 0.5 * p.sigma * p.sigma) * p.T;
        double diffusionCoeff = p.sigma * std::sqrt(p.T);
 
        for (double zi : z) {
            double ST = spot * std::exp(drift + diffusionCoeff * zi);
            double payoff = p.isCall ? std::max(ST - p.K, 0.0) : std::max(p.K - ST, 0.0);
            payoffSum += payoff;
        }
        double avgPayoff = payoffSum / static_cast<double>(z.size());
        return std::exp(-p.r * p.T) * avgPayoff;
    }
};
 
// ----------------------------------------------------------------------------
// ImpliedVolatilitySolver — Newton-Raphson root finder with arbitrage bounds.
// Always solves against the analytic Black-Scholes formula (the standard
// convention), regardless of which engine produced the market price.
// ----------------------------------------------------------------------------
class ImpliedVolatilitySolver {
public:
    explicit ImpliedVolatilitySolver(double tolerance = 1e-6, int maxIterations = 100)
        : tolerance_(tolerance), maxIterations_(maxIterations) {}
 
    // Returns {impliedVol, converged}. impliedVol is NaN if marketPrice
    // violates no-arbitrage bounds (no sigma can produce that price).
    std::pair<double, bool> solve(double marketPrice, OptionParams p) const {
        double df = std::exp(-p.r * p.T);
        double minPrice = p.isCall ? std::max(0.0, p.S0 - p.K * df)
                                    : std::max(0.0, p.K * df - p.S0);
        double maxPrice = p.isCall ? p.S0 : p.K * df;
 
        if (marketPrice <= minPrice + 1e-8 || marketPrice >= maxPrice - 1e-8) {
            return {std::nan(""), false};
        }
 
        BlackScholesEngine bs;
        double sigma = 0.20; // initial guess
 
        for (int i = 0; i < maxIterations_; ++i) {
            p.sigma = sigma;
            Greeks g = bs.price(p);
            double diff = marketPrice - g.premium;
 
            if (std::fabs(diff) < tolerance_) {
                return {sigma, true};
            }
            if (std::fabs(g.vega) < 1e-8) break;
 
            sigma += diff / g.vega;
            sigma = std::min(std::max(sigma, 0.0001), 5.0); // keep it in a sane domain
        }
        return {sigma, false};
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
 
    std::vector<Row> generate(const OptionParams& center, int strikesEachSide, double strikeStep) const {
        std::vector<Row> chain;
        for (int i = -strikesEachSide; i <= strikesEachSide; ++i) {
            double k = center.K + i * strikeStep;
            if (k <= 0.0) continue; // skip non-positive strikes
            chain.push_back({k, engine_.price(center.withStrike(k))});
        }
        return chain;
    }
 
private:
    const PricingEngine& engine_;
};
 
// ----------------------------------------------------------------------------
// Formatting helper (for the example usage in main() below only)
// ----------------------------------------------------------------------------
std::string fmt(double v, int prec = 4) {
    if (std::isnan(v)) return "n/a";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}
 
void printGreeks(const Greeks& g) {
    std::cout << "  Premium: " << fmt(g.premium)
              << "  Delta: "   << fmt(g.delta)
              << "  Gamma: "   << fmt(g.gamma)
              << "  Theta: "   << fmt(g.theta)
              << "  Vega: "    << fmt(g.vega)
              << "  Rho: "     << fmt(g.rho)
              << "  DTE: "     << g.dte << "\n";
}
 
// ----------------------------------------------------------------------------
// Example usage of all four pieces — no menu, no interactivity.
// ----------------------------------------------------------------------------
int main() {
    OptionParams p{100.0, 100.0, 0.05, 0.20, 1.0, true}; // S0, K, r, sigma, T, isCall
 
    BlackScholesEngine bsEngine;
    MonteCarloEngine   mcEngine(100000);
    ImpliedVolatilitySolver ivSolver;
 
    std::cout << "-- Black-Scholes --\n";
    Greeks bs = bsEngine.price(p);
    printGreeks(bs);
 
    std::cout << "\n-- Monte Carlo --\n";
    Greeks mc = mcEngine.price(p);
    printGreeks(mc);
 
    std::cout << "\n-- Implied volatility (given a market price of 10.45) --\n";
    auto [iv, converged] = ivSolver.solve(10.45, p);
    std::cout << "  IV: " << fmt(iv * 100, 2) << "%  converged: " << (converged ? "yes" : "no") << "\n";
 
    std::cout << "\n-- Option chain (Black-Scholes) --\n";
    OptionChainGenerator chainGen(bsEngine);
    auto chain = chainGen.generate(p, 5, 1.0);
    for (const auto& row : chain) {
        std::cout << "  Strike " << fmt(row.strike, 2) << ":";
        printGreeks(row.greeks);
    }
 
    return 0;
}
