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
// The estimator: turns independent samples into an average and its standard
// error. It knows nothing about options, so every simulation can use it.
// ----------------------------------------------------------------------------
struct Estimate {
    double mean;
    double standardError;
};
 
class SampleStatistics {
public:
    void add(double sample) {
        ++count_;
        sum_ += sample;
        squaredSum_ += sample * sample;
    }
 
    // Needs at least 2 samples. Assumes the samples are independent.
    Estimate estimate() const {
        const double n = static_cast<double>(count_);
        const double mean = sum_ / n;
        // Sample variance of one sample; the average of n of them has variance / n.
        const double variance = std::max(squaredSum_ - n * mean * mean, 0.0) / (n - 1.0);
        return {mean, std::sqrt(variance / n)};
    }
 
private:
    long long count_ = 0;
    double sum_ = 0.0;
    double squaredSum_ = 0.0;
};
 
// ----------------------------------------------------------------------------
// The estimator for samples that remember each other, as in a Markov chain.
// The autocorrelation time tau adds up how strongly a sample still resembles
// the ones before it. The error is then larger than for independent samples:
//   standard error = s / sqrt(N) * sqrt(1 + 2 tau)
// ----------------------------------------------------------------------------
struct CorrelatedEstimate {
    double mean;
    double standardError;       // NaN if the run is too short to measure tau
    double autocorrelationTime; // in samples; 0 for independent samples
    double effectiveSamples;    // independent samples that would be as good
};
 
class CorrelatedSampleStatistics {
public:
    void add(double sample) { samples_.push_back(sample); }
 
    // Needs at least 2 samples.
    CorrelatedEstimate estimate() const {
        const std::size_t count = samples_.size();
        const double n = static_cast<double>(count);
        double mean = 0.0;
        for (double sample : samples_) mean += sample;
        mean /= n;
 
        const double variance = autocovariance(mean, 0);
        // Equal samples can still show a tiny variance, from rounding in the mean.
        const double rounding = 1e-12 * mean;
        if (variance <= rounding * rounding) return {mean, 0.0, 0.0, n};
 
        // Distant samples add only noise to the sum, so stop once the lag is
        // several times longer than the memory measured so far.
        double tau = 0.0;
        for (std::size_t lag = 1; lag < count / 2; ++lag) {
            tau += autocovariance(mean, lag) / variance;
            if (static_cast<double>(lag) >= 6.0 * (tau + 0.5)) {
                const double inflation = std::max(1.0 + 2.0 * tau, 1.0 / n);
                return {mean, std::sqrt(variance / n * inflation), tau, n / inflation};
            }
        }
        const double unknown = std::nan("");
        return {mean, unknown, unknown, unknown};
    }
 
private:
    std::vector<double> samples_;
 
    double autocovariance(double mean, std::size_t lag) const {
        double sum = 0.0;
        const std::size_t pairs = samples_.size() - lag;
        for (std::size_t i = 0; i < pairs; ++i) {
            sum += (samples_[i] - mean) * (samples_[i + lag] - mean);
        }
        return sum / static_cast<double>(pairs);
    }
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
    int numSimulations_;
    Seed seed_;
 
    Estimate simulateWithShocks(const EuropeanOption& option, const Market& market,
                                const BlackScholesModel& model, const std::vector<double>& z) const {
        const double sigma = model.volatility, T = option.expiry;
        SampleStatistics payoffs;
        double drift = (market.rate - market.dividendYield - 0.5 * sigma * sigma) * T;
        double diffusionCoeff = sigma * std::sqrt(T);
 
        for (double zi : z) {
            double ST = market.spot * std::exp(drift + diffusionCoeff * zi);
            payoffs.add(option.payoff(ST));
        }
        const Estimate average = payoffs.estimate();
        const double df = std::exp(-market.rate * T);
        return {df * average.mean, df * average.standardError};
    }
};
 
// ----------------------------------------------------------------------------
// Contracts that depend on the whole price path, not only the final price.
// The path holds the stock price at equally spaced dates: path[0] is one step
// from now and the last entry is at expiry.
// ----------------------------------------------------------------------------
class PathContract {
public:
    virtual ~PathContract() = default;
    virtual double expiry() const = 0; // years from now
    virtual int steps() const = 0;     // number of dates in the path
    virtual double payoff(const std::vector<double>& path) const = 0;
};
 
enum class AverageType {
    Arithmetic, // the usual contract; has no simple exact price
    Geometric   // average of the logs; has an exact price, so it checks the paths
};
 
// Pays like a European option, but on the average price over the dates.
class AsianOption : public PathContract {
public:
    AsianOption(double strike, double expiry, OptionType type, int averagingDates,
                AverageType average = AverageType::Arithmetic)
        : onAverage_{strike, expiry, type}, averagingDates_(averagingDates), average_(average) {}
 
    double expiry() const override { return onAverage_.expiry; }
    int steps() const override { return averagingDates_; }
 
    double payoff(const std::vector<double>& path) const override {
        double sum = 0.0;
        if (average_ == AverageType::Arithmetic) {
            for (double price : path) sum += price;
            return onAverage_.payoff(sum / static_cast<double>(path.size()));
        }
        for (double price : path) sum += std::log(price);
        return onAverage_.payoff(std::exp(sum / static_cast<double>(path.size())));
    }
 
private:
    EuropeanOption onAverage_;
    int averagingDates_;
    AverageType average_;
};
 
// ----------------------------------------------------------------------------
// One step of the log price in the Black-Scholes model: a normal number with
// this mean (drift) and standard deviation (diffusion). Both samplers use it.
// ----------------------------------------------------------------------------
struct LogPriceStep {
    double drift;
    double diffusion;
 
    LogPriceStep(const Market& market, const BlackScholesModel& model, double expiry, int steps) {
        if (!(market.spot > 0.0) || !(model.volatility >= 0.0) || !(expiry > 0.0) || steps < 1) {
            throw std::invalid_argument(
                "A path needs spot > 0, volatility >= 0, expiry > 0 and at least 1 step");
        }
        const double dt = expiry / steps;
        const double sigma = model.volatility;
        drift = (market.rate - market.dividendYield - 0.5 * sigma * sigma) * dt;
        diffusion = sigma * std::sqrt(dt);
    }
};
 
// ----------------------------------------------------------------------------
// PathSampler — draws independent price paths for the Black-Scholes model.
// The log price is a random walk with drift, like a diffusing particle:
//   x(i+1) = x(i) + (r - q - sigma^2 / 2) dt + sigma sqrt(dt) z(i)
// With constant volatility this is exact at every date, however large dt is.
// ----------------------------------------------------------------------------
class PathSampler {
public:
    using Seed = std::mt19937::result_type;
 
    PathSampler(const Market& market, const BlackScholesModel& model, double expiry, int steps,
                Seed seed)
        : spot_(market.spot), step_(market, model, expiry, steps), generator_(seed),
          path_(static_cast<std::size_t>(steps)) {}
 
    // The returned path is overwritten by the next call.
    const std::vector<double>& next() {
        double x = 0.0; // log of (price / spot)
        for (double& price : path_) {
            x += step_.drift + step_.diffusion * normal_(generator_);
            price = spot_ * std::exp(x);
        }
        return path_;
    }
 
private:
    double spot_;
    LogPriceStep step_;
    std::mt19937 generator_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    std::vector<double> path_;
};
 
// ----------------------------------------------------------------------------
// PathMonteCarlo — prices any PathContract by averaging its discounted payoff.
// It never looks inside the contract, so a new contract needs no change here.
// ----------------------------------------------------------------------------
class PathMonteCarlo {
public:
    using Seed = PathSampler::Seed;
 
    explicit PathMonteCarlo(int numPaths = 100000, Seed seed = MonteCarloEngine::DEFAULT_SEED)
        : numPaths_(numPaths), seed_(seed) {
        if (numPaths < 2) {
            throw std::invalid_argument("PathMonteCarlo needs at least 2 paths");
        }
    }
 
    Estimate price(const PathContract& contract, const Market& market,
                   const BlackScholesModel& model) const {
        PathSampler sampler(market, model, contract.expiry(), contract.steps(), seed_);
        const double df = std::exp(-market.rate * contract.expiry());
        SampleStatistics payoffs;
        for (int i = 0; i < numPaths_; ++i) {
            payoffs.add(df * contract.payoff(sampler.next()));
        }
        return payoffs.estimate();
    }
 
private:
    int numPaths_;
    Seed seed_;
};
 
// ----------------------------------------------------------------------------
// MetropolisPathSampler — visits likely paths by changing one path a little at
// a time. A path is likely when its action is small:
//   A = sum over steps of (change in log price - drift)^2 / (2 diffusion^2)
// A move that lowers A is accepted; one that raises it is accepted with
// probability exp(-increase). This obeys detailed balance, so after a burn-in
// the paths follow the same distribution as PathSampler. They are not
// independent: each path is a small change to the one before.
// ----------------------------------------------------------------------------
class MetropolisPathSampler {
public:
    using Seed = std::mt19937::result_type;
 
    // moveSize is the largest move, in units of the spread of one step.
    MetropolisPathSampler(const Market& market, const BlackScholesModel& model, double expiry,
                          int steps, double moveSize, Seed seed)
        : spot_(market.spot), step_(market, model, expiry, steps),
          maxMove_(moveSize * step_.diffusion), generator_(seed),
          logPath_(static_cast<std::size_t>(steps) + 1), path_(static_cast<std::size_t>(steps)) {
        if (!(maxMove_ > 0.0)) {
            throw std::invalid_argument(
                "MetropolisPathSampler needs volatility > 0 and moveSize > 0");
        }
        // Start from the most likely path: drift only, no random kicks.
        for (std::size_t i = 1; i < logPath_.size(); ++i) {
            logPath_[i] = logPath_[i - 1] + step_.drift;
        }
    }
 
    // One sweep: try to move every point once. The returned path is
    // overwritten by the next call.
    const std::vector<double>& next() {
        for (std::size_t i = 1; i < logPath_.size(); ++i) tryToMove(i);
        for (std::size_t i = 0; i < path_.size(); ++i) {
            path_[i] = spot_ * std::exp(logPath_[i + 1]);
        }
        return path_;
    }
 
    double acceptanceRate() const {
        return tried_ == 0 ? 0.0 : static_cast<double>(accepted_) / static_cast<double>(tried_);
    }
 
private:
    double spot_;
    LogPriceStep step_;
    double maxMove_;
    std::mt19937 generator_;
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
    std::vector<double> logPath_; // log(price / spot); entry 0 is today and never moves
    std::vector<double> path_;
    long long tried_ = 0;
    long long accepted_ = 0;
 
    // The part of the action that belongs to one step of the path.
    double action(double from, double to) const {
        const double kick = (to - from - step_.drift) / step_.diffusion;
        return 0.5 * kick * kick;
    }
 
    void tryToMove(std::size_t i) {
        const double current = logPath_[i];
        const double proposed = current + maxMove_ * (2.0 * uniform_(generator_) - 1.0);
 
        // Only the steps that touch this point change. The last point has no
        // step after it.
        double change = action(logPath_[i - 1], proposed) - action(logPath_[i - 1], current);
        if (i + 1 < logPath_.size()) {
            change += action(proposed, logPath_[i + 1]) - action(current, logPath_[i + 1]);
        }
 
        ++tried_;
        if (change <= 0.0 || uniform_(generator_) < std::exp(-change)) {
            logPath_[i] = proposed;
            ++accepted_;
        }
    }
};
 
// ----------------------------------------------------------------------------
// HeatBathPathSampler — redraws one point at a time from its exact distribution,
// with the rest of the path frozen. Nothing is proposed, so nothing is rejected.
// A point between two neighbours is normal, with
//   mean = halfway between them,  spread = diffusion / sqrt(2)
// The drift cancels, because it pushes equally from both sides.
// ----------------------------------------------------------------------------
class HeatBathPathSampler {
public:
    using Seed = std::mt19937::result_type;
 
    HeatBathPathSampler(const Market& market, const BlackScholesModel& model, double expiry,
                        int steps, Seed seed)
        : spot_(market.spot), step_(market, model, expiry, steps), generator_(seed),
          logPath_(static_cast<std::size_t>(steps) + 1), path_(static_cast<std::size_t>(steps)) {
        for (std::size_t i = 1; i < logPath_.size(); ++i) {
            logPath_[i] = logPath_[i - 1] + step_.drift;
        }
    }
 
    // One sweep: redraw every point once. The returned path is overwritten by
    // the next call.
    const std::vector<double>& next() {
        for (std::size_t i = 1; i < logPath_.size(); ++i) redraw(i);
        for (std::size_t i = 0; i < path_.size(); ++i) {
            path_[i] = spot_ * std::exp(logPath_[i + 1]);
        }
        return path_;
    }
 
private:
    double spot_;
    LogPriceStep step_;
    std::mt19937 generator_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    std::vector<double> logPath_; // log(price / spot); entry 0 is today and never moves
    std::vector<double> path_;
 
    void redraw(std::size_t i) {
        double mean = logPath_[i - 1] + step_.drift;
        double spread = step_.diffusion;
        if (i + 1 < logPath_.size()) { // every point but the last has a right neighbour
            mean = 0.5 * (logPath_[i - 1] + logPath_[i + 1]);
            spread = step_.diffusion / std::sqrt(2.0);
        }
        logPath_[i] = mean + spread * normal_(generator_);
    }
};
 
// ----------------------------------------------------------------------------
// SpringChain — the price path as a mechanical system: beads joined by springs.
// Bead i sits at the path's log price at date i, with the drift taken out and
// measured in units of the spread of one step. The action is then the energy
// stored in the springs, with no market numbers left in it:
//   A = sum of (stretch of each spring)^2 / 2
// Bead 0 is today's price and never moves. The last bead has one spring only.
// ----------------------------------------------------------------------------
struct SpringChain {
    std::vector<double> position;
    std::vector<double> momentum;
 
    explicit SpringChain(int beads)
        : position(static_cast<std::size_t>(beads) + 1, 0.0),
          momentum(static_cast<std::size_t>(beads) + 1, 0.0) {}
 
    // H = kinetic energy + action. Exact motion would never change it.
    double energy() const {
        double sum = 0.0;
        for (std::size_t i = 1; i < position.size(); ++i) {
            const double stretch = position[i] - position[i - 1];
            sum += 0.5 * momentum[i] * momentum[i] + 0.5 * stretch * stretch;
        }
        return sum;
    }
 
    // Newton's laws in small time steps: half a kick, a full move, half a kick.
    void leapfrog(double timeStep, int count) {
        for (int n = 0; n < count; ++n) {
            kick(0.5 * timeStep);
            for (std::size_t i = 1; i < position.size(); ++i) {
                position[i] += timeStep * momentum[i];
            }
            kick(0.5 * timeStep);
        }
    }
 
private:
    // The force on a bead is minus the slope of the action: the pull of its springs.
    void kick(double time) {
        for (std::size_t i = 1; i < position.size(); ++i) {
            double force = position[i - 1] - position[i];
            if (i + 1 < position.size()) force += position[i + 1] - position[i];
            momentum[i] += time * force;
        }
    }
};
 
// ----------------------------------------------------------------------------
// HamiltonianPathSampler — moves the whole path at once. Every bead gets a random
// kick, the chain moves by Newton's laws, and the result is accepted with
// probability exp(-increase in energy). Leapfrog is reversible and preserves
// volume, so this obeys detailed balance.
// ----------------------------------------------------------------------------
class HamiltonianPathSampler {
public:
    using Seed = std::mt19937::result_type;
 
    // timeStep must be below 1, or the fastest springs can become unstable.
    // averageTime is how long the chain moves in one update, on average.
    HamiltonianPathSampler(const Market& market, const BlackScholesModel& model, double expiry,
                           int steps, double timeStep, double averageTime, Seed seed)
        : spot_(market.spot), step_(market, model, expiry, steps), timeStep_(timeStep),
          averageTime_(averageTime), generator_(seed), chain_(steps),
          path_(static_cast<std::size_t>(steps)) {
        if (!(timeStep > 0.0 && timeStep < 1.0) || !(averageTime > 0.0)) {
            throw std::invalid_argument(
                "HamiltonianPathSampler needs a time step between 0 and 1 and averageTime > 0");
        }
    }
 
    // One update of the whole path. The returned path is overwritten by the
    // next call.
    const std::vector<double>& next() {
        for (std::size_t i = 1; i < chain_.momentum.size(); ++i) {
            chain_.momentum[i] = normal_(generator_);
        }
        const std::vector<double> before = chain_.position;
        const double energyBefore = chain_.energy();
 
        // The time must be random. With a fixed time, a swing that returns to
        // its start in exactly that time would never change.
        const double time = 2.0 * averageTime_ * uniform_(generator_);
        chain_.leapfrog(timeStep_, std::max(1, static_cast<int>(std::lround(time / timeStep_))));
 
        const double increase = chain_.energy() - energyBefore;
        ++tried_;
        if (increase <= 0.0 || uniform_(generator_) < std::exp(-increase)) {
            ++accepted_;
        } else {
            chain_.position = before;
        }
 
        for (std::size_t i = 0; i < path_.size(); ++i) {
            const double steps = static_cast<double>(i + 1);
            path_[i] = spot_ * std::exp(steps * step_.drift + step_.diffusion * chain_.position[i + 1]);
        }
        return path_;
    }
 
    double acceptanceRate() const {
        return tried_ == 0 ? 0.0 : static_cast<double>(accepted_) / static_cast<double>(tried_);
    }
 
private:
    double spot_;
    LogPriceStep step_;
    double timeStep_;
    double averageTime_;
    std::mt19937 generator_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    std::uniform_real_distribution<double> uniform_{0.0, 1.0};
    SpringChain chain_;
    std::vector<double> path_;
    long long tried_ = 0;
    long long accepted_ = 0;
};
 
// ----------------------------------------------------------------------------
// Pricing with a Markov chain. The estimator is the same for every sampler:
// discard the burn-in, then average the discounted payoffs.
// ----------------------------------------------------------------------------
struct ChainSettings {
    int sweeps = 200000; // updates of the whole path
    int burnIn = 5000;   // first sweeps to discard, while the start is forgotten
    std::mt19937::result_type seed = MonteCarloEngine::DEFAULT_SEED;
};
 
template <typename Sampler>
CorrelatedEstimate averageOverChain(Sampler& sampler, const PathContract& contract,
                                    const Market& market, const ChainSettings& settings) {
    if (settings.sweeps < 2 || settings.burnIn < 0) {
        throw std::invalid_argument("A Markov chain needs at least 2 sweeps and burnIn >= 0");
    }
    for (int i = 0; i < settings.burnIn; ++i) sampler.next();
 
    const double df = std::exp(-market.rate * contract.expiry());
    CorrelatedSampleStatistics payoffs;
    for (int i = 0; i < settings.sweeps; ++i) {
        // A sweep that changed nothing still counts as a sample.
        payoffs.add(df * contract.payoff(sampler.next()));
    }
    return payoffs.estimate();
}
 
struct MetropolisSettings : ChainSettings {
    double moveSize = 2.5;
};
 
// For samplers that can reject a move.
struct ChainResult {
    CorrelatedEstimate price;
    double acceptanceRate;
};
 
class MetropolisMonteCarlo {
public:
    explicit MetropolisMonteCarlo(const MetropolisSettings& settings = MetropolisSettings())
        : settings_(settings) {}
 
    ChainResult price(const PathContract& contract, const Market& market,
                      const BlackScholesModel& model) const {
        MetropolisPathSampler sampler(market, model, contract.expiry(), contract.steps(),
                                      settings_.moveSize, settings_.seed);
        const CorrelatedEstimate price = averageOverChain(sampler, contract, market, settings_);
        return {price, sampler.acceptanceRate()};
    }
 
private:
    MetropolisSettings settings_;
};
 
class HeatBathMonteCarlo {
public:
    explicit HeatBathMonteCarlo(const ChainSettings& settings = ChainSettings())
        : settings_(settings) {}
 
    CorrelatedEstimate price(const PathContract& contract, const Market& market,
                             const BlackScholesModel& model) const {
        HeatBathPathSampler sampler(market, model, contract.expiry(), contract.steps(),
                                    settings_.seed);
        return averageOverChain(sampler, contract, market, settings_);
    }
 
private:
    ChainSettings settings_;
};
 
struct HamiltonianSettings : ChainSettings {
    double timeStep = 0.5;
    double timePerDate = 1.0; // a longer path swings more slowly, so it needs more time
};
 
class HamiltonianMonteCarlo {
public:
    explicit HamiltonianMonteCarlo(const HamiltonianSettings& settings = HamiltonianSettings())
        : settings_(settings) {}
 
    ChainResult price(const PathContract& contract, const Market& market,
                      const BlackScholesModel& model) const {
        HamiltonianPathSampler sampler(market, model, contract.expiry(), contract.steps(),
                                       settings_.timeStep, settings_.timePerDate * contract.steps(),
                                       settings_.seed);
        const CorrelatedEstimate price = averageOverChain(sampler, contract, market, settings_);
        return {price, sampler.acceptanceRate()};
    }
 
private:
    HamiltonianSettings settings_;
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
