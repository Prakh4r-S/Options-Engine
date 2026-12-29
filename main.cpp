#include "options_engine.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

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
    std::cout << "  Premium: " << fmt(g.premium);
    if (!std::isnan(g.standard_error)) {
        std::cout << " +/- " << fmt(g.standard_error);
    }
    std::cout << "  Delta: "   << fmt(g.delta)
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
    EuropeanOption    option{100.0, 1.0, OptionType::Call}; // strike, years to expiry, type
    Market            market{100.0, 0.05};                  // spot, interest rate
    BlackScholesModel model{0.20};                          // volatility
 
    BlackScholesEngine bsEngine;
    MonteCarloEngine   mcEngine(100000);
    ImpliedVolatilitySolver ivSolver;
 
    std::cout << "-- Black-Scholes --\n";
    Greeks bs = bsEngine.price(option, market, model);
    printGreeks(bs);
 
    std::cout << "\n-- Monte Carlo --\n";
    Greeks mc = mcEngine.price(option, market, model);
    printGreeks(mc);
 
    std::cout << "\n-- Implied volatility (given a market price of 10.45) --\n";
    auto [iv, converged] = ivSolver.solve(10.45, option, market);
    std::cout << "  IV: " << fmt(iv * 100, 2) << "%  converged: " << (converged ? "yes" : "no") << "\n";
 
    std::cout << "\n-- Option chain (Black-Scholes) --\n";
    OptionChainGenerator chainGen(bsEngine);
    auto chain = chainGen.generate(option, market, model, 5, 1.0);
    for (const auto& row : chain) {
        std::cout << "  Strike " << fmt(row.strike, 2) << ":";
        printGreeks(row.greeks);
    }
 
    std::cout << "\n-- Dividends lower a call and raise a put (Black-Scholes) --\n";
    EuropeanOption put = option;
    put.type = OptionType::Put;
    for (double dividendYield : {0.0, 0.02, 0.05}) {
        Market withDividend = market;
        withDividend.dividendYield = dividendYield;
        std::cout << "  Yield " << fmt(dividendYield * 100, 0) << "%:"
                  << "  Call: " << fmt(bsEngine.price(option, withDividend, model).premium)
                  << "  Put: "  << fmt(bsEngine.price(put, withDividend, model).premium) << "\n";
    }
 
    std::cout << "\n-- Asian call, average of 12 monthly prices (100000 paths) --\n";
    PathMonteCarlo pathEngine(100000);
    AsianOption asian(100.0, 1.0, OptionType::Call, 12);
    AsianOption geometric(100.0, 1.0, OptionType::Call, 12, AverageType::Geometric);
    Estimate asianPrice = pathEngine.price(asian, market, model);
    Estimate geometricPrice = pathEngine.price(geometric, market, model);
    std::cout << "  Ordinary average:  " << fmt(asianPrice.mean) << " +/- "
              << fmt(asianPrice.standardError) << "\n";
    std::cout << "  Geometric average: " << fmt(geometricPrice.mean) << " +/- "
              << fmt(geometricPrice.standardError) << "  (exact 5.9402)\n";
 
    std::cout << "\n-- The same Asian call with Metropolis (200000 sweeps) --\n";
    ChainResult metropolis = MetropolisMonteCarlo().price(asian, market, model);
    std::cout << "  Ordinary average:  " << fmt(metropolis.price.mean) << " +/- "
              << fmt(metropolis.price.standardError) << "\n"
              << "  Moves accepted: " << fmt(metropolis.acceptanceRate * 100, 0) << "%"
              << "  Autocorrelation time: " << fmt(metropolis.price.autocorrelationTime, 0)
              << " sweeps  Worth " << fmt(metropolis.price.effectiveSamples, 0)
              << " independent paths\n";
 
    std::cout << "\n-- The same Asian call with heat bath (200000 sweeps) --\n";
    CorrelatedEstimate heatBath = HeatBathMonteCarlo().price(asian, market, model);
    std::cout << "  Ordinary average:  " << fmt(heatBath.mean) << " +/- "
              << fmt(heatBath.standardError) << "\n"
              << "  Autocorrelation time: " << fmt(heatBath.autocorrelationTime, 0)
              << " sweeps  Worth " << fmt(heatBath.effectiveSamples, 0)
              << " independent paths\n";
 
    std::cout << "\n-- The same Asian call with Hamiltonian Monte Carlo (200000 updates) --\n";
    ChainResult hamiltonian = HamiltonianMonteCarlo().price(asian, market, model);
    std::cout << "  Ordinary average:  " << fmt(hamiltonian.price.mean) << " +/- "
              << fmt(hamiltonian.price.standardError) << "\n"
              << "  Moves accepted: " << fmt(hamiltonian.acceptanceRate * 100, 0) << "%"
              << "  Autocorrelation time: " << fmt(hamiltonian.price.autocorrelationTime, 1)
              << " updates  Worth " << fmt(hamiltonian.price.effectiveSamples, 0)
              << " independent paths\n";
 
    return 0;
}
