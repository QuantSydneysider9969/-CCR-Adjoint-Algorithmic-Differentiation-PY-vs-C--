// cva_model.hpp
// ============================================================================
// The CVA Monte-Carlo model, templated over the scalar type T so that the
// IDENTICAL code path is used for:
//   * T = double          -> the Finite-Difference (legacy) stream
//   * T = aad::adouble     -> the reverse-mode AAD (innovated) stream
//
// Model (spec 2.1): market GBM correlated with a CIR++ hazard intensity.
//   dS = (r - 0.5 sigma^2) dt + sigma dW^S
//   dlambda = kappa(theta - lambda) dt + eta sqrt(lambda) dW^lambda
//   d<W^S,W^lambda> = rho dt
// CVA = (1-R) * mean_paths sum_j V^+(t_j) (Surv(t_{j-1}) - Surv(t_j))
//
// Random numbers are pre-generated and passed in, so FD bumps and the AAD pass
// share common random numbers (apples-to-apples), exactly as in the Python
// prototype.
// ============================================================================
#ifndef CVA_MODEL_HPP
#define CVA_MODEL_HPP

#include "aad.hpp"
#include <vector>
#include <cmath>
#include <string>

// --- overloads so templated code compiles for plain double too -------------
inline double aad_exp (double x){ return std::exp(x); }
inline double aad_log (double x){ return std::log(x); }
inline double aad_sqrt(double x){ return std::sqrt(x); }
inline double aad_max0(double x){ return x > 0.0 ? x : 0.0; }
inline aad::adouble aad_exp (const aad::adouble& x){ return aad::exp(x); }
inline aad::adouble aad_log (const aad::adouble& x){ return aad::log(x); }
inline aad::adouble aad_sqrt(const aad::adouble& x){ return aad::sqrt(x); }
inline aad::adouble aad_max0(const aad::adouble& x){ return aad::max0(x); }

struct CIR {
    double kappa, theta, eta, lambda0;
};

struct Trade {
    std::string id;
    int    kind;        // 0 = swap, 1 = option
    double notional;
    double strike;      // moneyness in S/S0 units
    double direction;   // +1 / -1
    double maturity;
};

// Pre-generated normals: row-major [path*steps + step]
struct Randoms {
    int n_paths, n_steps;
    std::vector<double> z1, z2;
};

// ----------------------------------------------------------------------------
// CVA functional. params = {S0, sigma, lambda0, rho}; r, CIR(kappa,theta,eta)
// are fixed constants. Returns CVA as scalar of type T.
// ----------------------------------------------------------------------------
template <typename T>
T cva_value(const T& S0, const T& sigma, const T& lambda0, const T& rho,
            double r, const CIR& cir, const Trade& tr, const Randoms& R)
{
    const int P = R.n_paths, M = R.n_steps;
    const double dt = tr.maturity / M;
    const double sqdt = std::sqrt(dt);
    const double recov = 0.40;
    const double eps = 1e-12;

    T acc = T(0.0);   // accumulates sum of pathwise contributions

    for (int p = 0; p < P; ++p) {
        // --- market factor path (log-Euler) and intensity path together ---
        T logS = T(0.0);
        T lam  = lambda0;
        T survPrev = T(1.0);
        T integ = T(0.0);
        T contrib = T(0.0);

        for (int k = 0; k < M; ++k) {
            double zS = R.z1[p*M + k];
            // correlated normal for intensity
            // rho is type T; build zL = rho*zS + sqrt(1-rho^2)*z2
            T zLv = rho * zS + aad_sqrt(T(1.0) - rho*rho) * R.z2[p*M + k];

            // market factor update
            logS = logS + (r - 0.5*sigma*sigma)*dt + sigma*sqdt*zS;
            T Sratio = (S0 / 100.0) * aad_exp(logS);

            // intensity update (full-truncation Euler, eps-floored sqrt)
            T lp = aad_max0(lam);
            lam = aad_max0(lam + cir.kappa*(cir.theta - lp)*dt
                           + cir.eta*aad_sqrt(lp + eps)*sqdt*zLv);

            // survival via trapezoidal integral of intensity
            integ = integ + 0.5*(lp + aad_max0(lam))*dt;
            T surv = aad_exp(-integ);

            // exposure at t_{k+1}
            double disc = std::exp(-r * (k+1)*dt);
            T mtm;
            if (tr.kind == 0) {   // swap: linear
                mtm = tr.notional * tr.direction * (Sratio - tr.strike);
            } else {              // option: one-sided
                mtm = tr.notional * aad_max0(tr.direction * (Sratio - tr.strike));
            }
            T expo = aad_max0(mtm) * disc;
            T dPD  = survPrev - surv;
            contrib = contrib + expo * dPD;

            survPrev = surv;
        }
        acc = acc + contrib;
    }
    return (1.0 - recov) * acc / double(P);
}

#endif // CVA_MODEL_HPP
