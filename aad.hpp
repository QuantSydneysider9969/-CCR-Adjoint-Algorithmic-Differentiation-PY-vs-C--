// aad.hpp
// ============================================================================
// A self-contained reverse-mode Adjoint Algorithmic Differentiation (AAD)
// engine using operator overloading on a global tape (Wengert list).
//
// This is the "manual tape + dual-number arithmetic" implementation the project
// specification calls for (an alternative to dco/c++ or Adept). Every elementary
// operation on an `adouble` records a node storing its parent indices and the
// local partial derivatives; a single reverse sweep then propagates adjoints
// from the scalar output back to every input in O(1) passes, independent of the
// number of inputs.
//
// Performance notes (production engineering):
//   * The tape uses a Structure-of-Arrays layout (separate parent/weight
//     vectors) for cache efficiency during the reverse sweep.
//   * Leaves carry a sentinel parent (SELF) so the sweep skips them branchlessly.
//   * reserve() pre-sizes the arena to avoid reallocation during tape building,
//     which is the dominant cost of a naive node-per-op tape.
//
// Header-only, dependency-free, double precision.
// ============================================================================
#ifndef AAD_HPP
#define AAD_HPP

#include <vector>
#include <cmath>
#include <cstddef>
#include <limits>

namespace aad {

constexpr std::size_t SELF = std::numeric_limits<std::size_t>::max();

// Structure-of-Arrays tape for cache-friendly reverse sweeps.
class Tape {
public:
    std::vector<std::size_t> p1, p2;
    std::vector<double>      w1, w2;

    inline std::size_t push_leaf() {
        std::size_t idx = p1.size();
        p1.push_back(SELF); p2.push_back(SELF);
        w1.push_back(0.0);  w2.push_back(0.0);
        return idx;
    }
    inline std::size_t push_unary(std::size_t p, double w) {
        std::size_t idx = p1.size();
        p1.push_back(p);    p2.push_back(SELF);
        w1.push_back(w);    w2.push_back(0.0);
        return idx;
    }
    inline std::size_t push_binary(std::size_t a, std::size_t b, double wa, double wb) {
        std::size_t idx = p1.size();
        p1.push_back(a);    p2.push_back(b);
        w1.push_back(wa);   w2.push_back(wb);
        return idx;
    }
    void clear() { p1.clear(); p2.clear(); w1.clear(); w2.clear(); }
    void reserve(std::size_t n) { p1.reserve(n); p2.reserve(n); w1.reserve(n); w2.reserve(n); }
    std::size_t size() const { return p1.size(); }

    // Reverse sweep: adjoints d(output)/d(node) for all nodes.
    std::vector<double> backward(std::size_t out_idx) const {
        const std::size_t n = p1.size();
        std::vector<double> adj(n, 0.0);
        adj[out_idx] = 1.0;
        for (std::size_t i = n; i-- > 0; ) {
            double a = adj[i];
            if (a == 0.0) continue;
            std::size_t a1 = p1[i];
            if (a1 != SELF) {
                adj[a1] += a * w1[i];
                std::size_t a2 = p2[i];
                if (a2 != SELF) adj[a2] += a * w2[i];
            }
        }
        return adj;
    }
};

// A single global tape (sufficient for a single-threaded engine).
inline Tape& tape() { static Tape t; return t; }

// ---- The active differentiable scalar ------------------------------------
class adouble {
public:
    double      val;
    std::size_t idx;

    adouble() : val(0.0), idx(tape().push_leaf()) {}
    adouble(double v) : val(v), idx(tape().push_leaf()) {}
    adouble(double v, std::size_t i) : val(v), idx(i) {}

    double value() const { return val; }
};

// ---- Arithmetic operators -------------------------------------------------
inline adouble operator+(const adouble& a, const adouble& b) {
    return adouble(a.val + b.val, tape().push_binary(a.idx, b.idx, 1.0, 1.0));
}
inline adouble operator+(const adouble& a, double b) {
    return adouble(a.val + b, tape().push_unary(a.idx, 1.0));
}
inline adouble operator+(double a, const adouble& b) { return b + a; }

inline adouble operator-(const adouble& a, const adouble& b) {
    return adouble(a.val - b.val, tape().push_binary(a.idx, b.idx, 1.0, -1.0));
}
inline adouble operator-(const adouble& a, double b) {
    return adouble(a.val - b, tape().push_unary(a.idx, 1.0));
}
inline adouble operator-(double a, const adouble& b) {
    return adouble(a - b.val, tape().push_unary(b.idx, -1.0));
}
inline adouble operator-(const adouble& a) {
    return adouble(-a.val, tape().push_unary(a.idx, -1.0));
}

inline adouble operator*(const adouble& a, const adouble& b) {
    return adouble(a.val * b.val, tape().push_binary(a.idx, b.idx, b.val, a.val));
}
inline adouble operator*(const adouble& a, double b) {
    return adouble(a.val * b, tape().push_unary(a.idx, b));
}
inline adouble operator*(double a, const adouble& b) { return b * a; }

inline adouble operator/(const adouble& a, const adouble& b) {
    double inv = 1.0 / b.val;
    return adouble(a.val * inv,
                   tape().push_binary(a.idx, b.idx, inv, -a.val * inv * inv));
}
inline adouble operator/(const adouble& a, double b) {
    return adouble(a.val / b, tape().push_unary(a.idx, 1.0 / b));
}
inline adouble operator/(double a, const adouble& b) {
    double inv = 1.0 / b.val;
    return adouble(a * inv, tape().push_unary(b.idx, -a * inv * inv));
}

// ---- Elementary functions -------------------------------------------------
inline adouble exp(const adouble& a) {
    double v = std::exp(a.val);
    return adouble(v, tape().push_unary(a.idx, v));
}
inline adouble log(const adouble& a) {
    return adouble(std::log(a.val), tape().push_unary(a.idx, 1.0 / a.val));
}
inline adouble sqrt(const adouble& a) {
    double v = std::sqrt(a.val);
    double d = (v > 0.0) ? 0.5 / v : 0.0;
    return adouble(v, tape().push_unary(a.idx, d));
}
// The positive-part / max(x,0) operator: the exposure kink. Subgradient 1_{x>0}.
inline adouble max0(const adouble& a) {
    if (a.val > 0.0) return adouble(a.val, tape().push_unary(a.idx, 1.0));
    return adouble(0.0, tape().push_unary(a.idx, 0.0));
}
inline adouble fmax(const adouble& a, double b) {
    if (a.val > b) return adouble(a.val, tape().push_unary(a.idx, 1.0));
    return adouble(b, tape().push_leaf());   // constant branch
}

} // namespace aad
#endif // AAD_HPP
