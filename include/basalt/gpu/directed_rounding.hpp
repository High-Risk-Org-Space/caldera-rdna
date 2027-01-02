// include/basalt/gpu/directed_rounding.hpp - directed rounding (toward +inf /
// -inf) written out, for the HIP shim's __fmaf_ru/__fsub_rd/__fadd_ru/
// __dmul_ru/__dadd_ru/__dsqrt_ru, which used to alias the round-to-nearest
// forms (engine-core 33). The qsa_select bounds are only bounds if the error
// term rounds up and the lower end rounds down, so nearest is a wrong answer
// there, not an approximation.
//
// Method: compute the round-to-nearest result plus the exact residual of the
// operation (TwoSum for adds, FMA residual for products, scaled so the
// residual itself cannot underflow), then step one ulp in the directed
// direction when the residual says the exact value lies past the nearest
// result. Host/device shared so a CPU test drives the same code the HIP
// kernels call (tests/core/engine_core_mediums_test.cpp, checked against
// fesetround on the host).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define BASALT_DR_HD __host__ __device__
#else
#define BASALT_DR_HD
#endif
#if defined(__clang__) || defined(__GNUC__)
#define BASALT_DR_MEMCPY __builtin_memcpy
#else
#define BASALT_DR_MEMCPY std::memcpy
#endif

namespace basalt::gpu::directed {

BASALT_DR_HD inline uint32_t float_bits(float x) {
    uint32_t u;
    BASALT_DR_MEMCPY(&u, &x, 4);
    return u;
}
BASALT_DR_HD inline float bits_float(uint32_t u) {
    float x;
    BASALT_DR_MEMCPY(&x, &u, 4);
    return x;
}
BASALT_DR_HD inline uint64_t double_bits(double x) {
    uint64_t u;
    BASALT_DR_MEMCPY(&u, &x, 8);
    return u;
}
BASALT_DR_HD inline double bits_double(uint64_t u) {
    double x;
    BASALT_DR_MEMCPY(&x, &u, 8);
    return x;
}

BASALT_DR_HD inline float next_up(float x) {
    if (std::isnan(x) || x == std::numeric_limits<float>::infinity()) return x;
    if (x == 0) return bits_float(1);
    const uint32_t u = float_bits(x);
    return bits_float((u >> 31) ? u - 1 : u + 1);
}
BASALT_DR_HD inline float next_down(float x) {
    if (std::isnan(x) || x == -std::numeric_limits<float>::infinity()) return x;
    if (x == 0) return bits_float(0x80000001u);
    const uint32_t u = float_bits(x);
    return bits_float((u >> 31) ? u + 1 : u - 1);
}
BASALT_DR_HD inline double next_up(double x) {
    if (std::isnan(x) || x == std::numeric_limits<double>::infinity()) return x;
    if (x == 0) return bits_double(1);
    const uint64_t u = double_bits(x);
    return bits_double((u >> 63) ? u - 1 : u + 1);
}
BASALT_DR_HD inline double next_down(double x) {
    if (std::isnan(x) || x == -std::numeric_limits<double>::infinity()) return x;
    if (x == 0) return bits_double(0x8000000000000001ull);
    const uint64_t u = double_bits(x);
    return bits_double((u >> 63) ? u + 1 : u - 1);
}

namespace detail {
// The exact residual of s = a + b (TwoSum): a + b == s + err exactly,
// barring underflow of err itself.
BASALT_DR_HD inline double two_sum_err(double a, double b, double s) {
    const double bb = s - a;
    return (a - (s - bb)) + (b - bb);
}

// Round the exact value s + err (s a double, err its residual) to float,
// toward +inf (up) or -inf.
BASALT_DR_HD inline float float_directed(double s, double err, bool up) {
    if (std::isnan(s)) return std::numeric_limits<float>::quiet_NaN();
    const float r = (float) s;
    if (std::isinf(r)) {
        if (up) return r > 0 ? r : -std::numeric_limits<float>::max();
        return r < 0 ? r : std::numeric_limits<float>::max();
    }
    // Sign of (s + err) - r without losing a residual far below s in a
    // wider accumulator: when s == r the residual decides alone.
    const double diff = s - (double) r;
    int sign;
    if (diff == 0)
        sign = (err > 0) - (err < 0);
    else if (std::fabs(diff) > std::fabs(err))
        sign = diff > 0 ? 1 : -1;
    else {
        const long double t = (long double) diff + (long double) err;
        sign = (t > 0) - (t < 0);
    }
    if (up) return sign > 0 ? next_up(r) : r;
    return sign < 0 ? next_down(r) : r;
}
}  // namespace detail

BASALT_DR_HD inline float fadd_ru(float a, float b) {
    const double s = (double) a + (double) b;
    return detail::float_directed(s, detail::two_sum_err(a, b, s), true);
}
BASALT_DR_HD inline float fsub_rd(float a, float b) {
    const double s = (double) a - (double) b;
    return detail::float_directed(s, detail::two_sum_err(a, -(double) b, s), false);
}
BASALT_DR_HD inline float fmaf_ru(float a, float b, float c) {
    const double p = (double) a * (double) b;   // exact: 24x24-bit mantissas fit in 53
    const double s = p + (double) c;
    return detail::float_directed(s, detail::two_sum_err(p, c, s), true);
}

BASALT_DR_HD inline double dadd_ru(double a, double b) {
    const double s = a + b;
    if (std::isinf(s) && std::isfinite(a) && std::isfinite(b))
        return s > 0 ? s : -std::numeric_limits<double>::max();
    if (!std::isfinite(s)) return s;
    return detail::two_sum_err(a, b, s) > 0 ? next_up(s) : s;
}

BASALT_DR_HD inline double dmul_ru(double a, double b) {
    const double p = a * b;
    if (!std::isfinite(a) || !std::isfinite(b) || a == 0 || b == 0) return p;
    // Normalize the mantissas so the FMA residual is exact: near the
    // subnormal boundary the residual itself underflows to zero and its
    // sign (the whole answer) is lost.
    int ea = 0, eb = 0;
    const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
    const double m = ma * mb;
    const double err = std::fma(ma, mb, -m);
    const int e = ea + eb;
    if (e >= -1020) {
        const double r = std::ldexp(err > 0 ? next_up(m) : m, e);
        if (std::isinf(r) && r < 0) return -std::numeric_limits<double>::max();
        return r;
    }
    // The result is subnormal: round the exact pair (m, err) * 2^e up to
    // the 2^-1074 grid.
    const double s = std::ldexp(m, e + 1074), er = std::ldexp(err, e + 1074);
    const double fl = std::floor(s);
    const double n = (s > fl || er > 0) ? fl + 1 : fl;
    return std::ldexp(n, -1074);
}

BASALT_DR_HD inline double dsqrt_ru(double a) {
    if (!std::isfinite(a) || a == 0) return std::sqrt(a);
    // Scale into [0.5, 2) so the residual a - r*r cannot underflow (the
    // square root of a subnormal is normal, but its residual is not).
    int e = 0;
    double m = std::frexp(a, &e);
    if (e % 2 != 0) {
        m *= 2;
        --e;
    }
    double r = std::sqrt(m);
    if (std::fma(-r, r, m) > 0) r = next_up(r);
    return std::ldexp(r, e / 2);
}

BASALT_DR_HD inline float double2float_ru(double a) {
    const float r = (float) a;
    if (std::isnan(a)) return r;
    if (std::isinf(r)) return r > 0 ? r : -std::numeric_limits<float>::max();
    return (double) r < a ? next_up(r) : r;
}

}  // namespace basalt::gpu::directed
