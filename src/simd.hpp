#pragma once

#include <cstddef>
#include <cstdint>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define E8Q_HAS_TARGETED_X86_L2 1
#endif

namespace e8q::detail {

inline float l2_sqr_scalar(const float* lhs, const float* rhs, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i) {
        const float difference = lhs[i] - rhs[i];
        sum += difference * difference;
    }
    return sum;
}

#if defined(E8Q_HAS_TARGETED_X86_L2)
inline bool has_avx2_l2() {
    return __builtin_cpu_supports("avx2");
}

// Shared AVX2 squared-L2 kernel used by coarse search and exact refinement.
__attribute__((target("avx2"))) inline float l2_sqr_avx2(const float* lhs, const float* rhs,
                                                         std::size_t dimension) {
    __m256 accumulated = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16U <= dimension; i += 16U) {
        const __m256 difference0 =
            _mm256_sub_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i));
        const __m256 difference1 =
            _mm256_sub_ps(_mm256_loadu_ps(lhs + i + 8U), _mm256_loadu_ps(rhs + i + 8U));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference0, difference0));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference1, difference1));
    }
    for (; i + 8U <= dimension; i += 8U) {
        const __m256 difference = _mm256_sub_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference, difference));
    }

    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, accumulated);
    float sum = 0.0F;
    for (float lane : lanes)
        sum += lane;
    for (; i < dimension; ++i) {
        const float difference = lhs[i] - rhs[i];
        sum += difference * difference;
    }
    return sum;
}

template <std::size_t Dimension>
__attribute__((target("avx2"))) inline float l2_sqr_avx2_fixed(const float* lhs, const float* rhs) {
    __m256 accumulated = _mm256_setzero_ps();
    constexpr std::size_t vectorized16 = Dimension / 16U * 16U;
    std::size_t i = 0;
    for (; i < vectorized16; i += 16U) {
        const __m256 difference0 =
            _mm256_sub_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i));
        const __m256 difference1 =
            _mm256_sub_ps(_mm256_loadu_ps(lhs + i + 8U), _mm256_loadu_ps(rhs + i + 8U));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference0, difference0));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference1, difference1));
    }
    if constexpr ((Dimension - vectorized16) >= 8U) {
        const __m256 difference = _mm256_sub_ps(_mm256_loadu_ps(lhs + i), _mm256_loadu_ps(rhs + i));
        accumulated = _mm256_add_ps(accumulated, _mm256_mul_ps(difference, difference));
        i += 8U;
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, accumulated);
    float sum = 0.0F;
    for (float lane : lanes)
        sum += lane;
    for (; i < Dimension; ++i) {
        const float difference = lhs[i] - rhs[i];
        sum += difference * difference;
    }
    return sum;
}

inline float l2_sqr_avx2_fixed_dispatch(const float* lhs, const float* rhs, std::size_t dimension) {
#define E8Q_FIXED_L2_CASE(Dimension)                                                               \
    case Dimension:                                                                                \
        return l2_sqr_avx2_fixed<Dimension>(lhs, rhs)
    switch (dimension) {
        E8Q_FIXED_L2_CASE(64U);
        E8Q_FIXED_L2_CASE(96U);
        E8Q_FIXED_L2_CASE(100U);
        E8Q_FIXED_L2_CASE(128U);
        E8Q_FIXED_L2_CASE(200U);
        E8Q_FIXED_L2_CASE(256U);
        E8Q_FIXED_L2_CASE(384U);
        E8Q_FIXED_L2_CASE(420U);
        E8Q_FIXED_L2_CASE(512U);
        E8Q_FIXED_L2_CASE(768U);
        E8Q_FIXED_L2_CASE(960U);
        E8Q_FIXED_L2_CASE(1024U);
        E8Q_FIXED_L2_CASE(1536U);
        E8Q_FIXED_L2_CASE(2048U);
    default:
        return l2_sqr_avx2(lhs, rhs, dimension);
    }
#undef E8Q_FIXED_L2_CASE
}
#endif

inline float exact_l2_sqr_fast(const float* lhs, const float* rhs, std::size_t dimension) {
#if defined(E8Q_HAS_TARGETED_X86_L2)
    if (has_avx2_l2()) return l2_sqr_avx2_fixed_dispatch(lhs, rhs, dimension);
#endif
    return l2_sqr_scalar(lhs, rhs, dimension);
}

}  // namespace e8q::detail
