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

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define E8Q_HAS_TARGETED_X86_SIMD 1

namespace e8q::detail {

inline bool has_avx2() {
    return __builtin_cpu_supports("avx2");
}

inline bool has_avx512_vbmi() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

__attribute__((target("avx2"))) inline void avx2_accumulate_4bit(const std::int8_t* tables,
                                                                 const std::uint8_t* packed_codes,
                                                                 std::size_t blocks,
                                                                 std::int16_t* output) {
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    __m256i accumulated0 = _mm256_setzero_si256();
    __m256i accumulated1 = _mm256_setzero_si256();
    for (std::size_t block = 0; block < blocks; ++block) {
        const __m128i packed =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_codes + block * 16U));
        const __m128i low = _mm_and_si128(packed, nibble_mask);
        const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
        const __m256i codes = _mm256_set_m128i(high, low);
        const __m128i small_lut =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(tables + block * 16U));
        const __m256i lut = _mm256_broadcastsi128_si256(small_lut);
        const __m256i values = _mm256_shuffle_epi8(lut, codes);
        accumulated0 =
            _mm256_add_epi16(accumulated0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(values)));
        accumulated1 = _mm256_add_epi16(accumulated1,
                                        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(values, 1)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), accumulated0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 16U), accumulated1);
}

// Accumulate a 64-vector batch entirely in registers before materializing it.
__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void
avx512_accumulate_split64(const std::int8_t* tables0, const std::int8_t* tables1,
                          const std::uint8_t* codes, std::size_t blocks, std::int16_t* output) {
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i mask3c = _mm512_set1_epi8(0x3c);
    const __m512i mask3f = _mm512_set1_epi8(0x3f);
    __m512i accumulated_low = _mm512_setzero_si512();
    __m512i accumulated_high = _mm512_setzero_si512();
    for (std::size_t block = 0; block < blocks; ++block) {
        const __m512i code =
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes + block * 64U));
        const __m512i high = _mm512_and_si512(_mm512_srli_epi16(code, 2), mask3f);
        const __m512i first =
            _mm512_or_si512(_mm512_and_si512(high, mask3c), _mm512_and_si512(code, mask03));
        const __m512i lut0 =
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(tables0 + block * 64U));
        const __m512i lut1 =
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(tables1 + block * 64U));
        const __m512i sum = _mm512_add_epi8(_mm512_permutexvar_epi8(first, lut0),
                                            _mm512_permutexvar_epi8(high, lut1));
        accumulated_low =
            _mm512_add_epi16(accumulated_low, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(sum)));
        accumulated_high = _mm512_add_epi16(
            accumulated_high, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(sum, 1)));
    }
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(output), accumulated_low);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(output + 32U), accumulated_high);
}

}  // namespace e8q::detail
#endif
