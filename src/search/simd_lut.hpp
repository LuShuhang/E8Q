// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0
//
// Runtime-dispatched SIMD lookup kernels. All callers provide a scalar
// fallback, so unsupported processors preserve the same search semantics.

#pragma once

#include <cstddef>
#include <cstdint>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define E8Q_HAS_TARGETED_X86_SIMD 1
#endif

namespace e8q::detail {

#if defined(E8Q_HAS_TARGETED_X86_SIMD)
inline bool has_avx2() { return __builtin_cpu_supports("avx2"); }

inline bool has_avx512_vbmi() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

__attribute__((target("avx2"))) inline void avx2_lookup_4bit(
    const std::int8_t* table, const std::uint8_t* codes, std::int16_t* output
) {
    const __m128i small_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(table));
    const __m256i lut = _mm256_broadcastsi128_si256(small_lut);
    const __m256i input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    const __m256i looked_up = _mm256_shuffle_epi8(lut, input);
    alignas(32) std::int8_t temporary[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(temporary), looked_up);
    for (std::size_t i = 0; i < 32; ++i) output[i] += temporary[i];
}

__attribute__((target("avx512f,avx512bw,avx512vbmi"))) inline void avx512_lookup_split64(
    const std::int8_t* table0, const std::int8_t* table1, const std::uint8_t* codes, std::int16_t* output
) {
    const __m512i code = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes));
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i mask3f = _mm512_set1_epi8(0x3f);
    const __m512i low = _mm512_and_si512(code, mask03);
    const __m512i high = _mm512_and_si512(_mm512_srli_epi16(code, 2), mask3f);
    const __m512i idx0 = _mm512_or_si512(_mm512_and_si512(high, _mm512_set1_epi8(0x3c)), low);
    const __m512i lut0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(table0));
    const __m512i lut1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(table1));
    const __m512i sum = _mm512_add_epi8(
        _mm512_permutexvar_epi8(idx0, lut0), _mm512_permutexvar_epi8(high, lut1)
    );
    alignas(64) std::int8_t temporary[64];
    _mm512_store_si512(reinterpret_cast<__m512i*>(temporary), sum);
    for (std::size_t i = 0; i < 64; ++i) output[i] += temporary[i];
}
#endif

}  // namespace e8q::detail
