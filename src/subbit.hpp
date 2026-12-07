#pragma once
#include "e8_codebook.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace e8q::detail {
inline void write_bits(std::uint8_t* output, std::size_t bit_offset, std::uint8_t bits,
                       std::uint8_t value) {
    auto* bytes = output + bit_offset / 8;
    const unsigned shift = bit_offset % 8;
    const unsigned mask = ((1u << bits) - 1u) << shift;
    const unsigned field = (static_cast<unsigned>(value) << shift) & mask;
    bytes[0] = static_cast<std::uint8_t>((bytes[0] & ~mask) | field);
    if (shift + bits > 8)
        bytes[1] = static_cast<std::uint8_t>((bytes[1] & ~(mask >> 8)) | (field >> 8));
}

inline std::uint8_t read_bits(const std::uint8_t* input, std::size_t bit_offset,
                              std::uint8_t bits) {
    const auto* bytes = input + bit_offset / 8;
    const unsigned shift = bit_offset % 8;
    unsigned word = bytes[0];
    if (shift + bits > 8) word |= static_cast<unsigned>(bytes[1]) << 8;
    return static_cast<std::uint8_t>((word >> shift) & ((1u << bits) - 1u));
}

#if defined(E8Q_X86_KERNELS)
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

#endif
// Each 16-byte block contains 32 candidate IDs. Candidates 0..15 use
// the low nibbles, and 16..31 use the high nibbles, as in PQ FastScan.
inline void nibble_sums(const std::int8_t* lut, const std::uint8_t* packed,
                        std::size_t blocks, std::int16_t* sums) {
#if defined(E8Q_X86_KERNELS)
    if (__builtin_cpu_supports("avx2")) {
        avx2_accumulate_4bit(lut, packed, blocks, sums);
        return;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    int16x8_t totals[4] = {};
    const auto mask = vdupq_n_u8(15);
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto codes = vld1q_u8(packed + 16*b);
        const auto table = vld1q_s8(lut + 16*b);
        const auto low = vqtbl1q_s8(table, vandq_u8(codes, mask));
        const auto high = vqtbl1q_s8(table, vshrq_n_u8(codes, 4));
        totals[0] = vaddw_s8(totals[0], vget_low_s8(low));
        totals[1] = vaddw_s8(totals[1], vget_high_s8(low));
        totals[2] = vaddw_s8(totals[2], vget_low_s8(high));
        totals[3] = vaddw_s8(totals[3], vget_high_s8(high));
    }
    for (unsigned i = 0; i < 4; ++i) vst1q_s16(sums + 8*i, totals[i]);
    return;
#endif
    std::fill_n(sums, 32, 0);
    for (std::size_t b = 0; b < blocks; ++b) {
        for (unsigned i = 0; i < 16; ++i) {
            const auto pair = packed[16*b+i];
            sums[i] += lut[16*b+(pair & 15)];
            sums[16+i] += lut[16*b+(pair >> 4)];
        }
    }
}

struct SubBitQuery {
    std::vector<float> direct, pairs;
    std::vector<std::int8_t> nibbles;
    float scale = 1;
};

inline SubBitQuery prepare_subbit(const float* q, std::size_t blocks,
                                  const std::vector<Root>& roots) {
    SubBitQuery table;
    const auto width = roots.size();
    table.direct.resize(blocks * width);
    float maximum = 0;
    for (std::size_t b = 0; b < blocks; ++b) {
        for (std::size_t i = 0; i < width; ++i) {
            const float ip = dot(q + 8*b, roots[i].value.data(), 8);
            table.direct[b*width+i] = ip;
            maximum = std::max(maximum, std::abs(ip));
        }
    }
    // A 7-bit pair table has 16,384 entries per pair. The two 128-entry
    // block tables give the same rounded sum with a smaller working set.
    if (width == 128) return table;
    if (width != 16) {
        // Original CFS lookup: the earlier block occupies the low bits of a pair.
        const std::size_t stride = width*width;
        table.pairs.resize((blocks/2)*stride);
        for (std::size_t b=0;b+1<blocks;b+=2) {
            float* pair=table.pairs.data()+(b/2)*stride;
            const float* first=table.direct.data()+b*width;
            for (std::size_t hi=0;hi<width;++hi)
                for (std::size_t lo=0;lo<width;++lo)
                    pair[hi*width+lo]=first[lo]+first[width+hi];
        }
        return table;
    }
    table.scale = maximum > 0 ? std::max(maximum/63.f, std::numeric_limits<float>::min()) : 1.f;
    table.nibbles.resize(table.direct.size());
    for (std::size_t slot = 0; slot < table.direct.size(); ++slot) {
        const auto value = std::clamp(std::lround(table.direct[slot]/table.scale), -63L, 63L);
        table.nibbles[slot] = static_cast<std::int8_t>(value);
    }
    return table;
}


template<unsigned Bits>
inline float packed_row_score(const SubBitQuery& table, const std::uint8_t* codes,
                              std::size_t blocks) {
    constexpr unsigned width = 1u << Bits;
    constexpr unsigned pair_mask = width * width - 1;
    const float* lut = Bits == 7 ? table.direct.data() : table.pairs.data();
    float sum = 0;
    auto add_pair = [&](unsigned pair) {
        if constexpr (Bits == 7) {
            sum += (lut[pair & (width - 1)] + lut[width + (pair >> Bits)]);
            lut += 2 * width;
        } else {
            sum += lut[pair];
            lut += width * width;
        }
    };
    // Eight consecutive codes occupy exactly Bits bytes, even for the last row.
    while (blocks >= 8) {
        std::uint64_t word = 0;
        for (unsigned byte = 0; byte < Bits; ++byte)
            word |= static_cast<std::uint64_t>(codes[byte]) << (8 * byte);
        for (unsigned pair = 0; pair < 4; ++pair) {
            add_pair(static_cast<unsigned>(word) & pair_mask);
            word >>= 2 * Bits;
        }
        codes += Bits;
        blocks -= 8;
    }
    for (unsigned b = 0; b + 1 < blocks; b += 2) {
        const unsigned lo = read_bits(codes, b * Bits, Bits);
        const unsigned hi = read_bits(codes, (b + 1) * Bits, Bits);
        add_pair(lo | (hi << Bits));
    }
    if (blocks % 2) {
        const auto id = read_bits(codes, (blocks - 1) * Bits, Bits);
        sum += table.direct[table.direct.size() - width + id];
    }
    return sum;
}

template<unsigned Bits>
inline void score_packed_rows(const SubBitQuery& table, const std::uint8_t* codes,
                              std::size_t blocks, std::size_t count, std::size_t stride,
                              float* scores) {
    for (std::size_t row = 0; row < count; ++row)
        scores[row] = packed_row_score<Bits>(table, codes + row * stride, blocks);
}

inline void score_packed_rows(const SubBitQuery& table, const std::uint8_t* codes,
                              std::size_t blocks, std::size_t count, std::size_t stride,
                              unsigned bits, float* scores) {
    switch (bits) {
    case 5: return score_packed_rows<5>(table, codes, blocks, count, stride, scores);
    case 6: return score_packed_rows<6>(table, codes, blocks, count, stride, scores);
    case 7: return score_packed_rows<7>(table, codes, blocks, count, stride, scores);
    default: throw std::invalid_argument("packed FP32 lookup requires 5, 6, or 7 bits");
    }
}

inline void scan_nibbles(const SubBitQuery& table, const std::uint8_t* packed,
                         std::size_t blocks, float* scores) {
    constexpr std::size_t max_blocks = 32767 / 63;
    for (unsigned group = 0; group < 2; ++group) {
        std::int64_t totals[32]{};
        const auto* codes = packed + group*16*blocks;
        for (std::size_t b = 0; b < blocks; b += max_blocks) {
            alignas(32) std::int16_t partial[32];
            nibble_sums(table.nibbles.data()+16*b, codes+16*b, std::min(max_blocks, blocks-b), partial);
            for (unsigned lane = 0; lane < 32; ++lane) totals[lane] += partial[lane];
        }
        for (unsigned lane = 0; lane < 32; ++lane) scores[group*32+lane] = totals[lane]*table.scale;
    }
}
} // namespace e8q::detail
