#pragma once

// Reuse exactly the codewords, signs, byte layout and score storage of Fig. 4.
// The build places the hash-checked unmodified header next to this file.
#define fig4 fig4_reference
#include "original_fig4_layout.hpp"
#undef fig4

namespace fig4 {
using fig4_reference::ByteBlock;
using fig4_reference::code_map;
using fig4_reference::entries;
using fig4_reference::terms;

struct alignas(32) Lanes {
    std::array<int, 8> left{}, right{}, flip_left{}, flip_right{};
};

constexpr auto make_lanes() {
    std::array<std::array<Lanes, entries / 8>, 2> result{};
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < entries; ++i) {
            const auto t = terms[s][i];
            auto& lanes = result[s][i / 8];
            const int lane = i % 8;
            lanes.left[lane] = t.coord0;
            lanes.right[lane] = t.coord1;
            lanes.flip_left[lane] = t.sign0 < 0 ? INT32_MIN : 0;
            lanes.flip_right[lane] = t.sign1 < 0 ? INT32_MIN : 0;
        }
    }
    return result;
}
constexpr auto lanes = make_lanes();

struct PairGroups {
    std::array<Lanes, 4> group{};
    int count = 0;
};

constexpr PairGroups distinct_pairs() {
    PairGroups result{};
    bool seen[8][8]{};
    for (const auto& side : terms) {
        for (const auto& t : side) {
            int a = std::min(t.coord0, t.coord1), b = std::max(t.coord0, t.coord1);
            if (!seen[a][b]) {
                seen[a][b] = true;
                auto& group = result.group[result.count / 8];
                group.left[result.count % 8] = a;
                group.right[result.count % 8] = b;
                ++result.count;
            }
        }
    }
    // Padding lanes duplicate a valid pair, so they cannot increase the maximum.
    for (int i = result.count; i % 8 != 0; ++i) {
        result.group[i / 8].left[i % 8] = result.group[0].left[0];
        result.group[i / 8].right[i % 8] = result.group[0].right[0];
    }
    return result;
}
constexpr auto pairs = distinct_pairs();

inline __m256i load_lanes(const std::array<int, 8>& values) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(values.data()));
}

struct Tables {
    std::vector<ByteBlock> blocks;
    float scale = 1;

    void build(const float* query, size_t dim) {
        const size_t count = dim / 8;
        if (dim % 8 || count * 126 > 32767) throw std::invalid_argument("unsupported padded dimension");
        blocks.resize(count);
        const auto absolute = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
        auto largest = _mm256_setzero_ps();
        // Both relative signs are represented. For a given pair the largest
        // absolute table entry is (abs(left) + abs(right)) / sqrt(2).
        for (size_t b = 0; b < count; ++b) {
            const auto coords = _mm256_and_ps(_mm256_loadu_ps(query + 8*b), absolute);
            for (int g = 0; g < (pairs.count + 7) / 8; ++g) {
                const auto& indices = pairs.group[g];
                const auto left = _mm256_permutevar8x32_ps(coords, load_lanes(indices.left));
                const auto right = _mm256_permutevar8x32_ps(coords, load_lanes(indices.right));
                largest = _mm256_max_ps(largest, _mm256_add_ps(left, right));
            }
        }
        alignas(32) float maxima[8];
        _mm256_store_ps(maxima, largest);
        const float factor = rabitqlib::quant::ca256::kInvSqrt2;
        float peak = *std::max_element(maxima, maxima + 8) * factor;
        // Preserve the reference's float rounding before its division by 63.
        asm("" : "+x"(peak));
        scale = peak == 0 ? 1.f : peak / 63.f;
        const auto inverse = _mm256_set1_ps(1.f / scale);
        const auto normalization = _mm256_set1_ps(factor);
        for (size_t b = 0; b < count; ++b) {
            const auto coords = _mm256_loadu_ps(query + 8*b);
            for (int s = 0; s < 2; ++s) {
                for (int g = 0; g < entries / 8; ++g) {
                    const auto& index = lanes[s][g];
                    auto left = _mm256_permutevar8x32_ps(coords, load_lanes(index.left));
                    auto right = _mm256_permutevar8x32_ps(coords, load_lanes(index.right));
                    __m256 sum;
                    if constexpr (entries == 16) {
                        // The left table's relative sign is bit 3 of the slot.
                        // The right table uses bit 0. Express both as arithmetic
                        // so fast-math cannot merge positive and negative zero masks.
                        const auto plus = _mm256_add_ps(right, left);
                        const auto minus = _mm256_sub_ps(right, left);
                        sum = s == 0 ? (g == 0 ? plus : minus)
                                     : _mm256_blend_ps(plus, minus, 0xaa);
                    } else {
                        left = _mm256_xor_ps(left, _mm256_castsi256_ps(load_lanes(index.flip_left)));
                        right = _mm256_xor_ps(right, _mm256_castsi256_ps(load_lanes(index.flip_right)));
                        sum = _mm256_add_ps(left, right);
                    }
                    auto value = _mm256_mul_ps(sum, normalization);
                    // The original float scratch table rounds here. Prevent
                    // -Ofast from reassociating the two multiplications.
                    asm("" : "+x"(value));
                    const auto ints = _mm256_cvtps_epi32(_mm256_mul_ps(value, inverse));
                    const auto words = _mm_packs_epi32(_mm256_castsi256_si128(ints), _mm256_extracti128_si256(ints, 1));
                    auto bytes = _mm_packs_epi16(words, words);
                    // -128 and +128 are equal modulo 256, including after VPSIGNB.
                    if (s == 0) bytes = _mm_xor_si128(bytes, _mm_set1_epi8(-128));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(blocks[b].side[s].data() + 8*g), bytes);
                }
            }
        }
    }
};

#if defined(FIG4_A)
constexpr auto interleave_indices(int base) {
    std::array<uint16_t, 32> index{};
    for (int i = 0; i < 16; ++i) {
        index[2*i] = base + i;
        index[2*i+1] = base + i + 32;
    }
    return index;
}

struct SupportPairSums {
    __m512i words = _mm512_setzero_si512();
    __m512i odd = _mm512_setzero_si512();

    void add(const ByteBlock& block, const uint8_t* codes) {
        const auto c = _mm512_loadu_si512(codes);
        const auto left = _mm512_permutexvar_epi8(_mm512_srli_epi16(c, 2), _mm512_load_si512(block.side[0].data()));
        const auto right = _mm512_permutexvar_epi8(c, _mm512_load_si512(block.side[1].data()));
        const auto bytes = _mm512_add_epi8(left, right);
        words = _mm512_add_epi16(words, bytes);
        odd = _mm512_add_epi16(odd, _mm512_srli_epi16(bytes, 8));
    }
};

inline void scan(const uint8_t* codes, const Tables& tables, int16_t* scores) {
    // Alternate the two E8 half-table sums across independent accumulation chains.
    // The unsigned 16-bit additions give the original score modulo 2^16.
    const auto count = tables.blocks.size();
    SupportPairSums first, second;
    size_t b = 0;
    for (; b + 1 < count; b += 2) {
        first.add(tables.blocks[b], codes + 64 * b);
        second.add(tables.blocks[b + 1], codes + 64 * (b + 1));
    }
    if (b < count) first.add(tables.blocks[b], codes + 64 * b);
    const auto words = _mm512_add_epi16(first.words, second.words);
    auto odd = _mm512_add_epi16(first.odd, second.odd);
    const auto bias = _mm512_set1_epi16(static_cast<int16_t>(128 * count));
    const auto even = _mm512_sub_epi16(_mm512_sub_epi16(words, _mm512_slli_epi16(odd, 8)), bias);
    odd = _mm512_sub_epi16(odd, bias);
    alignas(64) static constexpr auto low = interleave_indices(0);
    alignas(64) static constexpr auto high = interleave_indices(16);
    _mm512_storeu_si512(scores, _mm512_permutex2var_epi16(even, _mm512_load_si512(low.data()), odd));
    _mm512_storeu_si512(scores + 32, _mm512_permutex2var_epi16(even, _mm512_load_si512(high.data()), odd));
}
#elif !defined(FIG4_B)
inline void scan(const uint8_t* codes, const Tables& tables, int16_t* scores) {
    fig4_reference::AlternatingSum first, second;
    const auto mask = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    for (const auto& block : tables.blocks) {
        const auto left = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block.side[0].data())));
        const auto right = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block.side[1].data())));
        const auto lookup = [&](const uint8_t* data) {
            const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
            const auto ix0 = _mm256_and_si256(_mm256_srli_epi16(c, 3), mask);
            const auto ix1 = _mm256_and_si256(_mm256_srli_epi16(c, 1), mask);
            const auto x = _mm256_sign_epi8(_mm256_shuffle_epi8(left, ix0), _mm256_or_si256(c, one));
            const auto y = _mm256_sign_epi8(_mm256_shuffle_epi8(right, ix1), _mm256_or_si256(_mm256_slli_epi16(c, 7), one));
            return _mm256_add_epi8(x, y);
        };
        first.add(lookup(codes));
        second.add(lookup(codes + 32));
        codes += 64;
    }
    const auto bias = 128 * static_cast<int>(tables.blocks.size());
    first.store(scores, bias);
    second.store(scores + 32, bias);
}
#else
#error This comparison covers the 64-entry AVX-512 and 16-entry AVX2 layouts.
#endif
}  // namespace fig4
