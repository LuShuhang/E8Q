#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <stdexcept>
#include <vector>
#include "rabitqlib/quantization/ca256_codebook.hpp"

namespace fig4 {
using Pair = std::array<int, 2>;
using Codebook = std::array<std::array<int, 4>, 16>;
constexpr Codebook supports{{
    {0,1,2,4},{3,5,6,7},{0,1,3,7},{2,4,5,6},
    {0,1,5,6},{2,3,4,7},{0,2,3,5},{1,4,6,7},
    {0,2,6,7},{1,3,4,5},{0,3,4,6},{1,2,5,7},
    {0,4,5,7},{1,2,3,6},{0,1,2,3},{4,5,6,7}
}};
// The permutation preserves all 16 support IDs from the archived index.
constexpr std::array<int,8> physical{0,4,2,1,6,3,7,5};
constexpr Pair pairs[2][4][2] = {
    {{{0,2},{1,4}},{{0,4},{1,2}},{{0,1},{5,6}},{{0,1},{4,7}}},
    {{{3,5},{6,7}},{{3,6},{5,7}},{{3,7},{2,4}},{{2,3},{5,6}}}
};
constexpr int ids[4][2][2] = {
    {{6,8},{9,7}},{{10,12},{13,11}},{{2,0},{1,3}},{{14,4},{5,15}}
};
#if defined(FIG4_A)
constexpr int entries=64;
#elif defined(FIG4_B)
constexpr int entries=32;
#else
constexpr int entries=16;
#endif
struct Term { int coord0, coord1, sign0, sign1; };

constexpr Term term(int side, int index) {
    if constexpr (entries==64) {
        const auto h = side==0 ? (index&15) : (index>>2);
        const auto signs = side==0 ? (index>>4) : (index&3);
        return {physical[supports[h][2*side]],physical[supports[h][2*side+1]],
                (signs&2) ? 1 : -1, (signs&1) ? 1 : -1};
    } else if constexpr (entries==32) {
        int g=side==0 ? (index&3) : (index>>3);
        int p=(index>>2)&1;
        int signs=side==0 ? (index>>3) : (index&3);
        auto coords=pairs[side][g][p];
        return {physical[coords[0]],physical[coords[1]], (signs&2) ? 1 : -1, (signs&1) ? 1 : -1};
    } else {
        int g=side==0 ? (index&3) : (index>>2);
        int p=side==0 ? ((index>>2)&1) : ((index>>1)&1);
        int t=side==0 ? (index>>3) : (index&1);
        auto coords=pairs[side][g][p];
        return {physical[coords[0]],physical[coords[1]], t ? -1 : 1, 1};
    }
}

constexpr auto make_terms() {
    std::array<std::array<Term,entries>,2> result{};
    for (int side=0; side<2; ++side)
        for (int i=0; i<entries; ++i) result[side][i]=term(side,i);
    return result;
}
constexpr auto terms=make_terms();

inline auto code_map() {
    std::array<uint8_t,256> mapping{};
    std::array<bool,256> seen{};
    for (int old=0; old<256; ++old) {
        const auto h=old>>4;
        std::array<int,8> signs{};
        for (int j=0; j<4; ++j) {
            auto coordinate=rabitqlib::quant::ca256::CA256_SUPPORTS[h][j];
            signs[coordinate]=(old&(1<<j)) ? -1 : 1;
        }
        const auto at=[&](int i) {
            if (!signs[physical[i]]) throw std::logic_error("figure and archived support differ");
            return signs[physical[i]];
        };
        int value=-1;
        if constexpr (entries==64) {
            const auto& s=supports[h];
            int first=2*(at(s[0])>0)+(at(s[1])>0);
            int second=2*(at(s[2])>0)+(at(s[3])>0);
            value=(first<<6)|(h<<2)|second;
        } else {
            for (int g=0; g<4; ++g) for (int p0=0; p0<2; ++p0) for (int p1=0; p1<2; ++p1) {
                if (ids[g][p0][p1]!=h) continue;
                auto a=pairs[0][g][p0], b=pairs[1][g][p1];
                int f0=at(a[1])<0, f1=at(b[1])<0;
                int t0=at(a[0])!=at(a[1]), t1=at(b[0])!=at(b[1]);
                if constexpr (entries==32) {
                    int first=2*(at(a[0])>0)+(at(a[1])>0);
                    int second=2*(at(b[0])>0)+(at(b[1])>0);
                    value=(first<<6)|(p0<<5)|(g<<3)|(p1<<2)|second;
                } else {
                    value=(f0<<7)|(t0<<6)|(p0<<5)|(g<<3)|(p1<<2)|(t1<<1)|f1;
                }
            }
        }
        if (value<0 || seen[value]) throw std::logic_error("layout is not bijective");
        seen[value]=true;
        mapping[old]=static_cast<uint8_t>(value);
        const int ix0=entries==64 ? value>>2 : entries==32 ? value>>3 : (value>>3)&15;
        const int ix1=entries==64 ? value&63 : entries==32 ? value&31 : (value>>1)&15;
        std::array<int,8> decoded{};
        for (int side=0; side<2; ++side) {
            const auto v=terms[side][side==0 ? ix0 : ix1];
            int polarity=entries==16 && (value & (side==0 ? 128 : 1)) ? -1 : 1;
            decoded[v.coord0]+=polarity*v.sign0;
            decoded[v.coord1]+=polarity*v.sign1;
        }
        if (decoded!=signs) throw std::logic_error("incorrect reconstructed codeword");
        if (h==4 && at(0)==1 && at(1)==-1 && at(5)==-1 && at(6)==1 &&
            value!=(entries==64 ? 0b10010001 : entries==32 ? 0b10011101 : 0b11011110))
            throw std::logic_error("Fig. 4 worked example differs");
    }
    return mapping;
}

struct alignas(entries) ByteBlock { std::array<std::array<int8_t,entries>,2> side; };
struct Tables {
    std::vector<ByteBlock> blocks;
    float scale=1;
    void build(const float* query, size_t dim) {
        const auto count=dim/8;
        if (dim%8 || count*126>32767) throw std::invalid_argument("unsupported padded dimension");
        using FloatBlock=std::array<std::array<float,entries>,2>;
        std::vector<FloatBlock> values(count);
        blocks.resize(count);
        float largest=0;
        for (size_t b=0; b<count; ++b) {
            const float* q=query+8*b;
            for (int side=0; side<2; ++side) for (int j=0; j<entries; ++j) {
                auto x=terms[side][j];
                float v=(x.sign0*q[x.coord0]+x.sign1*q[x.coord1])*rabitqlib::quant::ca256::kInvSqrt2;
                values[b][side][j]=v;
                largest=std::max(largest,std::abs(v));
            }
        }
        scale=largest==0 ? 1.f : largest/63.f;
        const auto inverse=_mm256_set1_ps(1.f/scale);
        for (size_t b=0; b<count; ++b) for (int side=0; side<2; ++side) {
            for (int j=0; j<entries; j+=8) {
                auto x=_mm256_loadu_ps(values[b][side].data()+j);
                auto q=_mm256_cvtps_epi32(_mm256_mul_ps(x,inverse));
                auto words=_mm_packs_epi32(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(blocks[b].side[side].data()+j),_mm_packs_epi16(words,words));
            }
        }
    }
};

#if defined(FIG4_A) || defined(FIG4_B)
static inline void scan(const uint8_t* codes, const Tables& tables, int16_t* scores) {
    auto low=_mm512_setzero_si512(), high=low;
    for (const auto& block:tables.blocks) {
        auto c=_mm512_loadu_si512(codes);
        __m512i a,b;
        if constexpr (entries==64) {
            a=_mm512_permutexvar_epi8(_mm512_srli_epi16(c,2),_mm512_load_si512(block.side[0].data()));
            b=_mm512_permutexvar_epi8(c,_mm512_load_si512(block.side[1].data()));
        } else {
            // Duplicating each 32-byte LUT makes index bit 5 irrelevant to VPERMB.
            auto first=_mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(block.side[0].data())));
            auto second=_mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(block.side[1].data())));
            a=_mm512_permutexvar_epi8(_mm512_srli_epi16(c,3),first);
            b=_mm512_permutexvar_epi8(c,second);
        }
        auto sum=_mm512_add_epi8(a,b);
        low=_mm512_add_epi16(low,_mm512_cvtepi8_epi16(_mm512_castsi512_si256(sum)));
        high=_mm512_add_epi16(high,_mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(sum,1)));
        codes+=64;
    }
    _mm512_storeu_si512(scores,low);
    _mm512_storeu_si512(scores+32,high);
}
#else
struct AlternatingSum {
    __m256i even=_mm256_setzero_si256(), odd=_mm256_setzero_si256();
    inline void add(__m256i s) {
        // Adding the entire words also adds the odd-byte sum to the high half.
        even=_mm256_add_epi16(even,s);
        odd=_mm256_add_epi16(odd,_mm256_srli_epi16(s,8));
    }
    inline void store(int16_t* out, int bias) const {
        const auto shift=_mm256_set1_epi16(bias);
        auto e=_mm256_sub_epi16(_mm256_sub_epi16(even,_mm256_slli_epi16(odd,8)),shift);
        auto o=_mm256_sub_epi16(odd,shift);
        auto lo=_mm256_unpacklo_epi16(e,o), hi=_mm256_unpackhi_epi16(e,o);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),_mm256_permute2x128_si256(lo,hi,0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+16),_mm256_permute2x128_si256(lo,hi,0x31));
    }
};
static inline void scan(const uint8_t* codes, const Tables& tables, int16_t* scores) {
    AlternatingSum first,second;
    auto mask=_mm256_set1_epi8(15), one=_mm256_set1_epi8(1), bias=_mm256_set1_epi8(-128);
    for (const auto& block:tables.blocks) {
        auto a=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block.side[0].data())));
        auto b=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block.side[1].data())));
        const auto lookup=[&] (const uint8_t* source) {
            auto c=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
            auto i0=_mm256_and_si256(_mm256_srli_epi16(c,3),mask);
            auto i1=_mm256_and_si256(_mm256_srli_epi16(c,1),mask);
            auto x=_mm256_sign_epi8(_mm256_shuffle_epi8(a,i0),_mm256_or_si256(c,one));
            auto y=_mm256_sign_epi8(_mm256_shuffle_epi8(b,i1),_mm256_or_si256(_mm256_slli_epi16(c,7),one));
            return _mm256_xor_si256(_mm256_add_epi8(x,y),bias);
        };
        first.add(lookup(codes));
        second.add(lookup(codes+32));
        codes+=64;
    }
    const auto correction=128*static_cast<int>(tables.blocks.size());
    first.store(scores,correction);
    second.store(scores+32,correction);
}
#endif
}  // namespace fig4
