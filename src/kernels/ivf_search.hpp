#pragma once

#include "../fast_layout.hpp"
#include "rabitqlib/quantization/ca256_codebook.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Eigen's inline reductions depend on the translation unit's ISA. Give each
// ISA its own instantiations in the same runtime-dispatched library.
#if defined(__AVX512F__)
#define Eigen E8QEigen512
#elif defined(__AVX2__)
#define Eigen E8QEigen256
#else
#define Eigen E8QEigenBase
#endif
#include <Eigen/Core>

namespace {
using namespace e8q::detail;
using FloatVector = Eigen::Map<const Eigen::VectorXf>;

inline float archived_l2(const float* a, const float* b, std::size_t dim) {
    const FloatVector u(a, dim), v(b, dim);
    return (u-v).dot(u-v);
}

inline float archived_exact_l2(const float* a, const float* b, std::size_t dim) {
#if defined(__AVX2__)
    if (dim == 128) {
        __m256 sum = _mm256_setzero_ps();
        for (std::size_t i = 0; i < dim; i += 8) {
            const auto diff = _mm256_sub_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(diff,diff));
        }
        alignas(32) float x[8];
        _mm256_store_ps(x, sum);
        return x[0]+x[1]+x[2]+x[3]+x[4]+x[5]+x[6]+x[7];
    }
#endif
    return archived_l2(a,b,dim);
}

inline void archived_flat(const float* query, const float* centroids, std::size_t dim,
                          std::size_t lists, std::size_t probes, std::vector<Candidate>& selected) {
    selected.resize(lists);
    for (std::size_t i = 0; i < lists; ++i)
        selected[i] = {static_cast<std::uint32_t>(i),
                       std::sqrt(archived_l2(query,centroids+i*dim,dim))};
    std::partial_sort(selected.begin(),selected.begin()+probes,selected.end());
    selected.resize(probes);
}

inline Factor archived_factor(const float* row, const float* center, const float* quantized, std::size_t dim) {
    const FloatVector residual(row,dim), centroid(center,dim), direction(quantized,dim);
    const float norm2=residual.dot(residual), ip=residual.dot(direction);
    if (ip==0.f) return {norm2,0.f,0.f};
    const float correction=centroid.dot(direction);
    const float ratio=std::max(0.f,norm2*direction.dot(direction)/(ip*ip)-1.f);
    const float error=std::sqrt(norm2)*1.9f*std::sqrt(ratio/static_cast<float>(dim-1));
    return {norm2+2.f*norm2*correction/ip,-2.f*norm2/ip,2.f*error};
}

// ca256_impl::nearest_root_id and ca256_code_with_factor use all 16 support
// sums in support order. v10's sign convention differs only in the low nibble.
inline Factor archived_encode(float* rotated, const float* center, std::size_t dim, std::uint8_t* codes) {
    namespace book = rabitqlib::quant::ca256;
    Eigen::Map<Eigen::VectorXf> residual(rotated,dim);
    const FloatVector centroid(center,dim);
    residual -= centroid;
    Eigen::VectorXf direction(dim);
    for (std::size_t b = 0; b < dim/8; ++b) {
        const float* block = rotated + 8*b;
        std::array<float,8> absolute;
        for (unsigned j=0; j<8; ++j) absolute[j]=std::abs(block[j]);
        float best_sum=std::numeric_limits<float>::lowest();
        unsigned best=0;
        for (unsigned h=0; h<16; ++h) {
            const auto& s=book::CA256_SUPPORTS[h];
            const float sum=absolute[s[0]]+absolute[s[1]]+absolute[s[2]]+absolute[s[3]];
            if (sum>best_sum) { best_sum=sum; best=h; }
        }
        unsigned code=best<<4;
        for (unsigned j=0; j<4; ++j)
            code |= static_cast<unsigned>(block[book::CA256_SUPPORTS[best][j]]<0) << j;
        const auto root=book::root(static_cast<std::uint8_t>(code));
        std::copy_n(root.values.data(),8,direction.data()+8*b);
        codes[b]=static_cast<std::uint8_t>(code ^ 15u);
    }
    return archived_factor(rotated,center,direction.data(),dim);
}

// IVF_CA256_FASTSCAN::search_lowerbound_exact and its estimate-only sibling.
// The result threshold changes immediately after each surviving posting.
template<bool Refine, class Score>
void archived_lists(const PostingLists& ix, const std::vector<Candidate>& selected, const float* query,
                    SearchBuffer& results, Score score) {
    const auto blocks=ix.padded/8;
    const auto words=tile_words(blocks);
    for (const auto& center : selected) {
        const auto list=center.id;
        const std::size_t begin=ix.offsets[list], end=ix.offsets[list+1];
        const auto* tile=ix.tiles+ix.tile_offsets[list];
        const float norm=center.distance, coarse=norm*norm;
        for (std::size_t start=begin; start<end; start+=kTileRows,tile+=words) {
            alignas(64) float ip[kTileRows], bounds[kTileRows];
            score(reinterpret_cast<const std::uint8_t*>(tile),ip);
            const float* add=tile+words-3*kTileRows;
            const float* rescale=add+kTileRows;
            const float* error=rescale+kTileRows;
            for (std::size_t j=0;j<kTileRows;++j) {
                const float estimate=add[j]+coarse+rescale[j]*ip[j];
                if constexpr (Refine) bounds[j]=estimate-error[j]*norm;
                else bounds[j]=estimate;
            }
            const auto valid=std::min(kTileRows,end-start);
            float threshold=results.threshold();
            for (std::size_t j=0;j<valid;++j) {
                if constexpr (Refine) {
                    if (bounds[j]<threshold) {
                        results.insert(ix.ids[start+j],archived_exact_l2(query,ix.raw+(start+j)*ix.dimension,ix.dimension));
                        threshold=results.threshold();
                    }
                } else {
                    results.insert(ix.ids[start+j],bounds[j]);
                }
            }
        }
    }
}

template<auto Prepare, auto Scan>
void archived_search(const PostingLists& ix, const float* query, const float* rotated, std::size_t k,
                     std::size_t probes, std::uint32_t* ids, float* distances, bool refine) {
    std::vector<Candidate> centers;
    if (ix.graph) {
        centers.resize(probes);
        ix.graph->nearest(rotated,probes,centers.data());
    } else archived_flat(rotated,ix.centroids,ix.padded,ix.lists,probes,centers);
    SearchBuffer results(k);
    auto search = [&](auto lookup) {
        if (refine) archived_lists<true>(ix,centers,query,results,lookup);
        else archived_lists<false>(ix,centers,query,results,lookup);
    };
    const std::size_t blocks=ix.padded/8;
    if (blocks<=kMaxTableBlocks) {
        const auto table=Prepare(rotated,blocks);
        search([&](const std::uint8_t* codes,float* ip) {
            alignas(64) std::int16_t sums[kTileRows];
            Scan(table,codes,sums);
            for (std::size_t j=0;j<kTileRows;++j) ip[j]=sums[j]*table.scale;
        });
    } else {
        // The public API also accepts lengths beyond a single int16 accumulator.
        std::vector<NativeTable> chunks;
        for (std::size_t b=0;b<blocks;b+=kMaxTableBlocks)
            chunks.push_back(Prepare(rotated+8*b,std::min(kMaxTableBlocks,blocks-b)));
        search([&](const std::uint8_t* codes,float* ip) {
            std::fill_n(ip,kTileRows,0.f);
            for (const auto& t:chunks) {
                alignas(64) std::int16_t sums[kTileRows];
                Scan(t,codes,sums);
                for (std::size_t j=0;j<kTileRows;++j) ip[j]+=sums[j]*t.scale;
                codes+=kTileRows*t.blocks;
            }
        });
    }
    results.copy_results(ids,distances);
}
} // namespace
#undef Eigen
