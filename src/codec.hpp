#pragma once

#include <e8q/ivf_index.hpp>
#include "ivf_support.hpp"
#include "fast_layout.hpp"
#include "subbit.hpp"

namespace e8q::detail {
struct QueryTables {
    FastQuery fast;
    SubBitQuery subbit;
};

struct Codec {
    IndexConfig config;
    const FastLayout* layout;
    Rotation rotation;
    std::size_t padded_dim, blocks, code_stride;
    std::vector<Root> roots;

    Codec(IndexConfig options, const Rotation* shared = nullptr)
        : config(options), layout(options.bits_per_8d == 8 ? &select_fast_layout(options.entries) : nullptr),
          rotation(shared ? *shared : Rotation::fht_kac(options.dimension)),
          padded_dim(rotation.padded_dimension()), blocks(padded_dim / kBlockDim),
          code_stride((blocks * options.bits_per_8d + 7) / 8) {
        if (!config.num_clusters || config.num_clusters > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("invalid IVF cluster count");
        if (rotation.dimension() != config.dimension)
            throw std::invalid_argument("rotation and codec dimensions differ");
        if (config.bits_per_8d < 4 || config.bits_per_8d > 8 ||
            (!layout && config.entries != (config.bits_per_8d == 4 ? 16u : 0u)))
            throw std::invalid_argument("invalid code rate or lookup table length");
        roots = layout ? make_ca256_roots() : make_cfs_roots(config.bits_per_8d);

    }

    Factor encode_vector(float* residual, const float* rotated_centroid,
                         std::uint8_t* output) const {
        if (layout) return layout->encode_row(residual, rotated_centroid, padded_dim, output);
        for (std::size_t dim = 0; dim < padded_dim; ++dim) {
            residual[dim] -= rotated_centroid[dim];
        }
        std::vector<float> direction(padded_dim);
        std::fill_n(output, code_stride, 0);
        for (std::size_t b = 0; b < blocks; ++b) {
            float best = -std::numeric_limits<float>::infinity();
            std::uint8_t id = 0;
            for (std::size_t i = 0; i < roots.size(); ++i) {
                const float score = dot(residual + 8*b, roots[i].value.data(), 8);
                if (score > best) {
                    best = score;
                    id = static_cast<std::uint8_t>(i);
                }
            }
            write_bits(output, b*config.bits_per_8d, config.bits_per_8d, id);
            std::copy_n(roots[id].value.data(),8,direction.data()+8*b);
        }
        return direction_factor(residual,rotated_centroid,direction.data(),padded_dim);
    }

    const char* backend_name() const {
        if (layout) return layout->backend;
        if (config.bits_per_8d != 4) return "Packed FP32 lookup";
#if defined(E8Q_X86_KERNELS)
        if (__builtin_cpu_supports("avx2")) return "AVX2 PQ4 FastScan";
#elif defined(__aarch64__) && defined(__ARM_NEON)
        return "ARM NEON PQ4 FastScan";
#endif
        return "Portable PQ4 FastScan";
    }

    std::uint8_t code_at(const std::uint8_t* codes, std::size_t b) const {
        return layout ? codes[b] : read_bits(codes, b*config.bits_per_8d, config.bits_per_8d);
    }

    QueryTables build_query_tables(const float* query) const {
        QueryTables tables;
        if (layout) {
            tables.fast = prepare_fast(query, blocks, *layout);
        } else {
            tables.subbit = prepare_subbit(query, blocks, roots);
        }
        return tables;
    }

    float score_scalar(const std::uint8_t* codes, const QueryTables& tables) const {
        if (layout) return score_one(tables.fast, *layout, codes, blocks);
        const auto& sub = tables.subbit;
        if (config.bits_per_8d == 4) {
            std::int64_t sum = 0;
            for (std::size_t b = 0; b < blocks; ++b) sum += sub.nibbles[b*16+code_at(codes,b)];
            return sum * sub.scale;
        }
        float score;
        score_packed_rows(sub, codes, blocks, 1, code_stride, config.bits_per_8d, &score);
        return score;
    }

    // Bytes for one 64-candidate tile. PQ4 uses two packed 32-candidate groups.
    std::size_t tile_bytes() const {
        return config.bits_per_8d == 4 ? 32*blocks : 64*code_stride;
    }
    void pack_lane(std::uint8_t* tile, std::size_t lane, const std::uint8_t* codes) const {
        if (layout) {
            for (std::size_t b = 0; b < blocks; ++b) tile[b*64+lane] = layout->encode[codes[b]];
        } else if (config.bits_per_8d == 4) {
            auto* group = tile + (lane/32)*16*blocks;
            const unsigned shift = (lane%32)/16*4;
            for (std::size_t b = 0; b < blocks; ++b)
                group[b*16+lane%16] |= code_at(codes,b) << shift;
        } else {
            std::copy_n(codes, code_stride, tile + lane*code_stride);
        }
    }
    void score_tile(const QueryTables& tables, const std::uint8_t* tile,
                    std::size_t count, float* scores) const {
        if (layout) scan_fast_batch(tables.fast, *layout, tile, scores);
        else if (config.bits_per_8d == 4) scan_nibbles(tables.subbit, tile, blocks, scores);
        else score_packed_rows(tables.subbit, tile, blocks, count, code_stride,
                               config.bits_per_8d, scores);
    }
};
} // namespace e8q::detail
