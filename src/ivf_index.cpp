#include <e8q/ivf_index.hpp>

#include "e8_codebook.hpp"
#include "internal.hpp"
#include "ivf_support.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif


namespace e8q {
namespace {

using detail::dot;
using detail::DiskHeader;
using detail::kBlockDim;
using detail::kCfsSupports;
using detail::kDiskMagic;
using detail::kDiskVersion;
using detail::kInvSqrt2;
using detail::l2_sqr;
using detail::make_cfs_roots;
using detail::make_e8_240_roots;
using detail::norm_sqr;
using detail::pair_id;
using detail::popcount4;
using detail::popcount8;
using detail::round_up_power_of_two;
using detail::Root;
using detail::SearchBuffer;
using detail::read_bits;
using detail::read_vector;
using detail::write_bits;
using detail::write_vector;
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
using detail::avx2_lookup_4bit;
using detail::avx512_accumulate_split64;
using detail::has_avx2;
using detail::has_avx512_vbmi;
#endif

constexpr float kErrorConstant = 1.9F;
struct Factor {
    float add = 0.0F;
    float rescale = 0.0F;
    float error = 0.0F;
};

}  // namespace

struct IVFIndex::Impl {
    explicit Impl(IndexConfig index_config) : config(std::move(index_config)) {
        validate_config();
        padded_dim = round_up_power_of_two(config.dimension);
        blocks = padded_dim / kBlockDim;
        code_stride = (blocks * static_cast<std::size_t>(config.bits_per_8d) + 7U) / 8U;
        initialise_codebook();
        rotation_signs = detail::make_fht_kac_signs(padded_dim);
    }

    IndexConfig config;
    std::size_t padded_dim = 0;
    std::size_t blocks = 0;
    std::size_t code_stride = 0;
    std::size_t num_vectors = 0;
    std::vector<float> rotation_signs;
    std::vector<float> rotated_centroids;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> ids;
    std::vector<Factor> factors;
    std::vector<std::uint8_t> codes;
    std::vector<float> reordered_raw;
    // FastScan keeps an additional list-major structure-of-arrays layout.
    // Every list is padded to a SIMD batch so lookup kernels never decode
    // point-major bit streams on the search hot path.
    std::vector<std::uint64_t> fast_offsets;
    std::vector<std::uint32_t> fast_capacities;
    std::vector<std::uint8_t> fast_codes;
    std::vector<std::uint64_t> fast_batch_offsets;
    std::vector<std::uint8_t> fast_batch_data;
    std::vector<Root> roots;
    std::array<std::uint8_t, 256> basic_b_map{};

    struct QueryTables {
        std::vector<float> direct;
        // 5--7 bit modes combine two adjacent 8D LUTs into one lookup.
        std::vector<float> fused_pairs;
        std::vector<std::int8_t> nibble;
        std::vector<std::int8_t> split0;
        std::vector<std::int8_t> split1;
        float scale = 1.0F;
    };

    void validate_config() const {
        if (config.dimension == 0 || config.num_clusters == 0) {
            throw std::invalid_argument("E8Q dimension and num_clusters must be positive");
        }
        if (config.bits_per_8d < 4U || config.bits_per_8d > 8U) {
            throw std::invalid_argument("bits_per_8d must be in [4, 8]");
        }
        if (config.fastscan && config.bits_per_8d != 4U && config.bits_per_8d != 8U) {
            throw std::invalid_argument("fastscan is supported only for 4 or 8 bits_per_8d");
        }
    }

    [[nodiscard]] bool basic_8bit() const {
        return config.bits_per_8d == 8U && !config.fastscan;
    }

    [[nodiscard]] bool cfs_8bit_fastscan() const {
        return config.bits_per_8d == 8U && config.fastscan;
    }

    void initialise_codebook() {
        if (basic_8bit()) {
            roots = make_e8_240_roots(basic_b_map);
        } else if (cfs_8bit_fastscan()) {
            roots = detail::make_ca256_roots();
        } else {
            roots = make_cfs_roots(config.bits_per_8d);
        }
    }

    void rotate(const float* input, float* output) const {
        detail::fht_kac_rotate(input, config.dimension, padded_dim, rotation_signs, output);
    }

    [[nodiscard]] std::uint8_t quantize_basic_block(const float* block) const {
        std::array<float, 8> absolute{};
        std::size_t first = 0;
        std::size_t second = 1;
        float first_abs = -1.0F;
        float second_abs = -1.0F;
        float sum_abs = 0.0F;
        float min_abs = std::numeric_limits<float>::max();
        std::size_t min_dim = 0;
        std::uint8_t negative_mask = 0;

        for (std::size_t dim = 0; dim < 8; ++dim) {
            absolute[dim] = std::abs(block[dim]);
            sum_abs += absolute[dim];
            if (block[dim] < 0.0F) {
                negative_mask |= static_cast<std::uint8_t>(1U << dim);
            }
            if (absolute[dim] < min_abs) {
                min_abs = absolute[dim];
                min_dim = dim;
            }
            if (absolute[dim] > first_abs) {
                second_abs = first_abs;
                second = first;
                first_abs = absolute[dim];
                first = dim;
            } else if (absolute[dim] > second_abs) {
                second_abs = absolute[dim];
                second = dim;
            }
        }
        if (first > second) {
            std::swap(first, second);
        }
        const std::uint8_t a_signs = static_cast<std::uint8_t>(
            (block[first] >= 0.0F ? 2U : 0U) | (block[second] >= 0.0F ? 1U : 0U)
        );
        const std::uint8_t a_code = static_cast<std::uint8_t>(pair_id(first, second) * 4U + a_signs);
        const float a_score = std::abs(block[first]) + std::abs(block[second]);

        std::uint8_t b_mask = negative_mask;
        float b_score = 0.5F * sum_abs;
        if ((popcount8(b_mask) & 1U) != 0U) {
            b_mask ^= static_cast<std::uint8_t>(1U << min_dim);
            b_score -= min_abs;
        }
        const std::uint8_t b_code = basic_b_map[b_mask];
        return b_score > a_score ? b_code : a_code;
    }

    [[nodiscard]] std::uint8_t quantize_cfs_full_block(const float* block) const {
        std::array<float, 8> absolute{};
        for (std::size_t dim = 0; dim < 8; ++dim) {
            absolute[dim] = std::abs(block[dim]);
        }
        float best_score = -1.0F;
        std::uint8_t best_code = 0;
        for (std::uint8_t support = 0; support < 16; ++support) {
            float score = 0.0F;
            std::uint8_t signs = 0;
            for (std::size_t t = 0; t < 4; ++t) {
                const std::size_t dim = detail::kCa256Supports[support][t];
                score += absolute[dim];
                if (block[dim] >= 0.0F) {
                    signs |= static_cast<std::uint8_t>(1U << t);
                }
            }
            if (score > best_score) {
                best_score = score;
                best_code = static_cast<std::uint8_t>((support << 4U) | signs);
            }
        }
        return best_code;
    }

    [[nodiscard]] std::uint8_t quantize_lowbit_block(const float* block) const {
        float best_score = -std::numeric_limits<float>::infinity();
        std::uint8_t best_code = 0;
        for (std::size_t code = 0; code < roots.size(); ++code) {
            const float score = dot(block, roots[code].value.data(), 8);
            if (score > best_score) {
                best_score = score;
                best_code = static_cast<std::uint8_t>(code);
            }
        }
        return best_code;
    }

    [[nodiscard]] std::uint8_t quantize_block(const float* block) const {
        if (basic_8bit()) {
            return quantize_basic_block(block);
        }
        if (cfs_8bit_fastscan()) {
            return quantize_cfs_full_block(block);
        }
        return quantize_lowbit_block(block);
    }

    void write_code(std::size_t point, std::size_t block, std::uint8_t code) {
        write_bits(codes.data() + point * code_stride, block * config.bits_per_8d, config.bits_per_8d, code);
    }

    [[nodiscard]] std::uint8_t code(std::size_t point, std::size_t block) const {
        return read_bits(codes.data() + point * code_stride, block * config.bits_per_8d, config.bits_per_8d);
    }

    void build_fast_layout() {
        fast_offsets.clear();
        fast_capacities.clear();
        fast_codes.clear();
        fast_batch_offsets.clear();
        fast_batch_data.clear();
        if (!config.fastscan) return;

        if (config.bits_per_8d == 4U) {
            fast_offsets.assign(config.num_clusters + 1U, 0U);
            fast_capacities.assign(config.num_clusters, 0U);
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                const std::size_t length = offsets[cluster + 1U] - offsets[cluster];
                const std::size_t capacity = (length + 63U) / 64U * 64U;
                fast_capacities[cluster] = static_cast<std::uint32_t>(capacity);
                fast_offsets[cluster + 1U] = fast_offsets[cluster] + capacity * blocks;
            }
            fast_codes.assign(static_cast<std::size_t>(fast_offsets.back()), 0U);
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                const std::size_t begin = offsets[cluster];
                const std::size_t length = offsets[cluster + 1U] - begin;
                const std::size_t capacity = fast_capacities[cluster];
                std::uint8_t* packed_list = fast_codes.data() + fast_offsets[cluster];
                for (std::size_t block = 0; block < blocks; ++block) {
                    for (std::size_t local = 0; local < length; ++local) {
                        packed_list[block * capacity + local] = code(begin + local, block);
                    }
                }
            }
        }

        if (!cfs_8bit_fastscan()) return;
        const std::size_t batch_bytes = fast_batch_bytes();
        fast_batch_offsets.assign(config.num_clusters + 1U, 0U);
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            const std::size_t length = offsets[cluster + 1U] - offsets[cluster];
            fast_batch_offsets[cluster + 1U] =
                fast_batch_offsets[cluster] + ((length + 63U) / 64U) * batch_bytes;
        }
        fast_batch_data.assign(static_cast<std::size_t>(fast_batch_offsets.back()), 0U);
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            const std::size_t begin = offsets[cluster];
            const std::size_t length = offsets[cluster + 1U] - begin;
            const std::size_t batch_count = (length + 63U) / 64U;
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                std::uint8_t* data = fast_batch_data.data() + fast_batch_offsets[cluster] + batch * batch_bytes;
                std::uint8_t* batch_codes = data;
                auto* batch_add = reinterpret_cast<float*>(batch_codes + blocks * 64U);
                auto* batch_rescale = batch_add + 64U;
                auto* batch_error = batch_rescale + 64U;
                auto* batch_ids = reinterpret_cast<std::uint32_t*>(batch_error + 64U);
                const std::size_t valid = std::min<std::size_t>(64U, length - batch * 64U);
                for (std::size_t lane = 0; lane < valid; ++lane) {
                    const std::size_t point = begin + batch * 64U + lane;
                    batch_add[lane] = factors[point].add;
                    batch_rescale[lane] = factors[point].rescale;
                    batch_error[lane] = factors[point].error;
                    batch_ids[lane] = ids[point];
                    for (std::size_t block = 0; block < blocks; ++block) {
                        batch_codes[block * 64U + lane] = code(point, block);
                    }
                }
            }
        }
    }

    [[nodiscard]] std::size_t fast_batch_bytes() const {
        return blocks * 64U + sizeof(float) * 64U * 3U + sizeof(std::uint32_t) * 64U;
    }

    [[nodiscard]] const Root& root_for_code(std::uint8_t code) const {
        return roots.at(code);
    }

    Factor encode_vector(const float* rotated_vector, const float* rotated_centroid, std::size_t point) {
        std::vector<float> residual(padded_dim);
        std::vector<float> quantized(padded_dim, 0.0F);
        for (std::size_t dim = 0; dim < padded_dim; ++dim) {
            residual[dim] = rotated_vector[dim] - rotated_centroid[dim];
        }
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto current_code = quantize_block(residual.data() + block * 8U);
            write_code(point, block, current_code);
            const auto& root = root_for_code(current_code);
            std::copy(root.value.begin(), root.value.end(), quantized.begin() + static_cast<std::ptrdiff_t>(block * 8U));
        }
        const float residual_norm_sqr = norm_sqr(residual.data(), padded_dim);
        float ip = dot(residual.data(), quantized.data(), padded_dim);
        if (std::abs(ip) < std::numeric_limits<float>::min()) {
            ip = std::copysign(std::numeric_limits<float>::min(), ip == 0.0F ? 1.0F : ip);
        }
        const float quantized_norm_sqr = norm_sqr(quantized.data(), padded_dim);
        float ratio = (residual_norm_sqr * quantized_norm_sqr) / (ip * ip) - 1.0F;
        ratio = std::max(0.0F, ratio);
        const float confidence = std::sqrt(residual_norm_sqr) * kErrorConstant *
            std::sqrt(ratio / static_cast<float>(std::max<std::size_t>(1, padded_dim - 1U)));
        const float centroid_ip = dot(rotated_centroid, quantized.data(), padded_dim);
        return {
            residual_norm_sqr + 2.0F * residual_norm_sqr * centroid_ip / ip,
            -2.0F * residual_norm_sqr / ip,
            2.0F * confidence,
        };
    }

    QueryTables build_query_tables(const float* rotated_query) const {
        QueryTables table;
        if (cfs_8bit_fastscan()) {
            table.split0.assign(blocks * 64U, 0);
            table.split1.assign(blocks * 64U, 0);
            std::vector<float> partial0(blocks * 64U, 0.0F);
            std::vector<float> partial1(blocks * 64U, 0.0F);
            float partial_max = 0.0F;
            for (std::size_t block = 0; block < blocks; ++block) {
                const float* query_block = rotated_query + block * 8U;
                for (std::uint8_t support = 0; support < 16; ++support) {
                    for (std::uint8_t signs = 0; signs < 4; ++signs) {
                        float lhs = 0.0F;
                        float rhs = 0.0F;
                        for (std::size_t t = 0; t < 2; ++t) {
                            const float sign = ((signs >> t) & 1U) != 0U ? 1.0F : -1.0F;
                            lhs += sign * query_block[detail::kCa256Supports[support][t]] * kInvSqrt2;
                            rhs += sign * query_block[detail::kCa256Supports[support][t + 2U]] * kInvSqrt2;
                        }
                        const std::size_t index = (static_cast<std::size_t>(support) << 2U) | signs;
                        partial0[block * 64U + index] = lhs;
                        partial1[block * 64U + index] = rhs;
                        partial_max = std::max({partial_max, std::abs(lhs), std::abs(rhs)});
                    }
                }
            }
            table.scale = partial_max > 0.0F ? partial_max / 63.0F : 1.0F;
            for (std::size_t i = 0; i < table.split0.size(); ++i) {
                table.split0[i] = static_cast<std::int8_t>(std::clamp(
                    static_cast<int>(std::lrint(partial0[i] / table.scale)), -63, 63
                ));
                table.split1[i] = static_cast<std::int8_t>(std::clamp(
                    static_cast<int>(std::lrint(partial1[i] / table.scale)), -63, 63
                ));
            }
            return table;
        }
        table.direct.resize(blocks * roots.size());
        float max_abs = 0.0F;
        for (std::size_t block = 0; block < blocks; ++block) {
            for (std::size_t root = 0; root < roots.size(); ++root) {
                const float value = dot(rotated_query + block * 8U, roots[root].value.data(), 8);
                table.direct[block * roots.size() + root] = value;
                max_abs = std::max(max_abs, std::abs(value));
            }
        }
        table.scale = max_abs > 0.0F ? max_abs / 63.0F : 1.0F;

        if (config.bits_per_8d >= 5U && config.bits_per_8d <= 7U) {
            const std::size_t cardinality = roots.size();
            const std::size_t pair_cardinality = cardinality * cardinality;
            const std::size_t pair_count = blocks / 2U;
            table.fused_pairs.resize(pair_count * pair_cardinality);
            for (std::size_t pair = 0; pair < pair_count; ++pair) {
                const std::size_t first_block = pair * 2U;
                for (std::size_t first = 0; first < cardinality; ++first) {
                    for (std::size_t second = 0; second < cardinality; ++second) {
                        const std::size_t fused_code = first * cardinality + second;
                        table.fused_pairs[pair * pair_cardinality + fused_code] =
                            table.direct[first_block * cardinality + first] +
                            table.direct[(first_block + 1U) * cardinality + second];
                    }
                }
            }
        }

        if (config.fastscan && config.bits_per_8d == 4U) {
            table.nibble.resize(blocks * 16U);
            for (std::size_t i = 0; i < table.nibble.size(); ++i) {
                const int value = static_cast<int>(std::lrint(table.direct[i] / table.scale));
                table.nibble[i] = static_cast<std::int8_t>(std::clamp(value, -63, 63));
            }
        }
        return table;
    }

    [[nodiscard]] float score_scalar(std::size_t point, const QueryTables& table) const {
        if (!table.fused_pairs.empty()) {
            const std::size_t cardinality = roots.size();
            const std::size_t pair_cardinality = cardinality * cardinality;
            float sum = 0.0F;
            std::size_t block = 0;
            for (; block + 1U < blocks; block += 2U) {
                const std::size_t fused_code =
                    static_cast<std::size_t>(code(point, block)) * cardinality + code(point, block + 1U);
                sum += table.fused_pairs[(block / 2U) * pair_cardinality + fused_code];
            }
            if (block < blocks) {
                sum += table.direct[block * cardinality + code(point, block)];
            }
            return sum;
        }
        float sum = 0.0F;
        for (std::size_t block = 0; block < blocks; ++block) {
            sum += table.direct[block * roots.size() + code(point, block)];
        }
        return sum;
    }

    void score_4bit_fast(
        const std::uint8_t* packed_list, std::size_t capacity, std::size_t count,
        const QueryTables& table, std::vector<float>& output
    ) const {
        output.assign(count, 0.0F);
        if (table.nibble.empty()) {
            for (std::size_t block = 0; block < blocks; ++block) {
                for (std::size_t i = 0; i < count; ++i) {
                    output[i] += table.direct[block * 16U + packed_list[block * capacity + i]];
                }
            }
            return;
        }
        std::vector<std::int16_t> accum(count, 0);
        for (std::size_t block = 0; block < blocks; ++block) {
            std::size_t lane = 0;
            for (; lane + 32U <= count; lane += 32U) {
                const std::uint8_t* code_lanes = packed_list + block * capacity + lane;
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
                if (has_avx2()) {
                    avx2_lookup_4bit(table.nibble.data() + block * 16U, code_lanes, accum.data() + lane);
                    continue;
                }
#endif
                for (std::size_t i = 0; i < 32U; ++i) accum[lane + i] += table.nibble[block * 16U + code_lanes[i]];
            }
            for (; lane < count; ++lane) {
                accum[lane] += table.nibble[block * 16U + packed_list[block * capacity + lane]];
            }
        }
        for (std::size_t i = 0; i < count; ++i) output[i] = static_cast<float>(accum[i]) * table.scale;
    }

    void score_range(
        std::size_t start, std::size_t count, std::size_t cluster,
        const QueryTables& table, std::vector<float>& output
    ) const {
        if (config.fastscan && config.bits_per_8d == 4U) {
            score_4bit_fast(
                fast_codes.data() + fast_offsets[cluster], fast_capacities[cluster], count, table, output
            );
        } else {
            output.resize(count);
            for (std::size_t i = 0; i < count; ++i) output[i] = score_scalar(start + i, table);
        }
    }

    template <std::size_t ExactDimension = 0U>
    void fast_scan_lowerbound_exact(
        std::size_t cluster,
        float cluster_distance,
        const QueryTables& table,
        const float* query,
        SearchBuffer& results
    ) const {
        const std::size_t begin = offsets[cluster];
        const std::size_t count = offsets[cluster + 1U] - begin;
        const std::size_t batch_bytes = fast_batch_bytes();
        const float query_centroid_norm = std::sqrt(cluster_distance);
        for (std::size_t batch = 0; batch < count; batch += 64U) {
            const std::size_t valid = std::min<std::size_t>(64U, count - batch);
            const std::uint8_t* batch_data = fast_batch_data.data() + fast_batch_offsets[cluster] +
                (batch / 64U) * batch_bytes;
            const std::uint8_t* batch_codes = batch_data;
            const auto* batch_add = reinterpret_cast<const float*>(batch_codes + blocks * 64U);
            const auto* batch_rescale = batch_add + 64U;
            const auto* batch_error = batch_rescale + 64U;
            const auto* batch_ids = reinterpret_cast<const std::uint32_t*>(batch_error + 64U);
            alignas(64) std::int16_t accumulated[64];
            alignas(64) float lower_bounds[64];
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
            if (has_avx512_vbmi()) {
                avx512_accumulate_split64(
                    table.split0.data(), table.split1.data(), batch_codes, blocks, accumulated
                );
            } else
#endif
            {
                std::fill_n(accumulated, 64U, static_cast<std::int16_t>(0));
                for (std::size_t block = 0; block < blocks; ++block) {
                    const std::uint8_t* block_codes = batch_codes + block * 64U;
                    for (std::size_t lane = 0; lane < valid; ++lane) {
                        const std::uint8_t current = block_codes[lane];
                        const std::size_t support = current >> 4U;
                        const std::size_t signs = current & 0x0FU;
                        accumulated[lane] +=
                            table.split0[block * 64U + (support << 2U) + (signs & 0x03U)] +
                            table.split1[block * 64U + (support << 2U) + (signs >> 2U)];
                    }
                }
            }
            for (std::size_t lane = 0; lane < valid; ++lane) {
                const float estimate = batch_add[lane] + cluster_distance +
                    batch_rescale[lane] * static_cast<float>(accumulated[lane]) * table.scale;
                lower_bounds[lane] = estimate - batch_error[lane] * query_centroid_norm;
            }
            float threshold = results.threshold();
            for (std::size_t lane = 0; lane < valid; ++lane) {
                const std::size_t point = begin + batch + lane;
                if (lower_bounds[lane] < threshold) {
                    float exact;
#if defined(E8Q_HAS_TARGETED_X86_L2)
                    if constexpr (ExactDimension != 0U) {
                        exact = detail::l2_sqr_avx2_fixed<ExactDimension>(
                            query, reordered_raw.data() + point * ExactDimension
                        );
                    } else
#endif
                    {
                        exact = l2_sqr(
                            query, reordered_raw.data() + point * config.dimension,
                            config.dimension
                        );
                    }
                    results.insert(batch_ids[lane], exact);
                    threshold = results.threshold();
                }
            }
        }
    }

    void dispatch_fast_scan_lowerbound_exact(
        std::size_t cluster,
        float cluster_distance,
        const QueryTables& table,
        const float* query,
        SearchBuffer& results
    ) const {
#if defined(E8Q_HAS_TARGETED_X86_L2)
        if (detail::has_avx2_l2()) {
#define E8Q_FAST_SCAN_EXACT_CASE(Dimension)                                      \
    case Dimension:                                                              \
        fast_scan_lowerbound_exact<Dimension>(                                   \
            cluster, cluster_distance, table, query, results);                   \
        return
            switch (config.dimension) {
                E8Q_FAST_SCAN_EXACT_CASE(64U);
                E8Q_FAST_SCAN_EXACT_CASE(96U);
                E8Q_FAST_SCAN_EXACT_CASE(100U);
                E8Q_FAST_SCAN_EXACT_CASE(128U);
                E8Q_FAST_SCAN_EXACT_CASE(200U);
                E8Q_FAST_SCAN_EXACT_CASE(256U);
                E8Q_FAST_SCAN_EXACT_CASE(384U);
                E8Q_FAST_SCAN_EXACT_CASE(420U);
                E8Q_FAST_SCAN_EXACT_CASE(512U);
                E8Q_FAST_SCAN_EXACT_CASE(768U);
                E8Q_FAST_SCAN_EXACT_CASE(960U);
                E8Q_FAST_SCAN_EXACT_CASE(1024U);
                E8Q_FAST_SCAN_EXACT_CASE(1536U);
                E8Q_FAST_SCAN_EXACT_CASE(2048U);
                default: break;
            }
#undef E8Q_FAST_SCAN_EXACT_CASE
        }
#endif
        fast_scan_lowerbound_exact(
            cluster, cluster_distance, table, query, results
        );
    }

#if defined(E8Q_HAS_TARGETED_X86_L2)
    template <std::size_t Dimension>
    __attribute__((target("avx2"))) void fill_cluster_distances_avx2(
        const float* rotated_query,
        std::vector<std::pair<float, std::uint32_t>>& distances
    ) const {
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            distances[cluster] = {
                detail::l2_sqr_avx2_fixed<Dimension>(
                    rotated_query, rotated_centroids.data() + cluster * Dimension
                ),
                static_cast<std::uint32_t>(cluster)
            };
        }
    }
#endif

    [[nodiscard]] std::vector<std::pair<float, std::uint32_t>> nearest_clusters(
        const float* rotated_query, std::size_t nprobe
    ) const {
        std::vector<std::pair<float, std::uint32_t>> distances(config.num_clusters);
        bool filled = false;
#if defined(E8Q_HAS_TARGETED_X86_L2)
        if (detail::has_avx2_l2()) {
#define E8Q_FILL_CLUSTER_CASE(Dimension)                                  \
    case Dimension:                                                       \
        fill_cluster_distances_avx2<Dimension>(rotated_query, distances); \
        filled = true;                                                    \
        break
            switch (padded_dim) {
                E8Q_FILL_CLUSTER_CASE(64U);
                E8Q_FILL_CLUSTER_CASE(128U);
                E8Q_FILL_CLUSTER_CASE(256U);
                E8Q_FILL_CLUSTER_CASE(512U);
                E8Q_FILL_CLUSTER_CASE(1024U);
                E8Q_FILL_CLUSTER_CASE(2048U);
                default: break;
            }
#undef E8Q_FILL_CLUSTER_CASE
        }
#endif
        if (!filled) {
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                distances[cluster] = {
                    l2_sqr(
                        rotated_query, rotated_centroids.data() + cluster * padded_dim, padded_dim
                    ),
                    static_cast<std::uint32_t>(cluster)
                };
            }
        }
        nprobe = std::min(nprobe, config.num_clusters);
        std::partial_sort(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(nprobe), distances.end());
        distances.resize(nprobe);
        return distances;
    }

    void search_estimate_only(
        const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* output_ids, float* output_distances
    ) const {
        if (config.bits_per_8d == 8U) {
            search_lowerbound_exact(query, k, nprobe, output_ids, output_distances);
            return;
        }
        std::vector<float> rotated_query(padded_dim);
        rotate(query, rotated_query.data());
        QueryTables table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        SearchBuffer results(k);
        std::vector<float> scores;
        for (const auto& cluster : clusters) {
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            score_range(begin, end - begin, cluster.second, table, scores);
            for (std::size_t local = 0; local < scores.size(); ++local) {
                const std::size_t point = begin + local;
                const float estimate =
                    factors[point].add + cluster.first + factors[point].rescale * scores[local];
                results.insert(ids[point], estimate);
            }
        }
        results.copy_results(output_ids, output_distances);
    }

    void search_lowerbound_exact(
        const float* query,
        std::size_t k,
        std::size_t nprobe,
        std::uint32_t* output_ids,
        float* output_distances
    ) const {
        if (config.bits_per_8d != 8U) {
            throw std::logic_error("lower-bound exact search is defined only for 8 bits_per_8d");
        }
        std::vector<float> rotated_query(padded_dim);
        rotate(query, rotated_query.data());
        QueryTables table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        SearchBuffer results(k);
        std::vector<float> scores;
        for (const auto& cluster : clusters) {
            if (cfs_8bit_fastscan()) {
                dispatch_fast_scan_lowerbound_exact(
                    cluster.second, cluster.first, table, query, results
                );
                continue;
            }
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            score_range(begin, end - begin, cluster.second, table, scores);
            const float query_centroid_norm = std::sqrt(cluster.first);
            for (std::size_t local = 0; local < scores.size(); ++local) {
                const std::size_t point = begin + local;
                const float estimate =
                    factors[point].add + cluster.first + factors[point].rescale * scores[local];
                const float lower_bound = estimate - factors[point].error * query_centroid_norm;
                const float threshold = results.threshold();
                if (lower_bound < threshold) {
                    const float exact = l2_sqr(
                        query, reordered_raw.data() + point * config.dimension, config.dimension
                    );
                    results.insert(ids[point], exact);
                }
            }
        }
        results.copy_results(output_ids, output_distances);
    }
};

IVFIndex::IVFIndex(IndexConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
IVFIndex::~IVFIndex() = default;
IVFIndex::IVFIndex(IVFIndex&&) noexcept = default;
IVFIndex& IVFIndex::operator=(IVFIndex&&) noexcept = default;

void IVFIndex::build(
    const float* base_vectors,
    std::size_t vector_count,
    const float* centroids,
    const std::uint32_t* cluster_ids,
    std::size_t num_threads
) {
    if (base_vectors == nullptr || centroids == nullptr || cluster_ids == nullptr || vector_count == 0U) {
        throw std::invalid_argument("build requires non-empty base vectors, centroids, and assignments");
    }
    auto& index = *impl_;
    index.num_vectors = vector_count;
    index.rotated_centroids.assign(index.config.num_clusters * index.padded_dim, 0.0F);
    for (std::size_t cluster = 0; cluster < index.config.num_clusters; ++cluster) {
        index.rotate(centroids + cluster * index.config.dimension, index.rotated_centroids.data() + cluster * index.padded_dim);
    }

    index.offsets.assign(index.config.num_clusters + 1U, 0U);
    for (std::size_t vector = 0; vector < vector_count; ++vector) {
        if (cluster_ids[vector] >= index.config.num_clusters) {
            throw std::invalid_argument("cluster assignment is outside num_clusters");
        }
        ++index.offsets[cluster_ids[vector] + 1U];
    }
    std::partial_sum(index.offsets.begin(), index.offsets.end(), index.offsets.begin());
    std::vector<std::uint32_t> positions(index.offsets.begin(), index.offsets.end() - 1);
    std::vector<std::size_t> reordered_position(vector_count);
    for (std::size_t vector = 0; vector < vector_count; ++vector) {
        reordered_position[vector] = positions[cluster_ids[vector]]++;
    }

    index.ids.assign(vector_count, 0U);
    index.factors.assign(vector_count, {});
    index.codes.assign(vector_count * index.code_stride, 0U);
    if (index.config.bits_per_8d == 8U) {
        index.reordered_raw.assign(vector_count * index.config.dimension, 0.0F);
    } else {
        index.reordered_raw.clear();
    }

#ifdef _OPENMP
    if (num_threads > 0U) omp_set_num_threads(static_cast<int>(num_threads));
#pragma omp parallel for
#endif
    for (std::int64_t vector = 0; vector < static_cast<std::int64_t>(vector_count); ++vector) {
        const auto source = static_cast<std::size_t>(vector);
        const std::size_t target = reordered_position[source];
        const std::uint32_t cluster = cluster_ids[source];
        std::vector<float> rotated(index.padded_dim);
        index.rotate(base_vectors + source * index.config.dimension, rotated.data());
        index.ids[target] = static_cast<std::uint32_t>(source);
        if (!index.reordered_raw.empty()) {
            std::copy_n(
                base_vectors + source * index.config.dimension,
                index.config.dimension,
                index.reordered_raw.data() + target * index.config.dimension
            );
        }
        index.factors[target] = index.encode_vector(
            rotated.data(), index.rotated_centroids.data() + static_cast<std::size_t>(cluster) * index.padded_dim, target
        );
    }
    index.build_fast_layout();
}

void IVFIndex::build(
    const float* base_vectors,
    std::size_t vector_count,
    std::size_t num_threads,
    std::size_t kmeans_iterations
) {
    const auto trained = detail::train_ivf_l2(
        impl_->config, base_vectors, vector_count, num_threads, kmeans_iterations
    );
    build(base_vectors, vector_count, trained.centroids.data(), trained.assignments.data(), num_threads);
}

void IVFIndex::save(const std::string& path) const {
    const auto& index = *impl_;
    if (index.num_vectors == 0U) throw std::logic_error("cannot save an empty E8Q index");
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("failed to open E8Q index for writing: " + path);
    DiskHeader header{};
    std::memcpy(header.magic, kDiskMagic, sizeof(kDiskMagic));
    header.version = kDiskVersion;
    header.dimension = index.config.dimension;
    header.padded_dimension = index.padded_dim;
    header.num_clusters = index.config.num_clusters;
    header.num_vectors = index.num_vectors;
    header.code_stride = index.code_stride;
    header.bits_per_8d = index.config.bits_per_8d;
    header.fastscan = index.config.fastscan ? 1U : 0U;
    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    write_vector(output, index.rotation_signs);
    write_vector(output, index.rotated_centroids);
    write_vector(output, index.offsets);
    write_vector(output, index.ids);
    write_vector(output, index.factors);
    write_vector(output, index.codes);
    write_vector(output, index.reordered_raw);
    write_vector(output, index.fast_offsets);
    write_vector(output, index.fast_capacities);
    write_vector(output, index.fast_codes);
    write_vector(output, index.fast_batch_offsets);
    write_vector(output, index.fast_batch_data);
    if (!output) throw std::runtime_error("failed while writing E8Q index: " + path);
}

IVFIndex IVFIndex::load(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("failed to open E8Q index: " + path);
    DiskHeader header{};
    input.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!input || std::memcmp(header.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 || header.version != kDiskVersion) {
        throw std::runtime_error("unsupported or corrupt E8Q index: " + path);
    }
    IVFIndex output({
        static_cast<std::size_t>(header.dimension),
        static_cast<std::size_t>(header.num_clusters),
        header.bits_per_8d,
        header.fastscan != 0U,
    });
    auto& index = *output.impl_;
    if (header.padded_dimension != index.padded_dim || header.code_stride != index.code_stride) {
        throw std::runtime_error("E8Q index rotation or code layout is incompatible with this build");
    }
    index.num_vectors = static_cast<std::size_t>(header.num_vectors);
    index.rotation_signs = read_vector<float>(input);
    index.rotated_centroids = read_vector<float>(input);
    index.offsets = read_vector<std::uint32_t>(input);
    index.ids = read_vector<std::uint32_t>(input);
    index.factors = read_vector<Factor>(input);
    index.codes = read_vector<std::uint8_t>(input);
    index.reordered_raw = read_vector<float>(input);
    index.fast_offsets = read_vector<std::uint64_t>(input);
    index.fast_capacities = read_vector<std::uint32_t>(input);
    index.fast_codes = read_vector<std::uint8_t>(input);
    index.fast_batch_offsets = read_vector<std::uint64_t>(input);
    index.fast_batch_data = read_vector<std::uint8_t>(input);
    if (!input || index.rotation_signs.size() != detail::kFhtKacRounds * index.padded_dim ||
        index.rotated_centroids.size() != index.config.num_clusters * index.padded_dim ||
        index.offsets.size() != index.config.num_clusters + 1U || index.ids.size() != index.num_vectors ||
        index.factors.size() != index.num_vectors || index.codes.size() != index.num_vectors * index.code_stride ||
        index.reordered_raw.size() != (index.config.bits_per_8d == 8U ? index.num_vectors * index.config.dimension : 0U) ||
        index.offsets.back() != index.num_vectors ||
        (index.config.fastscan && index.config.bits_per_8d == 4U &&
            (index.fast_offsets.size() != index.config.num_clusters + 1U ||
            index.fast_capacities.size() != index.config.num_clusters ||
            index.fast_offsets.back() != index.fast_codes.size())) ||
        (index.cfs_8bit_fastscan() &&
            (index.fast_batch_offsets.size() != index.config.num_clusters + 1U ||
             index.fast_batch_offsets.back() != index.fast_batch_data.size() ||
             !index.fast_offsets.empty() || !index.fast_capacities.empty() ||
             !index.fast_codes.empty())) ||
        (!index.cfs_8bit_fastscan() && (!index.fast_batch_offsets.empty() || !index.fast_batch_data.empty())) ||
        (!index.config.fastscan && (!index.fast_offsets.empty() || !index.fast_capacities.empty() || !index.fast_codes.empty()))) {
        throw std::runtime_error("corrupt E8Q index payload: " + path);
    }
    return output;
}

void IVFIndex::search(
    const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* ids, float* distances
) const {
    if (query == nullptr || ids == nullptr || k == 0U || nprobe == 0U) {
        throw std::invalid_argument("search requires a query, positive k/nprobe, and output IDs");
    }
    impl_->search_estimate_only(query, k, nprobe, ids, distances);
}

const IndexConfig& IVFIndex::config() const noexcept { return impl_->config; }
std::size_t IVFIndex::size() const noexcept { return impl_->num_vectors; }
std::size_t IVFIndex::padded_dimension() const noexcept { return impl_->padded_dim; }

}  // namespace e8q
