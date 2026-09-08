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

using detail::DiskHeader;
using detail::dot;
using detail::kBlockDim;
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
using detail::read_bits;
using detail::read_vector;
using detail::Root;
using detail::round_up_power_of_two;
using detail::SearchBuffer;
using detail::write_bits;
using detail::write_vector;
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
using detail::avx2_accumulate_4bit;
using detail::avx512_accumulate_split64;
using detail::has_avx2;
using detail::has_avx512_vbmi;
#endif

constexpr float kErrorConstant = 1.9F;

// The affine estimator is add + coarse_distance + rescale * <q, code>.
// error stores the data-side confidence term used by the lower-bound gate.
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
    // FastScan layouts are derived from canonical codes and rebuilt after load.
    // Lists are padded to complete SIMD batches to keep decoding off the hot
    // path.
    std::vector<std::uint64_t> fast_offsets;
    std::vector<std::uint8_t> fast_codes;
    std::vector<std::uint64_t> fast_batch_offsets;
    std::vector<std::uint8_t> fast_batch_codes;

    struct alignas(64) FastBatchMetadata {
        std::array<float, 64> add{};
        std::array<float, 64> rescale{};
        std::array<float, 64> error{};
        std::array<std::uint32_t, 64> ids{};
    };
    std::vector<FastBatchMetadata> fast_batch_metadata;
    std::vector<Root> roots;
    std::array<std::uint8_t, 256> basic_b_map{};

    struct QueryTables {
        std::vector<float> direct;
        std::vector<std::int8_t> nibble;
        std::vector<std::int8_t> split0;
        std::vector<std::int8_t> split1;
        float scale = 1.0F;
    };

    void validate_config() const {
        if (config.dimension == 0 || config.num_clusters == 0) {
            throw std::invalid_argument("E8Q dimension and num_clusters must be positive");
        }
        if (config.num_clusters > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("num_clusters exceeds the E8Q index ID range");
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

    [[nodiscard]] bool ca256_fastscan() const {
        return config.bits_per_8d == 8U && config.fastscan;
    }

    void initialise_codebook() {
        if (basic_8bit()) {
            roots = make_e8_240_roots(basic_b_map);
        } else if (ca256_fastscan()) {
            roots = detail::make_ca256_roots();
        } else {
            roots = make_cfs_roots(config.bits_per_8d);
        }
    }

    void rotate(const float* input, float* output) const {
        detail::fht_kac_rotate(input, config.dimension, padded_dim, rotation_signs, output);
    }

    // The best Type-I root uses the two largest coordinates. The best Type-II
    // root follows the sign pattern, with one minimum-magnitude parity repair.
    [[nodiscard]] std::uint8_t quantize_basic_block(const float* block) const {
        std::size_t first = 0;
        std::size_t second = 1;
        float first_abs = -1.0F;
        float second_abs = -1.0F;
        float sum_abs = 0.0F;
        float min_abs = std::numeric_limits<float>::max();
        std::size_t min_dim = 0;
        std::uint8_t negative_mask = 0;

        for (std::size_t dim = 0; dim < 8; ++dim) {
            const float absolute = std::abs(block[dim]);
            sum_abs += absolute;
            if (block[dim] < 0.0F) {
                negative_mask |= static_cast<std::uint8_t>(1U << dim);
            }
            if (absolute < min_abs) {
                min_abs = absolute;
                min_dim = dim;
            }
            if (absolute > first_abs) {
                second_abs = first_abs;
                second = first;
                first_abs = absolute;
                first = dim;
            } else if (absolute > second_abs) {
                second_abs = absolute;
                second = dim;
            }
        }
        if (first > second) {
            std::swap(first, second);
        }
        const std::uint8_t a_signs = static_cast<std::uint8_t>((block[first] >= 0.0F ? 2U : 0U) |
                                                               (block[second] >= 0.0F ? 1U : 0U));
        const std::uint8_t a_code =
            static_cast<std::uint8_t>(pair_id(first, second) * 4U + a_signs);
        const float a_score = first_abs + second_abs;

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
        float l1_norm = 0.0F;
        for (std::size_t dim = 0; dim < 8; ++dim) {
            absolute[dim] = std::abs(block[dim]);
            l1_norm += absolute[dim];
        }
        float best_score = -1.0F;
        std::uint8_t best_support = 0;
        // Only one support sum per complementary pair is needed.
        for (std::uint8_t pair = 0; pair < 8; ++pair) {
            const std::uint8_t support = static_cast<std::uint8_t>(pair * 2U);
            float score = 0.0F;
            for (std::size_t t = 0; t < 4; ++t) {
                const std::size_t dim = detail::kCfsSupports[support][t];
                score += absolute[dim];
            }
            if (score > best_score) {
                best_score = score;
                best_support = support;
            }
            const float complement_score = l1_norm - score;
            if (complement_score > best_score) {
                best_score = complement_score;
                best_support = static_cast<std::uint8_t>(support + 1U);
            }
        }
        std::uint8_t signs = 0;
        for (std::size_t t = 0; t < 4; ++t) {
            const std::size_t dim = detail::kCfsSupports[best_support][t];
            if (block[dim] >= 0.0F) signs |= static_cast<std::uint8_t>(1U << t);
        }
        return static_cast<std::uint8_t>((best_support << 4U) | signs);
    }

    [[nodiscard]] std::uint8_t quantize_lowbit_block(const float* block) const {
        const std::size_t retained_blocks = static_cast<std::size_t>(1U)
                                            << (config.bits_per_8d - 4U);
        float best_score = -std::numeric_limits<float>::infinity();
        std::uint8_t best_code = 0;

        // Each retained block contains both complementary supports and one
        // sign-parity class, preserving coordinate and antipodal symmetry.
        for (std::size_t retained = 0; retained < retained_blocks; ++retained) {
            const std::uint8_t pair = static_cast<std::uint8_t>(retained & 7U);
            const std::size_t required_parity = retained / 8U;
            for (std::uint8_t side = 0; side < 2U; ++side) {
                const std::uint8_t support = static_cast<std::uint8_t>(2U * pair + side);
                float absolute_sum = 0.0F;
                float minimum_absolute = std::numeric_limits<float>::max();
                std::size_t minimum_position = 0;
                std::uint8_t signs = 0;
                for (std::size_t position = 0; position < 4U; ++position) {
                    const std::size_t dim = detail::kCfsSupports[support][position];
                    const float absolute = std::abs(block[dim]);
                    absolute_sum += absolute;
                    if (absolute < minimum_absolute) {
                        minimum_absolute = absolute;
                        minimum_position = position;
                    }
                    if (block[dim] < 0.0F) signs |= static_cast<std::uint8_t>(1U << position);
                }
                float score = absolute_sum;
                if ((popcount4(signs) & 1U) != required_parity) {
                    signs ^= static_cast<std::uint8_t>(1U << minimum_position);
                    score -= 2.0F * minimum_absolute;
                }
                score *= kInvSqrt2;
                if (score > best_score) {
                    std::uint8_t parity_rank = 0;
                    for (std::uint8_t mask = 0; mask < signs; ++mask) {
                        if ((popcount4(mask) & 1U) == required_parity) ++parity_rank;
                    }
                    best_score = score;
                    best_code = static_cast<std::uint8_t>(
                        retained * 16U + static_cast<std::size_t>(side) * 8U + parity_rank);
                }
            }
        }
        return best_code;
    }

    [[nodiscard]] std::uint8_t quantize_block(const float* block) const {
        if (basic_8bit()) {
            return quantize_basic_block(block);
        }
        if (ca256_fastscan()) {
            return quantize_cfs_full_block(block);
        }
        return quantize_lowbit_block(block);
    }

    void write_code(std::size_t point, std::size_t block, std::uint8_t code) {
        if (config.bits_per_8d == 8U) {
            codes[point * code_stride + block] = code;
            return;
        }
        write_bits(codes.data() + point * code_stride, block * config.bits_per_8d,
                   config.bits_per_8d, code);
    }

    [[nodiscard]] std::uint8_t code(std::size_t point, std::size_t block) const {
        if (config.bits_per_8d == 8U) return codes[point * code_stride + block];
        return read_bits(codes.data() + point * code_stride, block * config.bits_per_8d,
                         config.bits_per_8d);
    }

    void build_fast_layout() {
        fast_offsets.clear();
        fast_codes.clear();
        fast_batch_offsets.clear();
        fast_batch_codes.clear();
        fast_batch_metadata.clear();
        if (!config.fastscan) return;

        if (config.bits_per_8d == 4U) {
            fast_offsets.assign(config.num_clusters + 1U, 0U);
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                const std::size_t length = offsets[cluster + 1U] - offsets[cluster];
                const std::size_t capacity = (length + 31U) / 32U * 32U;
                fast_offsets[cluster + 1U] =
                    fast_offsets[cluster] + (capacity / 32U) * blocks * 16U;
            }
            fast_codes.assign(static_cast<std::size_t>(fast_offsets.back()), 0U);
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                const std::size_t begin = offsets[cluster];
                const std::size_t length = offsets[cluster + 1U] - begin;
                std::uint8_t* packed_list = fast_codes.data() + fast_offsets[cluster];
                for (std::size_t local = 0; local < length; ++local) {
                    const std::size_t batch = local / 32U;
                    const std::size_t lane = local & 31U;
                    for (std::size_t block = 0; block < blocks; ++block) {
                        std::uint8_t& packed =
                            packed_list[batch * blocks * 16U + block * 16U + (lane & 15U)];
                        const std::uint8_t value = code(begin + local, block);
                        if (lane < 16U) {
                            packed = static_cast<std::uint8_t>((packed & 0xf0U) | value);
                        } else {
                            packed = static_cast<std::uint8_t>((packed & 0x0fU) | (value << 4U));
                        }
                    }
                }
            }
        }

        if (!ca256_fastscan()) return;
        const std::size_t code_bytes_per_batch = blocks * 64U;
        fast_batch_offsets.assign(config.num_clusters + 1U, 0U);
        std::size_t total_batches = 0U;
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            const std::size_t length = offsets[cluster + 1U] - offsets[cluster];
            const std::size_t batches = (length + 63U) / 64U;
            fast_batch_offsets[cluster + 1U] =
                fast_batch_offsets[cluster] + batches * code_bytes_per_batch;
            total_batches += batches;
        }
        fast_batch_codes.assign(static_cast<std::size_t>(fast_batch_offsets.back()), 0U);
        fast_batch_metadata.resize(total_batches);
        std::size_t metadata_offset = 0U;
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            const std::size_t begin = offsets[cluster];
            const std::size_t length = offsets[cluster + 1U] - begin;
            const std::size_t batch_count = (length + 63U) / 64U;
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                std::uint8_t* batch_codes = fast_batch_codes.data() + fast_batch_offsets[cluster] +
                                            batch * code_bytes_per_batch;
                FastBatchMetadata& metadata = fast_batch_metadata[metadata_offset + batch];
                const std::size_t valid = std::min<std::size_t>(64U, length - batch * 64U);
                for (std::size_t lane = 0; lane < valid; ++lane) {
                    const std::size_t point = begin + batch * 64U + lane;
                    metadata.add[lane] = factors[point].add;
                    metadata.rescale[lane] = factors[point].rescale;
                    metadata.error[lane] = factors[point].error;
                    metadata.ids[lane] = ids[point];
                    for (std::size_t block = 0; block < blocks; ++block) {
                        batch_codes[block * 64U + lane] = code(point, block);
                    }
                }
            }
            metadata_offset += batch_count;
        }
    }

    [[nodiscard]] std::size_t fast_batch_metadata_offset(std::size_t cluster) const {
        return static_cast<std::size_t>(fast_batch_offsets[cluster]) / (blocks * 64U);
    }

    [[nodiscard]] const Root& root_for_code(std::uint8_t code) const {
        return roots.at(code);
    }

    Factor encode_vector(float* residual, const float* rotated_centroid, std::size_t point) {
        for (std::size_t dim = 0; dim < padded_dim; ++dim) {
            residual[dim] -= rotated_centroid[dim];
        }
        const float residual_norm_sqr = norm_sqr(residual, padded_dim);
        float ip = 0.0F;
        float centroid_ip = 0.0F;
        float quantized_norm_sqr = 0.0F;
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto current_code = quantize_block(residual + block * 8U);
            write_code(point, block, current_code);
            const auto& root = root_for_code(current_code);
            ip += dot(residual + block * 8U, root.value.data(), 8U);
            centroid_ip += dot(rotated_centroid + block * 8U, root.value.data(), 8U);
            quantized_norm_sqr += dot(root.value.data(), root.value.data(), 8U);
        }
        if (std::abs(ip) < std::numeric_limits<float>::min()) {
            ip = std::copysign(std::numeric_limits<float>::min(), ip == 0.0F ? 1.0F : ip);
        }
        float ratio = (residual_norm_sqr * quantized_norm_sqr) / (ip * ip) - 1.0F;
        ratio = std::max(0.0F, ratio);
        const float confidence =
            std::sqrt(residual_norm_sqr) * kErrorConstant *
            std::sqrt(ratio / static_cast<float>(std::max<std::size_t>(1, padded_dim - 1U)));
        return {
            residual_norm_sqr + 2.0F * residual_norm_sqr * centroid_ip / ip,
            -2.0F * residual_norm_sqr / ip,
            2.0F * confidence,
        };
    }

    QueryTables build_query_tables(const float* rotated_query) const {
        QueryTables table;
        if (ca256_fastscan()) {
            // Split each 8-bit code into two overlapping 6-bit indices so both
            // 64-entry tables fit in AVX-512 registers.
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
                            lhs += sign * query_block[detail::kCfsSupports[support][t]] * kInvSqrt2;
                            rhs += sign * query_block[detail::kCfsSupports[support][t + 2U]] *
                                   kInvSqrt2;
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
                table.split0[i] = static_cast<std::int8_t>(
                    std::clamp(static_cast<int>(std::lrint(partial0[i] / table.scale)), -63, 63));
                table.split1[i] = static_cast<std::int8_t>(
                    std::clamp(static_cast<int>(std::lrint(partial1[i] / table.scale)), -63, 63));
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
        const std::uint8_t* point_codes = codes.data() + point * code_stride;
        if (config.bits_per_8d == 4U) {
            float sum = 0.0F;
            const std::size_t pairs = blocks / 2U;
            for (std::size_t pair = 0; pair < pairs; ++pair) {
                const std::uint8_t packed = point_codes[pair];
                sum += table.direct[(2U * pair) * 16U + (packed & 0x0FU)];
                sum += table.direct[(2U * pair + 1U) * 16U + (packed >> 4U)];
            }
            if ((blocks & 1U) != 0U) {
                sum += table.direct[(blocks - 1U) * 16U + (point_codes[pairs] & 0x0FU)];
            }
            return sum;
        }
        if (config.bits_per_8d >= 5U && config.bits_per_8d <= 7U) {
            const std::size_t cardinality = roots.size();
            const std::uint64_t mask = (1ULL << config.bits_per_8d) - 1ULL;
            const std::uint8_t* next = point_codes;
            std::uint64_t buffer = 0U;
            std::size_t available = 0U;
            float sum = 0.0F;
            // Decode the packed stream once from left to right instead of
            // extracting every unaligned code independently.
            for (std::size_t block = 0; block < blocks; ++block) {
                while (available < config.bits_per_8d) {
                    buffer |= static_cast<std::uint64_t>(*next++) << available;
                    available += 8U;
                }
                const std::size_t current = static_cast<std::size_t>(buffer & mask);
                buffer >>= config.bits_per_8d;
                available -= config.bits_per_8d;
                sum += table.direct[block * cardinality + current];
            }
            return sum;
        }
        float sum = 0.0F;
        for (std::size_t block = 0; block < blocks; ++block) {
            sum += table.direct[block * roots.size() + code(point, block)];
        }
        return sum;
    }

    void score_4bit_fast(const std::uint8_t* packed_list, std::size_t count,
                         const QueryTables& table, std::vector<float>& output) const {
        output.assign(count, 0.0F);
        const std::size_t batches = (count + 31U) / 32U;
        for (std::size_t batch = 0; batch < batches; ++batch) {
            const std::size_t valid = std::min<std::size_t>(32U, count - batch * 32U);
            const std::uint8_t* batch_codes = packed_list + batch * blocks * 16U;
            alignas(32) std::int16_t accum[32]{};
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
            if (!table.nibble.empty() && has_avx2()) {
                avx2_accumulate_4bit(table.nibble.data(), batch_codes, blocks, accum);
                for (std::size_t lane = 0; lane < valid; ++lane) {
                    output[batch * 32U + lane] = static_cast<float>(accum[lane]) * table.scale;
                }
                continue;
            }
#endif
            for (std::size_t lane = 0; lane < valid; ++lane) {
                float sum = 0.0F;
                for (std::size_t block = 0; block < blocks; ++block) {
                    const std::uint8_t packed = batch_codes[block * 16U + (lane & 15U)];
                    const std::uint8_t current = lane < 16U ? (packed & 0x0fU) : (packed >> 4U);
                    sum += table.direct[block * 16U + current];
                }
                output[batch * 32U + lane] = sum;
            }
        }
    }

    void score_ca256_fast(std::size_t cluster, std::size_t count, const QueryTables& table,
                          std::vector<float>& output) const {
        output.resize(count);
        for (std::size_t batch = 0; batch < count; batch += 64U) {
            const std::size_t valid = std::min<std::size_t>(64U, count - batch);
            const std::uint8_t* batch_codes = fast_batch_codes.data() +
                                              fast_batch_offsets[cluster] +
                                              (batch / 64U) * blocks * 64U;
            alignas(64) std::int16_t accumulated[64];
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
            if (has_avx512_vbmi()) {
                avx512_accumulate_split64(table.split0.data(), table.split1.data(), batch_codes,
                                          blocks, accumulated);
            } else
#endif
            {
                std::fill_n(accumulated, 64U, static_cast<std::int16_t>(0));
                for (std::size_t block = 0; block < blocks; ++block) {
                    const std::uint8_t* block_codes = batch_codes + block * 64U;
                    for (std::size_t lane = 0; lane < valid; ++lane) {
                        const std::uint8_t current = block_codes[lane];
                        const std::size_t support = current >> 4U;
                        const std::size_t signs = current & 0x0fU;
                        accumulated[lane] +=
                            table.split0[block * 64U + (support << 2U) + (signs & 0x03U)] +
                            table.split1[block * 64U + (support << 2U) + (signs >> 2U)];
                    }
                }
            }
            for (std::size_t lane = 0; lane < valid; ++lane) {
                output[batch + lane] = static_cast<float>(accumulated[lane]) * table.scale;
            }
        }
    }

    void score_range(std::size_t start, std::size_t count, std::size_t cluster,
                     const QueryTables& table, std::vector<float>& output) const {
        if (config.fastscan && config.bits_per_8d == 4U) {
            score_4bit_fast(fast_codes.data() + fast_offsets[cluster], count, table, output);
        } else if (ca256_fastscan()) {
            score_ca256_fast(cluster, count, table, output);
        } else {
            output.resize(count);
            for (std::size_t i = 0; i < count; ++i)
                output[i] = score_scalar(start + i, table);
        }
    }

    template <std::size_t ExactDimension = 0U>
    void fast_scan_lowerbound_exact(std::size_t cluster, float cluster_distance,
                                    const QueryTables& table, const float* query,
                                    SearchBuffer& results) const {
        const std::size_t begin = offsets[cluster];
        const std::size_t count = offsets[cluster + 1U] - begin;
        const float query_centroid_norm = std::sqrt(cluster_distance);
        const std::size_t metadata_begin = fast_batch_metadata_offset(cluster);
        for (std::size_t batch = 0; batch < count; batch += 64U) {
            const std::size_t valid = std::min<std::size_t>(64U, count - batch);
            const std::size_t batch_index = batch / 64U;
            const std::uint8_t* batch_codes =
                fast_batch_codes.data() + fast_batch_offsets[cluster] + batch_index * blocks * 64U;
            const FastBatchMetadata& metadata = fast_batch_metadata[metadata_begin + batch_index];
            alignas(64) std::int16_t accumulated[64];
            alignas(64) float lower_bounds[64];
#if defined(E8Q_HAS_TARGETED_X86_SIMD)
            if (has_avx512_vbmi()) {
                avx512_accumulate_split64(table.split0.data(), table.split1.data(), batch_codes,
                                          blocks, accumulated);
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
                const float estimate =
                    metadata.add[lane] + cluster_distance +
                    metadata.rescale[lane] * static_cast<float>(accumulated[lane]) * table.scale;
                lower_bounds[lane] = estimate - metadata.error[lane] * query_centroid_norm;
            }
            float threshold = results.threshold();
            for (std::size_t lane = 0; lane < valid; ++lane) {
                const std::size_t point = begin + batch + lane;
                if (lower_bounds[lane] < threshold) {
                    float exact;
#if defined(E8Q_HAS_TARGETED_X86_L2)
                    if constexpr (ExactDimension != 0U) {
                        exact = detail::l2_sqr_avx2_fixed<ExactDimension>(
                            query, reordered_raw.data() + point * ExactDimension);
                    } else
#endif
                    {
                        exact = l2_sqr(query, reordered_raw.data() + point * config.dimension,
                                       config.dimension);
                    }
                    results.insert(metadata.ids[lane], exact);
                    threshold = results.threshold();
                }
            }
        }
    }

    void dispatch_fast_scan_lowerbound_exact(std::size_t cluster, float cluster_distance,
                                             const QueryTables& table, const float* query,
                                             SearchBuffer& results) const {
#if defined(E8Q_HAS_TARGETED_X86_L2)
        if (detail::has_avx2_l2()) {
#define E8Q_FAST_SCAN_EXACT_CASE(Dimension)                                                        \
    case Dimension:                                                                                \
        fast_scan_lowerbound_exact<Dimension>(cluster, cluster_distance, table, query, results);   \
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
            default:
                break;
            }
#undef E8Q_FAST_SCAN_EXACT_CASE
        }
#endif
        fast_scan_lowerbound_exact(cluster, cluster_distance, table, query, results);
    }

#if defined(E8Q_HAS_TARGETED_X86_L2)
    template <std::size_t Dimension>
    __attribute__((target("avx2"))) void
    fill_cluster_distances_avx2(const float* rotated_query,
                                std::vector<std::pair<float, std::uint32_t>>& distances) const {
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            distances[cluster] = {
                detail::l2_sqr_avx2_fixed<Dimension>(rotated_query, rotated_centroids.data() +
                                                                        cluster * Dimension),
                static_cast<std::uint32_t>(cluster)};
        }
    }
#endif

    [[nodiscard]] std::vector<std::pair<float, std::uint32_t>>
    nearest_clusters(const float* rotated_query, std::size_t nprobe) const {
        std::vector<std::pair<float, std::uint32_t>> distances(config.num_clusters);
        bool filled = false;
#if defined(E8Q_HAS_TARGETED_X86_L2)
        if (detail::has_avx2_l2()) {
#define E8Q_FILL_CLUSTER_CASE(Dimension)                                                           \
    case Dimension:                                                                                \
        fill_cluster_distances_avx2<Dimension>(rotated_query, distances);                          \
        filled = true;                                                                             \
        break
            switch (padded_dim) {
                E8Q_FILL_CLUSTER_CASE(64U);
                E8Q_FILL_CLUSTER_CASE(128U);
                E8Q_FILL_CLUSTER_CASE(256U);
                E8Q_FILL_CLUSTER_CASE(512U);
                E8Q_FILL_CLUSTER_CASE(1024U);
                E8Q_FILL_CLUSTER_CASE(2048U);
            default:
                break;
            }
#undef E8Q_FILL_CLUSTER_CASE
        }
#endif
        if (!filled) {
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                distances[cluster] = {l2_sqr(rotated_query,
                                             rotated_centroids.data() + cluster * padded_dim,
                                             padded_dim),
                                      static_cast<std::uint32_t>(cluster)};
            }
        }
        nprobe = std::min(nprobe, config.num_clusters);
        std::partial_sort(distances.begin(),
                          distances.begin() + static_cast<std::ptrdiff_t>(nprobe), distances.end());
        distances.resize(nprobe);
        return distances;
    }

    void search_estimate_only(const float* query, std::size_t k, std::size_t nprobe,
                              std::uint32_t* output_ids, float* output_distances) const {
        std::vector<float> rotated_query(padded_dim);
        rotate(query, rotated_query.data());
        QueryTables table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        SearchBuffer results(k);
        std::vector<float> scores;
        for (const auto& cluster : clusters) {
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            if (!config.fastscan) {
                for (std::size_t point = begin; point < end; ++point) {
                    const float estimate = factors[point].add + cluster.first +
                                           factors[point].rescale * score_scalar(point, table);
                    results.insert(ids[point], estimate);
                }
                continue;
            }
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

    void search_lowerbound_exact(const float* query, std::size_t k, std::size_t nprobe,
                                 std::uint32_t* output_ids, float* output_distances) const {
        if (config.bits_per_8d != 8U) {
            throw std::logic_error("lower-bound exact search is defined only for 8 bits_per_8d");
        }
        std::vector<float> rotated_query(padded_dim);
        rotate(query, rotated_query.data());
        QueryTables table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        SearchBuffer results(k);
        for (const auto& cluster : clusters) {
            if (ca256_fastscan()) {
                dispatch_fast_scan_lowerbound_exact(cluster.second, cluster.first, table, query,
                                                    results);
                continue;
            }
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            const float query_centroid_norm = std::sqrt(cluster.first);
            for (std::size_t point = begin; point < end; ++point) {
                const float estimate = factors[point].add + cluster.first +
                                       factors[point].rescale * score_scalar(point, table);
                const float lower_bound = estimate - factors[point].error * query_centroid_norm;
                const float threshold = results.threshold();
                if (lower_bound < threshold) {
                    const float exact = l2_sqr(
                        query, reordered_raw.data() + point * config.dimension, config.dimension);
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

void IVFIndex::build(const float* base_vectors, std::size_t vector_count, const float* centroids,
                     const std::uint32_t* cluster_ids, std::size_t num_threads) {
#ifndef _OPENMP
    (void)num_threads;
#endif
    if (base_vectors == nullptr || centroids == nullptr || cluster_ids == nullptr ||
        vector_count == 0U) {
        throw std::invalid_argument(
            "build requires non-empty base vectors, centroids, and assignments");
    }
    if (vector_count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("num_vectors exceeds the E8Q index ID range");
    }
    if (num_threads > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("num_threads is too large");
    }
    auto& index = *impl_;
    index.num_vectors = vector_count;
    index.rotated_centroids.assign(index.config.num_clusters * index.padded_dim, 0.0F);
    for (std::size_t cluster = 0; cluster < index.config.num_clusters; ++cluster) {
        index.rotate(centroids + cluster * index.config.dimension,
                     index.rotated_centroids.data() + cluster * index.padded_dim);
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

    const auto encode_one = [&](std::size_t source, std::vector<float>& rotated) {
        const std::size_t target = reordered_position[source];
        const std::uint32_t cluster = cluster_ids[source];
        index.rotate(base_vectors + source * index.config.dimension, rotated.data());
        index.ids[target] = static_cast<std::uint32_t>(source);
        if (!index.reordered_raw.empty()) {
            std::copy_n(base_vectors + source * index.config.dimension, index.config.dimension,
                        index.reordered_raw.data() + target * index.config.dimension);
        }
        index.factors[target] = index.encode_vector(
            rotated.data(),
            index.rotated_centroids.data() + static_cast<std::size_t>(cluster) * index.padded_dim,
            target);
    };
#ifdef _OPENMP
    if (num_threads > 0U) omp_set_num_threads(static_cast<int>(num_threads));
#pragma omp parallel
    {
        // Reuse one rotation/residual buffer per worker across its assigned vectors.
        std::vector<float> rotated(index.padded_dim);
#pragma omp for
        for (std::int64_t vector = 0; vector < static_cast<std::int64_t>(vector_count); ++vector) {
            encode_one(static_cast<std::size_t>(vector), rotated);
        }
    }
#else
    std::vector<float> rotated(index.padded_dim);
    for (std::size_t vector = 0; vector < vector_count; ++vector)
        encode_one(vector, rotated);
#endif
    index.build_fast_layout();
}

void IVFIndex::build(const float* base_vectors, std::size_t vector_count, std::size_t num_threads,
                     std::size_t kmeans_iterations) {
    const auto trained = detail::train_ivf_l2(impl_->config, base_vectors, vector_count,
                                              num_threads, kmeans_iterations);
    build(base_vectors, vector_count, trained.centroids.data(), trained.assignments.data(),
          num_threads);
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
    // SIMD layouts are derived state and are rebuilt after loading.
    if (!output) throw std::runtime_error("failed while writing E8Q index: " + path);
}

IVFIndex IVFIndex::load(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("failed to open E8Q index: " + path);
    DiskHeader header{};
    input.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!input || std::memcmp(header.magic, kDiskMagic, sizeof(kDiskMagic)) != 0 ||
        header.version != kDiskVersion) {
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
        throw std::runtime_error(
            "E8Q index rotation or code layout is incompatible with this build");
    }
    index.num_vectors = static_cast<std::size_t>(header.num_vectors);
    index.rotation_signs = read_vector<float>(input);
    index.rotated_centroids = read_vector<float>(input);
    index.offsets = read_vector<std::uint32_t>(input);
    index.ids = read_vector<std::uint32_t>(input);
    index.factors = read_vector<Factor>(input);
    index.codes = read_vector<std::uint8_t>(input);
    index.reordered_raw = read_vector<float>(input);
    if (!input || index.rotation_signs.size() != detail::kFhtKacRounds * index.padded_dim ||
        index.rotated_centroids.size() != index.config.num_clusters * index.padded_dim ||
        index.offsets.size() != index.config.num_clusters + 1U ||
        index.ids.size() != index.num_vectors || index.factors.size() != index.num_vectors ||
        index.codes.size() != index.num_vectors * index.code_stride ||
        index.reordered_raw.size() !=
            (index.config.bits_per_8d == 8U ? index.num_vectors * index.config.dimension : 0U) ||
        index.offsets.back() != index.num_vectors ||
        !std::is_sorted(index.offsets.begin(), index.offsets.end())) {
        throw std::runtime_error("corrupt E8Q index payload: " + path);
    }
    index.build_fast_layout();
    return output;
}

void IVFIndex::search(const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* ids,
                      float* distances) const {
    if (query == nullptr || ids == nullptr || k == 0U || nprobe == 0U) {
        throw std::invalid_argument("search requires a query, positive k/nprobe, and output IDs");
    }
    if (impl_->config.bits_per_8d == 8U) {
        impl_->search_lowerbound_exact(query, k, nprobe, ids, distances);
    } else {
        impl_->search_estimate_only(query, k, nprobe, ids, distances);
    }
}

void IVFIndex::search_estimate_only(const float* query, std::size_t k, std::size_t nprobe,
                                    std::uint32_t* ids, float* distances) const {
    if (query == nullptr || ids == nullptr || k == 0U || nprobe == 0U) {
        throw std::invalid_argument("search_estimate_only requires a query, "
                                    "positive k/nprobe, and output IDs");
    }
    impl_->search_estimate_only(query, k, nprobe, ids, distances);
}

const IndexConfig& IVFIndex::config() const noexcept {
    return impl_->config;
}
std::size_t IVFIndex::size() const noexcept {
    return impl_->num_vectors;
}
std::size_t IVFIndex::padded_dimension() const noexcept {
    return impl_->padded_dim;
}

}  // namespace e8q
