// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0
//
// E8Q-specific IVF implementation. The lower-bound search organization and
// SIMD LUT batching are derived from the Apache-2.0 RaBitQ SIGMOD 2024 code.

#include <e8q/ivf_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define E8Q_X86_SIMD 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define E8Q_TARGET_AVX2 __attribute__((target("avx2")))
#define E8Q_TARGET_AVX512_VBMI __attribute__((target("avx512f,avx512bw,avx512vbmi")))
#else
#define E8Q_TARGET_AVX2
#define E8Q_TARGET_AVX512_VBMI
#endif

namespace e8q {
namespace {

constexpr std::size_t kBlockDim = 8;
constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kErrorConstant = 1.9F;
constexpr std::uint32_t kDiskVersion = 1;
constexpr char kDiskMagic[8] = {'E', '8', 'Q', 'I', 'V', 'F', '\0', '\0'};

struct Root {
    std::array<float, kBlockDim> value{};
    std::uint8_t support = 0;
    std::uint8_t signs = 0;
};

struct Factor {
    float add = 0.0F;
    float rescale = 0.0F;
    float error = 0.0F;
};

struct DiskHeader {
    char magic[8];
    std::uint32_t version;
    std::uint64_t dimension;
    std::uint64_t padded_dimension;
    std::uint64_t num_clusters;
    std::uint64_t num_vectors;
    std::uint64_t code_stride;
    std::uint8_t bits_per_8d;
    std::uint8_t fastscan;
    std::uint8_t reserved[6];
};

[[nodiscard]] std::size_t round_up_power_of_two(std::size_t value) {
    std::size_t out = 8;
    while (out < value) {
        out <<= 1U;
    }
    return out;
}

[[nodiscard]] std::size_t popcount4(std::uint8_t value) {
    value &= 0x0FU;
    std::size_t out = 0;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++out;
    }
    return out;
}

[[nodiscard]] std::size_t popcount8(std::uint8_t value) {
    std::size_t out = 0;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++out;
    }
    return out;
}

[[nodiscard]] float dot(const float* lhs, const float* rhs, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i) {
        sum += lhs[i] * rhs[i];
    }
    return sum;
}

[[nodiscard]] float l2_sqr(const float* lhs, const float* rhs, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i) {
        const float diff = lhs[i] - rhs[i];
        sum += diff * diff;
    }
    return sum;
}

[[nodiscard]] float norm_sqr(const float* vector, std::size_t dimension) {
    return dot(vector, vector, dimension);
}

[[nodiscard]] std::size_t pair_id(std::size_t first, std::size_t second) {
    std::size_t out = 0;
    for (std::size_t i = 0; i < first; ++i) {
        out += kBlockDim - i - 1;
    }
    return out + second - first - 1;
}

[[nodiscard]] Root cfs_root(std::uint8_t support, std::uint8_t signs);

// The 16 supports are the report's C_FS support set, arranged in complementary pairs.
constexpr std::uint8_t kCfsSupports[16][4] = {
    {0, 1, 2, 4}, {3, 5, 6, 7}, {0, 1, 3, 7}, {2, 4, 5, 6},
    {0, 1, 5, 6}, {2, 3, 4, 7}, {0, 2, 3, 5}, {1, 4, 6, 7},
    {0, 2, 6, 7}, {1, 3, 4, 5}, {0, 3, 4, 6}, {1, 2, 5, 7},
    {0, 4, 5, 7}, {1, 2, 3, 6}, {0, 1, 2, 3}, {4, 5, 6, 7},
};

[[nodiscard]] Root cfs_root(std::uint8_t support, std::uint8_t signs) {
    Root root;
    root.support = support;
    root.signs = signs;
    for (std::size_t t = 0; t < 4; ++t) {
        // The report encodes positive signs as one and negative signs as zero.
        root.value[kCfsSupports[support][t]] = ((signs >> t) & 1U) != 0U ? kInvSqrt2 : -kInvSqrt2;
    }
    return root;
}

[[nodiscard]] std::vector<Root> make_basic_roots(std::array<std::uint8_t, 256>& b_map) {
    std::vector<Root> roots(240);
    b_map.fill(0xffU);
    for (std::size_t first = 0; first < kBlockDim; ++first) {
        for (std::size_t second = first + 1; second < kBlockDim; ++second) {
            for (std::uint8_t positive_first = 0; positive_first < 2; ++positive_first) {
                for (std::uint8_t positive_second = 0; positive_second < 2; ++positive_second) {
                    const std::uint8_t sign_index = static_cast<std::uint8_t>(
                        (positive_first != 0U ? 2U : 0U) | (positive_second != 0U ? 1U : 0U)
                    );
                    const std::size_t id = pair_id(first, second) * 4U + sign_index;
                    roots[id].value[first] = positive_first != 0U ? 1.0F : -1.0F;
                    roots[id].value[second] = positive_second != 0U ? 1.0F : -1.0F;
                }
            }
        }
    }

    std::size_t id = 112;
    for (std::uint16_t mask = 0; mask < 256; ++mask) {
        const auto sign_mask = static_cast<std::uint8_t>(mask);
        if ((popcount8(sign_mask) & 1U) != 0U) {
            continue;
        }
        for (std::size_t dim = 0; dim < kBlockDim; ++dim) {
            roots[id].value[dim] = ((sign_mask >> dim) & 1U) != 0U ? -0.5F : 0.5F;
        }
        b_map[sign_mask] = static_cast<std::uint8_t>(id);
        ++id;
    }
    return roots;
}

[[nodiscard]] std::vector<Root> make_cfs_roots(std::uint8_t bits_per_8d) {
    if (bits_per_8d == 8U) {
        std::vector<Root> roots(256);
        for (std::size_t support = 0; support < 16; ++support) {
            for (std::size_t signs = 0; signs < 16; ++signs) {
                roots[(support << 4U) | signs] =
                    cfs_root(static_cast<std::uint8_t>(support), static_cast<std::uint8_t>(signs));
            }
        }
        return roots;
    }

    const std::size_t retained_blocks = static_cast<std::size_t>(1) << (bits_per_8d - 4U);
    std::vector<Root> roots;
    roots.reserve(retained_blocks * 16U);
    for (std::size_t block = 0; block < retained_blocks; ++block) {
        const std::uint8_t pair = static_cast<std::uint8_t>(block / 2U);
        const std::size_t parity = block & 1U;
        for (std::uint8_t side = 0; side < 2; ++side) {
            const std::uint8_t support = static_cast<std::uint8_t>(2U * pair + side);
            for (std::uint8_t signs = 0; signs < 16; ++signs) {
                if ((popcount4(signs) & 1U) == parity) {
                    roots.push_back(cfs_root(support, signs));
                }
            }
        }
    }
    return roots;
}

inline void write_bits(std::uint8_t* output, std::size_t bit_offset, std::uint8_t bits, std::uint8_t value) {
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        const std::uint8_t mask = static_cast<std::uint8_t>(1U << (absolute & 7U));
        auto& byte = output[absolute >> 3U];
        if (((value >> bit) & 1U) != 0U) {
            byte = static_cast<std::uint8_t>(byte | mask);
        } else {
            byte = static_cast<std::uint8_t>(byte & ~mask);
        }
    }
}

[[nodiscard]] std::uint8_t read_bits(
    const std::uint8_t* input, std::size_t bit_offset, std::uint8_t bits
) {
    std::uint8_t value = 0;
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        value |= static_cast<std::uint8_t>(((input[absolute >> 3U] >> (absolute & 7U)) & 1U) << bit);
    }
    return value;
}

template <typename T>
void write_vector(std::ofstream& output, const std::vector<T>& values) {
    const std::uint64_t count = values.size();
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (!values.empty()) {
        output.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
}

template <typename T>
std::vector<T> read_vector(std::ifstream& input) {
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (count > (std::numeric_limits<std::size_t>::max() / sizeof(T))) {
        throw std::runtime_error("corrupt E8Q index vector size");
    }
    std::vector<T> values(static_cast<std::size_t>(count));
    if (!values.empty()) {
        input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
    return values;
}

#if defined(E8Q_X86_SIMD)
[[nodiscard]] bool has_avx2() {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

[[nodiscard]] bool has_avx512_vbmi() {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
#else
    return false;
#endif
}

E8Q_TARGET_AVX2 void avx2_lookup_4bit(
    const std::int8_t* table, const std::uint8_t* codes, std::int16_t* output
) {
    const __m128i small_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(table));
    const __m256i lut = _mm256_broadcastsi128_si256(small_lut);
    const __m256i input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    const __m256i looked_up = _mm256_shuffle_epi8(lut, input);
    alignas(32) std::int8_t temporary[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(temporary), looked_up);
    for (std::size_t i = 0; i < 32; ++i) {
        output[i] += temporary[i];
    }
}

E8Q_TARGET_AVX512_VBMI void avx512_lookup_split64(
    const std::int8_t* table0,
    const std::int8_t* table1,
    const std::uint8_t* codes,
    std::int16_t* output
) {
    const __m512i code = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes));
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i mask3f = _mm512_set1_epi8(0x3f);
    const __m512i low = _mm512_and_si512(code, mask03);
    const __m512i high = _mm512_and_si512(_mm512_srli_epi16(code, 2), mask3f);
    const __m512i idx0 = _mm512_or_si512(_mm512_and_si512(high, _mm512_set1_epi8(0x3c)), low);
    const __m512i idx1 = high;
    const __m512i lut0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(table0));
    const __m512i lut1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(table1));
    const __m512i sum = _mm512_add_epi8(
        _mm512_permutexvar_epi8(idx0, lut0), _mm512_permutexvar_epi8(idx1, lut1)
    );
    alignas(64) std::int8_t temporary[64];
    _mm512_store_si512(reinterpret_cast<__m512i*>(temporary), sum);
    for (std::size_t i = 0; i < 64; ++i) {
        output[i] += temporary[i];
    }
}
#endif

}  // namespace

struct IVFIndex::Impl {
    explicit Impl(IndexConfig index_config) : config(std::move(index_config)) {
        validate_config();
        padded_dim = round_up_power_of_two(config.dimension);
        blocks = padded_dim / kBlockDim;
        code_stride = (blocks * static_cast<std::size_t>(config.bits_per_8d) + 7U) / 8U;
        initialise_codebook();
        initialise_rotation();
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
            roots = make_basic_roots(basic_b_map);
        } else {
            roots = make_cfs_roots(config.bits_per_8d);
        }
    }

    void initialise_rotation() {
        rotation_signs.resize(padded_dim);
        std::mt19937 generator(0xE8240U);
        std::uniform_int_distribution<int> bit(0, 1);
        for (float& sign : rotation_signs) {
            sign = bit(generator) == 0 ? -1.0F : 1.0F;
        }
    }

    void rotate(const float* input, float* output) const {
        for (std::size_t i = 0; i < padded_dim; ++i) {
            output[i] = (i < config.dimension ? input[i] : 0.0F) * rotation_signs[i];
        }
        // A normalized Walsh-Hadamard transform is an orthogonal random rotation.
        for (std::size_t width = 1; width < padded_dim; width <<= 1U) {
            for (std::size_t begin = 0; begin < padded_dim; begin += 2U * width) {
                for (std::size_t offset = 0; offset < width; ++offset) {
                    const float lhs = output[begin + offset];
                    const float rhs = output[begin + width + offset];
                    output[begin + offset] = lhs + rhs;
                    output[begin + width + offset] = lhs - rhs;
                }
            }
        }
        const float inv_norm = 1.0F / std::sqrt(static_cast<float>(padded_dim));
        for (std::size_t i = 0; i < padded_dim; ++i) {
            output[i] *= inv_norm;
        }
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
        float total_abs = 0.0F;
        std::array<float, 8> absolute{};
        for (std::size_t dim = 0; dim < 8; ++dim) {
            absolute[dim] = std::abs(block[dim]);
            total_abs += absolute[dim];
        }
        float best_score = -1.0F;
        std::uint8_t best_code = 0;
        for (std::uint8_t support = 0; support < 16; ++support) {
            float score = 0.0F;
            std::uint8_t signs = 0;
            for (std::size_t t = 0; t < 4; ++t) {
                const std::size_t dim = kCfsSupports[support][t];
                score += absolute[dim];
                if (block[dim] >= 0.0F) {
                    signs |= static_cast<std::uint8_t>(1U << t);
                }
            }
            // Complementary support scores can be obtained from total_abs; the
            // explicit loop keeps the implementation clear and deterministic.
            (void)total_abs;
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
                            lhs += sign * query_block[kCfsSupports[support][t]] * kInvSqrt2;
                            rhs += sign * query_block[kCfsSupports[support][t + 2U]] * kInvSqrt2;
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
        std::size_t start, std::size_t count, const QueryTables& table, std::vector<float>& output
    ) const {
        output.assign(count, 0.0F);
        if (table.nibble.empty()) {
            for (std::size_t i = 0; i < count; ++i) output[i] = score_scalar(start + i, table);
            return;
        }
        std::vector<std::int16_t> accum(count, 0);
        for (std::size_t block = 0; block < blocks; ++block) {
            std::size_t lane = 0;
            for (; lane + 32U <= count; lane += 32U) {
                alignas(32) std::uint8_t code_lanes[32];
                for (std::size_t i = 0; i < 32U; ++i) code_lanes[i] = code(start + lane + i, block);
#if defined(E8Q_X86_SIMD)
                if (has_avx2()) {
                    avx2_lookup_4bit(table.nibble.data() + block * 16U, code_lanes, accum.data() + lane);
                    continue;
                }
#endif
                for (std::size_t i = 0; i < 32U; ++i) accum[lane + i] += table.nibble[block * 16U + code_lanes[i]];
            }
            for (; lane < count; ++lane) {
                accum[lane] += table.nibble[block * 16U + code(start + lane, block)];
            }
        }
        for (std::size_t i = 0; i < count; ++i) output[i] = static_cast<float>(accum[i]) * table.scale;
    }

    void score_8bit_fast(
        std::size_t start, std::size_t count, const QueryTables& table, std::vector<float>& output
    ) const {
        output.assign(count, 0.0F);
        if (table.split0.empty()) {
            for (std::size_t i = 0; i < count; ++i) output[i] = score_scalar(start + i, table);
            return;
        }
        std::vector<std::int16_t> accum(count, 0);
        for (std::size_t block = 0; block < blocks; ++block) {
            std::size_t lane = 0;
            for (; lane + 64U <= count; lane += 64U) {
                alignas(64) std::uint8_t code_lanes[64];
                for (std::size_t i = 0; i < 64U; ++i) code_lanes[i] = code(start + lane + i, block);
#if defined(E8Q_X86_SIMD)
                if (has_avx512_vbmi()) {
                    avx512_lookup_split64(
                        table.split0.data() + block * 64U,
                        table.split1.data() + block * 64U,
                        code_lanes,
                        accum.data() + lane
                    );
                    continue;
                }
#endif
                for (std::size_t i = 0; i < 64U; ++i) {
                    const auto current = code_lanes[i];
                    const auto support = current >> 4U;
                    const auto signs = current & 0x0FU;
                    const auto first = static_cast<std::size_t>((support << 2U) | (signs & 0x03U));
                    const auto second = static_cast<std::size_t>((support << 2U) | (signs >> 2U));
                    accum[lane + i] += table.split0[block * 64U + first] + table.split1[block * 64U + second];
                }
            }
            for (; lane < count; ++lane) {
                const auto current = code(start + lane, block);
                const auto support = current >> 4U;
                const auto signs = current & 0x0FU;
                accum[lane] += table.split0[block * 64U + ((support << 2U) | (signs & 0x03U))] +
                               table.split1[block * 64U + ((support << 2U) | (signs >> 2U))];
            }
        }
        for (std::size_t i = 0; i < count; ++i) output[i] = static_cast<float>(accum[i]) * table.scale;
    }

    void score_range(
        std::size_t start, std::size_t count, const QueryTables& table, std::vector<float>& output
    ) const {
        if (config.fastscan && config.bits_per_8d == 4U) {
            score_4bit_fast(start, count, table, output);
        } else if (cfs_8bit_fastscan()) {
            score_8bit_fast(start, count, table, output);
        } else {
            output.resize(count);
            for (std::size_t i = 0; i < count; ++i) output[i] = score_scalar(start + i, table);
        }
    }

    [[nodiscard]] std::vector<std::pair<float, std::uint32_t>> nearest_clusters(
        const float* rotated_query, std::size_t nprobe
    ) const {
        std::vector<std::pair<float, std::uint32_t>> distances(config.num_clusters);
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            distances[cluster] = {
                l2_sqr(rotated_query, rotated_centroids.data() + cluster * padded_dim, padded_dim),
                static_cast<std::uint32_t>(cluster),
            };
        }
        nprobe = std::min(nprobe, config.num_clusters);
        std::partial_sort(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(nprobe), distances.end());
        distances.resize(nprobe);
        return distances;
    }

    template <typename Heap>
    static void insert(Heap& heap, std::size_t k, float distance, std::uint32_t id) {
        if (heap.size() < k) {
            heap.emplace(distance, id);
        } else if (distance < heap.top().first) {
            heap.pop();
            heap.emplace(distance, id);
        }
    }

    template <typename Heap>
    static void export_results(Heap& heap, std::size_t k, std::uint32_t* output_ids, float* output_distances) {
        std::vector<std::pair<float, std::uint32_t>> ordered;
        while (!heap.empty()) {
            ordered.push_back(heap.top());
            heap.pop();
        }
        std::sort(ordered.begin(), ordered.end());
        for (std::size_t i = 0; i < k; ++i) {
            output_ids[i] = i < ordered.size() ? ordered[i].second : std::numeric_limits<std::uint32_t>::max();
            if (output_distances != nullptr) {
                output_distances[i] = i < ordered.size() ? ordered[i].first : std::numeric_limits<float>::infinity();
            }
        }
    }

    void search_estimate_only(
        const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* output_ids, float* output_distances
    ) const {
        if (config.bits_per_8d == 8U) {
            throw std::logic_error("8 bits_per_8d requires external base vectors for lower-bound exact search");
        }
        std::vector<float> rotated_query(padded_dim);
        rotate(query, rotated_query.data());
        const auto table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        std::priority_queue<std::pair<float, std::uint32_t>> heap;
        std::vector<float> scores;
        for (const auto& cluster : clusters) {
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            score_range(begin, end - begin, table, scores);
            for (std::size_t local = 0; local < scores.size(); ++local) {
                const std::size_t point = begin + local;
                const float estimate = factors[point].add + cluster.first + factors[point].rescale * scores[local];
                insert(heap, k, estimate, ids[point]);
            }
        }
        export_results(heap, k, output_ids, output_distances);
    }

    void search_lowerbound_exact(
        const float* query,
        const float* base_vectors,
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
        const auto table = build_query_tables(rotated_query.data());
        const auto clusters = nearest_clusters(rotated_query.data(), nprobe);
        std::priority_queue<std::pair<float, std::uint32_t>> heap;
        std::vector<float> scores;
        for (const auto& cluster : clusters) {
            const std::size_t begin = offsets[cluster.second];
            const std::size_t end = offsets[cluster.second + 1U];
            score_range(begin, end - begin, table, scores);
            const float query_centroid_norm = std::sqrt(cluster.first);
            for (std::size_t local = 0; local < scores.size(); ++local) {
                const std::size_t point = begin + local;
                const float estimate = factors[point].add + cluster.first + factors[point].rescale * scores[local];
                const float lower_bound = estimate - factors[point].error * query_centroid_norm;
                const float threshold = heap.size() < k ? std::numeric_limits<float>::infinity() : heap.top().first;
                if (lower_bound < threshold) {
                    const float exact = l2_sqr(query, base_vectors + static_cast<std::size_t>(ids[point]) * config.dimension, config.dimension);
                    insert(heap, k, exact, ids[point]);
                }
            }
        }
        export_results(heap, k, output_ids, output_distances);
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
        index.factors[target] = index.encode_vector(
            rotated.data(), index.rotated_centroids.data() + static_cast<std::size_t>(cluster) * index.padded_dim, target
        );
    }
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
    if (!input || index.rotation_signs.size() != index.padded_dim ||
        index.rotated_centroids.size() != index.config.num_clusters * index.padded_dim ||
        index.offsets.size() != index.config.num_clusters + 1U || index.ids.size() != index.num_vectors ||
        index.factors.size() != index.num_vectors || index.codes.size() != index.num_vectors * index.code_stride ||
        index.offsets.back() != index.num_vectors) {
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

void IVFIndex::search(
    const float* query,
    const float* base_vectors,
    std::size_t k,
    std::size_t nprobe,
    std::uint32_t* ids,
    float* distances
) const {
    if (query == nullptr || base_vectors == nullptr || ids == nullptr || k == 0U || nprobe == 0U) {
        throw std::invalid_argument("exact search requires query, base vectors, positive k/nprobe, and output IDs");
    }
    impl_->search_lowerbound_exact(query, base_vectors, k, nprobe, ids, distances);
}

const IndexConfig& IVFIndex::config() const noexcept { return impl_->config; }
std::size_t IVFIndex::size() const noexcept { return impl_->num_vectors; }
std::size_t IVFIndex::padded_dimension() const noexcept { return impl_->padded_dim; }

}  // namespace e8q
