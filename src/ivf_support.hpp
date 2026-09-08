#pragma once

#include "internal.hpp"

#include <e8q/ivf_index.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define E8Q_HAS_TARGETED_X86_ROTATION 1
#endif

namespace e8q::detail {

constexpr std::size_t kFhtKacRounds = 4U;

inline std::vector<float> make_fht_kac_signs(std::size_t padded_dimension) {
    std::vector<float> signs(kFhtKacRounds * padded_dimension);
    std::mt19937 generator(0xE8240U);
    std::uniform_int_distribution<int> bit(0, 1);
    for (float& sign : signs)
        sign = bit(generator) == 0 ? -1.0F : 1.0F;
    return signs;
}

inline void fht_scalar(float* values, std::size_t dimension) {
    for (std::size_t width = 1U; width < dimension; width <<= 1U) {
        for (std::size_t begin = 0; begin < dimension; begin += 2U * width) {
            for (std::size_t offset = 0; offset < width; ++offset) {
                const float lhs = values[begin + offset];
                const float rhs = values[begin + width + offset];
                values[begin + offset] = lhs + rhs;
                values[begin + width + offset] = lhs - rhs;
            }
        }
    }
}

#if defined(E8Q_HAS_TARGETED_X86_ROTATION)
inline bool has_avx2_rotation() {
    return __builtin_cpu_supports("avx2");
}

__attribute__((target("avx2"))) inline void fht_avx2(float* values, std::size_t dimension) {
    for (std::size_t width = 1U; width < dimension; width <<= 1U) {
        if (width < 8U) {
            for (std::size_t begin = 0; begin < dimension; begin += 2U * width) {
                for (std::size_t offset = 0; offset < width; ++offset) {
                    const float lhs = values[begin + offset];
                    const float rhs = values[begin + width + offset];
                    values[begin + offset] = lhs + rhs;
                    values[begin + width + offset] = lhs - rhs;
                }
            }
            continue;
        }
        for (std::size_t begin = 0; begin < dimension; begin += 2U * width) {
            for (std::size_t offset = 0; offset < width; offset += 8U) {
                const __m256 lhs = _mm256_loadu_ps(values + begin + offset);
                const __m256 rhs = _mm256_loadu_ps(values + begin + width + offset);
                _mm256_storeu_ps(values + begin + offset, _mm256_add_ps(lhs, rhs));
                _mm256_storeu_ps(values + begin + width + offset, _mm256_sub_ps(lhs, rhs));
            }
        }
    }
}

#endif

inline void fht_kac_rotate(const float* input, std::size_t dimension, std::size_t padded_dimension,
                           const std::vector<float>& signs, float* output) {
    for (std::size_t i = 0; i < padded_dimension; ++i) {
        output[i] = i < dimension ? input[i] : 0.0F;
    }
    const float inverse_norm = 1.0F / std::sqrt(static_cast<float>(padded_dimension));
    for (std::size_t round = 0; round < kFhtKacRounds; ++round) {
        const float* round_signs = signs.data() + round * padded_dimension;
        for (std::size_t i = 0; i < padded_dimension; ++i)
            output[i] *= round_signs[i];
#if defined(E8Q_HAS_TARGETED_X86_ROTATION)
        if (has_avx2_rotation()) {
            fht_avx2(output, padded_dimension);
        } else {
            fht_scalar(output, padded_dimension);
        }
#else
        fht_scalar(output, padded_dimension);
#endif
        for (std::size_t i = 0; i < padded_dimension; ++i)
            output[i] *= inverse_norm;
    }
}

}  // namespace e8q::detail

namespace e8q::detail {

struct TrainedIVF {
    std::vector<float> centroids;
    std::vector<std::uint32_t> assignments;
};

// Deterministic sampled k-means used by the self-contained build overload.
inline TrainedIVF train_ivf_l2(const IndexConfig& config, const float* base_vectors,
                               std::size_t vector_count, std::size_t num_threads,
                               std::size_t kmeans_iterations) {
#ifndef _OPENMP
    (void)num_threads;
#endif
    if (base_vectors == nullptr || vector_count < config.num_clusters || kmeans_iterations == 0U) {
        throw std::invalid_argument("invalid standalone IVF training input");
    }
    const std::size_t train_count =
        std::min(vector_count, std::max<std::size_t>(config.num_clusters,
                                                     std::min<std::size_t>(200000U, vector_count)));
    std::vector<std::size_t> training_ids(train_count);
    for (std::size_t i = 0; i < train_count; ++i) {
        training_ids[i] = i * vector_count / train_count;
    }

    TrainedIVF result;
    result.centroids.resize(config.num_clusters * config.dimension);
    for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
        const std::size_t seed = training_ids[cluster * train_count / config.num_clusters];
        std::copy_n(base_vectors + seed * config.dimension, config.dimension,
                    result.centroids.data() + cluster * config.dimension);
    }

    std::vector<std::uint32_t> training_assignment(train_count);
    for (std::size_t iteration = 0; iteration < kmeans_iterations; ++iteration) {
#ifdef _OPENMP
        if (num_threads > 0U) omp_set_num_threads(static_cast<int>(num_threads));
#pragma omp parallel for
#endif
        for (std::int64_t position = 0; position < static_cast<std::int64_t>(train_count);
             ++position) {
            const float* vector =
                base_vectors + training_ids[static_cast<std::size_t>(position)] * config.dimension;
            float best_distance = std::numeric_limits<float>::infinity();
            std::uint32_t best_cluster = 0U;
            for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
                const float distance = l2_sqr(
                    vector, result.centroids.data() + cluster * config.dimension, config.dimension);
                if (distance < best_distance) {
                    best_distance = distance;
                    best_cluster = static_cast<std::uint32_t>(cluster);
                }
            }
            training_assignment[static_cast<std::size_t>(position)] = best_cluster;
        }

        std::vector<float> sums(result.centroids.size(), 0.0F);
        std::vector<std::size_t> counts(config.num_clusters, 0U);
        for (std::size_t position = 0; position < train_count; ++position) {
            const std::size_t cluster = training_assignment[position];
            const float* vector = base_vectors + training_ids[position] * config.dimension;
            ++counts[cluster];
            float* sum = sums.data() + cluster * config.dimension;
            for (std::size_t dim = 0; dim < config.dimension; ++dim)
                sum[dim] += vector[dim];
        }
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            if (counts[cluster] == 0U) continue;
            float* centroid = result.centroids.data() + cluster * config.dimension;
            const float* sum = sums.data() + cluster * config.dimension;
            const float inverse_count = 1.0F / static_cast<float>(counts[cluster]);
            for (std::size_t dim = 0; dim < config.dimension; ++dim) {
                centroid[dim] = sum[dim] * inverse_count;
            }
        }
    }

    result.assignments.resize(vector_count);
#ifdef _OPENMP
    if (num_threads > 0U) omp_set_num_threads(static_cast<int>(num_threads));
#pragma omp parallel for
#endif
    for (std::int64_t position = 0; position < static_cast<std::int64_t>(vector_count);
         ++position) {
        const float* vector = base_vectors + static_cast<std::size_t>(position) * config.dimension;
        float best_distance = std::numeric_limits<float>::infinity();
        std::uint32_t best_cluster = 0U;
        for (std::size_t cluster = 0; cluster < config.num_clusters; ++cluster) {
            const float distance = l2_sqr(
                vector, result.centroids.data() + cluster * config.dimension, config.dimension);
            if (distance < best_distance) {
                best_distance = distance;
                best_cluster = static_cast<std::uint32_t>(cluster);
            }
        }
        result.assignments[static_cast<std::size_t>(position)] = best_cluster;
    }
    return result;
}

}  // namespace e8q::detail
