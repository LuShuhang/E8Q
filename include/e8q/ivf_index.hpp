// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0
//
// E8Q is an E8-lattice quantizer derived from the engineering structure of
// the RaBitQ SIGMOD 2024 reference implementation. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace e8q {

/// Configuration for an IVF-L2 E8Q index.
/// bits_per_8d is the number of bits assigned to one 8D block, not bits/dim.
struct IndexConfig {
    std::size_t dimension = 0;
    std::size_t num_clusters = 0;
    std::uint8_t bits_per_8d = 8;
    bool fastscan = false;
};

/// A compact IVF index for E8Q distance estimation.
///
/// For 8 bits/8D, search uses E8Q-derived lower bounds followed by exact L2
/// refinement from an externally owned, contiguous base-vector array. For
/// 4--7 bits/8D, search returns the estimated-distance top-k directly.
class IVFIndex {
public:
    explicit IVFIndex(IndexConfig config);
    ~IVFIndex();
    IVFIndex(IVFIndex&&) noexcept;
    IVFIndex& operator=(IVFIndex&&) noexcept;
    IVFIndex(const IVFIndex&) = delete;
    IVFIndex& operator=(const IVFIndex&) = delete;

    /// Build from row-major base vectors, IVF centroids, and one cluster ID per vector.
    void build(
        const float* base_vectors,
        std::size_t num_vectors,
        const float* centroids,
        const std::uint32_t* cluster_ids,
        std::size_t num_threads = 0
    );

    /// Train a deterministic IVF-L2 coarse quantizer and build the index.
    /// This self-contained path is intended for direct use and small-to-medium
    /// datasets. For externally trained IVF centroids, use the overload above.
    void build(
        const float* base_vectors,
        std::size_t num_vectors,
        std::size_t num_threads = 0,
        std::size_t kmeans_iterations = 20
    );

    void save(const std::string& path) const;
    static IVFIndex load(const std::string& path);

    /// Estimate-only search. Valid only for bits_per_8d in [4, 7].
    void search(
        const float* query,
        std::size_t k,
        std::size_t nprobe,
        std::uint32_t* ids,
        float* distances = nullptr
    ) const;

    /// Lower-bound search with exact L2 refinement. Valid only for 8 bits/8D.
    /// base_vectors must be row-major and indexed by the original vector ID.
    void search(
        const float* query,
        const float* base_vectors,
        std::size_t k,
        std::size_t nprobe,
        std::uint32_t* ids,
        float* distances = nullptr
    ) const;

    [[nodiscard]] const IndexConfig& config() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t padded_dimension() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace e8q
