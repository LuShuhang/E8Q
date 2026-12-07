#pragma once

#include "quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <stdexcept>

namespace e8q {

struct IndexConfig {
    std::size_t dimension;
    std::size_t num_clusters;
    std::size_t entries;
    unsigned bits_per_8d = 8;

    // The 8-bit split-table length is always chosen by the caller.
    IndexConfig(std::size_t d, std::size_t lists, std::size_t table_entries)
        : dimension(d), num_clusters(lists), entries(table_entries) {}

    static IndexConfig subbit(std::size_t d, std::size_t lists, unsigned bits) {
        if (bits < 4 || bits > 7) throw std::invalid_argument("sub-bit rate must be 4 to 7 bits per 8D block");
        IndexConfig result(d, lists, bits == 4 ? 16 : 0);
        result.bits_per_8d = bits;
        return result;
    }
};

class IVFIndex {
  public:
    explicit IVFIndex(IndexConfig config);
    IVFIndex(IndexConfig config, const Rotation& rotation);
    ~IVFIndex();
    IVFIndex(IVFIndex&&) noexcept;
    IVFIndex& operator=(IVFIndex&&) noexcept;
    IVFIndex(const IVFIndex&) = delete;
    IVFIndex& operator=(const IVFIndex&) = delete;

    // Build from row-major vectors, centroids, and one cluster ID per vector.
    // A zero thread count leaves the OpenMP runtime default unchanged.
    void build(const float* base_vectors, std::size_t num_vectors, const float* centroids,
               const std::uint32_t* cluster_ids, std::size_t num_threads = 0);

    // Train the IVF-L2 coarse quantizer and build the index.
    void build(const float* base_vectors, std::size_t num_vectors, std::size_t num_threads = 0,
               std::size_t kmeans_iterations = 20);

    void save(const std::string& path) const;
    // Load a v10 index or an original CA256 index with caller-selected LUT width.
    static IVFIndex load(const std::string& path, std::size_t entries);
    // Load a v10 sub-bit or native CFS block-half index.
    static IVFIndex load_subbit(const std::string& path);
    void search(const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* ids,
                float* distances = nullptr) const;
    // Reuse common preprocessing. rotated_query must be this index's B-dimensional
    // transform of query; the original D-dimensional query is still used for exact L2.
    void search_rotated(const float* query, const float* rotated_query, std::size_t k,
                         std::size_t nprobe, std::uint32_t* ids, float* distances = nullptr) const;
    void search_batch(const float* queries, std::size_t count, std::size_t k,
                       std::size_t nprobe, std::uint32_t* ids, float* distances = nullptr) const;
    [[nodiscard]] const Rotation& rotation() const;

    // Return top-k by estimated distance only, using the same split LUT.
    void search_estimate_only(const float* query, std::size_t k, std::size_t nprobe,
                              std::uint32_t* ids, float* distances = nullptr) const;

    [[nodiscard]] const IndexConfig& config() const noexcept;
    [[nodiscard]] std::size_t entries() const noexcept;
    [[nodiscard]] const char* backend() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    // Working dimension after padding for the stored rotation.
    [[nodiscard]] std::size_t padded_dimension() const noexcept;

  private:
    static IVFIndex read_native_index(const std::string& path, std::size_t entries, bool subbit);
    static IVFIndex read_index(const std::string& path, std::size_t entries, bool subbit);
    struct Impl;
    explicit IVFIndex(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace e8q
