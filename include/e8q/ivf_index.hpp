#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace e8q {

// bits_per_8d is the number of bits assigned to one 8D block, not bits/dim.
// The defaults select the 8-bit CA256 FastScan path.
struct IndexConfig {
    std::size_t dimension = 0;
    std::size_t num_clusters = 0;
    std::uint8_t bits_per_8d = 8;
    bool fastscan = true;
};

class IVFIndex {
public:
    explicit IVFIndex(IndexConfig config);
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
    static IVFIndex load(const std::string& path);

    // 8-bit E8Q refines candidates with exact L2; 4--7 bit E8Q is estimate-only.
    void search(const float* query, std::size_t k, std::size_t nprobe, std::uint32_t* ids,
                float* distances = nullptr) const;

    // Return top-k by estimated distance only, including for 8-bit indexes.
    void search_estimate_only(const float* query, std::size_t k, std::size_t nprobe,
                              std::uint32_t* ids, float* distances = nullptr) const;

    [[nodiscard]] const IndexConfig& config() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    // The structured rotation pads to a power-of-two dimension (at least 8).
    [[nodiscard]] std::size_t padded_dimension() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace e8q
