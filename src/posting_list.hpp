#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits>
#include <memory>
#include <new>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace e8q::detail {

constexpr std::size_t kTileRows = 64;
struct Factor { float add = 0, rescale = 0, error = 0; };
struct Candidate {
    std::uint32_t id;
    float distance;
    bool operator<(const Candidate& other) const { return distance < other.distance; }
};

// The paper's IVF uses 64-byte-aligned arrays for the tiles and original rows.
template<class T> struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() = default;
    template<class U> AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{64}); }
    template<class U> bool operator==(const AlignedAllocator<U>&) const noexcept { return true; }
    template<class U> bool operator!=(const AlignedAllocator<U>&) const noexcept { return false; }
};
using AlignedFloats = std::vector<float, AlignedAllocator<float>>;

// The sorted buffer from the original IVF lower-bound search. An equal distance
// is inserted before the previous equal item, including at the current kth distance.
class SearchBuffer {
    std::vector<Candidate, AlignedAllocator<Candidate>> data_;
    std::size_t size_ = 0, capacity_;
public:
    explicit SearchBuffer(std::size_t k) : capacity_(k) {
        if (k >= data_.max_size()) throw std::length_error("k is too large");
        data_.resize(k + 1);
    }
    float threshold() const {
        return size_ == capacity_ ? data_[size_-1].distance : std::numeric_limits<float>::max();
    }
    void insert(std::uint32_t id, float distance) {
        if (distance > threshold()) return;
        std::size_t lo = 0, length = size_;
        while (length > 1) {
            const std::size_t half = length >> 1;
            length -= half;
            lo += static_cast<std::size_t>(data_[lo+half-1].distance < distance) * half;
        }
        if (lo < size_ && data_[lo].distance < distance) ++lo;
        std::memmove(data_.data()+lo+1, data_.data()+lo, (size_-lo)*sizeof(Candidate));
        data_[lo] = {id, distance};
        size_ += static_cast<std::size_t>(size_ < capacity_);
    }
    void copy_results(std::uint32_t* ids, float* distances) const {
        for (std::size_t i = 0; i < size_; ++i) ids[i] = data_[i].id;
        std::fill(ids+size_, ids+capacity_, UINT32_MAX);
        if (distances) {
            for (std::size_t i = 0; i < size_; ++i) distances[i] = data_[i].distance;
            std::fill(distances+size_, distances+capacity_, std::numeric_limits<float>::infinity());
        }
    }
};

class CentroidGraph {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit CentroidGraph(std::unique_ptr<Impl>);
public:
    static constexpr std::size_t min_clusters = 20000;
    CentroidGraph(const float* centers, std::size_t count, std::size_t dim, std::size_t threads);
    ~CentroidGraph();
    static std::unique_ptr<CentroidGraph> load(std::istream&, std::size_t count, std::size_t dim);
    void save(std::ostream&) const;
    void copy_centers(float* out) const;
    void nearest(const float* q, std::size_t probes, Candidate* out) const;
};

struct PostingLists {
    std::size_t dimension, padded, lists;
    const float* centroids;
    const std::uint32_t* offsets;
    const std::size_t* tile_offsets; // In float-sized words, indexed by list.
    const float* tiles;
    const float* raw;
    const std::uint32_t* ids;
    const CentroidGraph* graph;
};

// Each full-rate tile is [block-major byte codes][add[64]][rescale[64]][error[64]].
inline std::size_t tile_words(std::size_t blocks) {
    return kTileRows*blocks/sizeof(float) + 3*kTileRows;
}
using SearchPostings = void (*)(const PostingLists&, const float*, const float*, std::size_t,
                                std::size_t, std::uint32_t*, float*, bool);
using EncodeRow = Factor (*)(float*, const float*, std::size_t, std::uint8_t*);
Factor direction_factor(const float*, const float*, const float*, std::size_t dim);
void flat_centroids(const float*, const float*, std::size_t dim, std::size_t count,
                    std::size_t probes, std::vector<Candidate>&);
} // namespace e8q::detail
