#include <e8q/ivf_index.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t kDimension = 8;
    constexpr std::size_t kVectors = 4;
    constexpr std::size_t kClusters = 1;

    const std::vector<float> base = {
        1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    };
    const float query[kDimension] = {1, 0, 0, 0, 0, 0, 0, 0};

    // Select 16, 32, or 64 entries per split lookup table.
    e8q::IVFIndex index(e8q::IndexConfig{kDimension, kClusters, 32});
    index.build(base.data(), kVectors, 1);

    std::uint32_t ids[2];
    float distances[2];
    index.search(query, 2, 1, ids, distances);
    std::cout << "nearest id: " << ids[0] << ", squared L2: " << distances[0] << '\n';
}
