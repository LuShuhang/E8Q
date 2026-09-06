#include <e8q/ivf_index.hpp>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    // This tiny example assumes IVF centroids and assignments are already available.
    constexpr std::size_t kDimension = 8;
    constexpr std::size_t kVectors = 4;
    constexpr std::size_t kClusters = 1;

    const std::vector<float> base = {
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 0,
    };
    const std::vector<float> centroids(kDimension, 0.0F);
    const std::vector<std::uint32_t> assignments(kVectors, 0);
    const float query[kDimension] = {1, 0, 0, 0, 0, 0, 0, 0};

    // The default is 8 bits/8D, equal to 1 bit/dim.
    e8q::IVFIndex index({kDimension, kClusters});
    index.build(base.data(), kVectors, centroids.data(), assignments.data());

    std::uint32_t ids[2];
    float distances[2];
    index.search(query, base.data(), 2, 1, ids, distances);
    std::cout << "nearest id: " << ids[0] << ", squared L2: " << distances[0] << '\n';
}
