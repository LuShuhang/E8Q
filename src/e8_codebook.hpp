#pragma once

#include "internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace e8q::detail {

constexpr std::size_t kBlockDim = 8;
constexpr float kInvSqrt2 = 0.70710678118654752440F;

struct Root {
    std::array<float, kBlockDim> value{};
    std::uint8_t support = 0;
    std::uint8_t signs = 0;
};

inline std::size_t pair_id(std::size_t first, std::size_t second) {
    std::size_t out = 0;
    for (std::size_t i = 0; i < first; ++i) out += kBlockDim - i - 1U;
    return out + second - first - 1U;
}

constexpr std::uint8_t kCfsSupports[16][4] = {
    {0, 1, 2, 4}, {3, 5, 6, 7}, {0, 1, 3, 7}, {2, 4, 5, 6},
    {0, 1, 5, 6}, {2, 3, 4, 7}, {0, 2, 3, 5}, {1, 4, 6, 7},
    {0, 2, 6, 7}, {1, 3, 4, 5}, {0, 3, 4, 6}, {1, 2, 5, 7},
    {0, 4, 5, 7}, {1, 2, 3, 6}, {0, 1, 2, 3}, {4, 5, 6, 7},
};

// CA256 uses a support ordering tailored to its Split64 tables.
constexpr std::uint8_t kCa256Supports[16][4] = {
    {0, 2, 4, 6}, {1, 3, 5, 7}, {0, 1, 4, 5}, {2, 3, 6, 7},
    {0, 3, 4, 7}, {1, 2, 5, 6}, {0, 1, 2, 3}, {4, 5, 6, 7},
    {0, 2, 5, 7}, {1, 3, 4, 6}, {0, 1, 6, 7}, {2, 3, 4, 5},
    {0, 3, 5, 6}, {1, 2, 4, 7}, {0, 1, 2, 4}, {3, 5, 6, 7},
};

inline Root cfs_root(std::uint8_t support, std::uint8_t signs) {
    Root root;
    root.support = support;
    root.signs = signs;
    for (std::size_t t = 0; t < 4; ++t) {
        root.value[kCfsSupports[support][t]] = ((signs >> t) & 1U) != 0U ? kInvSqrt2 : -kInvSqrt2;
    }
    return root;
}

inline std::vector<Root> make_e8_240_roots(std::array<std::uint8_t, 256>& b_map) {
    std::vector<Root> roots(240);
    b_map.fill(0xffU);
    for (std::size_t first = 0; first < kBlockDim; ++first) {
        for (std::size_t second = first + 1; second < kBlockDim; ++second) {
            for (std::uint8_t positive_first = 0; positive_first < 2; ++positive_first) {
                for (std::uint8_t positive_second = 0; positive_second < 2; ++positive_second) {
                    const std::uint8_t signs = static_cast<std::uint8_t>(
                        (positive_first != 0U ? 2U : 0U) | (positive_second != 0U ? 1U : 0U)
                    );
                    Root& root = roots[pair_id(first, second) * 4U + signs];
                    root.value[first] = positive_first != 0U ? 1.0F : -1.0F;
                    root.value[second] = positive_second != 0U ? 1.0F : -1.0F;
                }
            }
        }
    }
    std::size_t id = 112;
    for (std::uint16_t mask = 0; mask < 256; ++mask) {
        const auto signs = static_cast<std::uint8_t>(mask);
        if ((popcount8(signs) & 1U) != 0U) continue;
        for (std::size_t dim = 0; dim < kBlockDim; ++dim) {
            roots[id].value[dim] = ((signs >> dim) & 1U) != 0U ? -0.5F : 0.5F;
        }
        b_map[signs] = static_cast<std::uint8_t>(id++);
    }
    return roots;
}

inline std::vector<Root> make_cfs_roots(std::uint8_t bits_per_8d) {
    if (bits_per_8d == 8U) {
        std::vector<Root> roots(256);
        for (std::size_t support = 0; support < 16; ++support) {
            for (std::size_t signs = 0; signs < 16; ++signs) {
                roots[(support << 4U) | signs] = cfs_root(static_cast<std::uint8_t>(support), static_cast<std::uint8_t>(signs));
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
                if ((popcount4(signs) & 1U) == parity) roots.push_back(cfs_root(support, signs));
            }
        }
    }
    return roots;
}

inline std::vector<Root> make_ca256_roots() {
    std::vector<Root> roots(256);
    for (std::uint8_t support = 0; support < 16; ++support) {
        for (std::uint8_t signs = 0; signs < 16; ++signs) {
            Root root;
            root.support = support;
            root.signs = signs;
            for (std::size_t t = 0; t < 4; ++t) {
                root.value[kCa256Supports[support][t]] =
                    ((signs >> t) & 1U) != 0U ? kInvSqrt2 : -kInvSqrt2;
            }
            roots[(support << 4U) | signs] = root;
        }
    }
    return roots;
}

}  // namespace e8q::detail
