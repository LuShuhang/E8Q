#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace rabitqlib::quant::ca256 {

constexpr std::size_t kBlockDim = 8;
constexpr std::size_t kSupportCount = 16;
constexpr std::size_t kSignsPerSupport = 16;
constexpr std::size_t kRootCount = kSupportCount * kSignsPerSupport;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

static constexpr std::uint8_t CA256_SUPPORTS[kSupportCount][4] = {
    {0, 2, 4, 6},
    {1, 3, 5, 7},
    {0, 1, 4, 5},
    {2, 3, 6, 7},
    {0, 3, 4, 7},
    {1, 2, 5, 6},
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {0, 2, 5, 7},
    {1, 3, 4, 6},
    {0, 1, 6, 7},
    {2, 3, 4, 5},
    {0, 3, 5, 6},
    {1, 2, 4, 7},
    {0, 1, 2, 4},
    {3, 5, 6, 7},
};

struct CA256Root {
    std::array<float, kBlockDim> values{};
};

inline constexpr std::uint8_t support_id(std::uint8_t code) { return code >> 4; }
inline constexpr std::uint8_t sign_mask(std::uint8_t code) { return code & 0x0f; }
inline constexpr bool valid_code(std::uint8_t) { return true; }

inline constexpr float sign_from_mask(std::uint8_t mask, std::size_t t) {
    return ((mask >> t) & 1U) != 0U ? -1.0f : 1.0f;
}

inline CA256Root root(std::uint8_t code) {
    CA256Root out{};
    const auto h = support_id(code);
    const auto m = sign_mask(code);
    for (std::size_t t = 0; t < 4; ++t) {
        out.values[CA256_SUPPORTS[h][t]] = sign_from_mask(m, t) * kInvSqrt2;
    }
    return out;
}

inline std::array<CA256Root, kRootCount> build_roots() {
    std::array<CA256Root, kRootCount> roots{};
    for (std::size_t code = 0; code < kRootCount; ++code) {
        roots[code] = root(static_cast<std::uint8_t>(code));
    }
    return roots;
}

template <typename T>
inline T dot_product(const T* block, std::uint8_t code) {
    const auto h = support_id(code);
    const auto m = sign_mask(code);
    T sum = 0;
    for (std::size_t t = 0; t < 4; ++t) {
        const std::size_t pos = CA256_SUPPORTS[h][t];
        const T sign = ((m >> t) & 1U) != 0U ? static_cast<T>(-1) : static_cast<T>(1);
        sum += block[pos] * sign;
    }
    return sum * static_cast<T>(kInvSqrt2);
}

}  // namespace rabitqlib::quant::ca256
