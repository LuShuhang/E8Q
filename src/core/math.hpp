// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace e8q::detail {

inline std::size_t round_up_power_of_two(std::size_t value) {
    std::size_t out = 8;
    while (out < value) out <<= 1U;
    return out;
}

inline std::size_t popcount4(std::uint8_t value) {
    value &= 0x0FU;
    std::size_t out = 0;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++out;
    }
    return out;
}

inline std::size_t popcount8(std::uint8_t value) {
    std::size_t out = 0;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++out;
    }
    return out;
}

inline float dot(const float* lhs, const float* rhs, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i) sum += lhs[i] * rhs[i];
    return sum;
}

inline float l2_sqr(const float* lhs, const float* rhs, std::size_t dimension) {
    float sum = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i) {
        const float difference = lhs[i] - rhs[i];
        sum += difference * difference;
    }
    return sum;
}

inline float norm_sqr(const float* vector, std::size_t dimension) {
    return dot(vector, vector, dimension);
}

}  // namespace e8q::detail
