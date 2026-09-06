// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace e8q::detail {

inline void write_bits(std::uint8_t* output, std::size_t bit_offset, std::uint8_t bits, std::uint8_t value) {
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        const std::uint8_t mask = static_cast<std::uint8_t>(1U << (absolute & 7U));
        std::uint8_t& byte = output[absolute >> 3U];
        if (((value >> bit) & 1U) != 0U) byte = static_cast<std::uint8_t>(byte | mask);
        else byte = static_cast<std::uint8_t>(byte & ~mask);
    }
}

inline std::uint8_t read_bits(const std::uint8_t* input, std::size_t bit_offset, std::uint8_t bits) {
    std::uint8_t value = 0;
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        value |= static_cast<std::uint8_t>(((input[absolute >> 3U] >> (absolute & 7U)) & 1U) << bit);
    }
    return value;
}

}  // namespace e8q::detail
