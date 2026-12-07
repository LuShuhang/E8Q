#pragma once

#include "../fast_layout.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace e8q::detail {
const FastLayout& portable_layout(std::size_t entries);
#if defined(E8Q_X86_KERNELS)
const FastLayout& avx2_layout(std::size_t entries);
const FastLayout& vbmi_layout(std::size_t entries);
const FastLayout& fig4_intel16();
const FastLayout& fig4_intel64();
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
const FastLayout& neon_layout(std::size_t entries);
#endif

// The v10 format assigns a set sign bit to +1. The archived kernels assign
// that bit to -1. Invert the sign nibble once when packing a posting list.
inline std::array<std::uint8_t, 256> from_experiment_map(const std::array<std::uint8_t, 256>& map) {
    std::array<std::uint8_t, 256> encoded{};
    for (unsigned i = 0; i < encoded.size(); ++i) encoded[i] = map[i ^ 15U];
    return encoded;
}
} // namespace e8q::detail
