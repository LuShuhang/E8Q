// Copyright 2026 Lu Shuhang
// SPDX-License-Identifier: Apache-2.0
//
// Versioned binary serialization helpers for the compact IVF payload.

#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace e8q::detail {

constexpr std::uint32_t kDiskVersion = 1;
constexpr char kDiskMagic[8] = {'E', '8', 'Q', 'I', 'V', 'F', '\0', '\0'};

struct DiskHeader {
    char magic[8];
    std::uint32_t version;
    std::uint64_t dimension;
    std::uint64_t padded_dimension;
    std::uint64_t num_clusters;
    std::uint64_t num_vectors;
    std::uint64_t code_stride;
    std::uint8_t bits_per_8d;
    std::uint8_t fastscan;
    std::uint8_t reserved[6];
};

template <typename T>
inline void write_vector(std::ofstream& output, const std::vector<T>& values) {
    const std::uint64_t count = values.size();
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (!values.empty()) {
        output.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
}

template <typename T>
inline std::vector<T> read_vector(std::ifstream& input) {
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        throw std::runtime_error("corrupt E8Q index vector size");
    }
    std::vector<T> values(static_cast<std::size_t>(count));
    if (!values.empty()) {
        input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
    return values;
}

}  // namespace e8q::detail
