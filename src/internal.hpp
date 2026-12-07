#pragma once

#include "simd.hpp"
#include "posting_list.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace e8q::detail {

inline std::size_t round_up_power_of_two(std::size_t value) {
    std::size_t result = 8U;
    while (result < value) {
        if (result > std::numeric_limits<std::size_t>::max() / 2U) {
            throw std::invalid_argument("E8Q dimension is too large");
        }
        result <<= 1U;
    }
    return result;
}

inline float dot(const float* lhs, const float* rhs, std::size_t dimension) {
    float result = 0.0F;
    for (std::size_t i = 0; i < dimension; ++i)
        result += lhs[i] * rhs[i];
    return result;
}

inline float l2_sqr(const float* lhs, const float* rhs, std::size_t dimension) {
    return exact_l2_sqr_fast(lhs, rhs, dimension);
}

inline float norm_sqr(const float* vector, std::size_t dimension) {
    return dot(vector, vector, dimension);
}

constexpr std::uint32_t kDiskVersion = 10U;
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

template <typename T> inline void write_array(std::ofstream& output, const T* data, std::size_t n) {
    const std::uint64_t count = n;
    output.write(reinterpret_cast<const char*>(&count), sizeof(count));
    if (n)
        output.write(reinterpret_cast<const char*>(data),
                     static_cast<std::streamsize>(sizeof(T) * n));
}

template <typename T, typename A>
inline void write_vector(std::ofstream& output, const std::vector<T,A>& values) {
    write_array(output, values.data(), values.size());
}

template <typename T> inline void check_array_size(std::ifstream& input, std::size_t expected) {
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input || count != expected ||
        count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(T))
        throw std::runtime_error("invalid E8Q index array length");
}

template <typename T, typename A = std::allocator<T>> inline std::vector<T,A> read_vector(std::ifstream& input, std::size_t n) {
    check_array_size<T>(input, n);
    std::vector<T,A> values(n);
    if (n && !input.read(reinterpret_cast<char*>(values.data()),
                         static_cast<std::streamsize>(sizeof(T) * n)))
        throw std::runtime_error("truncated E8Q index array");
    return values;
}

} // namespace e8q::detail
