#pragma once

#include "simd.hpp"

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

inline std::size_t popcount4(std::uint8_t value) {
    value &= 0x0FU;
    std::size_t result = 0U;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++result;
    }
    return result;
}

inline std::size_t popcount8(std::uint8_t value) {
    std::size_t result = 0U;
    while (value != 0U) {
        value &= static_cast<std::uint8_t>(value - 1U);
        ++result;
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

inline void write_bits(std::uint8_t* output, std::size_t bit_offset, std::uint8_t bits,
                       std::uint8_t value) {
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        const std::uint8_t mask = static_cast<std::uint8_t>(1U << (absolute & 7U));
        std::uint8_t& byte = output[absolute >> 3U];
        if (((value >> bit) & 1U) != 0U) {
            byte = static_cast<std::uint8_t>(byte | mask);
        } else {
            byte = static_cast<std::uint8_t>(byte & ~mask);
        }
    }
}

inline std::uint8_t read_bits(const std::uint8_t* input, std::size_t bit_offset,
                              std::uint8_t bits) {
    std::uint8_t value = 0U;
    for (std::uint8_t bit = 0; bit < bits; ++bit) {
        const std::size_t absolute = bit_offset + bit;
        value |=
            static_cast<std::uint8_t>(((input[absolute >> 3U] >> (absolute & 7U)) & 1U) << bit);
    }
    return value;
}

class SearchBuffer {
public:
    explicit SearchBuffer(std::size_t capacity) : capacity_(capacity) {}

    [[nodiscard]] float threshold() const {
        return data_.size() < capacity_ ? std::numeric_limits<float>::infinity()
                                        : data_.top().first;
    }

    void insert(std::uint32_t id, float distance) {
        if (distance >= threshold()) return;
        data_.emplace(distance, id);
        if (data_.size() > capacity_) data_.pop();
    }

    void copy_results(std::uint32_t* ids, float* distances) const {
        auto sorted = data_;
        const std::size_t size = sorted.size();
        for (std::size_t i = 0; i < capacity_ - size; ++i) {
            ids[size + i] = std::numeric_limits<std::uint32_t>::max();
            if (distances != nullptr) {
                distances[size + i] = std::numeric_limits<float>::infinity();
            }
        }
        for (std::size_t i = size; i > 0U; --i) {
            ids[i - 1U] = sorted.top().second;
            if (distances != nullptr) distances[i - 1U] = sorted.top().first;
            sorted.pop();
        }
    }

private:
    std::priority_queue<std::pair<float, std::uint32_t>> data_;
    std::size_t capacity_;
};

constexpr std::uint32_t kDiskVersion = 8U;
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
        output.write(reinterpret_cast<const char*>(values.data()),
                     static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
}

template <typename T> inline std::vector<T> read_vector(std::ifstream& input) {
    std::uint64_t count = 0U;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        throw std::runtime_error("corrupt E8Q index vector size");
    }
    std::vector<T> values(static_cast<std::size_t>(count));
    if (!values.empty()) {
        input.read(reinterpret_cast<char*>(values.data()),
                   static_cast<std::streamsize>(sizeof(T) * values.size()));
    }
    return values;
}

}  // namespace e8q::detail
