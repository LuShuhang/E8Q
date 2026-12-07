#pragma once
#include "posting_list.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace e8q::detail {
constexpr std::size_t kMaxTableBlocks = 32767 / 126;

// A native table owns the original experiment's query-table type.
struct NativeTable {
    std::shared_ptr<const void> state;
    std::size_t blocks;
    float scale;
};

struct FastLayout {
    std::size_t entries;
    const char* backend;
    std::array<std::uint8_t, 256> encode;
    NativeTable (*prepare)(const float*, std::size_t);
    void (*scan)(const NativeTable&, const std::uint8_t*, std::int16_t*);
    SearchPostings search;
    EncodeRow encode_row;
};

struct FastQuery {
    std::vector<NativeTable> chunks;
};

const FastLayout& select_fast_layout(std::size_t entries);
FastQuery prepare_fast(const float* query, std::size_t blocks, const FastLayout& layout);
void scan_fast_batch(const FastQuery& query, const FastLayout& layout,
                     const std::uint8_t* block_major_codes, float* scores);
float score_one(const FastQuery& query, const FastLayout& layout,
                const std::uint8_t* canonical_codes, std::size_t blocks);

} // namespace e8q::detail
