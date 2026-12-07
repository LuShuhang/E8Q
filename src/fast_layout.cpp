#include "kernels/backend.hpp"
namespace e8q::detail {
const FastLayout& select_fast_layout(std::size_t entries) {
    if (entries != 16 && entries != 32 && entries != 64)
        throw std::invalid_argument("entries must be 16, 32, or 64");
#if defined(E8Q_X86_KERNELS)
    const bool avx2 = __builtin_cpu_supports("avx2");
    const bool vbmi = avx2 && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512f") &&
                      __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
                      __builtin_cpu_supports("avx512vbmi");
    if (entries == 64 && vbmi) return fig4_intel64();
    if (entries == 16 && vbmi) return fig4_intel16();
    if (entries >= 32 && vbmi) return vbmi_layout(entries);
    if (avx2) return avx2_layout(entries);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return neon_layout(entries);
#endif
    return portable_layout(entries);
}

FastQuery prepare_fast(const float* q, std::size_t blocks, const FastLayout& layout) {
    FastQuery result;
    // Each 8D block contributes at most 2*63. Larger dimensions get an
    // independent table scale per chunk so the original int16 kernels stay exact.
    for (std::size_t first = 0; first < blocks; first += kMaxTableBlocks) {
        const auto count = std::min(kMaxTableBlocks, blocks - first);
        result.chunks.push_back(layout.prepare(q + 8 * first, count));
    }
    return result;
}

void scan_fast_batch(const FastQuery& query, const FastLayout& layout,
                     const std::uint8_t* codes, float* scores) {
    alignas(64) std::int16_t partial[64];
    std::fill_n(scores, 64, 0.f);
    for (const auto& table : query.chunks) {
        layout.scan(table, codes, partial);
        for (unsigned lane = 0; lane < 64; ++lane) scores[lane] += partial[lane] * table.scale;
        codes += 64 * table.blocks;
    }
}

float score_one(const FastQuery& query, const FastLayout& layout,
                const std::uint8_t* codes, std::size_t blocks) {
    std::vector<std::uint8_t> batch(blocks * 64);
    for (std::size_t b = 0; b < blocks; ++b) std::fill_n(batch.data() + 64*b, 64, layout.encode[codes[b]]);
    alignas(64) float scores[64];
    scan_fast_batch(query, layout, batch.data(), scores);
    return scores[0];
}
} // namespace e8q::detail
