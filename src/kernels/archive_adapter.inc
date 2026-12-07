#include "backend.hpp"
#include "ivf_search.hpp"
#if T4_AVX2 || T4_AVX512
#include <immintrin.h>
#endif
#if T4_NEON
#include <arm_neon.h>
#endif

namespace {
using namespace e8q::detail;
#include "estimation.inc"
#if T4_NEON
#include "neon_sign.hpp"
#endif
#if T4_AVX512
#include "signed32.inc"
#endif

template <unsigned Width>
std::array<std::uint8_t, 256> archive_map() {
    std::array<std::uint8_t, 256> map{};
    if constexpr (Width == 64) {
        for (unsigned i = 0; i < 256; ++i) map[i] = static_cast<std::uint8_t>(i);
    } else {
        build_relabel_C(map.data());
        if constexpr (Width == 16 || T4_AVX512)
            for (auto& byte : map) byte = relabel_C_to_D(byte);
    }
    return from_experiment_map(map);
}

template <unsigned Width>
NativeTable prepare_table(const float* q, std::size_t blocks) {
    auto table = std::make_shared<E8qQuery>();
    const std::size_t dim = blocks * 8;
    if constexpr (Width == 64) e8q_prepare(q, dim, *table);
    else if constexpr (Width == 16 || T4_AVX512) e8q_prepare_D(q, dim, *table);
    else e8q_prepare_C(q, dim, *table);
#if T4_AVX512
    if constexpr (Width == 64) e8q_expand_512(*table, blocks, false);
    else expand_signed32(*table, dim);
#elif T4_AVX2
    e8q_expand_x86(*table, blocks, Width == 64 ? 0 : Width == 32 ? 1 : 2);
#endif
    return {table, blocks, table->scale};
}

template <unsigned Width>
void scan_table(const NativeTable& table, const std::uint8_t* codes, std::int16_t* sums) {
    const auto& q = *static_cast<const E8qQuery*>(table.state.get());
#if T4_AVX512
    if constexpr (Width == 64) e8q_accum_avx512<false>(codes, q, table.blocks, sums);
    else compact_accumulate<Method::signed32>(codes, q, table.blocks, sums);
#elif T4_AVX2
    if constexpr (Width == 64) e8q_accum_avx2A(codes, q, table.blocks, sums);
    else if constexpr (Width == 32) e8q_accum_avx2C(codes, q, table.blocks, sums);
    else e8q_accum_avx2D(codes, q, table.blocks, sums);
#elif T4_NEON
    if constexpr (Width == 64) e8q_accum_neonA(codes, q, table.blocks, sums);
    else if constexpr (Width == 32) e8q_accum_neonC(codes, q, table.blocks, sums);
    else e8q_accum_neon_sign(codes, q, table.blocks, sums);
#else
    if constexpr (Width == 64) e8q_accum_scalar(codes, q, table.blocks, sums);
    else if constexpr (Width == 32) e8q_accum_scalarC(codes, q, table.blocks, sums);
    else e8q_accum_scalarD(codes, q, table.blocks, sums);
#endif
}

template <unsigned Width>
const FastLayout& get_layout(const char* backend) {
    static const FastLayout layout{Width, backend, archive_map<Width>(),
                                   prepare_table<Width>, scan_table<Width>,
                                   archived_search<prepare_table<Width>,scan_table<Width>>, archived_encode};
    return layout;
}
} // namespace

namespace e8q::detail {
const FastLayout& E8Q_ARCHIVE_LAYOUT(std::size_t entries) {
#if !T4_AVX512
    if (entries == 16) return get_layout<16>(E8Q_ARCHIVE_NAME);
#endif
    if (entries == 32) return get_layout<32>(E8Q_ARCHIVE_NAME);
    return get_layout<64>(E8Q_ARCHIVE_NAME);
}
} // namespace e8q::detail
