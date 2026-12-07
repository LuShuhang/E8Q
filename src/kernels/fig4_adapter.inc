#include "backend.hpp"
#include "rabitqlib/quantization/ca256_codebook.hpp"
#include <immintrin.h>
#include "ivf_search.hpp"

namespace {
#include "fig4_layout.hpp"
using namespace e8q::detail;

NativeTable prepare_table(const float* q, std::size_t blocks) {
    auto table = std::make_shared<fig4::Tables>();
    table->build(q, blocks * 8);
    return {table, blocks, table->scale};
}
void scan_table(const NativeTable& table, const std::uint8_t* codes, std::int16_t* sums) {
    fig4::scan(codes, *static_cast<const fig4::Tables*>(table.state.get()), sums);
}
} // namespace

namespace e8q::detail {
const FastLayout& E8Q_FIG4_LAYOUT() {
    static const FastLayout layout{fig4::entries, E8Q_FIG4_NAME,
                                   from_experiment_map(fig4::code_map()), prepare_table, scan_table,
                                   archived_search<prepare_table,scan_table>, archived_encode};
    return layout;
}
} // namespace e8q::detail
