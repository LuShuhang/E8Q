#define T4_AVX2 0
#define T4_AVX512 0
#define T4_NEON 0
#define E8Q_ARCHIVE_LAYOUT portable_layout
#define E8Q_ARCHIVE_NAME "scalar"
#include "archive_adapter.inc"

namespace e8q::detail {
Factor direction_factor(const float* residual, const float* centroid, const float* direction, std::size_t dim) {
    return archived_factor(residual,centroid,direction,dim);
}
void flat_centroids(const float* q, const float* c, std::size_t d, std::size_t lists,
                    std::size_t probes, std::vector<Candidate>& out) {
    archived_flat(q,c,d,lists,probes,out);
}
}
