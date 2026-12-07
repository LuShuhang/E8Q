#include "posting_list.hpp"
#include <hnswlib/hnswlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace e8q::detail {
struct CentroidGraph::Impl {
    std::size_t count, dim;
    hnswlib::L2Space space;
    hnswlib::HierarchicalNSW<float> index;
    Impl(std::size_t n, std::size_t d, bool build)
        : count(n), dim(d), space(d), index(&space,build ? n : 1,16,400) {}
};

CentroidGraph::CentroidGraph(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CentroidGraph::~CentroidGraph() = default;
CentroidGraph::CentroidGraph(const float* centers, std::size_t count, std::size_t dim, std::size_t threads)
    : impl_(std::make_unique<Impl>(count,dim,true)) {
#ifdef _OPENMP
    const int workers = threads ? static_cast<int>(threads) : omp_get_max_threads();
#pragma omp parallel for num_threads(workers)
#else
    (void)threads;
#endif
    for (std::size_t i=0;i<count;++i) impl_->index.addPoint(centers+i*dim,i);
}
void CentroidGraph::nearest(const float* q, std::size_t probes, Candidate* out) const {
    auto found=impl_->index.searchKnnWithEf(q,probes,std::max<std::size_t>(768,2*probes));
    if (found.size()!=probes) throw std::runtime_error("incomplete centroid graph");
    for (std::size_t i=0;i<probes;++i) {
        out[i]={static_cast<std::uint32_t>(found.top().second),std::sqrt(found.top().first)};
        found.pop();
    }
}
void CentroidGraph::save(std::ostream& out) const { impl_->index.saveIndex(out); }
std::unique_ptr<CentroidGraph> CentroidGraph::load(std::istream& in, std::size_t count, std::size_t dim) {
    // Verify the paper's native hnswlib header before it sizes internal arrays.
    const auto start=in.tellg();
    std::size_t header[6]{};
    if (!in.read(reinterpret_cast<char*>(header),sizeof(header)) || header[0]!=0 ||
        header[1]!=count || header[2]!=count || header[5]!=32*sizeof(unsigned)+sizeof(unsigned) ||
        header[4]!=header[5]+dim*sizeof(float) || header[3]!=header[4]+sizeof(hnswlib::labeltype))
        throw std::runtime_error("invalid centroid graph header");
    in.seekg(start);
    auto state=std::make_unique<Impl>(count,dim,false);
    state->index.loadIndex(in,&state->space,count);
    if (!in) throw std::runtime_error("truncated centroid graph");
    std::vector<bool> used(count);
    for (std::size_t i=0;i<count;++i) {
        const auto id=state->index.getExternalLabel(i);
        if (id>=count || used[id]) throw std::runtime_error("invalid centroid graph label");
        used[id]=true;
    }
    return std::unique_ptr<CentroidGraph>(new CentroidGraph(std::move(state)));
}
void CentroidGraph::copy_centers(float* out) const {
    for (std::size_t i=0;i<impl_->count;++i) {
        const auto label=impl_->index.getExternalLabel(i);
        std::memcpy(out+label*impl_->dim,impl_->index.getDataByInternalId(i),impl_->dim*sizeof(float));
    }
}
} // namespace e8q::detail
