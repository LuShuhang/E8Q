#include <e8q/ivf_index.hpp>
#include "codec.hpp"
#include "ivf_support.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <exception>

namespace e8q {
using detail::DiskHeader;
using detail::read_vector;
using detail::write_vector;

struct IVFIndex::Impl : detail::Codec {
    explicit Impl(IndexConfig config, const Rotation* shared = nullptr) : Codec(config, shared) {}
    std::size_t num_vectors = 0;
    std::vector<float> rotated_centroids;
    detail::AlignedFloats tiles, raw;
    std::vector<std::uint32_t> offsets, ids;
    std::vector<std::size_t> tile_offsets;
    std::unique_ptr<detail::CentroidGraph> graph;
    // Sub-bit indexes store packed canonical codes. PQ4 scans groups of nibbles.
    std::vector<detail::Factor> factors;
    std::vector<std::uint8_t> codes, nibbles;

    void allocate_tiles() {
        const auto stride = layout ? detail::tile_words(blocks) : tile_bytes();
        tile_offsets.assign(config.num_clusters+1,0);
        for (std::size_t list=0;list<config.num_clusters;++list) {
            const std::size_t count = offsets[list+1]-offsets[list];
            const auto batches = (count+63)/64;
            if (batches && stride > (SIZE_MAX-tile_offsets[list])/batches)
                throw std::length_error("posting list is too large");
            tile_offsets[list+1]=tile_offsets[list]+batches*stride;
        }
        if (layout) tiles.resize(tile_offsets.back());
        else if (config.bits_per_8d==4) nibbles.resize(tile_offsets.back());
    }
    void store(std::size_t list, std::size_t pos, const std::uint8_t* row, detail::Factor f) {
        const auto offset=pos-offsets[list], lane=offset%64;
        if (layout) {
            const auto words=detail::tile_words(blocks);
            auto* tile=tiles.data()+tile_offsets[list]+(offset/64)*words;
            pack_lane(reinterpret_cast<std::uint8_t*>(tile),lane,row);
            auto* add=tile+words-192;
            add[lane]=f.add;
            add[64+lane]=f.rescale;
            add[128+lane]=f.error;
        } else {
            factors[pos]=f;
            if (row!=codes.data()+pos*code_stride)
                std::copy_n(row,code_stride,codes.data()+pos*code_stride);
            if (config.bits_per_8d==4)
                pack_lane(nibbles.data()+tile_offsets[list]+(offset/64)*tile_bytes(),lane,row);
        }
    }
    void write_full_arrays(std::ofstream& file) const {
        std::array<std::uint8_t,256> canonical{};
        for (std::size_t i=0;i<256;++i) canonical[layout->encode[i]]=static_cast<std::uint8_t>(i);
        // Write in bounded chunks, preserving the v10 canonical representation.
        const auto words=detail::tile_words(blocks);
        const std::uint64_t count=num_vectors, bytes=count*code_stride;
        file.write(reinterpret_cast<const char*>(&count),sizeof(count));
        for (std::size_t l=0;l<config.num_clusters;++l) {
            for (std::size_t s=offsets[l];s<offsets[l+1];s+=64) {
                const auto valid=std::min<std::size_t>(64,offsets[l+1]-s);
                const auto* add=tiles.data()+tile_offsets[l]+((s-offsets[l])/64+1)*words-192;
                detail::Factor fs[64];
                for (std::size_t j=0;j<valid;++j) fs[j]={add[j],add[64+j],add[128+j]};
                file.write(reinterpret_cast<const char*>(fs),valid*sizeof(*fs));
            }
        }
        file.write(reinterpret_cast<const char*>(&bytes),sizeof(bytes));
        std::vector<std::uint8_t> rows(64*blocks);
        for (std::size_t l=0;l<config.num_clusters;++l) {
            for (std::size_t s=offsets[l];s<offsets[l+1];s+=64) {
                const auto valid=std::min<std::size_t>(64,offsets[l+1]-s);
                const auto* tile=reinterpret_cast<const std::uint8_t*>(tiles.data()+tile_offsets[l]+((s-offsets[l])/64)*words);
                for (std::size_t j=0;j<valid;++j)
                    for (std::size_t b=0;b<blocks;++b) rows[j*blocks+b]=canonical[tile[b*64+j]];
                file.write(reinterpret_cast<const char*>(rows.data()),valid*blocks);
            }
        }
    }
    void init_graph(std::size_t threads) {
        if (config.num_clusters>=detail::CentroidGraph::min_clusters)
            graph=std::make_unique<detail::CentroidGraph>(rotated_centroids.data(),config.num_clusters,padded_dim,threads);
    }
    void search(const float* q,const float* transformed,std::size_t k,std::size_t probes,
                std::uint32_t* out,float* distances,bool exact) const {
        if (!num_vectors) throw std::logic_error("build the index before searching");
        if (!q || !out || !k || !probes) throw std::invalid_argument("invalid search input");
        probes=std::min(probes,config.num_clusters);
        std::vector<float> rotated;
        if (!transformed) {
            rotated.resize(padded_dim);
            rotation.apply_query(q,rotated.data());
            transformed=rotated.data();
        }
        if (layout) {
            if (exact && raw.empty()) throw std::logic_error("this compact index supports estimate-only search");
            const detail::PostingLists view{config.dimension,padded_dim,config.num_clusters,
                rotated_centroids.data(),offsets.data(),tile_offsets.data(),tiles.data(),
                raw.data(),ids.data(),graph.get()};
            layout->search(view,q,transformed,k,probes,out,distances,exact);
            return;
        }
        std::vector<detail::Candidate> centers(probes);
        if (graph) graph->nearest(transformed,probes,centers.data());
        else detail::flat_centroids(transformed,rotated_centroids.data(),padded_dim,config.num_clusters,probes,centers);
        const auto tables=build_query_tables(transformed);
        detail::SearchBuffer results(k);
        for (const auto& center:centers) {
            const auto list=center.id;
            const float coarse=center.distance*center.distance;
            for (std::size_t start=offsets[list];start<offsets[list+1];start+=64) {
                const auto count=std::min<std::size_t>(64,offsets[list+1]-start);
                const auto* tile=config.bits_per_8d==4 ?
                    nibbles.data()+tile_offsets[list]+((start-offsets[list])/64)*tile_bytes() :
                    codes.data()+start*code_stride;
                float scores[64];
                score_tile(tables,tile,count,scores);
                for (std::size_t j=0;j<count;++j) {
                    const auto f=factors[start+j];
                    results.insert(ids[start+j],f.add+coarse+f.rescale*scores[j]);
                }
            }
        }
        results.copy_results(out,distances);
    }
};

IVFIndex::IVFIndex(IndexConfig config) : impl_(std::make_unique<Impl>(config)) {}
IVFIndex::IVFIndex(IndexConfig config, const Rotation& r) : impl_(std::make_unique<Impl>(config, &r)) {}
IVFIndex::IVFIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
IVFIndex::~IVFIndex() = default;
IVFIndex::IVFIndex(IVFIndex&&) noexcept = default;
IVFIndex& IVFIndex::operator=(IVFIndex&&) noexcept = default;

void IVFIndex::build(const float* vectors, std::size_t n, const float* centroids,
                     const std::uint32_t* assignments, std::size_t threads) {
    if (!vectors || !centroids || !assignments || !n || n > UINT32_MAX || threads > INT32_MAX)
        throw std::invalid_argument("invalid preassigned IVF build input");
    auto next = std::make_unique<Impl>(impl_->config, &impl_->rotation);
    auto& ix = *next;
    ix.num_vectors = n;
    const auto d = ix.config.dimension, p = ix.padded_dim, lists = ix.config.num_clusters;
    if (n > SIZE_MAX / d || lists > SIZE_MAX / p) throw std::length_error("index is too large");
    ix.rotated_centroids.resize(lists * p);
    ix.rotation.apply_rows(centroids, lists, ix.rotated_centroids.data(), threads);
    ix.offsets.resize(lists + 1);
    ix.ids.resize(n);
    for (std::size_t i=0;i<n;++i) {
        if (assignments[i]>=lists) throw std::invalid_argument("cluster ID out of range");
        ++ix.offsets[assignments[i]+1];
    }
    std::partial_sum(ix.offsets.begin(),ix.offsets.end(),ix.offsets.begin());
    auto next_id=ix.offsets;
    for (std::size_t i=0;i<n;++i) ix.ids[next_id[assignments[i]]++]=static_cast<std::uint32_t>(i);
    if (ix.layout) ix.raw.resize(n*d);
    else {
        ix.factors.resize(n);
        ix.codes.resize(n*ix.code_stride);
    }
    ix.allocate_tiles();
    std::exception_ptr failure;
#ifdef _OPENMP
    const int workers=threads ? static_cast<int>(threads) : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic) num_threads(workers)
#endif
    for (std::size_t list=0;list<lists;++list) {
        try {
            const std::size_t first=ix.offsets[list], last=ix.offsets[list+1];
            if (first==last) continue;
            std::vector<float> rotated((last-first)*p);
            for (std::size_t pos=first;pos<last;++pos) {
                const float* row=vectors+ix.ids[pos]*d;
                ix.rotation.apply(row,rotated.data()+(pos-first)*p);
                if (ix.layout) std::copy_n(row,d,ix.raw.data()+pos*d);
            }
            std::vector<std::uint8_t> code(ix.code_stride);
            for (std::size_t pos=first;pos<last;++pos) {
                auto factor=ix.encode_vector(rotated.data()+(pos-first)*p,ix.rotated_centroids.data()+list*p,code.data());
                ix.store(list,pos,code.data(),factor);
            }
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(e8q_build_failure)
#endif
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    ix.init_graph(threads);
    impl_.swap(next);
}

void IVFIndex::build(const float* x, std::size_t n, std::size_t threads, std::size_t iterations) {
    const auto trained = detail::train_ivf_l2(impl_->config, x, n, threads, iterations);
    build(x, n, trained.centroids.data(), trained.assignments.data(), threads);
}

void IVFIndex::save(const std::string& path) const {
    const auto& ix = *impl_;
    if (!ix.num_vectors) throw std::logic_error("cannot save an empty index");
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    DiskHeader h{};
    std::memcpy(h.magic, detail::kDiskMagic, sizeof(h.magic));
    h.version = detail::kDiskVersion;
    h.reserved[0] = ix.layout ? 2 : 3; // v10 full and sub-bit codebook tags.
    h.reserved[1] = static_cast<std::uint8_t>(ix.rotation.kind());
    h.reserved[2] = (ix.graph ? 1u : 0u) | (ix.layout && ix.raw.empty() ? 2u : 0u);
    h.dimension = ix.config.dimension;
    h.padded_dimension = ix.padded_dim;
    h.num_clusters = ix.config.num_clusters;
    h.num_vectors = ix.num_vectors;
    h.code_stride = ix.code_stride;
    h.bits_per_8d = static_cast<std::uint8_t>(ix.config.bits_per_8d);
    h.fastscan = ix.layout || ix.config.bits_per_8d == 4;
    file.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (ix.rotation.kind() == RotationKind::Dense) write_vector(file, ix.rotation.matrix());
    else write_vector(file, ix.rotation.signs());
    write_vector(file, ix.rotated_centroids);
    write_vector(file, ix.offsets);
    write_vector(file, ix.ids);
    if (ix.layout) ix.write_full_arrays(file);
    else { write_vector(file, ix.factors); write_vector(file, ix.codes); }
    write_vector(file, ix.raw);
    if (ix.graph) ix.graph->save(file);
    file.close();
    if (!file) throw std::runtime_error("failed to write " + path);
}

IVFIndex IVFIndex::load(const std::string& path, std::size_t entries) {
    return read_index(path,entries,false);
}
IVFIndex IVFIndex::load_subbit(const std::string& path) { return read_index(path,0,true); }
namespace {
template<class T> void read_native(std::istream& in, T* data, std::size_t n) {
    if (n>static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())/sizeof(T) ||
        (n && !in.read(reinterpret_cast<char*>(data),n*sizeof(T))))
        throw std::runtime_error("truncated native E8Q index");
}
std::size_t remaining(std::istream& in) {
    const auto start=in.tellg();
    in.seekg(0,std::ios::end);
    const auto end=in.tellg();
    in.seekg(start);
    if (!in || start<0 || end<start) throw std::runtime_error("invalid index length");
    return static_cast<std::size_t>(end-start);
}
}

IVFIndex IVFIndex::read_native_index(const std::string& path, std::size_t entries, bool subbit) {
    std::ifstream in(path,std::ios::binary);
    std::uint64_t header[4]{};
    read_native(in,header,subbit ? 4 : 3);
    const std::size_t n=header[0], d=header[1], lists=header[2], bits=subbit ? header[3] : 8;
    std::uint8_t flags[2];
    read_native(in,flags,2);
    if (!n || n>UINT32_MAX || !d || d>UINT32_MAX-63 || !lists || lists>UINT32_MAX ||
        flags[0]>1 || flags[1]!=0 || (subbit && (bits<4 || bits>7)) ||
        lists>remaining(in)/sizeof(std::uint64_t))
        throw std::runtime_error("unrecognized native E8Q L2 index");
    const auto p=(d+63)/64*64, blocks=p/8;
    if (n>SIZE_MAX/d/sizeof(float) || lists>SIZE_MAX/p/sizeof(float))
        throw std::runtime_error("invalid native E8Q dimensions");
    std::vector<std::uint64_t> sizes(lists);
    read_native(in,sizes.data(),lists);
    std::vector<std::uint32_t> offsets(lists+1);
    std::size_t batches=0;
    const std::size_t lanes=subbit ? 32 : 64;
    for (std::size_t l=0;l<lists;++l) {
        if (sizes[l]>n-offsets[l]) throw std::runtime_error("invalid native posting count");
        offsets[l+1]=static_cast<std::uint32_t>(offsets[l]+sizes[l]);
        batches+=(sizes[l]+lanes-1)/lanes;
    }
    if (offsets.back()!=n) throw std::runtime_error("invalid native posting offsets");
    const Rotation rotation=[&]() {
        if (flags[0]==1) {
            if (p/2>remaining(in)) throw std::runtime_error("truncated FHT state");
            std::vector<std::uint8_t> signs(p/2);
            read_native(in,signs.data(),signs.size());
            return Rotation::from_signs(d,signs.data(),signs.size());
        }
        if (p>SIZE_MAX/p/sizeof(float) || d*p>remaining(in)/sizeof(float))
            throw std::runtime_error("truncated dense rotation");
        std::vector<float> matrix(p*p,0.f);
        read_native(in,matrix.data(),d*p);
        return Rotation::from_matrix(d,p,matrix.data());
    }();
    const auto config=subbit ? IndexConfig::subbit(d,lists,bits) : IndexConfig(d,lists,entries);
    IVFIndex result(config,rotation);
    auto& ix=*result.impl_;
    ix.num_vectors=n;
    ix.offsets=std::move(offsets);
    if (lists>=detail::CentroidGraph::min_clusters) {
        std::ifstream sidecar(path+".hnsw",std::ios::binary);
        ix.graph=detail::CentroidGraph::load(sidecar,lists,p);
        ix.rotated_centroids.resize(lists*p);
        ix.graph->copy_centers(ix.rotated_centroids.data());
    } else {
        if (lists*p>remaining(in)/sizeof(float)) throw std::runtime_error("truncated centroids");
        ix.rotated_centroids.resize(lists*p);
        read_native(in,ix.rotated_centroids.data(),lists*p);
    }
    const auto stride=(blocks*bits)/8;
    const auto batch_bytes=lanes*(stride+3*sizeof(float));
    const auto id_bytes=n*sizeof(std::uint32_t), left=remaining(in);
    if (left<id_bytes || batches>(left-id_bytes)/batch_bytes) throw std::runtime_error("truncated native postings");
    const auto extra=left-id_bytes-batches*batch_bytes;
    const auto raw_bytes=n*d*sizeof(float);
    if (subbit ? extra!=1 : (extra && extra!=raw_bytes)) throw std::runtime_error("unrecognized native posting layout");
    ix.allocate_tiles();
    if (subbit) {
        // Each source tile contains 32 row-major packed codes, then three factor arrays.
        ix.codes.resize(n*stride);
        ix.factors.resize(n);
        std::vector<std::uint8_t> rows(lanes*stride);
        std::array<float,96> factors{};
        for (std::size_t l=0;l<lists;++l)
            for (std::size_t start=ix.offsets[l];start<ix.offsets[l+1];start+=lanes) {
                read_native(in,rows.data(),rows.size());
                read_native(in,factors.data(),factors.size());
                for (std::size_t j=0;j<std::min<std::size_t>(lanes,ix.offsets[l+1]-start);++j)
                    ix.store(l,start+j,rows.data()+j*stride,{factors[j],factors[32+j],factors[64+j]});
            }
    } else {
        read_native(in,ix.tiles.data(),ix.tiles.size());
        std::array<std::uint8_t,256> map{};
        for (unsigned i=0;i<256;++i) map[i]=ix.layout->encode[i^15u];
        if (!std::is_sorted(map.begin(),map.end()))
            for (std::size_t t=0;t<batches;++t) {
                auto* code=reinterpret_cast<std::uint8_t*>(ix.tiles.data()+t*detail::tile_words(blocks));
                for (std::size_t i=0;i<64*blocks;++i) code[i]=map[code[i]];
            }
        if (extra) {
            ix.raw.resize(n*d);
            read_native(in,ix.raw.data(),ix.raw.size());
        }
    }
    ix.ids.resize(n);
    read_native(in,ix.ids.data(),n);
    if (subbit) {
        std::uint8_t codebook=0;
        read_native(in,&codebook,1);
        if (codebook!=2) throw std::runtime_error("expected the CFS block-half codebook");
    }
    return result;
}
IVFIndex IVFIndex::read_index(const std::string& path, std::size_t entries, bool subbit) {
    std::ifstream file(path, std::ios::binary);
    DiskHeader h{};
    if (!file.read(h.magic,sizeof(h.magic))) throw std::runtime_error("cannot read " + path);
    if (std::memcmp(h.magic,detail::kDiskMagic,sizeof(h.magic))) return read_native_index(path,entries,subbit);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        h.version != detail::kDiskVersion || !h.dimension || h.dimension > UINT32_MAX - 63 ||
        !h.num_vectors || h.num_vectors > UINT32_MAX || !h.num_clusters || h.num_clusters > UINT32_MAX)
        throw std::runtime_error("expected a v10 E8Q FastScan index: " + path);
    const bool full = h.bits_per_8d == 8 && h.reserved[0] == 2 && h.fastscan == 1;
    const bool low = h.bits_per_8d >= 4 && h.bits_per_8d <= 7 && h.reserved[0] == 3 &&
                     h.fastscan == (h.bits_per_8d == 4);
    if (subbit ? !low : !full)
        throw std::runtime_error("index type does not match the requested loader");
    const std::size_t d = h.dimension;
    const std::size_t p = h.padded_dimension;
    const auto standard_p=d<=64 ? detail::round_up_power_of_two(d) : (d+63)/64*64;
    if ((p!=standard_p && !(d<=64 && p==64)) || ((p/8)*h.bits_per_8d+7)/8 != h.code_stride ||
        p > SIZE_MAX / p || h.num_vectors > SIZE_MAX / d || h.num_clusters > SIZE_MAX / p)
        throw std::runtime_error("invalid dimensions in " + path);
    const Rotation rotation = [&]() {
        if (h.reserved[1] == static_cast<unsigned>(RotationKind::Dense)) {
            const auto matrix = read_vector<float>(file, p * p);
            return Rotation::from_matrix(d, p, matrix.data());
        }
        if (h.reserved[1] == static_cast<unsigned>(RotationKind::FhtKac)) {
            const auto signs = read_vector<std::uint8_t>(file, p / 2);
            return Rotation::from_signs(d, signs.data(), signs.size());
        }
        throw std::runtime_error("unknown rotation in " + path);
    }();
    const auto config = subbit ? IndexConfig::subbit(d,h.num_clusters,h.bits_per_8d) :
                                IndexConfig(d,h.num_clusters,entries);
    IVFIndex result(config,rotation);
    auto& ix = *result.impl_;
    ix.num_vectors = h.num_vectors;
    ix.rotated_centroids = read_vector<float>(file, h.num_clusters * p);
    ix.offsets = read_vector<std::uint32_t>(file, h.num_clusters + 1);
    if (ix.offsets.front() != 0 || ix.offsets.back() != h.num_vectors ||
        !std::is_sorted(ix.offsets.begin(), ix.offsets.end())) throw std::runtime_error("invalid posting offsets");
    ix.ids = read_vector<std::uint32_t>(file, h.num_vectors);
    ix.allocate_tiles();
    if (full) {
        const auto factors=read_vector<detail::Factor>(file,h.num_vectors);
        detail::check_array_size<std::uint8_t>(file,h.num_vectors*ix.code_stride);
        std::vector<std::uint8_t> rows(64*ix.code_stride);
        for (std::size_t l=0;l<h.num_clusters;++l)
            for (std::size_t s=ix.offsets[l];s<ix.offsets[l+1];s+=64) {
                const auto count=std::min<std::size_t>(64,ix.offsets[l+1]-s);
                if (!file.read(reinterpret_cast<char*>(rows.data()),count*ix.code_stride))
                    throw std::runtime_error("truncated E8Q codes");
                for (std::size_t j=0;j<count;++j) ix.store(l,s+j,rows.data()+j*ix.code_stride,factors[s+j]);
            }
    } else {
        ix.factors=read_vector<detail::Factor>(file,h.num_vectors);
        ix.codes=read_vector<std::uint8_t>(file,h.num_vectors*ix.code_stride);
        if (ix.config.bits_per_8d==4)
            for (std::size_t l=0;l<h.num_clusters;++l)
                for (std::size_t i=ix.offsets[l];i<ix.offsets[l+1];++i)
                    ix.store(l,i,ix.codes.data()+i*ix.code_stride,ix.factors[i]);
    }
    ix.raw=read_vector<float,detail::AlignedAllocator<float>>(file,full && !(h.reserved[2]&2u) ? h.num_vectors*d : 0);
    if (h.reserved[2]&1u) ix.graph=detail::CentroidGraph::load(file,h.num_clusters,p);
    else ix.init_graph(1);
    return result;
}

void IVFIndex::search(const float* q, std::size_t k, std::size_t probes, std::uint32_t* ids, float* d) const {
    impl_->search(q, nullptr, k, probes, ids, d, true);
}
void IVFIndex::search_estimate_only(const float* q, std::size_t k, std::size_t probes,
                                    std::uint32_t* ids, float* d) const {
    impl_->search(q, nullptr, k, probes, ids, d, false);
}
void IVFIndex::search_rotated(const float* q, const float* rotated, std::size_t k,
                              std::size_t probes, std::uint32_t* ids, float* distances) const {
    if (!rotated) throw std::invalid_argument("null rotated query");
    impl_->search(q, rotated, k, probes, ids, distances, true);
}
void IVFIndex::search_batch(const float* q, std::size_t n, std::size_t k, std::size_t probes,
                            std::uint32_t* ids, float* distances) const {
    if (!impl_->num_vectors) throw std::logic_error("build the index before searching");
    if (!k || !probes || (n && (!q || !ids))) throw std::invalid_argument("invalid query batch");
    if (n > SIZE_MAX / std::max(k, impl_->padded_dim)) throw std::length_error("query batch too large");
    for (std::size_t i=0;i<n;++i)
        impl_->search(q+i*impl_->config.dimension,nullptr,k,probes,ids+i*k,distances ? distances+i*k : nullptr,true);
}
const Rotation& IVFIndex::rotation() const { return impl_->rotation; }
const IndexConfig& IVFIndex::config() const noexcept { return impl_->config; }
const char* IVFIndex::backend() const noexcept { return impl_->backend_name(); }
std::size_t IVFIndex::entries() const noexcept { return impl_->config.entries; }
std::size_t IVFIndex::size() const noexcept { return impl_->num_vectors; }
std::size_t IVFIndex::padded_dimension() const noexcept { return impl_->padded_dim; }
} // namespace e8q
