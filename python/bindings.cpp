#include <e8q/ivf_index.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>

namespace py = pybind11;
using namespace e8q;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Ids = py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

static void vector_shape(const Floats& a, std::size_t d) {
    if (a.ndim() != 1 || static_cast<std::size_t>(a.shape(0)) != d)
        throw py::value_error("expected a vector of the configured dimension");
}
static void matrix_shape(const Floats& a, std::size_t d) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(1)) != d)
        throw py::value_error("expected an (n, dimension) matrix");
}
template <class T> static py::array_t<T> array_copy(const std::vector<T>& data) {
    py::array_t<T> out(data.size());
    if (!data.empty())
        std::memcpy(out.mutable_data(), data.data(), data.size() * sizeof(T));
    return out;
}
static py::tuple search(const IVFIndex& ix, const Floats& q, std::size_t k, std::size_t nprobe,
                        bool estimate) {
    auto dim = ix.config().dimension;
    bool single = q.ndim() == 1;
    if (single)
        vector_shape(q, dim);
    else
        matrix_shape(q, dim);
    if (k == 0 || nprobe == 0)
        throw py::value_error("k and nprobe must be positive");
    auto count = single ? py::ssize_t(1) : q.shape(0);
    std::vector<py::ssize_t> shape;
    if (!single)
        shape.push_back(count);
    shape.push_back(static_cast<py::ssize_t>(k));
    py::array_t<std::uint32_t> ids(shape);
    py::array_t<float> distances(shape);
    auto* out = ids.mutable_data();
    auto* values = distances.mutable_data();
    auto* data = q.data();
    {
        py::gil_scoped_release release;
        if (!estimate && !single) {
            ix.search_batch(data,count,k,nprobe,out,values);
        } else for (py::ssize_t i = 0; i < count; ++i) {
            if (estimate)
                ix.search_estimate_only(data + i * dim, k, nprobe, out + i * k, values + i * k);
            else
                ix.search(data + i * dim, k, nprobe, out + i * k, values + i * k);
        }
    }
    return py::make_tuple(ids, distances);
}
PYBIND11_MODULE(_e8q, m) {
    py::class_<Rotation>(m,"Rotation")
        .def_static("fht_kac",&Rotation::fht_kac,py::arg("dimension"),py::arg("seed")=0)
        .def_static("random",&Rotation::random,py::arg("dimension"),py::arg("seed")=0)
        .def_static("from_matrix",[](std::size_t d,const Floats& matrix) {
            if (matrix.ndim()!=2 || matrix.shape(0)!=matrix.shape(1))
                throw py::value_error("rotation matrix must be square");
            return Rotation::from_matrix(d,matrix.shape(0),matrix.data());
        },py::arg("dimension"),py::arg("matrix"))
        .def_static("from_signs",[](std::size_t d,const Bytes& signs) {
            if (signs.ndim()!=1)throw py::value_error("expected a vector of sign bytes");
            return Rotation::from_signs(d,signs.data(),signs.size());
        },py::arg("dimension"),py::arg("signs"))
        .def_property_readonly("dimension",&Rotation::dimension)
        .def_property_readonly("padded_dimension",&Rotation::padded_dimension)
        .def_property_readonly("kind",[](const Rotation& r){return r.kind()==RotationKind::Dense?"dense":"fht_kac";})
        .def_property_readonly("matrix",[](const Rotation& r){
            if (r.kind()!=RotationKind::Dense)throw py::value_error("FHT rotation has sign bytes");
            const auto p=static_cast<py::ssize_t>(r.padded_dimension());
            py::array_t<float> out({p,p});std::memcpy(out.mutable_data(),r.matrix().data(),r.matrix().size()*sizeof(float));return out;
        })
        .def_property_readonly("signs",[](const Rotation& r){return array_copy(r.signs());})
        .def("apply",[](const Rotation& r,const Floats& input) {
            const bool single=input.ndim()==1;
            if(single)vector_shape(input,r.dimension());else matrix_shape(input,r.dimension());
            const py::ssize_t n=single?1:input.shape(0),p=r.padded_dimension();
            std::vector<py::ssize_t> shape=single?std::vector<py::ssize_t>{p}:std::vector<py::ssize_t>{n,p};
            py::array_t<float> out(shape);
            r.apply_rows(input.data(),n,out.mutable_data());return out;
        })
        .def("apply_query",[](const Rotation& r,const Floats& input) {
            const bool single=input.ndim()==1;
            if(single)vector_shape(input,r.dimension());else matrix_shape(input,r.dimension());
            const py::ssize_t n=single?1:input.shape(0),p=r.padded_dimension();
            std::vector<py::ssize_t> shape=single?std::vector<py::ssize_t>{p}:std::vector<py::ssize_t>{n,p};
            py::array_t<float> out(shape);
            if(single)r.apply_query(input.data(),out.mutable_data());
            else r.apply_queries(input.data(),n,out.mutable_data());
            return out;
        });
    py::class_<EncodedVector>(m, "EncodedVector")
        .def_property_readonly("codes", [](const EncodedVector& x) { return array_copy(x.codes); })
        .def_readonly("bits_per_8d", &EncodedVector::bits_per_8d)
        .def_readonly("add", &EncodedVector::add)
        .def_readonly("rescale", &EncodedVector::rescale)
        .def_readonly("error", &EncodedVector::error)
        .def_readonly("squared_norm", &EncodedVector::squared_norm);
    py::class_<PreparedQuery>(m, "PreparedQuery");
    py::class_<EncodedBatch>(m, "EncodedBatch").def("__len__", &EncodedBatch::size);
    py::class_<Estimate>(m, "Estimate")
        .def_readonly("squared_l2", &Estimate::squared_l2)
        .def_readonly("inner_product", &Estimate::inner_product)
        .def_readonly("l2_confidence_radius", &Estimate::l2_confidence_radius);
    py::class_<Quantizer>(m, "Quantizer")
        .def(py::init([](std::size_t d, std::size_t entries, py::object centroid, py::object rotation) {
                 Floats center;
                 const float* ptr = nullptr;
                 if (!centroid.is_none()) {
                     center = centroid.cast<Floats>();
                     vector_shape(center, d);
                     ptr = center.data();
                 }
                 if (!rotation.is_none()) return Quantizer(d, entries, ptr, rotation.cast<Rotation>());
                 return Quantizer(d, entries, ptr);
             }), py::arg("dimension"), py::arg("entries"), py::arg("centroid") = py::none(),
                 py::arg("rotation") = py::none())
        .def_static("subbit", [](std::size_t d, unsigned bits, py::object centroid, const Rotation* rotation) {
            Floats center;
            if (!centroid.is_none()) {
                center = centroid.cast<Floats>();
                vector_shape(center, d);
            }
            return Quantizer::subbit(d,bits,centroid.is_none() ? nullptr : center.data(),rotation);
        }, py::arg("dimension"), py::arg("bits_per_8d"), py::arg("centroid") = py::none(),
           py::arg("rotation") = nullptr)
        .def_property_readonly("bits_per_8d", &Quantizer::bits_per_8d)
        .def_property_readonly("entries", &Quantizer::entries)
        .def_property_readonly("backend", &Quantizer::backend)
        .def_property_readonly("rotation",[](const Quantizer& q){return q.rotation();})
        .def_property_readonly("code_bytes", &Quantizer::code_bytes)
        .def_property_readonly("padded_dimension", &Quantizer::padded_dimension)
        .def("encode",
             [](const Quantizer& q, const Floats& x) {
                 vector_shape(x, q.dimension());
                 return q.encode(x.data());
             })
        .def("encode_batch",
             [](const Quantizer& q, const Floats& x) {
                 matrix_shape(x, q.dimension());
                 auto n = x.shape(0);
                 auto ptr = x.data();
                 py::gil_scoped_release release;
                 return q.encode_batch(ptr, n);
             })
        .def("prepare_query",
             [](const Quantizer& q, const Floats& x) {
                 vector_shape(x, q.dimension());
                 return q.prepare_query(x.data());
             })
        .def("decode_direction",
             [](const Quantizer& q, const Bytes& x) {
                 if (x.ndim() != 1)
                     throw py::value_error("expected a one-dimensional code");
                 return array_copy(q.decode_direction(x.data(), x.size()));
             })
        .def("score", &Quantizer::score)
        .def("scan", [](const Quantizer& q, const PreparedQuery& p, const EncodedBatch& b) {
            std::vector<Estimate> scores;
            {
                py::gil_scoped_release release;
                scores = q.scan(p, b);
            }
            py::array_t<float> l2(scores.size()), ip(scores.size()), radius(scores.size());
            for (std::size_t i = 0; i < scores.size(); ++i) {
                l2.mutable_data()[i] = scores[i].squared_l2;
                ip.mutable_data()[i] = scores[i].inner_product;
                radius.mutable_data()[i] = scores[i].l2_confidence_radius;
            }
            return py::make_tuple(l2, ip, radius);
        });
    py::class_<IVFIndex>(m, "IVFIndex")
        .def(py::init([](std::size_t d, std::size_t n, std::size_t entries, py::object rotation) {
                 const IndexConfig config{d, n, entries};
                 if (!rotation.is_none()) return IVFIndex(config, rotation.cast<Rotation>());
                 return IVFIndex(config);
             }), py::arg("dimension"), py::arg("num_clusters"), py::arg("entries"),
                 py::arg("rotation") = py::none())
        .def_static("subbit", [](std::size_t d, std::size_t n, unsigned bits, const Rotation* rotation) {
            const auto config = IndexConfig::subbit(d,n,bits);
            return rotation ? IVFIndex(config,*rotation) : IVFIndex(config);
        }, py::arg("dimension"), py::arg("num_clusters"), py::arg("bits_per_8d"),
           py::arg("rotation") = nullptr)
        .def_property_readonly("bits_per_8d", [](const IVFIndex& ix){return ix.config().bits_per_8d;})
        .def_property_readonly("entries", &IVFIndex::entries)
        .def_property_readonly("backend", &IVFIndex::backend)
        .def_property_readonly("rotation", [](const IVFIndex& ix) { return ix.rotation(); })
        .def(
            "build",
            [](IVFIndex& ix, const Floats& x, std::size_t threads, std::size_t iterations) {
                matrix_shape(x, ix.config().dimension);
                auto n = x.shape(0);
                auto ptr = x.data();
                py::gil_scoped_release release;
                ix.build(ptr, n, threads, iterations);
            },
            py::arg("vectors"), py::arg("threads") = 0, py::arg("iterations") = 20)
        .def(
            "build_preassigned",
            [](IVFIndex& ix, const Floats& x, const Floats& centers, const Ids& ids,
               std::size_t threads) {
                matrix_shape(x, ix.config().dimension);
                matrix_shape(centers, ix.config().dimension);
                if (static_cast<std::size_t>(centers.shape(0)) != ix.config().num_clusters ||
                    ids.ndim() != 1 || ids.shape(0) != x.shape(0))
                    throw py::value_error("centroid or assignment count does not match");
                auto n = x.shape(0);
                auto a = x.data();
                auto c = centers.data();
                auto b = ids.data();
                py::gil_scoped_release release;
                ix.build(a, n, c, b, threads);
            },
            py::arg("vectors"), py::arg("centroids"), py::arg("cluster_ids"),
            py::arg("threads") = 0)
        .def(
            "search",
            [](const IVFIndex& ix, const Floats& q, std::size_t k, std::size_t probe) {
                return search(ix, q, k, probe, false);
            },
            py::arg("queries"), py::arg("k"), py::arg("nprobe"))
        .def(
            "search_rotated",
            [](const IVFIndex& ix,const Floats& raw,const Floats& transformed,
               std::size_t k,std::size_t probe) {
                const bool single=raw.ndim()==1;
                if(single){vector_shape(raw,ix.config().dimension);vector_shape(transformed,ix.padded_dimension());}
                else {matrix_shape(raw,ix.config().dimension);matrix_shape(transformed,ix.padded_dimension());
                    if(raw.shape(0)!=transformed.shape(0))throw py::value_error("query row counts differ");}
                if(!k || !probe)throw py::value_error("k and nprobe must be positive");
                const py::ssize_t n=single?1:raw.shape(0);
                std::vector<py::ssize_t> shape=single?std::vector<py::ssize_t>{static_cast<py::ssize_t>(k)}:
                    std::vector<py::ssize_t>{n,static_cast<py::ssize_t>(k)};
                py::array_t<std::uint32_t> ids(shape);py::array_t<float> distances(shape);
                const auto* x=raw.data();const auto* r=transformed.data();auto* out=ids.mutable_data();auto* dist=distances.mutable_data();
                {py::gil_scoped_release release;
                    for(py::ssize_t i=0;i<n;++i)ix.search_rotated(x+i*ix.config().dimension,
                        r+i*ix.padded_dimension(),k,probe,out+i*k,dist+i*k);}
                return py::make_tuple(ids,distances);
            },py::arg("queries"),py::arg("rotated_queries"),py::arg("k"),py::arg("nprobe"))
        .def(
            "search_estimate_only",
            [](const IVFIndex& ix, const Floats& q, std::size_t k, std::size_t probe) {
                return search(ix, q, k, probe, true);
            },
            py::arg("queries"), py::arg("k"), py::arg("nprobe"))
        .def("save", &IVFIndex::save)
        .def_static("load", &IVFIndex::load, py::arg("path"), py::arg("entries"))
        .def_static("load_subbit", &IVFIndex::load_subbit, py::arg("path"))
        .def("__len__", &IVFIndex::size)
        .def_property_readonly("padded_dimension", &IVFIndex::padded_dimension);
}
