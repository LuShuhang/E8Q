#include <e8q/quantizer.hpp>
#include "codec.hpp"

namespace e8q {
struct Quantizer::Impl : detail::Codec {
    std::vector<float> centroid, transformed_centroid;
    Impl(IndexConfig config, const float* center,
         const Rotation* shared = nullptr)
        : Codec(config, shared), centroid(config.dimension), transformed_centroid(padded_dim) {
        if (center)
            std::copy_n(center, config.dimension, centroid.data());
        rotation.apply(centroid.data(), transformed_centroid.data());
    }
};

struct PreparedQuery::Data {
    std::shared_ptr<const void> owner;
    detail::QueryTables tables;
    float coarse, squared_norm;
};
struct EncodedBatch::Data {
    std::shared_ptr<const void> owner;
    std::vector<std::uint8_t> codes;
    std::vector<detail::Factor> factors;
    std::vector<float> norms;
};

Quantizer::Quantizer(std::size_t d, std::size_t entries, const float* center)
    : impl_(std::make_shared<Impl>(IndexConfig{d,1,entries}, center)) {}
Quantizer::Quantizer(std::size_t d, std::size_t entries, const float* center,
                     const Rotation& rotation)
    : impl_(std::make_shared<Impl>(IndexConfig{d,1,entries}, center, &rotation)) {}
Quantizer::Quantizer(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
Quantizer Quantizer::subbit(std::size_t d, unsigned bits, const float* center, const Rotation* rotation) {
    return Quantizer(std::make_shared<Impl>(IndexConfig::subbit(d,1,bits), center, rotation));
}
unsigned Quantizer::bits_per_8d() const noexcept { return impl_->config.bits_per_8d; }
const Rotation& Quantizer::rotation() const { return impl_->rotation; }
const char* Quantizer::backend() const noexcept { return impl_->backend_name(); }
std::size_t Quantizer::entries() const noexcept { return impl_->config.entries; }
std::size_t Quantizer::dimension() const noexcept {
    return impl_->config.dimension;
}
std::size_t Quantizer::padded_dimension() const noexcept {
    return impl_->padded_dim;
}
std::size_t Quantizer::code_bytes() const noexcept {
    return impl_->code_stride;
}
std::size_t EncodedBatch::size() const noexcept {
    return data_->factors.size();
}

EncodedVector Quantizer::encode(const float* x) const {
    if (!x)
        throw std::invalid_argument("null input vector");
    EncodedVector out;
    out.codes.resize(code_bytes());
    out.bits_per_8d = bits_per_8d();
    std::vector<float> rotated(padded_dimension());
    impl_->rotation.apply(x, rotated.data());
    auto f =
        impl_->encode_vector(rotated.data(), impl_->transformed_centroid.data(), out.codes.data());
    out.add = f.add;
    out.rescale = f.rescale;
    out.error = f.error;
    out.squared_norm = detail::norm_sqr(x, dimension());
    return out;
}

std::vector<float> Quantizer::decode_direction(const std::uint8_t* codes, std::size_t bytes) const {
    if (!codes || bytes != code_bytes())
        throw std::invalid_argument("wrong code length");
    std::vector<float> out(padded_dimension());
    const float scale = 1.f / std::sqrt(2.f * impl_->blocks);
    for (std::size_t b = 0; b < impl_->blocks; ++b) {
        const auto id = impl_->code_at(codes,b);
        for (std::size_t j = 0; j < 8; ++j)
            out[8 * b + j] = impl_->roots[id].value[j] * scale;
    }
    return out;
}

PreparedQuery Quantizer::prepare_query(const float* q) const {
    if (!q)
        throw std::invalid_argument("null query");
    auto out = std::make_shared<PreparedQuery::Data>();
    out->owner = impl_;
    std::vector<float> rotated(padded_dimension());
    impl_->rotation.apply_query(q, rotated.data());
    out->tables = impl_->build_query_tables(rotated.data());
    out->coarse = detail::l2_sqr(q, impl_->centroid.data(), dimension());
    out->squared_norm = detail::norm_sqr(q, dimension());
    return PreparedQuery(std::move(out));
}

static Estimate finish_estimate(float value, float coarse, float query_norm, float vector_norm,
                                const detail::Factor& factor) {
    const float distance = coarse + factor.add + factor.rescale * value;
    return {distance, 0.5f * (query_norm + vector_norm - distance),
            factor.error * std::sqrt(coarse)};
}

Estimate Quantizer::score(const PreparedQuery& q, const EncodedVector& x) const {
    if (q.data_->owner != impl_ || x.codes.size() != code_bytes() || x.bits_per_8d != bits_per_8d())
        throw std::invalid_argument("incompatible query or code length");
    float value = impl_->score_scalar(x.codes.data(), q.data_->tables);
    return finish_estimate(value, q.data_->coarse, q.data_->squared_norm, x.squared_norm,
                           {x.add, x.rescale, x.error});
}

EncodedBatch Quantizer::encode_batch(const float* rows, std::size_t n) const {
    if (n && !rows)
        throw std::invalid_argument("null batch");
    if (n > (std::numeric_limits<std::size_t>::max() / std::max(dimension(), code_bytes())) - 63)
        throw std::length_error("batch is too large");
    auto out = std::make_shared<EncodedBatch::Data>();
    out->owner = impl_;
    out->factors.resize(n);
    out->norms.resize(n);
    const auto stride = code_bytes();
    out->codes.resize(((n + 63) / 64) * impl_->tile_bytes());
    std::vector<float> rotated(padded_dimension());
    std::vector<std::uint8_t> scratch(stride);
    for (std::size_t i = 0; i < n; ++i) {
        const float* x = rows + i * dimension();
        impl_->rotation.apply(x, rotated.data());
        auto* codes = scratch.data();
        out->factors[i] =
            impl_->encode_vector(rotated.data(), impl_->transformed_centroid.data(), codes);
        out->norms[i] = detail::norm_sqr(x, dimension());
        impl_->pack_lane(out->codes.data() + (i/64)*impl_->tile_bytes(), i%64, codes);
    }
    return EncodedBatch(std::move(out));
}

std::vector<Estimate> Quantizer::scan(const PreparedQuery& q, const EncodedBatch& batch) const {
    const auto& data = *batch.data_;
    if (q.data_->owner != impl_ || data.owner != impl_)
        throw std::invalid_argument("query and batch must use the same quantizer");
    std::vector<Estimate> out(batch.size());
    for (std::size_t first = 0; first < out.size(); first += 64) {
        alignas(64) float scores[64];
        const auto count = std::min<std::size_t>(64, out.size() - first);
        impl_->score_tile(q.data_->tables, data.codes.data() + (first/64)*impl_->tile_bytes(), count, scores);
        for (std::size_t j = 0; j < count; ++j)
            out[first + j] = finish_estimate(scores[j], q.data_->coarse, q.data_->squared_norm,
                                             data.norms[first + j], data.factors[first + j]);
    }
    return out;
}
} // namespace e8q
