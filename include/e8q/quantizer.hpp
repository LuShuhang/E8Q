#pragma once

#include "rotation.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <utility>

namespace e8q {

struct EncodedVector {
    std::vector<std::uint8_t> codes;
    float add = 0, rescale = 0, error = 0, squared_norm = 0;
    unsigned bits_per_8d = 8;
};

struct Estimate {
    float squared_l2;
    float inner_product;
    float l2_confidence_radius;  // Geometric radius: encoding error factor × query-to-centroid norm.
};

class PreparedQuery;
class EncodedBatch;

// All inputs are contiguous float32 vectors in the original coordinate system.
// A null centroid denotes the origin. A codec owns a copy of its centroid.
class Quantizer {
  public:
    // entries is the caller-selected length of each half-table (16, 32, or 64).
    explicit Quantizer(std::size_t dimension, std::size_t entries,
                       const float* centroid = nullptr);
    Quantizer(std::size_t dimension, std::size_t entries, const float* centroid,
              const Rotation& rotation);
    static Quantizer subbit(std::size_t dimension, unsigned bits_per_8d,
                            const float* centroid = nullptr, const Rotation* rotation = nullptr);
    [[nodiscard]] unsigned bits_per_8d() const noexcept;
    [[nodiscard]] std::size_t entries() const noexcept;
    [[nodiscard]] const char* backend() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] std::size_t padded_dimension() const noexcept;
    [[nodiscard]] std::size_t code_bytes() const noexcept;
    [[nodiscard]] const Rotation& rotation() const;
    [[nodiscard]] EncodedVector encode(const float* vector) const;
    // Unit code direction in the rotated, padded coordinate system.
    [[nodiscard]] std::vector<float> decode_direction(const std::uint8_t* codes,
                                                      std::size_t bytes) const;
    [[nodiscard]] PreparedQuery prepare_query(const float* query) const;
    [[nodiscard]] Estimate score(const PreparedQuery& query, const EncodedVector& vector) const;
    [[nodiscard]] EncodedBatch encode_batch(const float* rows, std::size_t count) const;
    [[nodiscard]] std::vector<Estimate> scan(const PreparedQuery& query,
                                             const EncodedBatch& batch) const;

  private:
    struct Impl;
    explicit Quantizer(std::shared_ptr<Impl> impl);
    std::shared_ptr<const Impl> impl_;
};

class PreparedQuery {
    friend class Quantizer;
    struct Data;
    std::shared_ptr<const Data> data_;
    explicit PreparedQuery(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
};

class EncodedBatch {
    friend class Quantizer;
    struct Data;
    std::shared_ptr<const Data> data_;
    explicit EncodedBatch(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

  public:
    [[nodiscard]] std::size_t size() const noexcept;
};

} // namespace e8q
