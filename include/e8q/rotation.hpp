#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace e8q {

enum class RotationKind : std::uint8_t { Dense = 1, FhtKac = 2 };

// Shared preprocessing state. Import the same matrix or sign bytes when two
// indexes must use the same transform. Matrices must be orthogonal (up to FP32
// rounding); from_matrix validates shape/finite entries, not orthogonality.
// Row vectors multiply the supplied matrix on the right.
class Rotation {
  public:
    // Four signed FHT/Kac rounds, as in the original E8Q index.
    static Rotation fht_kac(std::size_t dimension, std::uint64_t seed = 0);
    static Rotation random(std::size_t dimension, std::uint64_t seed = 0);
    static Rotation from_matrix(std::size_t dimension, std::size_t padded_dimension,
                                const float* row_major_matrix);
    static Rotation from_signs(std::size_t dimension, const std::uint8_t* signs,
                               std::size_t bytes);
    [[nodiscard]] RotationKind kind() const noexcept;
    [[nodiscard]] std::size_t dimension() const noexcept;
    [[nodiscard]] std::size_t padded_dimension() const noexcept;
    [[nodiscard]] const std::vector<float>& matrix() const noexcept;
    [[nodiscard]] const std::vector<std::uint8_t>& signs() const noexcept;

    // Construction follows RaBitQ's FP32 projection convention. Buffers must not overlap.
    void apply(const float* input, float* output) const;
    void apply_rows(const float* input, std::size_t count, float* output,
                    std::size_t threads = 1) const;
    // The original E8Q query and database use the same FP32 rotation.
    void apply_query(const float* input, float* output) const;
    void apply_queries(const float* input, std::size_t count, float* output) const;

  private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit Rotation(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
};
} // namespace e8q
