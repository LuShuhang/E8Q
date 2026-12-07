# Kernel origins

The query-table builders, code maps and integer accumulators come from the E8Q authors' FastScan implementation. The hardware adapters expose those kernels through a common interface and convert between the on-disk and kernel sign conventions.

- `fig4_layout.hpp` and `original_fig4_layout.hpp` implement the Intel Figure 4 kernels. They use the published CA256 codebook under `rabitqlib/quantization`.
- `estimation.inc` contains the E8Q portion of `t4_e2e_v3.cpp`, including its direct, product and sign layouts. `neon_sign.hpp` supplies the AArch64 sign accumulator.
- `signed32.inc` contains the signed 32-entry table expansion and packed accumulator from the x86 `layout.hpp`.

The 64-row IVF loop and structural encoder follow `IVF_CA256_FASTSCAN`. The 4–7-bit codebooks and paired FP32 tables follow the original CFS block-half implementation. The HNSW dependency in `third_party/hnswlib` includes its original license; its stream I/O and per-query search depth are adapted for the library interface.

All E8Q kernels are distributed under the package license.
