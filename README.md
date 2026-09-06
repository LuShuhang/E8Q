# E8Q

E8Q is a training-free 8D lattice quantizer for IVF-L2 vector search. It
implements the E8Q technical report's three variants through one compact C++17
API:

| `bits_per_8d` | `fastscan` | Quantizer and search path |
| --- | --- | --- |
| `8` (default) | `false` | Original E8Q-240 with lower-bound exact-L2 refinement |
| `8` | `true` | CFS-256 Split64 FastScan with scalar fallback |
| `4` | `false` | 16-code symmetry-preserving CFS codebook |
| `4` | `true` | PQ-style 4-bit SIMD LUT scan with scalar fallback |
| `5`, `6`, `7` | `false` | Symmetry-preserving CFS subsets with fused pair LUTs |

`bits_per_8d` always means the number of bits used by one 8D block. The
default `8 bits/8D` is exactly `1 bit/dim`; `4 bits/8D` is `0.5 bit/dim`.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/e8q_basic_search
```

For standalone use, `build(base, nb, num_threads)` deterministically trains an
IVF-L2 coarse quantizer and assigns the base vectors. For pipelines that already
train IVF centroids, the second `build` overload accepts row-major centroids and
one assignment per vector, avoiding duplicated coarse training.

## Minimal API

```cpp
#include <e8q/ivf_index.hpp>

e8q::IndexConfig config;
config.dimension = dim;
config.num_clusters = nlist;
config.bits_per_8d = 8;  // default: 1 bit/dim
config.fastscan = false;

e8q::IVFIndex index(config);
index.build(base, nb, 32);  // self-contained IVF training + E8Q encoding
index.save("e8q.index");

// 8-bit E8Q uses lower bounds and exact L2 from the external base array.
index.search(query, base, k, nprobe, ids, distances);

// Low-bit E8Q (4--7 bits/8D) performs estimate-only ranking.
// index.search(query, k, nprobe, ids, distances);
```

The index file stores IDs, IVF metadata, compressed codes, rotation state, and
estimator factors. It never stores raw vectors. The technical report is kept in
this repository as [E8Q technical report.pdf](E8Q%20technical%20report.pdf).

## License and Attribution

E8Q is Apache-2.0 licensed. Its IVF/FastScan engineering structure was
developed with reference to the original 1-bit RaBitQ SIGMOD 2024 code release.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
