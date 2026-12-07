# E8Q 1.0.0

E8Q is a low-bit directional quantizer for vector search. Its training-free codebook is derived from the roots of the E₈ lattice. At one bit per dimension, it quantizes eight-dimensional subvectors with near-optimal expected quantization similarity. For this one-bit quantizer, the paper derives an unbiased distance estimator and a tight error bound.

This library implements E8Q-FS, the FastScan variant that uses lookup tables in SIMD registers, and sub-bit quantization down to 0.5 bits per dimension through block-wise codeword selection. [arXiv paper](https://arxiv.org/abs/2612.06162) · [Technical Report (PDF)](https://github.com/LuShuhang/E8Q/blob/main/E8Q-technical-report.pdf)

## 1. Environment Requirements

- **Compiler** — GCC or Clang with C++17 support.
- **Build system** — CMake 3.16 or later.
- **Optional**
  - OpenMP for parallel index construction.
  - AVX2 or AVX-512 VBMI on x86, or NEON on AArch64, for accelerated search.
  - Python 3.9 or later and NumPy 1.22 or later for the Python bindings.

---

## 2. Clone & Configure

```sh
git clone https://github.com/LuShuhang/E8Q.git
cd E8Q
```

From the source directory, configure a release build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

---

## 3. Build

```sh
cmake --build build --parallel
```

To use E8Q in another CMake project, run `cmake --install build --prefix "$PWD/build/install"`. Add that prefix to `CMAKE_PREFIX_PATH`, call `find_package(e8q 1.0 CONFIG REQUIRED)` and link your target to `e8q::e8q`.

For the Python bindings, install from the source directory.

```sh
python -m pip install .
```

---

## 4. Run

Run the C++ example to build an IVF index and search for the nearest vectors. [Example source](examples/basic_search.cpp)

```sh
./build/e8q_basic_search
```

The code budget is measured in bits per eight-dimensional block after padding. [IVF API](include/e8q/ivf_index.hpp) · [Standalone quantizer example](examples/basic_quantize.cpp)

| Bits per 8D block | Bits per dimension | IVF search mode |
| ---: | ---: | --- |
| 8 | 1 | FastScan. Choose 16, 32 or 64 table entries. Surviving candidates are ranked by exact squared L2. |
| 4 | 4/8 | 16-entry PQ-style FastScan by default. Returns estimated squared L2. |
| 5, 6, 7 | 5/8, 6/8, 7/8 | Scans packed codes and returns estimated squared L2. |

With the Python bindings installed, run `python examples/basic_search.py` or try a batched query.

```python
import numpy as np
import e8q

rng = np.random.default_rng(42)
vectors = rng.standard_normal((512, 96), dtype=np.float32)
queries = rng.standard_normal((4, 96), dtype=np.float32)

index = e8q.IVFIndex(dimension=96, num_clusters=8, entries=32)
index.build(vectors, threads=1)
ids, squared_l2 = index.search(queries, k=10, nprobe=4)
```

For a sub-bit index, use `e8q.IVFIndex.subbit(96, 8, bits_per_8d=4)` with the same `build` and `search` calls. Use `save(path)` for either index. Reopen an 8-bit index with `e8q.IVFIndex.load(path, entries=32)` and a sub-bit index with `e8q.IVFIndex.load_subbit(path)`. [Python example](examples/basic_search.py)

## Project Structure

```text
E8Q/
├── include/e8q/               # Public C++ API
│   ├── ivf_index.hpp          # Build, search, save and load an index
│   ├── quantizer.hpp          # Encode vectors and estimate distances
│   └── rotation.hpp           # Create and apply rotations
├── src/                       # IVF index, codebooks and packed encodings
│   └── kernels/               # Portable and SIMD FastScan kernels
├── python/                    # NumPy bindings and the e8q package
├── examples/
│   ├── basic_search.cpp       # Build and query an IVF index
│   ├── basic_quantize.cpp     # Encode and score a vector
│   └── basic_search.py        # Run full-rate and sub-bit search
├── third_party/               # Bundled dependencies
├── cmake/                     # CMake package configuration template
├── CMakeLists.txt             # C++ build and installation
├── pyproject.toml             # Python package configuration
└── E8Q-technical-report.pdf   # Companion technical report
```

## Citation

```bibtex
@misc{lu2026e8q,
  title = {{E8Q}: Near-Optimal Low-Bit Vector Quantization Leveraging {$E_8$} Lattice Geometry for Fast Vector Search},
  author = {Shuhang Lu and Yitong Song and Pengcheng Zhang and Minghui Jiang and Jianliang Xu and Xuanhe Zhou and Fan Wu},
  year = {2026},
  eprint = {2612.06162},
  archivePrefix = {arXiv},
  primaryClass = {cs.DB}
}
```
