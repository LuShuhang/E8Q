# E8Q

E8Q is an 8-dimensional lattice quantizer for IVF-L2 vector search. The
algorithm is described in the [E8Q technical report](E8Q%20technical%20report.pdf).

## 1. Environment Requirements

- Compiler
  - GCC >= 9 or Clang >= 10
- Build System
  - CMake >= 3.16
- Optional
  - OpenMP for parallel index construction
  - AVX2 or AVX-512 VBMI for accelerated search

---

## 2. Clone & Configure

```bash
git clone git@github.com:LuShuhang/E8Q.git
cd E8Q
```

---

## 3. Build

```bash
cmake -S . -B release -DCMAKE_BUILD_TYPE=Release
cmake --build release -j
```

---

## 4. Run

Run the minimal build-and-search example:

```bash
./release/e8q_basic_search
```

The public API is declared in `include/e8q/ivf_index.hpp`. Its quantization
budget is configured in bits per 8D block:

| `bits_per_8d` | `fastscan` | Search mode |
| --- | --- | --- |
| `8` | `false` | E8Q-240 with exact-distance refinement |
| `8` (default) | `true` | CA256 FastScan with exact-distance refinement |
| `4` | `false` | 4-bit low-bit E8Q |
| `4` | `true` | 4-bit low-bit E8Q with FastScan |
| `5`, `6`, `7` | `false` | Low-bit E8Q with packed LUT scan |

The default configuration uses CA256 FastScan with `8 bits/8D`, equivalent to
`1 bit/dim`. Set `fastscan=false` explicitly to use the E8Q-240 path.
