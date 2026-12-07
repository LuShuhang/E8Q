import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import e8q

def example_entries():
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return 32
    if machine not in {"x86_64", "amd64", "i386", "i686"}:
        return 16
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        info = cpuinfo.read_text().lower()
    elif platform.system() == "Darwin":
        info = subprocess.check_output(["sysctl", "-n", "machdep.cpu.vendor",
                                        "machdep.cpu.leaf7_features"], text=True).lower()
    else:
        vendor = os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()).lower()
        # NumPy reports ISA availability to this process, including the OS state.
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as features
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__ as features
        info = vendor + (" avx512f" if features.get("AVX512F", False) else "")
    if "avx512f" in info:
        if "genuineintel" in info:
            return 64
        if "authenticamd" in info:
            return 32
    return 16


entries = example_entries()
rng = np.random.default_rng(42)
vectors = rng.standard_normal((512, 96)).astype("float32")
codec = e8q.Quantizer(96, entries=entries)
encoded = codec.encode_batch(vectors[:32])
l2, inner_product, radius = codec.scan(codec.prepare_query(vectors[0]), encoded)
print("First estimated squared distance:", l2[0])

index = e8q.IVFIndex(96, 8, entries=entries)
index.build(vectors, threads=1)
ids, distances = index.search(vectors[0], k=4, nprobe=8)
print("Nearest IDs:", ids, "squared distances:", distances)

# A 4-bit code per 8D block selects the PQ-style 16-entry FastScan.
compact = e8q.IVFIndex.subbit(96, 8, bits_per_8d=4)
compact.build(vectors, threads=1)
ids, estimates = compact.search(vectors[0], k=4, nprobe=8)
print(compact.backend, ids, estimates)
