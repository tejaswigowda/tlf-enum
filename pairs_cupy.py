"""Fallback for pairs.cu when nvcc is not installed: same kernel through CuPy (NVRTC).
pip install cupy-cuda12x   (runs on CUDA 13 drivers)
usage: python3 pairs_cupy.py pairs_in_8.bin counts_8.bin
"""
import sys, time, numpy as np, cupy as cp
src = open("pairs.cu").read()
kernel = src[src.index("template <int W>"):src.index("template <int W>\nvoid run")]
code = "typedef unsigned long long uint64_t;\n" + kernel
f = open(sys.argv[1], "rb")
m, W = (int(v) for v in np.fromfile(f, "<i4", 2)); k = int(np.fromfile(f, "<i8", 1)[0])
tabs = np.fromfile(f, "<u8", k * W); req = np.fromfile(f, "<u8", k * W)
mod = cp.RawModule(code=code, options=("-std=c++17",), name_expressions=[f"count_pairs<{W}>"])
fn = mod.get_function(f"count_pairs<{W}>")
dT, dR = cp.asarray(tabs), cp.asarray(req); dC = cp.zeros(k, dtype=cp.uint64)
threads = 256; blocks = (k + threads - 1) // threads
print(f"level m={m}: k={k:,}, {W} words/table, {k*k:.3e} pair tests", flush=True)
t0 = time.time()
fn((blocks,), (threads,), (dT, dR, np.int64(k), dC), shared_mem=threads * W * 8)
cp.cuda.Device().synchronize()
counts = cp.asnumpy(dC)
print(f"candidate pairs for level {m+1}: {int(counts.sum())}   (max per A {int(counts.max())})   {time.time()-t0:.1f} s")
counts.astype("<u8").tofile(sys.argv[2])
