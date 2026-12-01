"""Write the binary input for pairs.cu from level{m}.npz.

For each canonical function A on m variables (the A side of level m+1), store its truth table and
its required mask R(A) = OR_i shift_i(A restricted to x_i = 0): a candidate B must satisfy
B <= A and R(A) <= B (the order conditions of Section 7.1).

file layout (little-endian): int32 m, int32 W (64-bit words per table), int64 k,
                             uint64 tabs[k][W], uint64 req[k][W]
usage: python3 prep_pairs.py 8   -> pairs_in_8.bin
"""
import sys, numpy as np
from build_level import load

def main(m):
    L = load(f"level{m}.npz")
    A = L["tabs"]                       # bool (k, N)
    k, N = A.shape
    idx = np.arange(N)
    R = np.zeros_like(A)
    for i in range(m):
        z = idx[((idx >> i) & 1) == 0]  # points with x_i = 0
        R[:, z + (1 << i)] |= A[:, z]
    W = max(1, N // 64)
    def words(Bm):
        pad = W * 64 - N
        if pad: Bm = np.concatenate([Bm, np.zeros((k, pad), dtype=bool)], axis=1)
        return np.packbits(Bm, axis=1, bitorder="little").view("<u8")
    with open(f"pairs_in_{m}.bin", "wb") as f:
        np.array([m, W], dtype="<i4").tofile(f)
        np.array([k], dtype="<i8").tofile(f)
        words(A).tofile(f)
        words(R).tofile(f)
    print(f"wrote pairs_in_{m}.bin: k={k:,} functions, {W} words per table")

if __name__ == "__main__":
    main(int(sys.argv[1]))
