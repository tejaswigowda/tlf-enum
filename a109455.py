"""A109455(n) from a stored level file: sum over canonical F of prod over relevant symmetric blocks (b+1).
usage: python3 a109455.py levelN.tlv"""
import sys, numpy as np, struct
f = sys.argv[1]
hdr = open(f, 'rb').read(20)
m, W, k = struct.unpack('<IIQ', hdr[4:20])
N = 1 << m
tabs = np.memmap(f, dtype='<u8', mode='r', offset=20, shape=(k, W))
pts = np.arange(N)
def flip(i): return pts ^ (1 << i)
def swap(i, j):
    bi = (pts >> i) & 1; bj = (pts >> j) & 1
    return pts ^ ((bi ^ bj) << i) ^ ((bi ^ bj) << j)
total = 0; CH = 100000
for s in range(0, k, CH):
    t = np.asarray(tabs[s:s + CH])
    bits = np.unpackbits(t.view(np.uint8), axis=1, bitorder='little').astype(bool)[:, :N]
    rel = np.stack([(bits != bits[:, flip(i)]).any(1) for i in range(m)], 1)
    sym = np.stack([(bits == bits[:, swap(i, i + 1)]).all(1) for i in range(m - 1)], 1)
    prod = np.ones(len(t), dtype=object)
    for r in range(len(t)):
        p = 1; run = 0
        for i in range(m):
            if not rel[r, i]:
                if run: p *= run + 1
                run = 0; continue
            if run and sym[r, i - 1]: run += 1
            else:
                if run: p *= run + 1
                run = 1
        if run: p *= run + 1
        prod[r] = p
    total += int(sum(prod))
print(f"A109455({m}) = {total:,}  from {k:,} canonical functions")
