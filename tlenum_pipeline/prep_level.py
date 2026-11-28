"""Convert level{m}.npz (from build_level.py) to level{m}.tlv for tlenum.
layout: 'TLV1', int32 m, int32 Wl (64-bit words per table), int64 k, uint64 tabs[k][Wl], int64 W[k][m], int64 T[k]
usage: python3 prep_level.py 8
"""
import sys, numpy as np
m = int(sys.argv[1]); d = np.load(f"level{m}.npz")
N = 1 << m; Wl = max(1, N // 64)
bits = np.unpackbits(d["tabs"], axis=1, bitorder="little")[:, :N]
pad = Wl * 64 - N
if pad: bits = np.concatenate([bits, np.zeros((bits.shape[0], pad), dtype=bits.dtype)], axis=1)
tabs = np.packbits(bits, axis=1, bitorder="little").view("<u8")
W = d["W"].astype("<i8"); T = d["T"].astype("<i8"); k = len(T)
assert W.shape == (k, m)
with open(f"level{m}.tlv", "wb") as f:
    f.write(b"TLV1"); np.array([m, Wl], "<i4").tofile(f); np.array([k], "<i8").tofile(f)
    tabs.tofile(f); W.tofile(f); T.tofile(f)
print(f"level{m}.tlv: k={k:,}, m={m}, {Wl} words/table, max weight {int(W.max()) if k else 0}")
