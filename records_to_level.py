"""Turn tlenum --write records (from level m) into level{m+1}.tlv, verifying every realization.

record layout (little-endian, 96 bytes): uint32 a, uint32 b, int64 T, int64 w[10]
F = B (x_m = 0 half) || A (x_m = 1 half), with A, B taken from the parent level.
usage: python3 prep... ; python3 records_to_level.py level8.tlv run9  -> level9.tlv
"""
import sys, glob, numpy as np

def load_tlv(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"TLV1"
        m, Wl = np.fromfile(f, "<i4", 2); k = int(np.fromfile(f, "<i8", 1)[0]); m = int(m); Wl = int(Wl)
        tabs = np.fromfile(f, "<u8", k * Wl).reshape(k, Wl)
    return m, Wl, k, tabs

def main(parent, rundir):
    m, Wl, k, tabs = load_tlv(parent)
    N = 1 << m; nv = m + 1; NF = 1 << nv; Wf = max(1, NF // 64)
    rec = np.dtype([("a", "<u4"), ("b", "<u4"), ("T", "<i8"), ("w", "<i8", (10,))])
    files = sorted(glob.glob(f"{rundir}/records_*.bin"))
    R = np.concatenate([np.fromfile(f, dtype=rec) for f in files]) if files else np.zeros(0, dtype=rec)
    order = np.lexsort((R["b"], R["a"])); R = R[order]
    bits = np.unpackbits(tabs.view(np.uint8), axis=1, bitorder="little")[:, :N]
    F = np.concatenate([bits[R["b"]], bits[R["a"]]], axis=1).astype(bool)          # (r, 2N)
    W = R["w"][:, :nv]; T = R["T"]
    pts = ((np.arange(NF)[:, None] >> np.arange(nv)[None, :]) & 1).astype(np.int64)
    bad = 0
    for c0 in range(0, len(R), 200000):
        S = W[c0:c0 + 200000] @ pts.T
        ok = ((S >= T[c0:c0 + 200000, None]) == F[c0:c0 + 200000]).all(1)
        bad += int((~ok).sum())
    assert bad == 0, f"{bad} records fail verification"
    pad = Wf * 64 - NF
    Fb = F if not pad else np.concatenate([F, np.zeros((len(F), pad), bool)], axis=1)
    packed = np.packbits(Fb, axis=1, bitorder="little").view("<u8")
    out = f"level{nv}.tlv"
    with open(out, "wb") as f:
        f.write(b"TLV1"); np.array([nv, Wf], "<i4").tofile(f); np.array([len(R)], "<i8").tofile(f)
        packed.tofile(f); W.astype("<i8").tofile(f); T.astype("<i8").tofile(f)
    print(f"{out}: {len(R):,} functions on {nv} variables, all realizations verified; max weight {int(W.max()) if len(R) else 0}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
